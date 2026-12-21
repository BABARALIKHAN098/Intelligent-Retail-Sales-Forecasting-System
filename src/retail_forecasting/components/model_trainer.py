"""Train, select, refit and publish one versioned 28-day demand forecast."""

import gc
import json
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from ..constants import PROJECT_ROOT
from ..entity.artifact_entity import FeatureEngineeringArtifact, ModelTrainerArtifact
from ..entity.config_entity import ModelTrainerConfig
from ..exceptions import ModelTrainerError
from ..utils.common import file_hash
from ..utils.logger import get_logger
from .forecast_model import ForecastBundle, encode, predict_matrix
from .trainer_tracking import Tracking
from .training_data import Scores, inspect_features, prepare, read_window, require, sample_window

logger = get_logger(__name__)
BASELINE = "seasonal_naive"


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def vocabulary(frame, columns):
    return {k: sorted(frame[k].dropna().unique().tolist()) for k in columns}


def fit(kind, matrix, y, names, categories, cfg):
    """Fit one native booster on every row in this partition, without early stopping."""
    params = dict(dict(cfg.models)[kind])
    rounds = params.pop("n_estimators")
    cat = [i for i, k in enumerate(names) if k in categories]
    if kind == "lightgbm":
        import lightgbm as lgb

        dataset = lgb.Dataset(matrix, label=y, feature_name=list(names), categorical_feature=cat)
        params.update(
            objective="regression",
            verbosity=-1,
            seed=cfg.random_state,
            num_threads=cfg.threads,
            force_col_wise=True,
            deterministic=True,
        )
        return lgb.train(params, dataset, num_boost_round=rounds)
    import xgboost as xgb

    params.update(
        objective="reg:squarederror", tree_method="hist", seed=cfg.random_state, nthread=cfg.threads
    )
    types = ["c" if i in cat else "q" for i in range(len(names))]
    dataset = xgb.QuantileDMatrix(
        matrix,
        label=y,
        feature_types=types,
        feature_names=list(names),
        max_bin=params["max_bin"],
        nthread=cfg.threads,
    )
    return xgb.train(params, dataset, num_boost_round=rounds)


def choose(results):
    # Stable name tie-break avoids selecting based on test scores or iteration order.
    return min(results, key=lambda name: (results[name]["validation"]["mae"], name))


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig):
        self.config = config
        self.names = config.features.predictors
        self.candidates = [BASELINE, *dict(config.models)]

    def _select(self, groups, days, splits, folder, tracking):
        cfg = self.config
        cutoff = splits["train"]["last_day"]
        train = {k: Scores(1) for k in self.candidates}
        valid = {k: Scores(cfg.forecast_horizon) for k in self.candidates}
        elapsed = dict.fromkeys(self.candidates, 0.0)
        for i, (key, parts) in enumerate(sorted(groups.items()), 1):
            logger.info("Selection partition %d/%d %s", i, len(groups), key)
            data = read_window(parts, days, 0, cutoff)
            validation = read_window(parts, days, cutoff, splits["validation"]["last_day"])
            # Learn categories solely from this partition's training window.
            cats = vocabulary(data, cfg.categorical)
            x = encode(data, self.names, cats)
            y = data[cfg.features.target].to_numpy(copy=True)
            xv = encode(validation, self.names, cats)
            yv = validation[cfg.features.target].to_numpy(copy=True)
            del data, validation
            baseline = x[:, self.names.index("lag_28")]
            available = np.tile(np.arange(cutoff) >= cfg.forecast_horizon, len(y) // cutoff)
            train[BASELINE].update(y[available], baseline[available])
            valid[BASELINE].update(yv, predict_matrix(BASELINE, None, xv, self.names, cfg.threads))
            for kind in self.candidates[1:]:
                started = time.perf_counter()
                logger.info("Fitting %s on %d rows", kind, len(y))
                model = fit(kind, x, y, self.names, cats, cfg)
                elapsed[kind] += time.perf_counter() - started
                predictions = predict_matrix(kind, model, xv, self.names, cfg.threads)
                valid[kind].update(yv, predictions)
                tracking.log_values({}, {
                    f"partition_{kind}_validation_mae": np.abs(yv - predictions).mean(),
                    f"progress_{kind}_fit_seconds": elapsed[kind],
                }, step=i)
                fitted = predict_matrix(kind, model, x, self.names, cfg.threads)
                train[kind].update(y[available], fitted[available])
                del fitted
                logger.info(
                    "%s partition validation MAE %.5f", kind, np.abs(yv - predictions).mean()
                )
                del model
                gc.collect()
            del x, y, xv, yv, baseline
        comparison = {}
        for k in self.candidates:
            n = splits["train"]["rows"]
            excluded = cfg.forecast_horizon * (n // cutoff)
            training = train[k].report(n - excluded)
            training.update(excluded=excluded, coverage=(n - excluded) / n)
            comparison[k] = dict(
                train=training,
                validation=valid[k].report(splits["validation"]["rows"]),
                fit_seconds=elapsed[k],
            )
        save(folder / "model_comparison.json", comparison)
        winner = choose(comparison)
        logger.info(
            "Locked %s at validation MAE %.6f", winner, comparison[winner]["validation"]["mae"]
        )
        return winner, comparison

    def _refit(self, groups, days, splits, winner, bundle, tracking):
        """Freeze selection, fit through the validation boundary, then score the final horizon."""
        cfg = self.config
        stop = splits["validation"]["last_day"]
        scores = Scores(cfg.forecast_horizon)
        manifest = dict(
            kind=winner, predictors=self.names, partition_by=cfg.partition_by, groups={}
        )
        totals = np.zeros((2, cfg.test_days))
        importances = np.zeros(len(self.names))
        samples = []
        residuals = []
        started = time.perf_counter()
        with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as z:
            for i, (key, parts) in enumerate(sorted(groups.items()), 1):
                logger.info("Refit %s partition %d/%d", winner, i, len(groups))
                data = read_window(parts, days, 0, stop)
                cats = vocabulary(data, cfg.categorical)
                model = None
                content = b""
                if winner != BASELINE:
                    matrix = encode(data, self.names, cats)
                    labels = data[cfg.features.target].to_numpy(copy=True)
                    del data
                    model = fit(winner, matrix, labels, self.names, cats, cfg)
                    del matrix, labels
                    if winner == "lightgbm":
                        content = model.model_to_string().encode()
                        importances += model.feature_importance(importance_type="gain")
                    else:
                        content = bytes(model.save_raw(raw_format="ubj"))
                        gains = model.get_score(importance_type="total_gain")
                        importances += np.array([gains.get(k, 0) for k in self.names])
                else:
                    del data
                entry = f"partition-{i}"
                z.writestr(entry, content)
                manifest["groups"][json.dumps(list(key))] = dict(file=entry, categories=cats)
                test = read_window(parts, days, stop, days)
                y = test[cfg.features.target].to_numpy()
                pred = predict_matrix(
                    winner, model, encode(test, self.names, cats), self.names, cfg.threads
                )
                scores.update(y, pred)
                totals += np.stack([y, pred]).reshape(2, -1, cfg.test_days).sum(axis=1)
                residuals.append(y - pred)
                samples.append((test[list(self.names)].iloc[:3].copy(), pred[:3].copy()))
                tracking.log_values({}, {"refit_partitions_completed": i}, step=i)
                del model, test
                gc.collect()
            z.writestr("manifest.json", json.dumps(manifest))
        sample = pd.concat([x for x, _ in samples], ignore_index=True)
        expected = np.concatenate([v for _, v in samples])
        np.testing.assert_allclose(
            ForecastBundle(bundle).predict(sample), expected, rtol=1e-5, atol=1e-6
        )
        return (
            scores.report(splits["test"]["rows"]),
            time.perf_counter() - started,
            sample,
            expected,
            totals,
            np.concatenate(residuals),
            importances,
        )

    def _save_model(self, folder, bundle, sample, expected):
        import mlflow
        from mlflow.models import ModelSignature
        from mlflow.types import ColSpec, Schema

        # The signature accepts null event labels and nullable numeric history without integer casts.
        signature = ModelSignature(
            inputs=Schema(
                [
                    ColSpec("string" if k in self.config.categorical else "double", k)
                    for k in self.names
                ]
            ),
            outputs=Schema([ColSpec("double")]),
        )
        model_dir = folder / "model"
        requirements = [
            f"{name}=={version(name)}"
            for name in ("mlflow", "numpy", "pandas", "lightgbm", "xgboost")
        ]
        mlflow.pyfunc.save_model(
            path=str(model_dir),
            python_model=str(Path(__file__).with_name("mlflow_forecast.py")),
            artifacts={"bundle": str(bundle)},
            code_paths=[str(Path(__file__).with_name("forecast_model.py"))],
            signature=signature,
            pip_requirements=requirements,
        )
        self._verify_model(model_dir, sample, expected)
        return model_dir

    def _verify_model(self, path, sample, expected):
        import mlflow

        frame = sample.copy()
        for name in self.names:
            if name not in self.config.categorical:
                frame[name] = frame[name].astype("float64")
        loaded = mlflow.pyfunc.load_model(str(path))
        np.testing.assert_allclose(loaded.predict(frame), expected, rtol=1e-5, atol=1e-6)

    def track_mlflow(self, tracking, folder, params, metrics, sample, expected):
        """Publish and verify the exact evaluated bundle inside the current DagsHub run."""
        scalar = {}
        for split, result in metrics.items():
            for key in ("mae", "rmse", "wape", "count", "coverage"):
                scalar[f"{split}_{key}"] = result[key]
            for day, row in enumerate(result["by_horizon"], 1):
                for key in ("mae", "rmse", "wape", "count"):
                    scalar[f"{split}_day_{day:02d}_{key}"] = row[key]
        comparison = json.loads((folder / "model_comparison.json").read_text())
        for name, entry in comparison.items():
            for key in ("mae", "rmse", "wape"):
                scalar[f"{name}_validation_{key}"] = entry["validation"][key]
            scalar[f"{name}_fit_seconds"] = entry["fit_seconds"]
        scalar["refit_and_test_seconds"] = params.pop("refit_and_test_seconds")
        tracking.log_values({}, scalar)
        files = [
            "split_manifest.json",
            "feature_dictionary.json",
            "configuration.json",
            "model_comparison.json",
            "evaluation_metrics.json",
            "training_report.json",
        ]
        for name in ("evaluation_metrics.json", "training_report.json"):
            tracking.upload(
                folder / "evidence" / name if name == "training_report.json" else folder / name
            )
        for name in ("model", "plots"):
            tracking.upload(folder / name, name)
            files.extend(f"{name}/{p.name}" for p in (folder / name).iterdir())
        tracking.verify(scalar, params, files)
        with TemporaryDirectory() as tmp:
            downloaded = tracking.download(Path(tmp))

            # Do not execute a downloaded model until its entire file set matches the local bytes.
            def inventory(path):
                return {
                    p.relative_to(path): file_hash(p, 1024**2)
                    for p in path.rglob("*")
                    if p.is_file()
                }

            require(
                inventory(downloaded) == inventory(folder / "model"), "Remote model files differ"
            )
            self._verify_model(downloaded, sample, expected)

    def run(self, artifact: FeatureEngineeringArtifact, *,
            sample_size: tuple[int, int] | None = None) -> ModelTrainerArtifact:
        cfg = self.config
        start = time.perf_counter()
        local_id = uuid4().hex
        tracking = None
        folder = None
        try:
            logger.info(
                "Starting model training feature_run=%s trainer_run=%s", artifact.run_id, local_id
            )
            r, meta, splits = inspect_features(artifact, cfg)
            window = None
            if sample_size is not None:
                window, splits = sample_window(r, *sample_size, cfg)
            tracking = Tracking(cfg)
            tags = dict(
                snapshot_id=artifact.snapshot_id,
                feature_run_id=artifact.run_id,
                transformation_run=r["transformation_run"],
                validation_run=r["validation_run"],
                trainer_run_id=local_id,
                feature_version=r["version"],
                git_commit=revision(),
            )
            if window:
                tags["data_scope"] = f"sample: first {window['series']} series, last {window['days']} days"
            tracking.start(local_id, tags)
            logger.info("MLflow experiment=%s run=%s", tracking.experiment_id, tracking.run_id)
            destination = cfg.output_dir / artifact.snapshot_id / local_id
            destination.mkdir(parents=True)
            folder = destination
            params = dict(
                horizon=cfg.forecast_horizon,
                random_state=cfg.random_state,
                primary_metric=cfg.primary_metric,
                predictor_count=len(self.names),
                partition_by=",".join(cfg.partition_by),
                preprocessing="train-only vocabulary; unknown categories and missing history as NaN",
                predictions="clip at zero",
                threads=cfg.threads,
                max_partition_rows=cfg.max_partition_rows,
                lightgbm_objective="regression",
                xgboost_objective="reg:squarederror",
                xgboost_tree_method="hist",
            )
            if window:
                params.update(data_scope=tags["data_scope"], sample_rows=window["rows"])
            for name, settings in cfg.models:
                params.update({f"{name}_{k}": v for k, v in settings})
            for name, spec in splits.items():
                logger.info(
                    "%s %s through %s: %d rows", name, spec["start"], spec["end"], spec["rows"]
                )
                params.update({f"{name}_{k}": v for k, v in spec.items() if k in ("start", "end")})
            save(folder / "configuration.json", params)
            save(folder / "split_manifest.json", splits)
            save(folder / "feature_dictionary.json", meta)
            # Prove that the authenticated store accepts artifacts before fitting any booster.
            initial_files = ["split_manifest.json", "configuration.json", "feature_dictionary.json"]
            counts = {f"{name}_rows": spec["rows"] for name, spec in splits.items()}
            tracking.log_values(params.copy(), counts)
            for name in initial_files:
                tracking.upload(folder / name)
            tracking.verify(counts, params.copy(), initial_files)
            with TemporaryDirectory(prefix="retail-fit-") as tmp:
                groups, hashes = prepare(artifact, r, cfg, Path(tmp), window)
                if window:
                    r = window
                save(folder / "input_hashes.json", hashes)
                logger.info("All %d rows staged in %d partitions", r["rows"], len(groups))
                tracking.log_values({}, {"total_partitions": len(groups)})
                winner, comparison = self._select(groups, r["days"], splits, folder, tracking)
                tracking.log_values({"selected_model": winner}, {
                    f"{name}_validation_mae": entry["validation"]["mae"]
                    for name, entry in comparison.items()
                })
                tracking.upload(folder / "model_comparison.json")
                bundle = Path(tmp) / "forecast.zip"
                test, duration, sample, expected, totals, residuals, importance = self._refit(
                    groups, r["days"], splits, winner, bundle, tracking
                )
                metrics = dict(
                    train=comparison[winner]["train"],
                    validation=comparison[winner]["validation"],
                    test=test,
                )
                save(folder / "evaluation_metrics.json", metrics)
                plots(folder / "plots", comparison, test, totals, residuals, importance, self.names)
                model_dir = self._save_model(folder, bundle, sample, expected)
            model_uri = f"runs:/{tracking.run_id}/model"
            result = dict(
                **tags,
                experiment_id=tracking.experiment_id,
                mlflow_run_id=tracking.run_id,
                model_uri=model_uri,
                best_model=winner,
                metrics=metrics,
                split_manifest=splits,
                refit_and_test_seconds=duration,
                selection_rule="lowest validation MAE then name",
                baseline_policy="lag_28. All training scores exclude the first 28 days per series.",
                fit_policy="all training rows; fixed winner refit on train plus validation",
                evaluation_utc=datetime.now(timezone.utc).isoformat(),
            )
            # Upload the evaluated summary before run closure. Local completion is the release signal.
            final = folder / "training_report.json"
            staging = folder / "evidence"
            staging.mkdir()
            save(staging / "training_report.json", dict(result, status="evaluated"))
            params.update(selected_model=winner, refit_and_test_seconds=duration)
            self.track_mlflow(tracking, folder, params, metrics, sample, expected)
            tracking.finish("FINISHED")
            temp = folder / "report.tmp"
            save(
                temp, dict(result, status="completed", duration_seconds=time.perf_counter() - start)
            )
            temp.replace(final)
            logger.info(
                "Completed trainer run %s model=%s test MAE=%.6f report=%s",
                local_id,
                winner,
                test["mae"],
                final,
            )
            return ModelTrainerArtifact(
                artifact.snapshot_id,
                artifact.run_id,
                local_id,
                "completed",
                model_dir,
                final,
                winner,
                metrics,
                folder / "model_comparison.json",
                tracking.experiment_id,
                tracking.run_id,
                model_uri,
            )
        except Exception as exc:
            run_id = tracking.run_id if tracking else None
            if run_id:
                try:
                    tracking.finish("FAILED")
                except Exception:
                    logger.warning("Unable to confirm failed MLflow run closure")
            if folder:
                try:
                    save(
                        folder / "failure.json",
                        dict(
                            status="failed",
                            trainer_run_id=local_id,
                            mlflow_run_id=run_id,
                            error_type=type(exc).__name__,
                        ),
                    )
                except OSError:
                    logger.warning("Unable to persist training failure diagnostics")
            logger.error("Training failed local=%s remote=%s", local_id, run_id)
            if isinstance(exc, ModelTrainerError):
                raise
            raise ModelTrainerError(f"Training {local_id} failed: {exc}") from exc


def plots(folder, comparison, test, totals, residuals, importance, names):
    from matplotlib.figure import Figure

    folder.mkdir()

    def chart(name, title, ylabel):
        fig = Figure(figsize=(9, 4), layout="constrained")
        ax = fig.subplots()
        ax.set(title=title, ylabel=ylabel)
        return fig, ax

    fig, ax = chart("forecast", "Daily demand across all stores", "Units")
    for values, label in zip(totals, ["Actual", "Predicted"]):
        ax.plot(np.arange(1, len(values) + 1), values, label=label)
    ax.set_xlabel("Forecast day")
    ax.legend()
    fig.savefig(folder / "forecast.png")
    fig, ax = chart("comparison", "Validation error by candidate", "MAE (units)")
    ax.bar(list(comparison), [v["validation"]["mae"] for v in comparison.values()])
    fig.savefig(folder / "comparison.png")
    fig, ax = chart("horizon", "Holdout error by day", "MAE (units)")
    ax.plot(np.arange(1, len(test["by_horizon"]) + 1), [d["mae"] for d in test["by_horizon"]])
    ax.set_xlabel("Forecast day")
    fig.savefig(folder / "horizon.png")
    fig, ax = chart("errors", "Holdout residual distribution", "Count (log scale)")
    ax.hist(residuals, bins=120, log=True)
    ax.set_xlabel("Actual minus predicted units")
    fig.savefig(folder / "errors.png")
    fig, ax = chart("bias", "Mean residual by forecast day", "Units")
    ax.bar(np.arange(1, len(totals[0]) + 1), residuals.reshape(-1, len(totals[0])).mean(axis=0))
    ax.axhline(0, color="black", lw=0.8)
    fig.savefig(folder / "residuals.png")
    if importance.any():
        fig, ax = chart("importance", "Top predictors by summed gain", "")
        idx = importance.argsort()[-12:]
        ax.barh(np.array(names)[idx], importance[idx])
        fig.savefig(folder / "importance.png")
