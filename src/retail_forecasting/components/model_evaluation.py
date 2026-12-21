"""Replay one frozen model and publish a separate, verified evaluation run."""

import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from ..entity.artifact_entity import FeatureEngineeringArtifact, ModelEvaluationArtifact, ModelTrainerArtifact
from ..entity.config_entity import ModelEvaluationConfig
from ..exceptions import ModelEvaluationError
from ..utils.logger import get_logger
from .evaluation_inputs import batches, check_signature, inspect_inputs, inventory
from .evaluation_metrics import FORECASTS, METRICS, ForecastScores, decide, reconcile
from .hierarchy_metrics import Hierarchy
from .trainer_tracking import Tracking
from .training_data import require

logger = get_logger(__name__)


def save(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf8")


def plots(folder, horizon):
    from matplotlib.figure import Figure

    days = [row["day"] for row in horizon]
    folder.mkdir()
    files = []
    for key, title in (("forecast_units", "Total units"), ("mae", "Mean absolute error"),
                       ("bias", "Mean forecast minus actual units")):
        fig = Figure(figsize=(9, 4), layout="constrained")
        ax = fig.subplots()
        if key == "forecast_units":
            ax.plot(days, [row["model"]["actual_units"] for row in horizon], label="Actual")
        if key == "bias":
            ax.axhline(0, color="gray", lw=0.8)
        for name in FORECASTS:
            ax.plot(days, [row[name][key] for row in horizon], label=name.title())
        ax.set(title=title, xlabel="Forecast day", ylabel="Units")
        ax.legend()
        path = folder / f"{key}.png"
        fig.savefig(path)
        files.append(path)
    return files


def scalar_metrics(metrics, horizon):
    values = {"mae_improvement_pct": metrics["mae_improvement_pct"]}
    for name in FORECASTS:
        for key in (*METRICS, "wrmsse"):
            values[f"{name}_{key}"] = metrics[name][key]
        for row in horizon:
            for key in METRICS:
                values[f"{name}_day_{row['day']:02d}_{key}"] = row[name][key]
    return {k: v for k, v in values.items() if v is not None}


class ModelEvaluation:
    def __init__(self, config: ModelEvaluationConfig):
        self.cfg = config

    def _replay(self, trainer, features, evidence, model, scratch, tracking):
        cfg = self.cfg
        tc = cfg.trainer
        scores = ForecastScores(evidence.splits["test"])
        hierarchy = None
        if evidence.scope["kind"] == "full":
            hierarchy = Hierarchy(scratch, tc.forecast_horizon)
        count = 0
        for sales, frame in batches(cfg, features, evidence):
            inputs = frame[list(tc.features.predictors)].copy()
            for name in inputs:
                if name not in tc.categorical:
                    inputs[name] = inputs[name].astype("float64")
            pred = np.asarray(model.predict(inputs), dtype=float)
            require(pred.shape == (len(frame),), "Expected exactly one prediction per row")
            scores.add(frame, pred)
            if hierarchy:
                hierarchy.add(sales, frame, pred)
            count += len(sales)
            tracking.log_values({}, {"processed_series": count}, step=count)
            logger.info("Evaluated %d/%d series", count, evidence.scope["series"])
        metrics, horizon, slices = scores.report()
        reconcile(cfg, trainer.metrics["test"], metrics, horizon)
        details = hierarchy.report() if hierarchy else {"reason": "incomplete_hierarchy"}
        for name in FORECASTS:
            metrics[name]["wrmsse"] = details.get(name)
            if "reason" in details:
                metrics[name]["wrmsse_reason"] = details["reason"]
        if "reason" in details:
            logger.warning("WRMSSE unavailable: %s", details["reason"])
        return metrics, horizon, slices, details

    def run(self, trainer: ModelTrainerArtifact,
            features: FeatureEngineeringArtifact) -> ModelEvaluationArtifact:
        cfg = self.cfg
        started = time.perf_counter()
        local_id = uuid4().hex
        tracking = folder = None
        closed = False
        try:
            evidence = inspect_inputs(cfg, trainer, features)
            scope = evidence.scope["kind"]
            destination = cfg.output_dir / trainer.snapshot_id / trainer.run_id / local_id
            require(destination.resolve() == destination, "Redirected output")
            destination.mkdir(parents=True)
            folder = destination
            tags = dict(evidence.parent_tags, evaluation_run_id=local_id, evaluation_scope=scope,
                        source_model_uri=trainer.model_uri)
            tags["mlflow.parentRunId"] = trainer.mlflow_run_id
            test = evidence.splits["test"]
            settings = dict(scope=scope, selected_model=trainer.best_model,
                            series_batch_size=cfg.series_batch_size, horizon=cfg.trainer.forecast_horizon,
                            test_start=test["start"], test_end=test["end"], rtol=cfg.rtol, atol=cfg.atol,
                            min_mae_improvement_pct=cfg.min_mae_improvement_pct)
            counts = {"expected_series": evidence.scope["series"], "expected_rows": test["rows"]}
            files = {"configuration.json": settings, "scope_manifest.json": evidence.scope,
                     "split_manifest.json": evidence.splits}
            for name, content in files.items():
                save(folder / name, content)

            tracking = Tracking(cfg.trainer, existing_only=True)
            with TemporaryDirectory(prefix="forecast-eval-") as tmp:
                downloaded = tracking.parent_model(trainer, evidence.parent_tags, Path(tmp))
                require(inventory(downloaded) == evidence.model_files, "Remote model differs")
                check_signature(downloaded, cfg.trainer, trainer.best_model)
                tracking.start(local_id, tags, prefix=f"retail-evaluation-{scope}")
                logger.info("Evaluating %s parent=%s child=%s", scope, trainer.mlflow_run_id,
                            tracking.run_id)
                tracking.log_values(settings, counts)
                for name in files:
                    tracking.upload(folder / name)
                import mlflow

                model = mlflow.pyfunc.load_model(str(downloaded))
                with (Path(tmp) / "hierarchy.bin").open("w+b") as scratch:
                    metrics, horizon, slices, details = self._replay(
                        trainer, features, evidence, model, scratch, tracking
                    )

            decision, reasons = decide(scope, metrics, cfg.min_mae_improvement_pct)
            artifact = ModelEvaluationArtifact(
                trainer.snapshot_id, features.run_id, trainer.run_id, local_id, "completed",
                scope, decision, reasons, trainer.best_model, trainer.model_uri, metrics,
                folder / "evaluation_report.json", tracking.experiment_id,
                trainer.mlflow_run_id, tracking.run_id,
            )
            result = asdict(artifact)
            result.pop("report_path")
            result.update(evaluated_utc=datetime.now(timezone.utc).isoformat(),
                          settings=settings, split_manifest=evidence.splits)
            outputs = {"metrics.json": metrics, "horizon.json": horizon, "slices.json": slices,
                       "hierarchy.json": details,
                       "evaluation_summary.json": dict(result, status="evaluated")}
            figures = plots(folder / "plots", horizon)
            for name, content in outputs.items():
                save(folder / name, content)
                tracking.upload(folder / name)
            for path in figures:
                tracking.upload(path, "plots")
            scalars = scalar_metrics(metrics, horizon)
            scalars["duration_seconds"] = time.perf_counter() - started
            tracking.log_values({}, scalars)
            decision_tags = {"decision": decision, "reasons": ",".join(reasons) or "none"}
            tracking.tag(decision_tags)
            names = [*files, *outputs, *(f"plots/{p.name}" for p in figures)]
            tracking.verify({**counts, **scalars, "processed_series": evidence.scope["series"]},
                            settings, names, tags={**tags, **decision_tags})
            evidence.recheck(trainer)
            tracking.finish("FINISHED")
            closed = True
            staged = folder / "report.tmp"
            save(staged, dict(result, duration_seconds=time.perf_counter() - started))
            staged.replace(artifact.report_path)
            return artifact
        except Exception as exc:
            run_id = tracking.run_id if tracking else None
            if run_id and not closed:
                try:
                    tracking.finish("FAILED")
                except Exception:
                    logger.warning("Could not confirm evaluation run closure")
            if folder:
                try:
                    save(folder / "failure.json", dict(status="failed", run_id=local_id,
                         mlflow_run_id=run_id, error_type=type(exc).__name__))
                except OSError:
                    logger.warning("Unable to persist evaluation failure diagnostics")
            logger.error("Evaluation failed local=%s remote=%s", local_id, run_id)
            raise ModelEvaluationError(f"Evaluation {local_id} failed") from exc
