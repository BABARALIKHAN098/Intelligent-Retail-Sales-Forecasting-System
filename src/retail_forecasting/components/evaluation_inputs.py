"""Resolve a frozen trainer run and stream its original series in manifest order."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from ..entity.artifact_entity import FeatureEngineeringArtifact, ModelTrainerArtifact
from ..utils.common import file_hash
from .training_data import inspect_features, require, sample_window


def digest(path):
    require(path.resolve() == path and path.is_file(), "Missing or redirected evidence")
    return file_hash(path, 1024**2)


def read(path):
    require(path.resolve() == path, "Redirected report")
    return json.loads(path.read_text(encoding="utf8"))


def identifier(value):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]+", value), "Invalid run ID")
    return value


def resolve_artifacts(cfg, report_path):
    path = Path(report_path).absolute()
    root = cfg.trainer.output_dir
    require(path.resolve() == path and path.parent.parent.parent == root
            and path.name == "training_report.json", "Expected a trainer report under its root")
    r = read(path)
    snapshot = identifier(r["snapshot_id"])
    run = identifier(r["trainer_run_id"])
    feature_id = identifier(r["feature_run_id"])
    folder = root / snapshot / run
    require(path.parent == folder and r["status"] == "completed", "Incomplete or misplaced trainer")
    trainer = ModelTrainerArtifact(
        snapshot, feature_id, run, r["status"], folder / "model", path, r["best_model"],
        r["metrics"], folder / "model_comparison.json", identifier(r["experiment_id"]),
        identifier(r["mlflow_run_id"]), r["model_uri"],
    )
    base = cfg.trainer.features.output_dir / snapshot / feature_id
    feature_path = base / "feature_engineering_report.json"
    f = read(feature_path)
    features = FeatureEngineeringArtifact(
        snapshot, r["transformation_run"], feature_id, f["status"], base, feature_path,
        base / "feature_dictionary.json", f["rows"], len(f["predictors"]),
    )
    return trainer, features


def inventory(folder):
    require(folder.resolve() == folder and folder.is_dir(), "Invalid model directory")
    files = {}
    for path in folder.rglob("*"):
        require(path.resolve() == path, "Redirected model file")
        if path.is_file():
            files[path.relative_to(folder).as_posix()] = digest(path)
    require("MLmodel" in files, "Missing MLflow model")
    return files


def check_signature(folder, cfg, winner):
    metadata = yaml.safe_load((folder / "MLmodel").read_text(encoding="utf8"))
    signature = metadata["signature"]
    inputs = [{"name": k, "type": "string" if k in cfg.categorical else "double",
               "required": True} for k in cfg.features.predictors]
    require(json.loads(signature["inputs"]) == inputs and
            json.loads(signature["outputs"]) == [{"type": "double", "required": True}],
            "Model signature mismatch")
    flavor = metadata["flavors"]["python_function"]
    bundle = "artifacts/forecast.zip"
    require(flavor["artifacts"]["bundle"]["path"] == bundle and flavor["code"] == "code"
            and (folder / "code/forecast_model.py").is_file()
            and (folder / "mlflow_forecast.py").is_file(), "Invalid forecast packaging")
    with ZipFile(folder / bundle) as archive:
        spec = json.loads(archive.read("manifest.json"))
        require(spec["kind"] == winner and tuple(spec["predictors"]) == cfg.features.predictors
                and tuple(spec["partition_by"]) == cfg.partition_by and spec["groups"],
                "Wrong estimator or feature order")
        for group in spec["groups"].values():
            require(set(group["categories"]) == set(cfg.categorical)
                    and group["file"] in archive.namelist(), "Missing fitted preprocessing")


@dataclass
class Evidence:
    source: dict
    scope: dict
    splits: dict
    hashes: dict
    model_files: dict
    parent_tags: dict

    def recheck(self, trainer):
        for path, value in self.hashes.items():
            require(digest(path) == value, "Input changed during evaluation")
        require(inventory(trainer.model_path) == self.model_files, "Model changed during evaluation")


def inspect_inputs(cfg, trainer, features):
    tc = cfg.trainer
    require(resolve_artifacts(cfg, trainer.report_path) == (trainer, features),
            "Artifacts disagree with saved reports")
    folder = trainer.report_path.parent
    paths = [trainer.report_path, trainer.comparison_path, features.report_path,
             features.dictionary_path]
    paths += [folder / name for name in ("configuration.json", "evaluation_metrics.json",
              "feature_dictionary.json", "split_manifest.json", "input_hashes.json")]
    hashes = {p: digest(p) for p in paths}
    r = read(trainer.report_path)
    f, dictionary, splits = inspect_features(features, tc)
    params = read(folder / "configuration.json")
    winner = trainer.best_model
    require(winner in {"seasonal_naive", *dict(tc.models)}
            and read(trainer.comparison_path)[winner]["validation"] == trainer.metrics["validation"]
            and trainer.model_uri == f"runs:/{trainer.mlflow_run_id}/model"
            and read(folder / "evaluation_metrics.json") == trainer.metrics
            and read(folder / "feature_dictionary.json") == dictionary
            and r["validation_run"] == f["validation_run"]
            and r["feature_version"] == tc.features.version
            and params["horizon"] == tc.forecast_horizon == 28
            and params["predictor_count"] == len(tc.features.predictors),
            "Inconsistent trainer evidence")
    tags = {k: r[k] for k in ("snapshot_id", "feature_run_id", "trainer_run_id",
                              "validation_run", "transformation_run", "feature_version")}
    window = f
    rule = r.get("data_scope")
    require(rule == params.get("data_scope"), "Conflicting sampling rules")
    if rule is not None:
        match = re.fullmatch(r"sample: first ([1-9][0-9]*) series, last ([1-9][0-9]*) days", rule)
        require(match, "Unknown sampling rule")
        window, splits = sample_window(f, *map(int, match.groups()), tc)
        require(params["sample_rows"] == window["rows"], "Sample size mismatch")
        tags["data_scope"] = rule
    else:
        require("sample_rows" not in params, "Missing sampling rule")
    require(splits == r["split_manifest"] == read(folder / "split_manifest.json")
            and all(params[f"{name}_{key}"] == split[key]
                    for name, split in splits.items() for key in ("start", "end")),
            "Split dates or counts disagree")
    require(sum(p["rows"] for p in f["parts"]) == f["rows"], "Feature inventory count mismatch")
    parts = f["parts"][:1] if rule else f["parts"]
    recorded = read(folder / "input_hashes.json")
    require(set(recorded) == {p["file"] for p in parts}, "Incorrect trainer part inventory")
    for part in parts:
        path = features.output_dir / part["file"]
        require(path.parent == features.output_dir and path.stat().st_size == part["bytes"]
                and digest(path) == recorded[path.name], "Feature part mismatch")
        hashes[path] = recorded[path.name]
    scope = {k: window[k] for k in ("series", "days", "rows", "start_date", "end_date")}
    scope.update(kind="sample" if rule else "full", rule=rule or "all series and days",
                 input_hashes=recorded)
    return Evidence(f, scope, splits, hashes, inventory(trainer.model_path), tags)


def batches(cfg, features, evidence):
    """Yield one history matrix and its aligned holdout rows per series batch."""
    source, scope = evidence.source, evidence.scope
    days = source["days"]
    dates = pd.date_range(source["start_date"], periods=days).values
    seen, ids = set(), set()
    horizon = cfg.trainer.forecast_horizon
    schema = [(name, dtype) for name, dtype, _ in cfg.trainer.features.columns]
    total = 0
    for part in source["parts"]:
        if part["file"] not in scope["input_hashes"]:
            continue
        with pq.ParquetFile(features.output_dir / part["file"]) as pf:
            require([(f.name, str(f.type)) for f in pf.schema_arrow] == schema
                    and pf.metadata.num_rows == part["rows"] and part["rows"] % days == 0,
                    "Feature schema or size mismatch")
            size = min(cfg.series_batch_size, scope["series"]) * days
            for batch in pf.iter_batches(batch_size=size):
                n = min(len(batch) // days, scope["series"] - len(seen))
                require(n > 0 and len(batch) % days == 0, "Incomplete or extra series")
                table = batch.slice(0, n * days)
                require((table.column("date").to_numpy(zero_copy_only=False).reshape(n, days) == dates).all(),
                        "Missing, duplicate or reordered dates")
                labels = {}
                for key in ("id", "store_id", "item_id", "cat_id", "state_id", "dept_id"):
                    values = table.column(key).to_numpy(zero_copy_only=False).reshape(n, days)
                    require((values == values[:, :1]).all() and all(values[:, 0]), "Mixed series")
                    labels[key] = values[:, 0]
                for sid, store, item in zip(labels["id"], labels["store_id"], labels["item_id"]):
                    require(sid not in ids and (store, item) not in seen, "Duplicate series")
                    ids.add(sid)
                    seen.add((store, item))
                sales = table.column("sales").to_numpy().reshape(n, days)[:, -scope["days"]:]
                require(np.isfinite(sales).all() and (sales >= 0).all(), "Invalid demand")
                total += int(sales.sum())
                idx = (np.arange(n)[:, None] * days + np.arange(days - horizon, days)).ravel()
                test = table.take(idx).to_pandas()
                actual_lags = sales[:, -2*horizon:-horizon].ravel()
                require(np.array_equal(test["lag_28"], actual_lags), "Misaligned seasonal baseline")
                yield sales, test
                if scope["kind"] == "sample" and len(seen) == scope["series"]:
                    break
    require(len(seen) == scope["series"], "Incorrect series count")
    if scope["kind"] == "full":
        require(total == source["total_sales"], "Demand totals changed")
