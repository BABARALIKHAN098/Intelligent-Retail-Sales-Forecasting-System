"""Local inference from an explicitly selected, evaluated forecast bundle."""

import hashlib
from io import BytesIO
from threading import Lock

import numpy as np
import pandas as pd

from ..components.evaluation_inputs import (
    batches, check_signature, identifier, inspect_inputs, read, resolve_artifacts,
)
from ..components.forecast_model import ForecastBundle
from ..components.training_data import require
from ..config.configuration import ConfigurationManager
from ..constants import PROJECT_ROOT


class UnknownSeries(LookupError):
    """A requested store and item are outside the fitted scope."""


class PredictionPipeline:
    def __init__(self, manager=None):
        manager = manager or ConfigurationManager()
        cfg = manager.get_model_evaluation_config()
        path = PROJECT_ROOT / manager.prediction["evaluation_report"]
        root = cfg.output_dir
        require(path.resolve() == path and path.is_relative_to(root)
                and path.name == "evaluation_report.json", "Invalid evaluation report path")
        report = read(path)
        snapshot = identifier(report["snapshot_id"])
        run = identifier(report["trainer_run_id"])
        require(path.parent == root / snapshot / run / identifier(report["run_id"])
                and report["status"] == "completed", "Incomplete evaluation")
        trainer, features = resolve_artifacts(
            cfg, cfg.trainer.output_dir / snapshot / run / "training_report.json"
        )
        evidence = inspect_inputs(cfg, trainer, features)
        scope = evidence.scope["kind"]
        decision = "diagnostic_only" if scope == "sample" else "accepted"
        require(report["decision"] == decision and report["scope"] == scope
                and report["trainer_mlflow_run_id"] == trainer.mlflow_run_id
                and report["feature_run_id"] == features.run_id
                and report["model_uri"] == trainer.model_uri
                and report["best_model"] == trainer.best_model
                and report["split_manifest"] == evidence.splits
                and read(path.parent / "scope_manifest.json") == evidence.scope,
                "Evaluation does not authorize this model and scope")
        check_signature(trainer.model_path, cfg.trainer, trainer.best_model)
        # Pin the exact fitted bytes. Only the project's local inference code runs.
        data = (trainer.model_path / "artifacts/forecast.zip").read_bytes()
        require(hashlib.sha256(data).hexdigest() == manager.prediction["bundle_sha256"],
                "Forecast bundle digest mismatch")
        self.bundle = ForecastBundle(BytesIO(data))
        self.lock = Lock()
        self.names = list(cfg.trainer.features.predictors)
        self.info = dict(model=trainer.best_model, scope=scope, decision=decision,
                         trainer_run_id=run, feature_version=cfg.trainer.features.version)
        self.metrics = report.get("metrics")
        self.horizon = cfg.trainer.forecast_horizon
        self.diagnostics = None
        horizon_file = path.parent / "horizon.json"
        if horizon_file.is_file():
            import json
            try:
                days = json.loads(horizon_file.read_text(encoding="utf8"))
                if len(days) == self.horizon and all(
                    d["day"] == i and all(d[k]["count"] * self.horizon == self.metrics[k]["count"]
                    and np.isfinite(d[k]["mae"]) for k in ("model", "baseline"))
                    for i, d in enumerate(days, 1)
                ):
                    self.diagnostics = [dict(day=d["day"], model=d["model"]["mae"],
                                             baseline=d["baseline"]["mae"]) for d in days]
            except (ValueError, OSError, KeyError, TypeError):
                pass  # Missing optional diagnostics must not disable replay.
        self.window = evidence.splits["test"]
        # Retain only the holdout predictors. Never serve sales or raw audit fields.
        self.series = {}
        for _, frame in batches(cfg, features, evidence):
            predictors = frame[self.names]
            for i in range(0, len(frame), self.horizon):
                row = frame.iloc[i]
                self.series[row.store_id, row.item_id] = predictors.iloc[i:i + self.horizon]
        evidence.recheck(trainer)

    def replay(self, store_id, item_id):
        frame = self.series.get((store_id, item_id))
        if frame is None:
            raise UnknownSeries
        dates = pd.date_range(self.window["start"], periods=self.horizon)
        return [{"date": day.date(), "predicted_sales": value}
                for day, value in zip(dates, self.predict(frame), strict=True)]

    def predict(self, frame):
        for row in frame.itertuples(index=False):
            history = self.series.get((row.store_id, row.item_id))
            if history is None:
                raise UnknownSeries
            if any(getattr(row, key) != history.iloc[0][key]
                   for key in ("state_id", "cat_id", "dept_id")):
                raise UnknownSeries
        # Uvicorn can run synchronous requests concurrently. The archive shares a cursor.
        with self.lock:
            values = self.bundle.predict(frame[self.names])
        if values.shape != (len(frame),) or not np.isfinite(values).all() or (values < 0).any():
            raise RuntimeError("Invalid model output")
        return values.tolist()
