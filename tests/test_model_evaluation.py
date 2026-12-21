import json
import shutil
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import yaml

import main
from src.retail_forecasting.components.evaluation_inputs import (
    Evidence, batches, check_signature, inspect_inputs,
)
from src.retail_forecasting.components.evaluation_metrics import ForecastScores, decide, reconcile
from src.retail_forecasting.components.model_evaluation import ModelEvaluation
from src.retail_forecasting.components.model_trainer import ModelTrainer
from src.retail_forecasting.config.configuration import ConfigurationManager
from src.retail_forecasting.exceptions import ModelEvaluationError
from src.retail_forecasting.pipeline.training_pipeline import TrainingPipeline
from tests.test_model_trainer import training


@pytest.fixture
def cfg(tmp_path):
    return replace(ConfigurationManager().get_model_evaluation_config(), output_dir=tmp_path / "eval")


@pytest.mark.parametrize("name,value", [
    ("series_batch_size", 0), ("series_batch_size", 251), ("atol", -1),
    ("rtol", float("inf")), ("min_mae_improvement_pct", 101),
])
def test_invalid_settings(name, value):
    m = ConfigurationManager()
    m.evaluation_params[name] = value
    with pytest.raises(ModelEvaluationError):
        m.get_model_evaluation_config()


def test_overlap_blocked():
    m = ConfigurationManager()
    m.evaluation["output_dir"] = m.trainer["output_dir"]
    with pytest.raises(ModelEvaluationError):
        m.get_model_evaluation_config()


def test_duplicate_dates_fail_before_inference(training, cfg):
    tc, features = training
    source = json.loads(features.report_path.read_text())
    part = features.output_dir / source["parts"][0]["file"]
    table = pq.read_table(part)
    indices = np.arange(len(table))
    indices[1] = 0
    pq.write_table(table.take(indices), part)
    scope = dict(kind="full", series=source["series"], days=source["days"],
                 input_hashes={part.name: "already checked"})
    evidence = Evidence(source, scope, {}, {}, {}, {})
    with pytest.raises(ValueError, match="duplicate"):
        next(batches(replace(cfg, trainer=tc), features, evidence))


def test_wrong_signature_rejected(cfg, tmp_path):
    signature = {"inputs": json.dumps([{"name": "sales", "type": "double"}]),
                 "outputs": json.dumps([{"type": "double", "required": True}])}
    (tmp_path / "MLmodel").write_text(yaml.safe_dump(dict(signature=signature)))
    with pytest.raises(ValueError, match="signature"):
        check_signature(tmp_path, cfg.trainer, "lightgbm")


@pytest.mark.parametrize("sample", [True, False])
def test_replay_without_training(training, cfg, tmp_path, monkeypatch, sample):
    tc, features = training
    cfg = replace(cfg, trainer=tc, series_batch_size=1)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///" + (tmp_path / "test.db").as_posix())
    monkeypatch.setenv("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    with patch("src.retail_forecasting.components.model_trainer.Tracking") as mocked:
        parent = mocked.return_value
        parent.experiment_id = "1"
        parent.run_id = "parent"
        parent.upload.side_effect = lambda p, subdir=None: (
            shutil.copytree(p, tmp_path / "remote") if subdir == "model" else None
        )
        parent.download.return_value = tmp_path / "remote"
        trainer = ModelTrainer(tc).run(features, sample_size=(1, 245) if sample else None)
    original = trainer.report_path.read_bytes()

    with (patch("src.retail_forecasting.components.model_evaluation.Tracking") as mocked,
          patch.object(ConfigurationManager, "get_model_evaluation_config", return_value=cfg),
          patch.object(TrainingPipeline, "build_features", side_effect=AssertionError),
          patch.object(ModelTrainer, "run", side_effect=AssertionError),
          patch("src.retail_forecasting.components.model_trainer.fit", side_effect=AssertionError)):
        tracker = mocked.return_value
        tracker.experiment_id = "1"
        tracker.run_id = "child"
        tracker.parent_model.side_effect = lambda a, b, p: shutil.copytree(tmp_path / "remote", p / "model")
        result = TrainingPipeline().evaluate_existing(trainer.report_path)
        assert trainer.report_path.read_bytes() == original
        assert result.metrics["model"]["mae"] == pytest.approx(trainer.metrics["test"]["mae"])
        assert result.metrics["model"]["count"] == (28 if sample else 56)
        assert result.decision == ("diagnostic_only" if sample else "rejected")
        if sample:
            assert result.metrics["model"]["wrmsse_reason"] == "incomplete_hierarchy"
        else:
            assert result.metrics["model"]["wrmsse"] is not None
        tracker.start.assert_called_once()
        assert tracker.start.call_args.args[1]["mlflow.parentRunId"] == "parent"
        assert tracker.log_values.call_args_list[0].args[1]["expected_rows"] == (28 if sample else 56)
        assert any("processed_series" in c.args[1] for c in tracker.log_values.call_args_list)
        tracker.finish.assert_called_once_with("FINISHED")
        assert json.loads(result.report_path.read_text())["status"] == "completed"
        files = tracker.verify.call_args.args[2]
        assert "horizon.json" in files and "plots/mae.png" in files
        assert all(p.endswith((".json", ".png")) for p in files)
        assert len(json.loads((result.report_path.parent / "horizon.json").read_text())) == 28

        # Malformed remote bytes must never be executed.
        tracker.run_id = None
        (tmp_path / "remote" / "MLmodel").write_text("changed")
        with patch("mlflow.pyfunc.load_model") as load, pytest.raises(ModelEvaluationError):
            ModelEvaluation(cfg).run(trainer, features)
        load.assert_not_called()
        tracker.finish.assert_called_once_with("FINISHED")
        with pytest.raises(ValueError):
            inspect_inputs(cfg, replace(trainer, run_id="other"), features)
        next(features.output_dir.glob("*.parquet")).write_bytes(b"changed")
        with pytest.raises(ValueError):
            inspect_inputs(cfg, trainer, features)


def test_cli_existing_failure_and_no_fallback(tmp_path):
    with (patch.object(TrainingPipeline, "run") as train,
          patch("main.configure_logging"), patch("main.logger")):
        assert main.main(tmp_path / "missing.json") == 1
        train.assert_not_called()


@pytest.mark.parametrize("decision,code", [("accepted", 0), ("rejected", 2), ("diagnostic_only", 0)])
def test_cli_exit(decision, code):
    with patch.object(TrainingPipeline, "evaluate_existing") as existing, patch("main.configure_logging"):
        existing.return_value.decision = decision
        assert main.main("report") == code
        existing.assert_called_once_with("report")


def test_keyed_scores_and_reconciliation(cfg):
    frame = pd.DataFrame(dict(sales=[0, 2, 0, 2], lag_28=[0, 2, 0, 2],
        date=["2020-01-01", "2020-01-02"] * 2, store_id=["A", "A", "B", "B"], cat_id="C"))
    test = dict(start="2020-01-01", end="2020-01-02", rows=4)
    scores = ForecastScores(test)
    scores.add(frame, np.ones(4))
    result, daily, slices = scores.report()
    other = ForecastScores(test)
    other.add(frame.iloc[[3, 1, 2]], np.ones(3))
    other.add(frame.iloc[[0]], np.ones(1))
    assert other.report() == (result, daily, slices)
    row = result["model"]
    assert row["mae"] == row["rmse"] == 1 and row["bias"] == 0 and row["wape"] == 100
    assert daily[0]["model"]["wape"] is None and daily[0]["model"]["bias"] == 1
    assert result["mae_improvement_pct"] is None
    reference = dict(row, by_horizon=[d["model"] for d in daily])
    reconcile(cfg, reference, result, daily)
    with pytest.raises(ValueError, match="mae"):
        reconcile(cfg, dict(reference, mae=0), result, daily)
    for invalid in (-1, np.inf, np.nan):
        with pytest.raises(ValueError):
            scores.add(frame, [invalid] * 4)


@pytest.mark.parametrize("scope,mae,wrmsse,minimum,decision", [
    ("sample", 1, None, 0, "diagnostic_only"), ("full", 1.5, 1, 25, "accepted"),
    ("full", 1.5, 1, 26, "rejected"), ("full", 2, 1, 0, "rejected"),
    ("full", 1.5, None, 0, "rejected"),
])
def test_decision(scope, mae, wrmsse, minimum, decision):
    metrics = dict(model=dict(mae=mae, wrmsse=wrmsse), baseline=dict(mae=2, wrmsse=1),
                   mae_improvement_pct=100*(2-mae)/2)
    assert decide(scope, metrics, minimum)[0] == decision
