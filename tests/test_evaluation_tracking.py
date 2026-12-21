import json
import traceback
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from src.retail_forecasting.components import model_evaluation as module
from src.retail_forecasting.components.trainer_tracking import Tracking
from src.retail_forecasting.exceptions import ModelEvaluationError, ModelTrainerError


def test_parent_cannot_become_writable_child():
    tracker = object.__new__(Tracking)
    tracker.experiment_id = "1"
    tracker.run_id = None
    tracker.client = Mock()
    tracker.client.create_run.return_value.info.run_id = "parent"
    with pytest.raises(ModelTrainerError):
        tracker.start("local", {"mlflow.parentRunId": "parent"}, prefix="retail-evaluation")
    assert tracker.run_id is None
    tracker.client.set_terminated.assert_not_called()


def test_read_only_parent_redacts_transport_errors(tmp_path):
    tracking = object.__new__(Tracking)
    tracking.client = Mock()
    tracking.experiment_id = "1"
    tracking.run_id = None
    trainer = SimpleNamespace(mlflow_run_id="parent", experiment_id="1", best_model="lightgbm")
    parent = tracking.client.get_run.return_value
    parent.info.run_id = "parent"
    parent.info.status = "FINISHED"
    parent.info.experiment_id = "1"
    parent.info.artifact_uri = "mlflow-artifacts:/1/parent/artifacts"
    parent.data.params = {"selected_model": "lightgbm"}
    parent.data.tags = {"trainer_run_id": "trainer"}
    tracking.client.download_artifacts.side_effect = RuntimeError("credential-placeholder")
    with pytest.raises(ModelTrainerError) as err:
        tracking.parent_model(trainer, parent.data.tags, tmp_path)
    assert "credential-placeholder" not in "".join(traceback.format_exception(err.value))
    tracking.client.download_artifacts.assert_called_once_with("parent", "model", str(tmp_path))
    assert tracking.run_id is None
    parent.info.status = "RUNNING"
    with pytest.raises(ModelTrainerError):
        tracking.parent_model(trainer, parent.data.tags, tmp_path)
    assert tracking.client.download_artifacts.call_count == 1


@pytest.mark.parametrize("stage", ["auth", "download", "upload", "verify", "closure", "publish"])
def test_failure_does_not_publish(stage, tmp_path, monkeypatch):
    cfg = SimpleNamespace(output_dir=tmp_path, trainer=SimpleNamespace(forecast_horizon=28),
                          series_batch_size=1, rtol=1e-5, atol=1e-6, min_mae_improvement_pct=0)
    trainer = SimpleNamespace(snapshot_id="snapshot", feature_run_id="feature", run_id="trainer",
                              mlflow_run_id="parent", model_uri="runs:/parent/model", best_model="x")
    features = SimpleNamespace(run_id="feature")
    evidence = Mock(scope={"kind": "sample", "series": 1}, parent_tags={}, model_files={},
                    splits={"test": {"start": "a", "end": "b", "rows": 28}})
    monkeypatch.setattr(module, "inspect_inputs", lambda *args: evidence)
    monkeypatch.setattr(module, "inventory", lambda path: {})
    monkeypatch.setattr(module, "check_signature", lambda *args: None)
    monkeypatch.setattr(module, "plots", lambda *args: [])
    monkeypatch.setattr(module, "scalar_metrics", lambda *args: {})
    evaluation = module.ModelEvaluation(cfg)
    monkeypatch.setattr(evaluation, "_replay", lambda *args: ({}, [], [], {}))
    error = ModelTrainerError("sanitized failure")
    with patch.object(module, "Tracking") as make, patch("mlflow.pyfunc.load_model"):
        tracker = make.return_value
        tracker.experiment_id = "1"
        tracker.run_id = None if stage in ("auth", "download") else "child"
        if stage == "auth":
            make.side_effect = error
        elif stage == "download":
            tracker.parent_model.side_effect = error
        elif stage in ("upload", "verify"):
            getattr(tracker, stage).side_effect = error
        elif stage == "closure":
            tracker.finish.side_effect = [error, None]
        else:
            monkeypatch.setattr(module.Path, "replace", Mock(side_effect=OSError("interrupted")))
        with pytest.raises(ModelEvaluationError):
            evaluation.run(trainer, features)
        if stage in ("auth", "download"):
            tracker.finish.assert_not_called()
        elif stage == "publish":
            tracker.finish.assert_called_once_with("FINISHED")
        elif stage == "closure":
            assert tracker.finish.call_args_list == [call("FINISHED"), call("FAILED")]
        else:
            tracker.finish.assert_called_once_with("FAILED")
    assert not list(tmp_path.rglob("evaluation_report.json"))
    failure = json.loads(next(tmp_path.rglob("failure.json")).read_text())
    assert failure["status"] == "failed"
    assert failure["mlflow_run_id"] != "parent"
