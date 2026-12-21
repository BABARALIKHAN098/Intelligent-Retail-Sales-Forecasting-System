import json
import os
import traceback
from dataclasses import replace
import shutil
from unittest.mock import call, patch

import numpy as np
import pandas as pd
import pytest

from src.retail_forecasting.components.feature_engineering import FeatureEngineering
from src.retail_forecasting.components.model_evaluation import ModelEvaluation
from src.retail_forecasting.components.model_trainer import (
    ModelTrainer,
    choose,
    vocabulary,
)
from src.retail_forecasting.components.training_data import Scores, split_manifest
from src.retail_forecasting.config.configuration import ConfigurationManager
from src.retail_forecasting.components.trainer_tracking import load_environment, remote
from src.retail_forecasting.exceptions import ModelTrainerError
from src.retail_forecasting.pipeline.training_pipeline import TrainingPipeline
from tests.test_feature_engineering import fixture, source_fixture


@pytest.fixture
def training(tmp_path):
    m = ConfigurationManager()
    m.transformation["output_dir"] = str(tmp_path / "transformed")
    m.features["output_dir"] = str(tmp_path / "features")
    m.trainer["output_dir"] = str(tmp_path / "models")
    for model in m.trainer_params["models"].values():
        model["n_estimators"] = 3
    cfg = m.get_model_trainer_config()
    artifact = FeatureEngineering(cfg.features).run(
        source_fixture(cfg.features.input_dir, fixture())
    )
    return cfg, artifact


@pytest.mark.parametrize("closure_failure", [False, True])
def test_end_to_end(training, tmp_path, monkeypatch, closure_failure):
    cfg, features = training
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///" + (tmp_path / "temp.db").as_posix())
    monkeypatch.setenv("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    with patch("src.retail_forecasting.components.model_trainer.Tracking") as tracking:
        client = tracking.return_value
        client.experiment_id = "1"
        client.run_id = "remote-id"

        def upload(path, subdir=None):
            if subdir == "model":
                shutil.copytree(path, tmp_path / "remote")

        client.upload.side_effect = upload
        client.download.return_value = tmp_path / "remote"
        if closure_failure:
            client.finish.side_effect = [ModelTrainerError("closure failed"), None]
            with pytest.raises(ModelTrainerError, match="closure failed"):
                ModelTrainer(cfg).run(features)
            assert client.finish.call_args_list == [call("FINISHED"), call("FAILED")]
            assert not list(cfg.output_dir.glob("*/*/training_report.json"))
            assert len(list(cfg.output_dir.glob("*/*/failure.json"))) == 1
            return

        from src.retail_forecasting.components import model_trainer

        with patch.object(model_trainer, "read_window", wraps=model_trainer.read_window) as windows:
            result = ModelTrainer(cfg).run(features)
        intervals = [c.args[2:] for c in windows.call_args_list]
        assert intervals.count((342, 370)) == intervals.count((0, 342)) > 0
        first_refit = intervals.index((0, 342))
        assert set(intervals[:first_refit]) == {(0, 314), (314, 342)}
        assert intervals[first_refit:] == [(0, 342), (342, 370)] * intervals.count((0, 342))
        for candidate in json.loads(result.comparison_path.read_text()).values():
            assert candidate["train"]["count"] == 2 * (314 - 28)
            assert candidate["train"]["excluded"] == 56
            assert candidate["validation"]["count"] == 56
        client.start.assert_called_once()
        client.finish.assert_called_once_with("FINISHED")
        assert client.verify.call_count == 2
        initial, counts = client.log_values.call_args_list[0].args
        assert initial["horizon"] == 28 and counts["test_rows"] == 56
        assert client.verify.call_args_list[0].args[:2] == (counts, initial)
        assert any("partition_lightgbm_validation_mae" in c.args[1] and c.kwargs["step"] == 1
                   for c in client.log_values.call_args_list)
        params = next(c.args[0] for c in client.log_values.call_args_list if "selected_model" in c.args[0])
        _, scores = client.log_values.call_args.args
        assert params["selected_model"] == result.best_model
        assert scores["test_day_28_count"] == 2
        assert scores["validation_mae"] == result.metrics["validation"]["mae"]
        assert "seasonal_naive_validation_mae" in scores
        assert client.verify.call_args.args[1] == {**initial, **params}
        assert result.model_path.is_dir()
        assert result.metrics["test"]["count"] == 56
        assert result.metrics["validation"]["coverage"] == 1
        report = json.loads(result.report_path.read_text())
        assert report["status"] == "completed"
        assert report["split_manifest"]["train"]["last_day"] == 314
        assert set(json.loads(result.comparison_path.read_text())) == {
            "lightgbm",
            "xgboost",
            "seasonal_naive",
        }


def test_chronology(training):
    cfg, artifact = training
    r = json.loads(artifact.report_path.read_text())
    splits = split_manifest(r, cfg)
    assert splits["validation"]["first_day"] == 315
    assert splits["test"]["first_day"] == 343
    with pytest.raises(ValueError):
        split_manifest(dict(r, days=369), cfg)
    frame = pd.DataFrame({"item_id": ["a", "a", "unseen"]})
    assert vocabulary(frame.iloc[:2], ["item_id"]) == {"item_id": ["a"]}


def test_sample_keeps_recent_dates_and_complete_holdout(training, tmp_path):
    from src.retail_forecasting.components.training_data import (
        inspect_features, prepare, read_window, sample_window,
    )

    cfg, artifact = training
    report, _, full = inspect_features(artifact, cfg)
    window, splits = sample_window(report, 1, 245, cfg)
    assert splits["train"]["rows"] == 189
    for name in ("validation", "test"):
        assert splits[name]["rows"] == 28
        assert splits[name]["start"] == full[name]["start"]
        assert splits[name]["end"] == full[name]["end"]
    groups, _ = prepare(artifact, report, cfg, tmp_path, window)
    parts, = groups.values()
    actual = read_window(parts, 245, 0, 245)
    source = pd.read_parquet(artifact.output_dir / report["parts"][0]["file"])
    expected = source.iloc[:report["days"]].tail(245)
    np.testing.assert_array_equal(actual["sales"], expected["sales"])
    with pytest.raises(ValueError):
        sample_window(report, 1, 56, cfg)
    with pytest.raises(ValueError):
        sample_window(report, report["series"] + 1, 245, cfg)


def test_metrics_and_selection():
    scores = Scores(2)
    scores.update(np.array([0, 2, 0, 2]), np.array([1, 2, 0, 0]))
    r = scores.report(4)
    assert r["mae"] == 0.75 and r["rmse"] == pytest.approx(np.sqrt(1.25)) and r["wape"] == 75
    assert r["by_horizon"][0]["wape"] is None
    with pytest.raises(ValueError):
        scores.update(np.array([2]), np.array([np.nan]))
    assert (
        choose(
            {
                "b": {"validation": {"mae": 2}, "test": {"mae": 0}},
                "a": {"validation": {"mae": 1}, "test": {"mae": 5}},
            }
        )
        == "a"
    )


@pytest.fixture
def env(tmp_path,monkeypatch):
    for key in ("URI","USERNAME","PASSWORD","TOKEN","INSECURE_TLS"):
        monkeypatch.setenv("MLFLOW_TRACKING_"+key,"")
        monkeypatch.delenv("MLFLOW_TRACKING_"+key, raising=False)
    example=tmp_path/".env"
    example.write_text("MLFLOW_TRACKING_URI=https://dagshub.com/example/retail.mlflow\n"
                       "MLFLOW_TRACKING_USERNAME=fixture\nMLFLOW_TRACKING_PASSWORD=sensitive-placeholder\n")
    return example


def test_environment_precedence(env,monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME","provided")
    assert load_environment("example/retail",env)=="https://dagshub.com/example/retail.mlflow"
    assert os.environ["MLFLOW_TRACKING_USERNAME"]=="provided"


@pytest.mark.parametrize("k,v",[
    ("URI","http://dagshub.com/example/retail.mlflow"),
    ("URI","https://user:secret@dagshub.com/example/retail.mlflow"),
    ("URI","https://dagshub.com.evil.invalid/example/retail.mlflow"),
    ("URI","https://dagshub.com/example/other.mlflow"),
    ("PASSWORD",""),("USERNAME"," "),("INSECURE_TLS","true"),("TOKEN","unsafe")
])
def test_invalid_remote(env,k,v,monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_"+k,v)
    with pytest.raises(ModelTrainerError) as err:
        load_environment("example/retail",env)
    assert "secret" not in str(err.value) and "sensitive-placeholder" not in str(err.value)


def test_remote_redaction():
    with pytest.raises(ModelTrainerError) as err:
        with remote("connection"):
            raise RuntimeError("sensitive-placeholder")
    assert "sensitive-placeholder" not in "".join(traceback.format_exception(err.value))


@pytest.mark.parametrize("case", ["upload","verification","memory"])
def test_tracking_failure(training,case):
    cfg,artifact=training
    if case=="memory":
        cfg=replace(cfg,max_partition_rows=2)
    with patch("src.retail_forecasting.components.model_trainer.Tracking") as mock:
        client=mock.return_value
        client.run_id="failed-remote"
        client.experiment_id="1"
        if case=="upload":
            client.upload.side_effect=ModelTrainerError("upload failed")
        if case=="verification":
            client.verify.side_effect=ModelTrainerError("verification failed")
        with patch.object(ModelTrainer,"_select") as select,pytest.raises(ModelTrainerError):
            ModelTrainer(cfg).run(artifact)
        select.assert_not_called()
        client.finish.assert_called_once_with("FAILED")
    assert not list(cfg.output_dir.rglob("training_report.json"))
    failure=json.loads(next(cfg.output_dir.rglob("failure.json")).read_text())
    assert failure["mlflow_run_id"]=="failed-remote"


def test_invalid_features_do_not_open_run(training):
    cfg,artifact=training
    meta=json.loads(artifact.dictionary_path.read_text())
    meta["predictors"].append("sales")
    artifact.dictionary_path.write_text(json.dumps(meta))
    with patch("src.retail_forecasting.components.model_trainer.Tracking") as mocked:
        with pytest.raises(ModelTrainerError,match="feature contract"):
            ModelTrainer(cfg).run(artifact)
        mocked.assert_not_called()


def test_pipeline_handoff():
    with (patch.object(TrainingPipeline, "build_features") as features,
          patch.object(ModelTrainer, "run") as train,
          patch.object(ModelEvaluation, "run") as evaluate):
        assert TrainingPipeline().run() is evaluate.return_value
        evaluate.assert_called_once_with(train.return_value, features.return_value)
        train.assert_called_once_with(features.return_value)
        features.side_effect=ValueError("upstream failed")
        with pytest.raises(ValueError):
            TrainingPipeline().run()
        train.assert_called_once()
        evaluate.assert_called_once()
