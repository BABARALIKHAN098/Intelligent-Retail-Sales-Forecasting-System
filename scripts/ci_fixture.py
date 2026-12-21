"""Build an isolated, disposable API sample using the test series and real model code."""

import argparse
import os
import shutil
from pathlib import Path
from unittest.mock import patch

import yaml

from src.retail_forecasting.components.feature_engineering import FeatureEngineering
from src.retail_forecasting.components.model_evaluation import ModelEvaluation
from src.retail_forecasting.components.model_trainer import ModelTrainer
from src.retail_forecasting.config.configuration import ConfigurationManager
from src.retail_forecasting.constants import CONFIG_PATH
from src.retail_forecasting.utils.common import file_hash, read_yaml
from tests.test_feature_engineering import fixture, source_fixture


def build(root: Path):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    os.environ["MLFLOW_TRACKING_URI"] = "sqlite:///" + (root / "fixture.db").as_posix()
    os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"
    manager = ConfigurationManager()
    manager.transformation["output_dir"] = str(root / "source")
    for section in (manager.features, manager.trainer, manager.evaluation):
        section["output_dir"] = str(root / section["output_dir"])
    for candidate in manager.trainer_params["models"].values():
        candidate["n_estimators"] = 3

    cfg = manager.get_model_evaluation_config()
    fc = cfg.trainer.features
    features = FeatureEngineering(fc).run(source_fixture(fc.input_dir, fixture()))
    remote = root / "mock-store"

    def upload(path, subdir=None):
        if subdir == "model":
            shutil.copytree(path, remote)

    with patch("src.retail_forecasting.components.model_trainer.Tracking") as tracking:
        parent = tracking.return_value
        parent.run_id = "ci-parent"
        parent.experiment_id = "1"
        parent.upload.side_effect = upload
        parent.download.return_value = remote
        trainer = ModelTrainer(cfg.trainer).run(features, sample_size=(1, 245))

    with patch("src.retail_forecasting.components.model_evaluation.Tracking") as tracking:
        child = tracking.return_value
        child.run_id = "ci-child"
        child.experiment_id = "1"
        child.parent_model.side_effect = lambda a, b, dest: shutil.copytree(remote, dest / "model")
        result = ModelEvaluation(cfg).run(trainer, features)
    if result.decision != "diagnostic_only":
        raise ValueError("Unexpected CI evaluation decision")

    # Only this disposable config is mounted for the smoke test.
    config = read_yaml(CONFIG_PATH)
    config["prediction"] = {
        "evaluation_report": result.report_path.relative_to(root).as_posix(),
        "bundle_sha256": file_hash(trainer.model_path / "artifacts/forecast.zip", 1024**2),
    }
    (root / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    build(parser.parse_args().destination)
