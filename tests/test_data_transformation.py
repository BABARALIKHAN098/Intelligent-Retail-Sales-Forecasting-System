import json
import logging
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch

import pandas as pd
import pyarrow.parquet as pq
import pytest

from src.retail_forecasting.components.data_ingestion import DataIngestion
from src.retail_forecasting.components.data_transformation import DataTransformation
from src.retail_forecasting.components.data_validation import DataValidation
from src.retail_forecasting.config.configuration import ConfigurationManager
from src.retail_forecasting.exceptions import TransformationError, ValidationError
from src.retail_forecasting.pipeline.training_pipeline import TrainingPipeline
from src.retail_forecasting.utils.common import file_hash
from src.retail_forecasting.utils.logger import configure_logging


@pytest.fixture
def manager(tmp_path):
    settings = ConfigurationManager()
    settings.config.update(source_dir=str(tmp_path / "csv"), output_dir=str(tmp_path / "snapshots"))
    settings.validation["report_dir"] = str(tmp_path / "validation")
    settings.transformation["output_dir"] = str(tmp_path / "output")
    settings.features["output_dir"] = str(tmp_path / "features")
    settings.transformation_params["series_batch_size"] = 1
    settings.validation_params["price_batch_size"] = 1
    for name, table in settings.schema["tables"].items():
        table["rows"] = 3 if name == "calendar" else 2
        if "days" in table:
            table["days"] = 2
    cfg = settings.get_data_ingestion_config()
    cfg.source_dir.mkdir()
    rows = {
        "sales": [
            ["A", "a", "D", "C", "CA_1", "CA", 1, 0],
            ["B", "b", "D", "C", "TX_1", "TX", 0, 0],
        ],
        "calendar": [
            [f"2020-01-0{i}", i, day, i, 1, 2020, f"d_{i}", "", "", "", "", 1, 0, 0]
            for i, day in enumerate(["Wednesday", "Thursday", "Friday"], 1)
        ],
        "prices": [["CA_1", "a", 1, 2.5], ["TX_1", "b", 2, 3]],
    }
    for key, spec in cfg.files.items():
        data = rows.get(key, [[1] * len(spec.columns)] * spec.rows)
        pd.DataFrame(data, columns=spec.columns).to_csv(cfg.source_dir / spec.name, index=False)
    return settings


def test_pipeline_warning_and_reconciliation(manager, caplog):
    with (
        patch(
            "src.retail_forecasting.pipeline.training_pipeline.ConfigurationManager",
            return_value=manager,
        ),
        caplog.at_level(logging.INFO),
    ):
        artifact = TrainingPipeline().build_features()
    assert artifact.rows == 4 and artifact.status == "completed"
    feature_report = json.loads(artifact.report_path.read_text())
    assert artifact.predictor_count == 38
    assert feature_report["transformation_run"] == artifact.transformation_run_id
    source = Path(feature_report["source_report"])
    report = json.loads(source.read_text())
    assert report["warnings"] == 1 and report["unlisted_zero_weeks"] == 2
    assert report["coverage"]["ratio"] == 1 and all(report["checks"].values())
    parts = [source.parent / part["file"] for part in report["parts"]]
    frame = pq.read_table(parts).to_pandas()
    assert frame.sales.tolist() == [1, 0, 0, 0]
    assert frame.snap.tolist() == [1, 1, 0, 0]
    assert frame.sell_price.fillna(-1).tolist() == [2.5, -1, -1, 3]
    assert any(r.levelno == logging.WARNING and "S04" in r.message for r in caplog.records)
    for text in (
        "Starting ingestion",
        "Validation passed",
        "Transformation completed",
        "Starting feature engineering",
        "Features completed",
        artifact.run_id,
        report["run_id"],
    ):
        assert text in caplog.text


def test_mandatory_failure_stops_pipeline(manager):
    cfg = manager.get_data_ingestion_config()
    path = cfg.source_dir / cfg.files["sales"].name
    frame = pd.read_csv(path)
    frame.loc[0, "d_2"] = 2
    frame.to_csv(path, index=False)
    with (
        patch(
            "src.retail_forecasting.pipeline.training_pipeline.ConfigurationManager",
            return_value=manager,
        ),
        pytest.raises(ValidationError, match="Validation failed"),
    ):
        TrainingPipeline().build_features()
    assert not manager.get_data_transformation_config().output_dir.exists()


@pytest.mark.parametrize(
    "case,reason",
    [
        ("hash", "Hash mismatch"),
        ("duplicate", "Duplicate price key"),
        ("write", "disk full"),
        ("coverage", "X02 mismatch"),
        ("wrong_snapshot", "Wrong validation report location"),
    ],
)
def test_failed_transform_never_releases_data(manager, case, reason):
    cfg = manager.get_data_transformation_config()
    snapshot = DataIngestion(manager.get_data_ingestion_config()).run()
    paths = snapshot.training
    decision = DataValidation(cfg.validation).run(snapshot.snapshot_id, paths)
    report = json.loads(decision.report_path.read_text())
    if case in ("hash", "duplicate"):
        path = paths["prices"]
        prices = pd.read_csv(path)
        prices.iloc[1] = prices.iloc[0]
        prices.to_csv(path, index=False)
        # Bypass only the checksum guard to exercise duplicate detection across chunks.
        if case == "duplicate":
            report["inputs"]["prices"]["sha256"] = file_hash(path, 1024)
    elif case == "coverage":
        report["rules"]["X02"]["count"] += 1
    elif case == "wrong_snapshot":
        decision = replace(decision, snapshot_id="other")
    decision.report_path.write_text(json.dumps(report))
    with patch.object(pq, "write_table", wraps=pq.write_table) as write:
        if case == "write":
            write.side_effect = OSError("disk full")
        with pytest.raises(TransformationError, match=reason) as caught:
            DataTransformation(cfg).run(decision, paths)
    assert isinstance(caught.value.__cause__, OSError if case == "write" else ValueError)
    assert not list(cfg.output_dir.rglob("transformation_report.json"))


def test_logger_is_idempotent(tmp_path, capsys):
    isolated = logging.Logger("test")
    try:
        with patch("logging.getLogger", return_value=isolated):
            path = configure_logging(tmp_path)
            assert configure_logging(tmp_path) == path
        isolated.info("stage started")
        assert path.read_text().count("INFO | test | stage started") == 1
        assert capsys.readouterr().err.count("stage started") == 1
    finally:
        for handler in isolated.handlers:
            handler.close()


def test_all_zero_snapshot(manager):
    cfg = manager.get_data_ingestion_config()
    path = cfg.source_dir / cfg.files["sales"].name
    frame = pd.read_csv(path)
    frame["d_1"] = 0
    frame.to_csv(path, index=False)
    with patch(
        "src.retail_forecasting.pipeline.training_pipeline.ConfigurationManager",
        return_value=manager,
    ):
        artifact = TrainingPipeline().build_features()
    feature_report = json.loads(artifact.report_path.read_text())
    assert artifact.predictor_count == 38
    assert feature_report["transformation_run"] == artifact.transformation_run_id
    source = Path(feature_report["source_report"])
    report = json.loads(source.read_text())
    assert report["coverage"] == {"positive_days": 0, "covered_days": 0, "ratio": None}
    assert report["warnings"] == 2 and report["zero_days"] == artifact.rows


def test_cli_logs_cause_and_returns_failure(manager, tmp_path):
    import main
    from src.retail_forecasting.utils import logger as logging_utils

    # Use a private logger so the test cannot replace the host application's handlers.
    isolated = logging.Logger("cli")
    try:
        with patch.object(logging_utils.logging, "getLogger", return_value=isolated):
            path = configure_logging(tmp_path)
        cfg = manager.get_data_ingestion_config()
        (cfg.source_dir / cfg.files["prices"].name).unlink()
        with (
            patch.object(main, "logger", isolated),
            patch.object(main, "configure_logging", return_value=path),
            patch(
                "src.retail_forecasting.pipeline.training_pipeline.ConfigurationManager",
                return_value=manager,
            ),
        ):
            assert main.main() == 1
        log = path.read_text()
        assert "ERROR" in log and "FileNotFoundError" in log and "IngestionError" in log
        assert cfg.files["prices"].name in log
    finally:
        for handler in isolated.handlers:
            handler.close()


def test_stage_errors_capture_original_location():
    from src.retail_forecasting.exceptions import CustomException, IngestionError

    for stage_error in (IngestionError, ValidationError, TransformationError):
        try:
            raise OSError("source failure")
        except OSError as exc:
            line = exc.__traceback__.tb_lineno
            error = stage_error(str(exc))
        assert isinstance(error, CustomException)
        assert __file__ in str(error)
        assert f"line number: [{line}]" in str(error)
    assert str(ValidationError("blocked")) == "blocked"
