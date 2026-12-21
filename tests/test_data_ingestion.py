import json
from dataclasses import replace
from unittest.mock import patch

import pytest
import yaml

from src.retail_forecasting.components.data_ingestion import DataIngestion
from src.retail_forecasting.config.configuration import ConfigurationManager
from src.retail_forecasting.exceptions import IngestionError
from src.retail_forecasting.pipeline.training_pipeline import TrainingPipeline


@pytest.fixture
def config(tmp_path):
    settings = ConfigurationManager()
    settings.config["source_dir"] = str(tmp_path / "input")
    settings.config["output_dir"] = str(tmp_path / "output")
    settings.params["buffer_size"] = 5
    settings.params["batch_size"] = 1
    for table in settings.schema["tables"].values():
        table["rows"] = 1
        if "days" in table:
            table["days"] = 2

    config = settings.get_data_ingestion_config()
    config.source_dir.mkdir()
    for spec in config.files.values():
        header = ",".join(spec.columns)
        row = ",".join(["1"] * len(spec.columns))
        payload = header.encode("utf-8-sig") + b"\r\n"
        # Evaluation targets must never be decoded.
        payload += b"\xff" if spec.role == "backtest" else row.encode() + b"\n"
        (config.source_dir / spec.name).write_bytes(payload)
    return config


def test_create_and_reuse(config):
    component = DataIngestion(config)
    first = component.run()
    assert first.status == "created"
    manifest = first.manifest_path.read_bytes()
    assert len(json.loads(manifest)["files"]) == 5
    for path in [*first.training.values(), first.backtest, first.reference]:
        assert path.read_bytes() == (config.source_dir / path.name).read_bytes()
    assert first.backtest.parent.name == "backtest"
    assert first.reference.parent.name == "reference"
    second = component.run()
    assert second == replace(first, status="reused")
    assert second.manifest_path.read_bytes() == manifest


def test_changed_source_and_version(config):
    original = DataIngestion(config).run()
    path = config.source_dir / config.files["sales"].name
    path.write_bytes(path.read_bytes().replace(b"1\n", b"2\n"))
    changed = DataIngestion(config).run()
    updated = DataIngestion(replace(config, version="v2")).run()
    assert len({original.snapshot_id, changed.snapshot_id, updated.snapshot_id}) == 3
    assert original.training["sales"].read_bytes().endswith(b"1\n")


@pytest.mark.parametrize("bad_data", [None, b"", b"id,id\n", b"header", b"1,2\n", b"1,2,3,4\n1,2,3,4\n"])
def test_invalid_inputs(config, bad_data):
    path = config.source_dir / config.files["prices"].name
    header = path.read_bytes().splitlines(keepends=True)[0]
    if bad_data is None:
        path.unlink()
    elif bad_data in (b"", b"id,id\n"):
        path.write_bytes(bad_data)
    else:
        path.write_bytes(header if bad_data == b"header" else header + bad_data)
    with pytest.raises(IngestionError, match=path.name) as failure:
        DataIngestion(config).run()
    assert isinstance(failure.value.__cause__, FileNotFoundError if bad_data is None else ValueError)
    assert not config.output_dir.exists()


@pytest.mark.parametrize("damage", ["manifest", "missing", "checksum"])
def test_preserve_broken_snapshot(config, damage):
    result = DataIngestion(config).run()
    path = result.training["sales"]
    if damage == "manifest":
        path = result.manifest_path
        path.write_bytes(b"{")
    elif damage == "missing":
        path.unlink()
    else:
        path.write_bytes(b"x" * path.stat().st_size)
    before = path.read_bytes() if path.exists() else None
    with pytest.raises(IngestionError, match=path.name) as failure:
        DataIngestion(config).run()
    assert isinstance(failure.value.__cause__, ValueError)
    assert (path.read_bytes() if path.exists() else None) == before


def test_failed_copy_cleans_only_own_stage(config):
    other = config.output_dir / ".stage-other"
    other.mkdir(parents=True)
    with patch("shutil.copyfile", side_effect=OSError("interrupted")):
        with pytest.raises(IngestionError, match="interrupted") as failure:
            DataIngestion(config).run()
        assert isinstance(failure.value.__cause__, OSError)
    assert list(config.output_dir.iterdir()) == [other]


def test_pipeline_handoff(config):
    with (
        patch.object(ConfigurationManager, "get_data_ingestion_config", return_value=config),
        patch("src.retail_forecasting.pipeline.training_pipeline.DataValidation") as validator,
        patch("src.retail_forecasting.pipeline.training_pipeline.DataTransformation") as transform,
        patch("src.retail_forecasting.pipeline.training_pipeline.FeatureEngineering") as features,
    ):
        decision = validator.return_value.run.return_value
        decision.status = "passed"
        decision.snapshot_id = DataIngestion(config).run().snapshot_id
        transform.return_value.run.return_value.snapshot_id = decision.snapshot_id
        result = TrainingPipeline().build_features()
        snapshot, inputs = validator.return_value.run.call_args.args
        assert snapshot == inputs["sales"].parent.parent.name
        assert set(inputs) == {"sales", "calendar", "prices"}
        assert all(path.parent.name == "training" for path in inputs.values())
        transform.return_value.run.assert_called_once_with(decision, inputs)
        features.return_value.run.assert_called_once_with(transform.return_value.run.return_value)
        assert result is features.return_value.run.return_value
        (config.source_dir / config.files["calendar"].name).unlink()
        with pytest.raises(IngestionError) as failure:
            TrainingPipeline().build_features()
        assert isinstance(failure.value.__cause__, FileNotFoundError)
        validator.return_value.run.assert_called_once()


def test_settings(tmp_path):
    settings = ConfigurationManager()
    settings.config["output_dir"] = settings.config["source_dir"]
    with pytest.raises(ValueError, match="separate"):
        settings.get_data_ingestion_config()
    params = tmp_path / "params.yaml"
    params.write_text(yaml.safe_dump({"data_ingestion": {"batch_size": 0}}))
    with pytest.raises(ValueError, match="batch_size"):
        ConfigurationManager(params_path=params).get_data_ingestion_config()
