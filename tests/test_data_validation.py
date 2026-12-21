import json
from dataclasses import replace
from unittest.mock import patch

import pandas as pd
import pytest

from src.retail_forecasting.components.data_validation import DataValidation, units
from src.retail_forecasting.config.configuration import ConfigurationManager
from src.retail_forecasting.exceptions import ValidationError
from src.retail_forecasting.pipeline.training_pipeline import TrainingPipeline


def test_validation(tmp_path):
    base = tmp_path
    config = ConfigurationManager().get_data_validation_config()
    names = {k: v.name for k, v in config.files.items()}
    keys = names.keys()
    columns = {k: v.columns for k, v in config.files.items()}
    ids = columns["sales"][:6]
    week = config.week_key
    folder = base / "mini" / "training"
    folder.mkdir(parents=True)
    files = {k: folder / names[k] for k in keys}
    layout = dict(columns, sales=ids + ["d_1", "d_2", "d_3"])
    sales = pd.DataFrame(
        [["A", "a", "D", "C", "CA_1", "CA", 1, 1, 1], ["B", "b", "D", "C", "CA_1", "CA", 0, 0, 0]],
        columns=layout["sales"],
    )
    cal = pd.DataFrame(
        [
            [
                f"2020-01-0{i}",
                1 if i < 4 else 2,
                day,
                i,
                i * 0 + 1,
                2020,
                f"d_{i}",
                "",
                "",
                "",
                "",
                0,
                0,
                0,
            ]
            for i, day in enumerate(["Wednesday", "Thursday", "Friday", "Saturday"], 1)
        ],
        columns=layout["calendar"],
    )
    price = pd.DataFrame([["CA_1", "a", 1, 2], ["CA_1", "b", 2, 3]], columns=layout["prices"])
    original = dict(sales=sales, calendar=cal, prices=price)

    specs = {
        k: replace(v, columns=layout[k], rows=len(original[k])) for k, v in config.files.items()
    }
    config = replace(config, files=specs, snapshot_root=base, report_dir=base / "reports")

    def validate(batch=1):
        validator = DataValidation(replace(config, sales_batch_size=batch, price_batch_size=batch))
        artifact = validator.run("mini", files)
        report = json.loads(artifact.report_path.read_text())
        assert artifact.status == report["status"]
        assert artifact.warning_count == report["warning_count"]
        return report

    def case(label, status, changes=(), rule=None, reverse=False, batch=1):
        data = {k: v.astype(object).copy() for k, v in original.items()}
        for key, row, col, value in changes:
            data[key].loc[row, col] = value
        for key, df in data.items():
            (df.iloc[::-1] if reverse else df).to_csv(files[key], index=False)
        r = validate(batch)
        assert r["status"] == status, (label, r)
        if rule:
            assert r["rules"][rule]["outcome"] == "fail", label
        return r

    good = case("Valid zeros, blank events and future week", "passed")
    assert good["rules"]["S04"]["count"] == good["rules"]["X02"]["count"] == 1
    again = case("Reordered and rebatched", "passed", reverse=True, batch=2)
    assert good["coverage"] == again["coverage"]
    for k in units:
        for field in ("outcome", "count"):
            assert good["rules"][k][field] == again["rules"][k][field]
    for rule, key, col, value in [
        ("S01", "sales", "id", "A"),
        ("S01", "sales", "item_id", " "),
        ("S02", "sales", "state_id", "TX"),
        ("S03", "sales", "d_2", ""),
        ("S03", "sales", "d_1", "bad"),
        ("S03", "sales", "d_1", "inf"),
        ("S03", "sales", "d_1", -1),
        ("S03", "sales", "d_1", 1.5),
        ("C01", "calendar", "date", "2020-01-01"),
        ("C01", "calendar", "d", ""),
        ("C02", "calendar", "weekday", "Friday"),
        ("C03", "calendar", "snap_CA", 2),
        ("C04", "calendar", "event_name_1", "event"),
        ("P02", "prices", "sell_price", -1),
        ("P03", "prices", "item_id", "unknown"),
        ("P03", "prices", week, 99),
    ]:
        case(f"{rule} {col}={value!r}", "failed", [(key, 1, col, value)], rule)
    case(
        "P01 duplicate across batches",
        "failed",
        [("prices", 1, "item_id", "a"), ("prices", 1, week, 1)],
        "P01",
    )
    missing = case("Unpriced positive week", "failed", [("prices", 0, week, 2)], "X01")
    assert missing["rules"]["X01"]["count"] == 3
    none = case("No positive days", "passed", [("sales", 0, d, 0) for d in layout["sales"][6:]])
    assert none["coverage"]["ratio"] is None and none["rules"]["X01"]["outcome"] == "warning"

    assert good["warning_count"] == 1
    assert none["warning_count"] == 2

    with patch(
        "src.retail_forecasting.components.data_validation.read_text",
        side_effect=OSError("interrupted"),
    ):
        assert validate()["status"] == "error"
    with pytest.raises(ValidationError, match="Could not save") as failure:
        DataValidation(replace(config, report_dir=files["calendar"])).run("mini", files)

    assert isinstance(failure.value.__cause__, OSError)
    with (
        patch("src.retail_forecasting.pipeline.training_pipeline.DataTransformation") as transform,
        patch("src.retail_forecasting.pipeline.training_pipeline.FeatureEngineering") as features,
        patch("src.retail_forecasting.pipeline.training_pipeline.DataIngestion") as ingestion,
        patch.object(ConfigurationManager, "get_data_validation_config", return_value=config),
    ):
        snapshot = ingestion.return_value.run.return_value
        snapshot.snapshot_id = "mini"
        snapshot.training = files
        transform.return_value.run.return_value.snapshot_id = "mini"
        assert TrainingPipeline().build_features() is features.return_value.run.return_value
        assert transform.return_value.run.call_args.args[1] is files
        files["prices"].unlink()
        with pytest.raises(ValidationError, match="Validation error"):
            TrainingPipeline().build_features()
        transform.return_value.run.assert_called_once()
        features.return_value.run.assert_called_once_with(transform.return_value.run.return_value)
    missing = validate()
    assert missing["rules"]["S03"]["outcome"] == "pass"
    assert missing["rules"]["X01"]["outcome"] == "blocked"
    assert missing["rules"]["P01"]["count"] is None
    price.assign(extra=1).to_csv(files["prices"], index=False)
    assert validate()["status"] == "failed"
    price.to_csv(files["prices"], index=False)
    for key in ("sales", "calendar"):
        path = files.pop(key)
        result = validate()
        assert result["rules"]["P03"]["outcome"] == "blocked"
        assert result["rules"]["P02"]["outcome"] == "pass"
        files[key] = path
    files["sales"] = base / names["sales"]
    assert validate()["status"] == "failed"
