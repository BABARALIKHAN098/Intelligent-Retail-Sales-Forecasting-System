import json
import logging
from dataclasses import replace
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from src.retail_forecasting.components.data_transformation import output_schema
from src.retail_forecasting.components.feature_engineering import (
    IDS,
    FeatureEngineering,
    engineer,
    write_json,
)
from src.retail_forecasting.config.configuration import ConfigurationManager
from src.retail_forecasting.entity.artifact_entity import DataTransformationArtifact
from src.retail_forecasting.exceptions import FeatureEngineeringError

SCHEMA = output_schema(IDS, "wm_yr_wk")


@pytest.fixture
def cfg(tmp_path):
    manager = ConfigurationManager()
    manager.transformation["output_dir"] = str(tmp_path / "inputs")
    manager.features["output_dir"] = str(tmp_path / "features")
    return manager.get_feature_engineering_config()


def fixture(days=370):
    rows = []
    for store, state in [("A", "CA"), ("B", "TX")]:
        for i, dt in enumerate(pd.date_range("2020-01-01", periods=days)):
            w = i // 7
            row = {
                "id": store + "-x",
                "item_id": "x",
                "store_id": store,
                "state_id": state,
                "dept_id": "D",
                "cat_id": "C",
                "d": f"d_{i + 1}",
                "date": dt.date(),
                "wm_yr_wk": str(w),
                "sales": i + 1 if store == "A" else 0,
                "weekday": dt.day_name(),
                "wday": dt.weekday() + 1,
                "month": dt.month,
                "year": dt.year,
                "snap": int(store == "A"),
                "sell_price": None if store == "B" and w == 1 else 10.0 + w,
            }
            if i == 1:
                row.update(
                    event_name_1="Fair",
                    event_type_1="Local",
                    event_name_2="Game",
                    event_type_2="Sport",
                )
            rows.append(row)
    return pa.Table.from_pylist(rows, schema=SCHEMA)


def source_fixture(base, t, split=False):
    folder = base / "mini" / uuid4().hex
    folder.mkdir(parents=True)
    if split:
        t = t.take(np.random.default_rng(7).permutation(len(t)))
    parts = []
    for n, table in enumerate(t.to_batches(max_chunksize=173 if split else len(t))):
        path = folder / f"part-{n}.parquet"
        pq.write_table(pa.Table.from_batches([table]), path)
        parts.append(
            {"file": path.name, "rows": len(table), "bytes": path.stat().st_size}
        )
    path = folder / "transformation_report.json"
    write_json(
        path,
        {
            "status": "completed",
            "snapshot_id": "mini",
            "run_id": folder.name,
            "validation_run": "unit",
            "parts": parts,
            "series": 2,
            "days": len(t) // 2,
            "rows": len(t),
            "start_date": "2020-01-01",
            "end_date": "2021-01-04",
            "schema": str(SCHEMA),
            "total_sales": pc.sum(t["sales"]).as_py(),
            "checks": {
                k: True
                for k in (
                    "series_totals",
                    "daily_totals",
                    "cells",
                    "inventory",
                    "hashes",
                    "X01",
                    "X02",
                )
            },
        },
    )
    return DataTransformationArtifact("mini", "completed", path, folder, len(t))


def test_cutoff_and_isolation(cfg):
    t = fixture()
    dates = pd.date_range("2020-01-01", periods=370)
    out, meta = engineer(t, dates, cfg)
    a, b = out.slice(0, 370).to_pandas(), out.slice(370).to_pandas()
    assert [
        a[k].first_valid_index() + 1 for k in ("lag_28", "rolling_mean_7", "lag_364")
    ] == [
        29,
        35,
        365,
    ]
    assert a.loc[34, "rolling_mean_7"] == 4 and a.loc[34, "rolling_std_7"] == 2
    assert a.loc[41, "sales_trend_7"] == 7 and a.loc[34, "lag_28"] == 7
    assert (
        a.loc[34, "days_since_last_sale"] == 0 and b.days_since_last_sale.isna().all()
    )
    assert (
        b.loc[55, "zero_sales_ratio_28"] == 1 and b.loc[35, "price_missing_flag"] == 1
    )
    assert np.isnan(b.loc[42, "weekly_price_change"]) and np.isclose(
        a.loc[35, "weekly_price_change"], 0.1
    )
    assert (
        b.price_missing_flag.iloc[:28].isna().all()
        and b.history_days_available.iloc[28] == 1
    )
    assert a.loc[1, "event_count"] == 2 and a.snap.eq(1).all() and b.snap.eq(0).all()
    short = engineer(fixture(4), dates[:4], cfg)[0]
    assert short["lag_28"].null_count == 8
    # Alter the first series after day 7. All predictors through day 35 must stay fixed.
    changed = t.to_pylist()
    for row in changed[7:370]:
        row["sales"] += 100
        row["sell_price"] *= 2
    other = engineer(pa.Table.from_pylist(changed, schema=SCHEMA), dates, cfg)[0]
    predictors = meta["predictors"]
    assert (
        out.select(predictors)
        .slice(0, 35)
        .equals(other.select(predictors).slice(0, 35))
    )
    assert out.slice(370).equals(other.slice(370))

    # Also isolate different items in the same store, including their price histories.
    extra = [dict(row, id="A-y", item_id="y") for row in changed[:370]]
    combined = pa.concat_tables([t, pa.Table.from_pylist(extra, schema=SCHEMA)])
    multi, _ = engineer(combined, dates, cfg)
    assert multi.slice(0, len(t)).equals(out)
    assert multi["lag_28"][740 + 35].as_py() == 108
    assert multi["price_lag_28"][740 + 35].as_py() == 22
    for key in ("lag_28", "rolling_mean_7", "price_lag_28"):
        assert out[key][35] != other[key][35]


def test_split_shuffled_and_rebatched(cfg, caplog):
    def read(split, size):
        upstream = source_fixture(cfg.input_dir, fixture(), split)
        result = FeatureEngineering(replace(cfg, series_batch_size=size)).run(upstream)
        report = json.loads(result.report_path.read_text())
        assert report["status"] == result.status == "completed" and all(
            report["checks"].values()
        )
        assert report["missing_counts"]["lag_28"] == 56
        assert report["transformation_run"] == upstream.output_dir.name
        meta = json.loads(result.dictionary_path.read_text())
        assert meta["predictors"] == list(cfg.predictors)
        assert set(meta["predictors"]).isdisjoint(
            {"id", "date", "sales", "d", "wm_yr_wk", "sell_price"}
        )
        return (
            pq.read_table(sorted(result.output_dir.glob("*.parquet")))
            .to_pandas()
            .sort_values(["id", "date"])
            .reset_index(drop=True)
        )

    with caplog.at_level(logging.INFO):
        left, right = read(False, 2), read(True, 1)
    pd.testing.assert_frame_equal(left, right, rtol=1e-6, atol=1e-6)
    assert left.isna().equals(right.isna())
    assert "Verified 2 feature parts" in caplog.text


@pytest.mark.parametrize(
    "key,value",
    [
        ("series_batch_size", 0),
        ("log_every_parts", True),
        ("horizon", 27),
        ("lags", [1, 28]),
        ("lags", [28, 28]),
        ("rolling_windows", []),
        ("trend_window", 0),
        ("compression", "unknown"),
    ],
)
def test_bad_settings(key, value):
    manager = ConfigurationManager()
    manager.feature_params[key] = value
    with pytest.raises(FeatureEngineeringError) as err:
        manager.get_feature_engineering_config()
    assert isinstance(err.value.__cause__, ValueError)


def test_overlapping_directories():
    manager = ConfigurationManager()
    manager.features["output_dir"] = manager.transformation["output_dir"]
    with pytest.raises(FeatureEngineeringError, match="overlaps"):
        manager.get_feature_engineering_config()


@pytest.mark.parametrize(
    "case,reason",
    [
        ("incomplete", "Incomplete transformation"),
        ("missing", "unexpected parts"),
        ("hash", "Changed input"),
        ("duplicate", "Duplicate day"),
        ("gap", "date gap"),
        ("hierarchy", "Inconsistent"),
        ("totals", "Daily totals mismatch"),
        ("artifact", "Artifact row count"),
        ("location", "Wrong report location"),
        ("write", "disk failure"),
        ("changed", "Source changed during run"),
    ],
)
def test_failure_blocks_publication(cfg, case, reason, caplog):
    t = fixture()
    rows = t.to_pylist()
    if case == "duplicate":
        rows[1] = rows[0]
    elif case == "gap":
        rows[1]["date"] = rows[-1]["date"]
    elif case == "hierarchy":
        rows[1]["dept_id"] = "other"
    upstream = source_fixture(cfg.input_dir, pa.Table.from_pylist(rows, schema=SCHEMA))
    report = json.loads(upstream.report_path.read_text())
    if case == "incomplete":
        report["status"] = "failed"
    elif case == "missing":
        (upstream.output_dir / report["parts"][0]["file"]).unlink()
    elif case == "hash":
        report["parts"][0]["sha256"] = "wrong"
    elif case == "totals":
        report["total_sales"] += 1
    elif case == "artifact":
        upstream = replace(upstream, rows=1)
    elif case == "location":
        upstream = replace(upstream, snapshot_id="other")
    write_json(upstream.report_path, report)
    original = pq.write_table

    def write(*args, **kwargs):
        if case == "write":
            raise OSError("disk failure")
        if case == "changed":
            upstream.report_path.write_text("changed")
        return original(*args, **kwargs)

    with (
        patch.object(pq, "write_table", side_effect=write),
        pytest.raises(FeatureEngineeringError, match=reason) as failure,
    ):
        FeatureEngineering(cfg).run(upstream)
    assert isinstance(
        failure.value.__cause__, OSError if case == "write" else ValueError
    )
    assert "line number" in str(failure.value)
    assert any(
        r.levelno == logging.ERROR and reason in r.message for r in caplog.records
    )
    assert not list(cfg.output_dir.rglob("feature_engineering_report.json"))
    if case in ("write", "changed", "totals"):
        assert len(list(cfg.output_dir.rglob("failure.json"))) == 1


def test_cli_propagates_failure_and_preserves_previous_run(cfg, caplog):
    import main

    source = source_fixture(cfg.input_dir, fixture())
    component = FeatureEngineering(cfg)
    previous = component.run(source)
    original = previous.report_path.read_bytes()
    with (
        patch.object(
            main, "configure_logging", return_value=cfg.output_dir / "test.log"
        ),
        patch.object(
            main.TrainingPipeline, "run", side_effect=lambda: component.run(source)
        ),
        patch.object(pq, "write_table", side_effect=OSError("part write interrupted")),
        patch(
            "src.retail_forecasting.components.feature_engineering.write_json",
            side_effect=OSError("diagnostics unavailable"),
        ),
        caplog.at_level(logging.WARNING),
    ):
        assert main.main() == 1
    assert "Could not save failure diagnostics" in caplog.text
    assert "part write interrupted" in caplog.text
    errors = [r for r in caplog.records if r.exc_info]
    assert len(errors) == 1
    assert isinstance(errors[0].exc_info[1], FeatureEngineeringError)
    assert isinstance(errors[0].exc_info[1].__cause__, OSError)
    assert previous.report_path.read_bytes() == original
    assert list(cfg.output_dir.rglob("feature_engineering_report.json")) == [
        previous.report_path
    ]


@pytest.mark.parametrize("name", ["target", "audit", "sell_price"])
def test_unsafe_predictor_contract(name):
    manager = ConfigurationManager()
    schema = manager.feature_schema
    if name == "sell_price":
        schema["columns"]["sell_price"] = schema["columns"].pop("price_lag_28")
    else:
        schema[name] = "id" if name == "target" else ["id", "d", "date", "sales"]
    with pytest.raises(FeatureEngineeringError, match="Invalid target"):
        manager.get_feature_engineering_config()


def test_failed_dictionary_write_cannot_publish(cfg):
    upstream = source_fixture(cfg.input_dir, fixture())

    def fail_dictionary(path, data):
        if path.name == "feature_dictionary.json":
            raise OSError("dictionary write interrupted")
        write_json(path, data)

    with (
        patch(
            "src.retail_forecasting.components.feature_engineering.write_json",
            side_effect=fail_dictionary,
        ),
        pytest.raises(FeatureEngineeringError, match="dictionary write interrupted"),
    ):
        FeatureEngineering(cfg).run(upstream)
    assert not list(cfg.output_dir.rglob("feature_engineering_report.json"))
    assert len(list(cfg.output_dir.rglob("failure.json"))) == 1
