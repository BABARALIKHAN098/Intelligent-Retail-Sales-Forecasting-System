"""HTTP contract tests with a tiny offline, deterministic forecast."""

from threading import Lock
from unittest.mock import Mock
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import FeatureRow, create_app
from src.retail_forecasting.config.configuration import ConfigurationManager
from src.retail_forecasting.pipeline.prediction_pipeline import PredictionPipeline


def row():
    cfg = ConfigurationManager().get_feature_engineering_config()
    result = {
        name: None if nullable else 1
        for name, _, nullable in cfg.columns if name in cfg.predictors
    }
    result.update(store_id="S", item_id="A", cat_id="C", dept_id="D", state_id="CA",
                  year=2016, is_event=False, lag_28=3)
    return result


@pytest.fixture(autouse=True)
def trusted_contract_tests(monkeypatch):
    import app
    original = app.install
    def isolated(api):
        deps = original(api)
        for dependency in (deps[0], deps[2]):
            api.dependency_overrides[dependency] = lambda: SimpleNamespace(grants=[["S", "A"]])
        return deps
    monkeypatch.setattr(app, "install", isolated)
    monkeypatch.setenv("RETAIL_PROBE", "t"*32)


@pytest.fixture
def service():
    pipeline = object.__new__(PredictionPipeline)
    pipeline.info = dict(model="seasonal_naive", scope="sample", decision="diagnostic_only",
                         trainer_run_id="test", feature_version="m5-features-v1")
    pipeline.lock = Lock()
    pipeline.names = list(row())
    pipeline.series = {("S", "A"): pd.DataFrame([row()] * 28)}
    pipeline.window = dict(start="2016-03-28", end="2016-04-24")
    pipeline.horizon = 28
    pipeline.bundle = Mock()
    pipeline.bundle.predict.side_effect = lambda df: df["lag_28"].to_numpy(dtype=float)
    return pipeline


def test_startup_health_and_replay(service):
    loader = Mock(return_value=service)
    with TestClient(create_app(loader)) as client:
        client.headers.update({"X-Retail": "1", "X-Probe": "t"*32})
        assert client.get("/health").json()["series_count"] == 1
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404
        result = client.post("/predict", json=dict(store_id="S", item_id="A"))
        assert result.status_code == 200
        assert result.json()["mode"] == "historical_replay"
        assert result.json()["decision"] == "diagnostic_only"
        daily = result.json()["predictions"]
        assert len(daily) == 28
        assert daily[0] == {"date": "2016-03-28", "predicted_sales": 3.0}
        assert daily[-1]["date"] == "2016-04-24"
        assert client.post("/predict", json=dict(store_id="S", item_id="B")).status_code == 404
        assert client.post("/predict", json=dict(store_id=" ", item_id="A")).status_code == 422
    loader.assert_called_once()


def test_features_order_and_validation(service):
    assert list(FeatureRow.model_fields) == service.names
    with TestClient(create_app(lambda: service)) as client:
        client.headers.update({"X-Retail": "1", "X-Probe": "t"*32})
        def post(rows):
            return client.post("/predict/features", json={"rows": rows})

        first = dict(reversed(list(row().items())))
        result = post([first, dict(first, lag_28=7)])
        assert result.status_code == 200
        assert result.json()["predictions"] == [3.0, 7.0]
        assert list(service.bundle.predict.call_args.args[0].columns) == service.names
        for invalid in ([], [first] * 29, [dict(first, sales=1)], [dict(first, date="2020-01-01")],
                        [dict(first, month=13)], [dict(first, lag_28=None)], [{}]):
            assert post(invalid).status_code == 422
        assert post([dict(first, cat_id="wrong")]).status_code == 404
        service.bundle.predict.assert_called_once()


def test_unavailable_model_does_not_leak_startup_error():
    with TestClient(create_app(Mock(side_effect=ValueError("private path")))) as client:
        client.headers.update({"X-Retail": "1", "X-Probe": "t"*32})
        for response in (client.get("/health"), client.post("/predict", json={
            "item_id": "A", "store_id": "S"
        })):
            assert response.status_code == 503
            assert "private path" not in response.text


def test_bad_model_output_never_served(service):
    service.bundle.predict.side_effect = lambda frame: np.full(len(frame), np.nan)
    with pytest.raises(RuntimeError, match="Invalid model output"):
        service.replay("S", "A")
