"""FastAPI entry point for local retail demand forecasting."""

import logging
from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated, Literal

import pandas as pd
from pathlib import Path
from fastapi.staticfiles import StaticFiles
from workspace import install, check
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, create_model

from src.retail_forecasting.constants import SCHEMA_PATH
from src.retail_forecasting.pipeline.prediction_pipeline import PredictionPipeline, UnknownSeries
from src.retail_forecasting.utils.common import read_yaml

logger = logging.getLogger(__name__)
Code = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Series(Input):
    store_id: Code = Field(examples=["CA_1"])
    item_id: Code = Field(examples=["HOBBIES_1_001"])


def feature_schema():
    """Use the same field names, order and nullability as the training schema."""
    contract = read_yaml(SCHEMA_PATH)["feature_engineering"]
    bounds = {
        "day_of_week": (0, 6), "day_of_month": (1, 31), "month": (1, 12),
        "quarter": (1, 4), "year": (1, 9999), "event_count": (0, 2),
        "is_weekend": (0, 1), "is_month_start": (0, 1), "is_month_end": (0, 1),
        "snap": (0, 1), "price_missing_flag": (0, 1), "zero_sales_ratio_28": (0, 1),
    }
    fields = {}
    for name, column in contract["columns"].items():
        if name == contract["target"] or name in contract["audit"]:
            continue
        dtype = column["type"]
        if dtype == "string":
            kind = Code
        elif dtype == "bool":
            kind = bool
        else:
            numeric = int if dtype.startswith("int") else float
            limit = 2**31 - 1 if numeric is int else 3.4e38
            low = -limit if name in ("sales_trend_7", "weekly_price_change") else 0
            low, high = bounds.get(name, (low, limit))
            kind = Annotated[numeric, Field(ge=low, le=high)]
        fields[name] = (kind | None if column["nullable"] else kind, ...)
    return create_model("FeatureRow", __base__=Input, **fields)


FeatureRow = feature_schema()


class FeatureBatch(Input):
    rows: list[FeatureRow] = Field(min_length=1, max_length=28)


class ModelInfo(BaseModel):
    model: str
    trainer_run_id: str
    feature_version: str
    scope: Literal["sample", "full"]
    decision: Literal["diagnostic_only", "accepted"]


class DailyForecast(BaseModel):
    date: date
    predicted_sales: float = Field(ge=0)


class Replay(ModelInfo):
    mode: Literal["historical_replay"] = "historical_replay"
    store_id: str
    item_id: str
    predictions: list[DailyForecast]


class Predictions(ModelInfo):
    mode: Literal["provided_features"] = "provided_features"
    predictions: list[float]


def create_app(loader=PredictionPipeline):
    @asynccontextmanager
    async def lifespan(api):
        api.state.pipeline = None
        try:
            api.state.pipeline = loader()
        except Exception:
            logger.exception("Forecast startup failed. Check the configured evaluation and bundle.")
        yield
        api.state.pipeline = None

    api = FastAPI(
        docs_url=None, redoc_url=None, openapi_url=None,
        title="Retail Demand Forecast API", version="1.0.0", lifespan=lifespan,
        description="Replay the saved 28-day holdout or score supplied forecast features. "
                    "Sample models are for diagnostics only.",
    )

    forecast, authorized, analyst, probe = install(api)

    def ready():
        if getattr(api.state, "pipeline", None) is None:
            raise HTTPException(503, "Forecast model is unavailable")
        return api.state.pipeline

    @api.exception_handler(UnknownSeries)
    async def unknown_series(request: Request, exc: UnknownSeries):
        return JSONResponse(status_code=404, content={"detail": "Unknown store, item or hierarchy"})

    @api.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        # Return the field and reason without echoing the submitted rows.
        errors = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    @api.get("/", include_in_schema=False)
    def index():
        if not (frontend / "index.html").is_file():
            raise HTTPException(503, "Build the RetailIQ frontend first.")
        return FileResponse(frontend / "index.html")

    frontend = Path(__file__).parent / "frontend" / "dist"
    if (frontend / "assets").is_dir():
        api.mount("/assets", StaticFiles(directory=frontend / "assets"))

    @api.get("/api/catalog")
    def catalog(user=Depends(authorized)):
        service = ready()
        return dict(**service.info, start=service.window["start"], end=service.window["end"],
                    series=sorted(set(map(tuple, user.grants)).intersection(service.series)))

    @api.get("/api/evaluation")
    def evaluation(user=Depends(authorized)):
        service = ready()
        check(any(tuple(pair) in service.series for pair in user.grants))
        metrics = getattr(service, "metrics", None) or {}
        fields = ("mae", "rmse", "bias", "wape", "coverage", "wrmsse", "wrmsse_reason", "count")
        check(all(isinstance(metrics.get(k), dict) and metrics[k].get("count") == len(service.series)*28
                  for k in ("model", "baseline")), 503, "Evaluation unavailable.")
        return dict(**service.info, population=len(service.series), start=service.window["start"],
                    end=service.window["end"], improvement=metrics.get("mae_improvement_pct"),
                    metrics={k: {f: metrics[k].get(f) for f in fields} for k in ("model", "baseline")})

    @api.get("/api/diagnostics")
    def diagnostics(user=Depends(analyst)):
        service = ready()
        check(any(tuple(pair) in service.series for pair in user.grants))
        check(getattr(service, "diagnostics", None), 503, "Diagnostics unavailable.")
        return dict(**service.info, days=service.diagnostics)

    @api.get("/api/contract")
    def contract(user=Depends(analyst)):
        return FeatureRow.model_json_schema()["properties"]

    @api.get("/health", summary="Check readiness and the loaded model")
    def health(request: Request):
        service = ready()
        api.state.check_release()
        if not probe(request):
            return {"status": "ready"}
        return dict(status="ready", **service.info, series_count=len(service.series),
                    horizon=service.horizon, replay_start=service.window["start"],
                    replay_end=service.window["end"])

    @api.post("/predict", summary="Replay the evaluated 28-day window")
    def predict(series: Series, user=Depends(forecast)) -> Replay:
        """Return historical holdout predictions for a known store and product."""
        service = ready()
        if user and [series.store_id, series.item_id] not in user.grants:
            raise UnknownSeries
        predictions = service.replay(series.store_id, series.item_id)
        return Replay(**service.info, **series.model_dump(), predictions=predictions)

    @api.post("/predict/features", summary="Score 1–28 engineered feature rows")
    def predict_features(batch: FeatureBatch, user=Depends(analyst)) -> Predictions:
        """Supply all predictors using the target day minus 28 cutoff. Results follow input order."""
        service = ready()
        if any([r.store_id, r.item_id] not in user.grants for r in batch.rows):
            raise UnknownSeries
        frame = pd.DataFrame([row.model_dump() for row in batch.rows])
        if service.info["model"] == "seasonal_naive" and frame["lag_28"].isna().any():
            raise HTTPException(422, "The seasonal model requires lag_28")
        return Predictions(**service.info, predictions=service.predict(frame))

    return api


app = create_app()
