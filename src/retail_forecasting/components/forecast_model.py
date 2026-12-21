"""Portable preprocessing and prediction code packaged with the fitted MLflow model."""

import json
from zipfile import ZipFile

import numpy as np
import pandas as pd


def encode(frame, names, categories):
    """Apply only the vocabulary fitted on the applicable historical window."""
    matrix = np.empty((len(frame), len(names)), dtype=np.float32)
    for j, name in enumerate(names):
        if name in categories:
            codes = pd.Categorical(frame[name], categories=categories[name]).codes
            matrix[:, j] = np.where(codes < 0, np.nan, codes)
        else:
            matrix[:, j] = frame[name].to_numpy(dtype=np.float32, na_value=np.nan)
    return matrix


def predict_matrix(kind, model, matrix, names, threads):
    if kind == "seasonal_naive":
        result = matrix[:, names.index("lag_28")]
    elif kind == "lightgbm":
        result = model.predict(matrix, num_threads=threads)
    else:
        result = model.inplace_predict(matrix)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite demand prediction")
    return np.maximum(result, 0)


def load_booster(kind, data, threads):
    if kind == "lightgbm":
        import lightgbm as lgb

        return lgb.Booster(model_str=data.decode("utf8"))
    if kind == "xgboost":
        import xgboost as xgb

        model = xgb.Booster()
        model.load_model(bytearray(data))
        model.set_param({"nthread": threads})
        return model
    if kind != "seasonal_naive":
        raise ValueError("Unknown estimator")
    return None


class ForecastBundle:
    """Route known store/category groups to their fitted native boosters."""

    def __init__(self, path):
        self.path = path
        with ZipFile(path) as z:
            self.spec = json.loads(z.read("manifest.json"))

    def predict(self, frame):
        result = np.full(len(frame), np.nan)
        names = self.spec["predictors"]
        with ZipFile(self.path) as z:
            for key, idx in frame.groupby(self.spec["partition_by"], observed=True).indices.items():
                record = self.spec["groups"].get(json.dumps(list(key)))
                if record is None:
                    raise ValueError("Unknown forecast partition")
                matrix = encode(frame.iloc[idx], names, record["categories"])
                model = load_booster(self.spec["kind"], z.read(record["file"]), 1)
                result[idx] = predict_matrix(self.spec["kind"], model, matrix, names, 1)
        if not np.isfinite(result).all():
            raise ValueError("Missing forecast partition")
        return result
