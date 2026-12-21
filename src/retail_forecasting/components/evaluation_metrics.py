"""Streaming forecast comparisons and deterministic evaluation decisions."""

from collections import defaultdict
from math import isclose

import numpy as np
import pandas as pd

from ..utils.logger import get_logger
from .training_data import require

logger = get_logger(__name__)
FORECASTS = ("model", "baseline")
METRICS = ("mae", "rmse", "bias", "wape", "count", "coverage")


def summarize(values, expected):
    count, demand, signed, absolute, squared = values
    require(count == expected and count > 0, "Incomplete evaluation coverage")
    result = dict(count=int(count), coverage=float(count / expected), actual_units=float(demand),
                  forecast_units=float(demand + signed), mae=float(absolute / count),
                  rmse=float(np.sqrt(squared / count)), bias=float(signed / count),
                  wape=float(100 * absolute / demand) if demand else None)
    if not demand:
        result["wape_reason"] = "Zero absolute demand"
    return result


class ForecastScores:
    """Pool sums by independent slice, keeping no individual forecasts."""

    def __init__(self, test):
        self.start = pd.Timestamp(test["start"])
        self.days = (pd.Timestamp(test["end"]) - self.start).days + 1
        self.expected = test["rows"]
        self.sums = defaultdict(lambda: np.zeros((2, 5), dtype=float))

    def add(self, frame, predictions):
        y = frame["sales"].to_numpy(dtype=float)
        estimates = np.stack((predictions, frame["lag_28"].to_numpy(dtype=float)))
        require(estimates.shape == (2, len(y)) and np.isfinite(estimates).all()
                and (estimates >= 0).all() and np.isfinite(y).all() and (y >= 0).all(),
                "Invalid forecast or demand")
        err = estimates - y
        terms = np.stack((np.ones_like(err), np.broadcast_to(y, err.shape),
                          err, np.abs(err), err**2), axis=1)
        self.sums[("overall",)] += terms.sum(axis=2)
        days = (pd.to_datetime(frame["date"]) - self.start).dt.days.to_numpy() + 1
        require(((days >= 1) & (days <= self.days)).all(), "Date outside holdout")
        for day in np.unique(days):
            self.sums[("day", int(day))] += terms[:, :, days == day].sum(axis=2)
        for (store, category), idx in frame.groupby(["store_id", "cat_id"], observed=True).indices.items():
            subtotal = terms[:, :, idx].sum(axis=2)
            for key in (("store", store), ("category", category), ("store_category", store, category)):
                self.sums[key] += subtotal

    def report(self):
        overall = self.sums[("overall",)]
        require(sum(k[0] == "day" for k in self.sums) == self.days, "Incomplete daily scores")
        for kind in ("day", "store", "category", "store_category"):
            subtotal = sum(v for k, v in self.sums.items() if k[0] == kind)
            require(np.allclose(subtotal, overall, rtol=1e-10, atol=1e-7), "Slice totals disagree")
        result = {name: summarize(v, self.expected) for name, v in zip(FORECASTS, overall)}
        horizon, slices = [], []
        for key, values in sorted(self.sums.items()):
            if key[0] == "overall":
                continue
            if key[0] == "day":
                expected = self.expected // self.days
            else:
                # Upstream checks require one row per date for every series.
                expected = int(values[0, 0]) // self.days * self.days
            row = {name: summarize(v, expected) for name, v in zip(FORECASTS, values)}
            if key[0] == "day":
                horizon.append(dict(day=key[1], **row))
            else:
                slices.append(dict(level=key[0], keys=list(key[1:]), **row))
        if any(row["model"]["wape"] is None for row in [result, *horizon, *slices]):
            logger.warning("WAPE omitted for zero-demand groups")
        baseline = result["baseline"]["mae"]
        result["mae_improvement_pct"] = None
        if baseline:
            result["mae_improvement_pct"] = 100 * (baseline - result["model"]["mae"]) / baseline
        else:
            result["mae_improvement_reason"] = "zero_baseline_mae"
            logger.warning("MAE improvement undefined for a perfect baseline")
        return result, horizon, slices


def reconcile(cfg, reference, metrics, horizon):
    daily = reference["by_horizon"]
    require(len(daily) == len(horizon), "Trainer horizon mismatch")
    for expected, actual in [(reference, metrics["model"]), *zip(daily, (d["model"] for d in horizon))]:
        require(expected["count"] == actual["count"], "Trainer count mismatch")
        for key in ("mae", "rmse", "wape", "coverage"):
            if key == "coverage" and key not in expected and expected is not reference:
                continue
            a, b = actual[key], expected[key]
            if a is None or b is None:
                require(a is b and key == "wape" and expected.get("wape_reason"),
                        "Trainer null mismatch")
            else:
                require(isclose(a, b, abs_tol=cfg.atol, rel_tol=cfg.rtol),
                        f"Trainer {key} mismatch")


def decide(scope, metrics, threshold):
    if scope == "sample":
        return "diagnostic_only", ("incomplete_hierarchy",)
    reasons = []
    if metrics["model"]["wrmsse"] is None or metrics["baseline"]["wrmsse"] is None:
        reasons.append("wrmsse_unavailable")
    if metrics["model"]["mae"] >= metrics["baseline"]["mae"]:
        reasons.append("no_strict_mae_improvement")
    elif metrics["mae_improvement_pct"] < threshold:
        reasons.append("below_minimum_improvement")
    return ("rejected" if reasons else "accepted"), tuple(reasons)
