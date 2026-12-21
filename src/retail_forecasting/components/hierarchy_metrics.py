"""Full-history M5 hierarchy scores using disk-backed daily aggregates."""

import numpy as np

from .training_data import require

LEVELS = (
    (), ("state_id",), ("store_id",), ("cat_id",), ("dept_id",),
    ("state_id", "cat_id"), ("state_id", "dept_id"), ("store_id", "cat_id"),
    ("store_id", "dept_id"), ("item_id",), ("item_id", "state_id"), ("item_id", "store_id"),
)


class Hierarchy:
    """Keep offsets in memory and one double-precision vector per group on disk."""

    def __init__(self, scratch, horizon):
        self.file = scratch
        self.h = horizon
        self.index = {level: {} for level in LEVELS}
        self.size = None
        self.error = None

    def _read(self, pos):
        self.file.seek(pos)
        return np.frombuffer(self.file.read(self.size), dtype=np.float64)

    def add(self, sales, test, predictions):
        h = self.h
        prices = test["price_lag_28"].to_numpy(dtype=float).reshape(-1, h)
        flags = test["price_missing_flag"].to_numpy().reshape(-1, h)
        baseline = sales[:, -2*h:-h]
        require(np.array_equal(test["lag_28"], baseline.ravel())
                and np.array_equal(flags, np.isnan(prices)), "Misaligned revenue inputs")
        # Each test day's lagged price and units refer to the same pre-holdout day.
        missing = (baseline > 0) & (~np.isfinite(prices) | (prices < 0))
        if missing.any():
            self.error = "missing_or_invalid_price"
            return
        revenue = (np.where(baseline > 0, prices, 0) * baseline).sum(axis=1)
        rows = np.column_stack((sales, predictions.reshape(-1, h), baseline, revenue)).astype(float)
        self.size = rows.shape[1] * rows.itemsize
        for labels, row in zip(test.iloc[::h].to_dict("records"), rows):
            for level, offsets in self.index.items():
                key = tuple(labels[k] for k in level)
                if key in offsets:
                    pos = offsets[key]
                    aggregate = self._read(pos) + row
                    self.file.seek(pos)
                else:
                    offsets[key] = self.file.seek(0, 2)
                    aggregate = row
                self.file.write(aggregate.tobytes())

    def report(self):
        if self.error:
            return {"reason": self.error}
        h = self.h
        levels = []
        for level, offsets in self.index.items():
            weighted = np.zeros(2)
            revenue = 0.0
            skipped = 0
            for pos in offsets.values():
                vector = self._read(pos)
                amount = vector[-1]
                if amount == 0:
                    skipped += 1
                    continue
                history = vector[:-3*h-1]
                first = np.flatnonzero(history)
                if not len(first) or len(history) - first[0] < 2:
                    return {"reason": "undefined_scale"}
                scale = np.mean(np.diff(history[first[0]:]) ** 2)
                if not np.isfinite(scale) or scale <= 0:
                    return {"reason": "undefined_scale"}
                actual, model, baseline = vector[-3*h-1:-1].reshape(3, h)
                mse = np.mean((np.stack((model, baseline)) - actual) ** 2, axis=1)
                weighted += amount * np.sqrt(mse / scale)
                revenue += amount
            if revenue == 0:
                return {"reason": "zero_level_revenue"}
            if levels:
                require(np.isclose(revenue, levels[0]["revenue"], rtol=1e-10),
                        "Hierarchy revenue weights disagree")
            scores = weighted / revenue
            levels.append(dict(level="/".join(level) or "total", groups=len(offsets),
                               zero_weight=skipped, revenue=float(revenue),
                               model=float(scores[0]), baseline=float(scores[1]),
                               model_contribution=float(scores[0] / len(LEVELS)),
                               baseline_contribution=float(scores[1] / len(LEVELS))))
        return dict(levels=levels, **{
            name: sum(row[name] for row in levels) / len(levels)
            for name in ("model", "baseline")
        })
