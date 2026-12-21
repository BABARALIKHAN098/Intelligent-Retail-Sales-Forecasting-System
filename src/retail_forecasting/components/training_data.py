"""Bounded feature reads, chronological splitting and forecast metrics."""

import json
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..utils.common import file_hash
from ..utils.logger import get_logger

logger = get_logger(__name__)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def split_manifest(report, cfg):
    days = pd.date_range(report["start_date"], report["end_date"])
    valid = len(days) - cfg.test_days - cfg.validation_days
    holdout = len(days) - cfg.test_days
    require(
        len(days) == report["days"] and valid > cfg.forecast_horizon,
        "Insufficient or inconsistent history",
    )
    splits = {}
    for name, start, stop in (
        ("train", 0, valid),
        ("validation", valid, holdout),
        ("test", holdout, len(days)),
    ):
        splits[name] = dict(
            start=str(days[start].date()),
            end=str(days[stop - 1].date()),
            first_day=start + 1,
            last_day=stop,
            rows=report["series"] * (stop - start),
        )
    return splits


def inspect_features(artifact, cfg):
    base = artifact.output_dir
    require(
        artifact.status == "completed"
        and base.resolve() == base
        and base.parent.parent == cfg.features.output_dir
        and base.name == artifact.run_id
        and base.parent.name == artifact.snapshot_id,
        "Wrong feature artifact",
    )
    for path, name in [
        (artifact.report_path, "feature_engineering_report.json"),
        (artifact.dictionary_path, "feature_dictionary.json"),
    ]:
        require(path == base / name and path.resolve() == path, "Invalid feature metadata path")
    report = json.loads(artifact.report_path.read_text(encoding="utf8"))
    meta = json.loads(artifact.dictionary_path.read_text(encoding="utf8"))
    required = {
        "inventory",
        "hierarchy",
        "keys",
        "targets",
        "series_totals",
        "daily_totals",
        "readback",
        "source_hashes",
    }
    require(
        report["status"] == "completed"
        and all(report["checks"].get(k) is True for k in required)
        and report["run_id"] == artifact.run_id
        and report["snapshot_id"] == artifact.snapshot_id
        and report["transformation_run"] == artifact.transformation_run_id,
        "Incomplete or mismatched feature report",
    )
    require(
        report["rows"] == artifact.rows == report["series"] * report["days"] > 0,
        "Feature dimensions mismatch",
    )
    for obj in (report, meta):
        require(
            obj["version"] == cfg.features.version
            and obj["horizon"] == cfg.forecast_horizon
            and tuple(obj["predictors"]) == cfg.features.predictors,
            "Unexpected feature contract",
        )
    require(
        artifact.predictor_count == len(cfg.features.predictors)
        and list(meta["columns"]) == [k for k, _, _ in cfg.features.columns],
        "Unexpected columns",
    )
    for k, t, _ in cfg.features.columns:
        role = (
            "target"
            if k == cfg.features.target
            else "audit"
            if k in cfg.features.audit
            else "predictor"
        )
        require(
            meta["columns"][k]["type"] == t and meta["columns"][k]["role"] == role,
            f"Invalid feature {k}",
        )
    names = [part["file"] for part in report["parts"]]
    require(
        len(set(names)) == len(names) and set(names) == {p.name for p in base.glob("*.parquet")},
        "Feature inventory mismatch",
    )
    return report, meta, split_manifest(report, cfg)


def sample_window(report, series, days, cfg):
    """Select a fixed prefix of series and the most recent complete daily window."""
    require(0 < series <= report["parts"][0]["rows"] // report["days"], "Invalid sample size")
    require(0 < days <= report["days"], "Invalid sample window")
    start = pd.Timestamp(report["end_date"]) - pd.Timedelta(days=days - 1)
    window = dict(series=series, days=days, start_date=str(start.date()),
                  end_date=report["end_date"], rows=series * days)
    return window, split_manifest(window, cfg)


def prepare(artifact, report, cfg, scratch, window=None):
    """Spool complete series to local partitions. No training dates are sampled."""
    days = report["days"]
    date_grid = pd.date_range(report["start_date"], periods=days).values
    seen, pairs, groups, hashes = set(), set(), defaultdict(list), {}
    sizes = defaultdict(int)
    total = 0
    selected = [*cfg.features.predictors, cfg.features.target]
    for number, part in enumerate(report["parts"]):
        if window and len(seen) == window["series"]:
            break
        path = artifact.output_dir / part["file"]
        require(
            path.resolve() == path and path.stat().st_size == part["bytes"],
            f"Changed part {path.name}",
        )
        hashes[path.name] = file_hash(path, 1024**2)
        with pq.ParquetFile(path) as pf:
            require(
                [(f.name, str(f.type)) for f in pf.schema_arrow]
                == [(k, t) for k, t, _ in cfg.features.columns],
                "Parquet schema mismatch",
            )
            require(
                pf.metadata.num_rows == part["rows"] and part["rows"] % days == 0,
                "Expected complete series in each production part",
            )
            for block, batch in enumerate(
                pf.iter_batches(batch_size=days * min(128, cfg.features.series_batch_size))
            ):
                table = pa.Table.from_batches([batch])
                if window:
                    remaining = window["series"] - len(seen)
                    if not remaining:
                        break
                    table = table.slice(0, remaining * days)
                n = len(table) // days
                require(
                    n * days == len(table)
                    and (table["date"].to_numpy().reshape(n, days) == date_grid).all(),
                    "Date gap or duplicate",
                )
                labels = {}
                for k in ("id", "store_id", "item_id", "cat_id"):
                    values = table[k].to_numpy().reshape(n, days)
                    require((values == values[:, :1]).all(), "Mixed series")
                    labels[k] = values[:, 0].tolist()
                sales = table["sales"].to_numpy().reshape(n, days)
                lag = table["lag_28"].to_numpy().reshape(n, days)
                h = cfg.forecast_horizon
                require(
                    np.isnan(lag[:, :h]).all() and np.array_equal(lag[:, h:], sales[:, :-h]),
                    "Misaligned lag_28",
                )
                total += int(sales.sum())
                by_key = defaultdict(list)
                for i, identifier in enumerate(labels["id"]):
                    pair = (labels["store_id"][i], labels["item_id"][i])
                    require(identifier not in seen and pair not in pairs, "Duplicate series")
                    seen.add(identifier)
                    pairs.add(pair)
                    key = tuple(labels[k][i] for k in cfg.partition_by)
                    by_key[key].append(i)
                for key, indices in by_key.items():
                    keep = window["days"] if window else days
                    sizes[key] += len(indices) * keep
                    require(sizes[key] <= cfg.max_partition_rows, "Partition exceeds row budget")
                    rows = (np.asarray(indices)[:, None] * days + np.arange(days - keep, days)).ravel()
                    shard = table.select(selected).take(rows)
                    dest = scratch / f"{number}-{block}-{len(groups)}-{indices[0]}.parquet"
                    pq.write_table(shard, dest, compression="snappy")
                    groups[key].append(dest)
        require(file_hash(path, 1024**2) == hashes[path.name], "Input changed during staging")
        if (number + 1) % 20 == 0:
            logger.info("Verified and staged %d feature parts", number + 1)
    if window:
        require(len(seen) == window["series"] and sum(sizes.values()) == window["rows"],
                "Incomplete sample")
    else:
        require(len(seen) == report["series"] and total == report["total_sales"], "Incomplete staging")
    return groups, hashes


def read_window(parts, days, start, stop):
    """Slice each series before fitting or converting to pandas."""
    frames = []
    for path in parts:
        table = pq.read_table(path)
        idx = np.arange(len(table)).reshape(-1, days)[:, start:stop].ravel()
        frames.append(table.take(idx))
    return pa.concat_tables(frames).to_pandas()


class Scores:
    """Pool absolute and squared errors across groups before taking ratios."""

    def __init__(self, horizon):
        self.values = np.zeros((horizon, 4), dtype=float)

    def update(self, y, pred):
        require(
            len(y) == len(pred) and np.isfinite(pred).all() and np.isfinite(y).all(),
            "Nonfinite or missing prediction",
        )
        error = np.asarray(y, dtype=float) - pred
        bins = np.arange(len(y)) % len(self.values)
        for j, w in enumerate((None, np.abs(error), error**2, np.abs(y))):
            self.values[:, j] += np.bincount(bins, weights=w, minlength=len(self.values))

    def report(self, expected):
        def metrics(values):
            n, ae, se, demand = values
            require(n > 0, "Empty evaluation")
            result = dict(
                count=int(n),
                mae=ae / n,
                rmse=float(np.sqrt(se / n)),
                wape=100 * ae / demand if demand else None,
            )
            if not demand:
                result["wape_reason"] = "Zero absolute demand"
            return result

        result = metrics(self.values.sum(axis=0))
        result["coverage"] = result["count"] / expected
        require(result["count"] == expected, "Incomplete prediction coverage")
        result["by_horizon"] = [metrics(row) for row in self.values] if len(self.values) > 1 else []
        if result["wape"] is None or any(row["wape"] is None for row in result["by_horizon"]):
            logger.warning("WAPE undefined for zero-demand evaluation windows")
        return result
