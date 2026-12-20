"""Build leakage-safe historical predictors from one verified transformation."""

import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..entity.artifact_entity import (
    DataTransformationArtifact,
    FeatureEngineeringArtifact,
)
from ..entity.config_entity import FeatureEngineeringConfig
from ..exceptions import FeatureEngineeringError
from ..utils.common import file_hash
from ..utils.logger import get_logger
from .data_transformation import EVENTS, output_schema

log = get_logger(__name__)
IDS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return file_hash(path, 1024**2)


def inventory(report, schema):
    """Index series locations without loading the entire daily dataset."""
    r = json.loads(report.read_text(encoding="utf8"))
    check(
        report.parent.name == r["run_id"]
        and report.parent.parent.name == r["snapshot_id"],
        "Report identity mismatch",
    )
    required = {
        "series_totals",
        "daily_totals",
        "cells",
        "inventory",
        "hashes",
        "X01",
        "X02",
    }
    check(
        r["status"] == "completed"
        and required <= r["checks"].keys()
        and all(v is True for v in r["checks"].values()),
        "Incomplete transformation",
    )
    check(
        r["schema"] == str(schema) and r["series"] * r["days"] == r["rows"] > 0,
        "Invalid source contract",
    )
    folder = report.parent
    names = [p["file"] for p in r["parts"]]
    check(
        len(set(names)) == len(names)
        and set(names) == {p.name for p in folder.glob("*.parquet")},
        "Missing, duplicate or unexpected parts",
    )
    files, hashes = defaultdict(list), {}
    rows = 0
    for part in r["parts"]:
        path = folder / part["file"]
        check(
            path.resolve() == path and path.stat().st_size == part["bytes"],
            f"Invalid part {path}",
        )
        hashes[path.name] = digest(path)
        # Older Spec 07 reports predate recorded part hashes.
        check(
            part.get("sha256", hashes[path.name]) == hashes[path.name],
            f"Changed input {path}",
        )
        with pq.ParquetFile(path) as pf:
            check(
                pf.schema_arrow == schema and pf.metadata.num_rows == part["rows"],
                f"Wrong schema or row count {path}",
            )
            rows += part["rows"]
            found = {}
            for chunk in pf.iter_batches(columns=["id"], batch_size=65536):
                found.update(dict.fromkeys(pc.unique(chunk.column(0)).to_pylist()))
            for key in found:
                files[key].append(path)
    check(
        rows == r["rows"] and len(files) == r["series"], "Incomplete series inventory"
    )
    return r, files, hashes


def batches(files, size, days):
    """Gather whole series across parts before computing any lag or window."""
    check(size > 0, "Invalid batch size")
    keys = list(files)
    for start in range(0, len(keys), size):
        selected = keys[start : start + size]
        wanted = pa.array(selected, type=pa.string())
        chunks = []
        count = 0
        for path in dict.fromkeys(p for key in selected for p in files[key]):
            with pq.ParquetFile(path) as pf:
                for chunk in pf.iter_batches(batch_size=min(65536, size * days)):
                    mask = pc.is_in(chunk.column(0), value_set=wanted)
                    if pc.any(mask).as_py():
                        chunk = chunk if pc.all(mask).as_py() else chunk.filter(mask)
                        count += len(chunk)
                        check(count <= len(selected) * days, "Too many series rows")
                        chunks.append(chunk)
        check(count == len(selected) * days, "Missing series rows")
        table = pa.Table.from_batches(chunks)
        chunks.clear()
        codes = pc.index_in(table["id"], value_set=wanted).to_numpy()
        dates = table["date"].to_numpy()
        if (np.diff(codes) < 0).any() or (
            (codes[1:] == codes[:-1]) & (dates[1:] < dates[:-1])
        ).any():
            table = table.take(np.lexsort((dates, codes)))
        yield table
        del table


def validate_grid(t, dates, mappings, schema, series_key):
    width = len(dates)
    first = np.arange(0, len(t), width)
    for field in schema:
        if not field.nullable:
            check(t[field.name].null_count == 0, f"Unexpected null in {field.name}")
    for k in IDS:
        check(
            pc.all(
                pc.equal(
                    t[k], t[k].take(first).take(np.repeat(np.arange(len(first)), width))
                )
            ).as_py(),
            f"Inconsistent {k} within series",
        )
    labels = t.select(IDS).take(first).to_pylist()
    for row in labels:
        pair = tuple(row[k] for k in series_key)
        check(pair not in mappings["pairs"], "Duplicate product-store series")
        mappings["pairs"][pair] = row["id"]
        for key, value in [
            ("store_id", "state_id"),
            ("item_id", "dept_id"),
            ("item_id", "cat_id"),
            ("dept_id", "cat_id"),
        ]:
            check(
                mappings[key, value].setdefault(row[key], row[value]) == row[value],
                f"Inconsistent {key} to {value}",
            )
    check(
        (t["date"].to_numpy().reshape(-1, width) == dates.values).all(),
        "Duplicate day or date gap",
    )
    day = pa.array([f"d_{i + 1}" for i in range(width)])
    check(
        pc.all(pc.equal(t["d"], day.take(np.arange(len(t)) % width))).as_py(),
        "Incorrect day ID",
    )


def shift(x, n):
    result = np.full(x.shape, np.nan)
    if n < x.shape[1]:
        result[:, n:] = x[:, :-n]
    return result


def window_mean(x, n):
    # Prefix sums include a leading zero. Incomplete windows are never averaged.
    result = np.full(x.shape, np.nan)
    prefix = np.pad(x.cumsum(axis=1, dtype=float), ((0, 0), (1, 0)))
    result[:, n - 1 :] = (prefix[:, n:] - prefix[:, :-n]) / n
    return result


def historical(y, price, weeks, cfg):
    """Each matrix row is an independent series. Shift every window to its last allowed day."""
    H = cfg.horizon
    for n in cfg.lags:
        yield f"lag_{n}", shift(y, n), pa.int32(), f"Observed units on t-{n}"
    for n in cfg.rolling_windows:
        mean = window_mean(y, n)
        variance = window_mean(y * y, n) - mean**2
        yield (
            f"rolling_mean_{n}",
            shift(mean, H),
            pa.float32(),
            f"Mean of {n} days through cutoff",
        )
        yield (
            f"rolling_std_{n}",
            shift(np.sqrt(np.maximum(variance, 0)), H),
            pa.float32(),
            f"Population SD of {n} days through cutoff",
        )
    yield from demand_features(y, cfg)
    yield from price_features(price, weeks, H)
    idx = np.arange(y.shape[1])
    yield (
        "history_days_available",
        np.broadcast_to(np.maximum(0, idx + 1 - H), y.shape),
        pa.int32(),
        "Observed days through cutoff, zero before history",
    )


def demand_features(y, cfg):
    H = cfg.horizon
    yield (
        "zero_sales_ratio_28",
        shift(window_mean(y == 0, cfg.zero_sales_window), H),
        pa.float32(),
        "Fraction of zero days in 28 days through cutoff",
    )
    idx = np.arange(y.shape[1])
    last = np.maximum.accumulate(np.where(y > 0, idx, -1), axis=1)
    yield (
        "days_since_last_sale",
        shift(np.where(last < 0, np.nan, idx - last), H),
        pa.int32(),
        "Cutoff minus last positive day, null if none",
    )
    mean = window_mean(y, cfg.trend_window)
    yield (
        "sales_trend_7",
        shift(mean - shift(mean, cfg.trend_window), H),
        pa.float32(),
        "Latest 7-day mean minus preceding 7-day mean",
    )


def price_features(price, weeks, H):
    # Look up the preceding calendar week even when its price was absent.
    idx = np.arange(price.shape[1])
    cutoff = shift(price, H)
    yield "price_lag_28", cutoff, pa.float64(), "Price at cutoff, null if unlisted"
    yield (
        "price_missing_flag",
        shift(np.isnan(price), H),
        pa.int8(),
        "1 if cutoff day has no price, null before history",
    )
    starts = np.r_[0, 1 + np.flatnonzero(weeks[1:] != weeks[:-1])]
    check(len(starts) == len(set(weeks)), "Non-contiguous calendar week")
    previous = np.r_[0, starts[:-1]][np.searchsorted(starts, idx, side="right") - 1]
    prior = price[:, previous]
    prior[:, : starts[1] if len(starts) > 1 else len(idx)] = np.nan
    yield (
        "weekly_price_change",
        shift(price / prior - 1, H),
        pa.float32(),
        "Cutoff price / preceding week price - 1, null if either missing",
    )


def engineer(t, dates, cfg):
    """Construct one feature batch and its explicit predictor allowlist."""
    WEEK = cfg.week_key
    width = len(dates)
    y = t["sales"].to_numpy().reshape(-1, width).astype(float)
    price = t["sell_price"].to_numpy().reshape(y.shape)
    check(
        (y >= 0).all() and (y <= np.iinfo(np.int32).max).all(),
        "Unsupported sales value",
    )
    check(
        (np.isnan(price) | (np.isfinite(price) & (price > 0))).all(),
        "Invalid listed price",
    )
    check(not ((y > 0) & np.isnan(price)).any(), "Unpriced positive sales")
    weeks = t[WEEK].slice(0, width).to_numpy()
    index = np.arange(len(t), dtype=np.int32) % width
    check(
        pc.all(pc.equal(t[WEEK], t[WEEK].slice(0, width).take(index))).as_py(),
        "Inconsistent weeks",
    )
    cols, dictionary = {}, {}

    def put(name, values, formula, boundary, role="predictor", nulls="Required"):
        cols[name] = values
        dictionary[name] = {
            "type": str(values.type),
            "role": role,
            "formula": formula,
            "boundary": boundary,
            "nulls": nulls,
        }

    for name in IDS + ["d", "date", WEEK, "sales"]:
        role = (
            "target"
            if name == "sales"
            else "audit"
            if name in ("id", "d", "date", WEEK)
            else "predictor"
        )
        put(
            name,
            t[name],
            "Original " + name,
            "Static" if name in IDS else "Target day",
            role,
        )
    calendar = {
        "day_of_week": dates.day_of_week,
        "is_weekend": dates.day_of_week >= 5,
        "day_of_month": dates.day,
        "month": dates.month,
        "quarter": dates.quarter,
        "year": dates.year,
        "is_month_start": dates.is_month_start,
        "is_month_end": dates.is_month_end,
    }
    for name, values in calendar.items():
        a = pa.array(np.asarray(values, dtype="int16" if name == "year" else "int8"))
        put(
            name,
            a.take(index),
            "Monday=0 through Sunday=6"
            if name == "day_of_week"
            else "Calendar " + name.replace("_", " "),
            "Target day",
        )
    for name in EVENTS + ["snap"]:
        put(
            name,
            t[name],
            "Scheduled " + name,
            "Known for target day",
            nulls="Empty event slot" if name in EVENTS else "Required",
        )
    count = pc.add(
        *[pc.cast(pc.is_valid(t[f"event_name_{i}"]), pa.int8()) for i in (1, 2)]
    )
    put("event_count", count, "Count occupied event slots", "Known for target day")
    put("is_event", pc.greater(count, 0), "event_count > 0", "Known for target day")
    for name, x, dtype, formula in historical(y, price, weeks, cfg):
        a = pa.array(x.ravel(), mask=np.isnan(x.ravel()), type=dtype)
        put(
            name,
            a,
            formula,
            "Through t-28 inclusive",
            nulls="Required"
            if name == "history_days_available"
            else "Insufficient history or missing required observation",
        )
    predictors = [k for k, v in dictionary.items() if v["role"] == "predictor"]
    check(
        set(predictors).isdisjoint({"sales", "sell_price", "date", "d", "id", WEEK}),
        "Unsafe predictors",
    )
    check(tuple(predictors) == cfg.predictors, "Unexpected predictor order")
    check(
        tuple(cols) == tuple(k for k, _, _ in cfg.columns), "Unexpected output columns"
    )
    for k, dtype, nullable in cfg.columns:
        check(str(cols[k].type) == dtype, f"Incorrect feature type for {k}")
        check(
            nullable == (dictionary[k]["nulls"] != "Required"),
            f"Incorrect nullability for {k}",
        )
        check(nullable or cols[k].null_count == 0, f"Unexpected missing values in {k}")
    return pa.table(cols), {
        "predictors": predictors,
        "columns": dictionary,
        "horizon": cfg.horizon,
        "version": cfg.version,
    }


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")


class FeatureEngineering:
    def __init__(self, config: FeatureEngineeringConfig):
        self.config = config
        self.schema = output_schema(IDS, config.week_key)

    def _validate_input(self, artifact):
        report = artifact.report_path
        folder = artifact.output_dir
        check(artifact.status == "completed", "Incomplete transformation artifact")
        check(
            report == folder / "transformation_report.json"
            and report.resolve() == report
            and folder.parent.parent == self.config.input_dir
            and folder.parent.name == artifact.snapshot_id,
            f"Wrong report location {report}",
        )
        report_hash = digest(report)
        r, files, hashes = inventory(report, self.schema)
        check(r["rows"] == artifact.rows, "Artifact row count mismatch")
        log.info(
            "Verified transformation %s, %d parts and %d series",
            r["run_id"],
            len(hashes),
            len(files),
        )
        return r, files, hashes, report_hash

    def run(self, artifact: DataTransformationArtifact) -> FeatureEngineeringArtifact:
        """Only publish a completed report after readback and source reconciliation."""
        run = uuid4().hex
        cfg = self.config
        folder = None
        log.info(
            "Starting feature engineering snapshot=%s run=%s version=%s horizon=%d batch=%d input=%s",
            artifact.snapshot_id,
            run,
            cfg.version,
            cfg.horizon,
            cfg.series_batch_size,
            artifact.report_path,
        )
        try:
            start, started = time.perf_counter(), utc()
            r, files, hashes, report_hash = self._validate_input(artifact)
            destination = cfg.output_dir / artifact.snapshot_id / run
            destination.mkdir(parents=True)
            folder = destination
            stats, dictionary = self._write_parts(folder, r, files)
            report = artifact.report_path
            check(
                digest(report) == report_hash
                and {p.name for p in report.parent.glob("*.parquet")} == set(hashes)
                and all(digest(report.parent / k) == v for k, v in hashes.items()),
                "Source changed during run",
            )
            dictionary_path = folder / "feature_dictionary.json"
            write_json(dictionary_path, dictionary)
            check(
                json.loads(dictionary_path.read_text(encoding="utf8")) == dictionary,
                "Dictionary readback failed",
            )
            settings = asdict(cfg)
            for key in ("input_dir", "output_dir"):
                settings[key] = str(settings[key])
            stats.update(
                version=cfg.version,
                horizon=cfg.horizon,
                settings=settings,
                series_batch=cfg.series_batch_size,
                run_id=run,
                source_report=str(report),
                source_report_sha256=report_hash,
                input_hashes=hashes,
                transformation_run=r["run_id"],
                snapshot_id=artifact.snapshot_id,
                validation_run=r["validation_run"],
                started_utc=started,
                status="completed",
                finished_utc=utc(),
                duration_seconds=round(time.perf_counter() - start, 3),
            )
            final = folder / "feature_engineering_report.json"
            temp = folder / "report.tmp"
            write_json(temp, stats)
            temp.replace(final)
            log.info(
                "Features completed in %.2fs: %d rows, %d predictors, report=%s dictionary=%s",
                stats["duration_seconds"],
                stats["rows"],
                len(cfg.predictors),
                final,
                dictionary_path,
            )
            return FeatureEngineeringArtifact(
                artifact.snapshot_id,
                r["run_id"],
                run,
                "completed",
                folder,
                final,
                dictionary_path,
                stats["rows"],
                len(cfg.predictors),
            )
        except FeatureEngineeringError:
            raise
        except Exception as exc:
            log.error(
                "Feature run %s stopped for %s: %s", run, artifact.report_path, exc
            )
            if folder is not None:
                try:
                    write_json(
                        folder / "failure.json",
                        {"status": "failed", "run_id": run, "error": str(exc)},
                    )
                except (OSError, ValueError, TypeError):
                    log.warning("Could not save failure diagnostics for %s", run)
            raise FeatureEngineeringError(f"Feature run {run} failed: {exc}") from exc

    def _write_parts(self, folder, r, files):
        cfg = self.config
        size = cfg.series_batch_size
        dates = pd.date_range(r["start_date"], r["end_date"])
        check(len(dates) == r["days"], "Date range mismatch")
        mappings, missing = defaultdict(dict), Counter()
        before = np.zeros(len(dates), dtype=np.int64)
        after = np.zeros_like(before)
        parts = []
        rows = 0
        for number, source in enumerate(batches(files, size, len(dates))):
            validate_grid(source, dates, mappings, self.schema, cfg.series_key)
            units = source["sales"].to_numpy().reshape(-1, len(dates))
            before += units.sum(axis=0)
            table, meta = engineer(source, dates, cfg)
            if number == 0:
                schema, dictionary = table.schema, meta
            check(table.schema == schema and meta == dictionary, "Feature schema drift")
            path = folder / f"part-{number:04d}.parquet"
            pq.write_table(table, path, compression=cfg.compression)
            actual = pq.read_table(path)
            check(table.equals(actual), f"Readback mismatch {path}")
            del table
            for key in IDS + ["d", "date", "sales"]:
                check(source[key].equals(actual[key]), f"Changed {key} in {path}")
            saved = actual["sales"].to_numpy().reshape(units.shape)
            check(
                np.array_equal(saved.sum(axis=1), units.sum(axis=1)),
                "Series totals mismatch",
            )
            after += saved.sum(axis=0)
            rows += len(actual)
            missing.update({k: actual[k].null_count for k in actual.column_names})
            parts.append(
                {"file": path.name, "rows": len(actual), "bytes": path.stat().st_size}
            )
            if (
                number == 0
                or (number + 1) % cfg.log_every_parts == 0
                or rows == r["rows"]
            ):
                log.info(
                    "Verified %d feature parts, %d/%d rows", number + 1, rows, r["rows"]
                )
            del source, actual, units, saved
        check(
            rows == r["rows"] and len(mappings["pairs"]) == r["series"],
            "Incomplete output",
        )
        check(
            np.array_equal(before, after) and int(after.sum()) == r["total_sales"],
            "Daily totals mismatch",
        )
        check(
            {p.name for p in folder.glob("*.parquet")} == {p["file"] for p in parts},
            "Output inventory mismatch",
        )
        stats = {
            "rows": rows,
            "series": r["series"],
            "days": len(dates),
            "total_sales": int(after.sum()),
            "start_date": r["start_date"],
            "end_date": r["end_date"],
            "parts": parts,
            "missing_counts": dict(missing),
            "predictors": dictionary["predictors"],
            "output_bytes": sum(p["bytes"] for p in parts),
            "checks": {
                "inventory": True,
                "hierarchy": True,
                "keys": True,
                "targets": True,
                "series_totals": True,
                "daily_totals": True,
                "readback": True,
                "source_hashes": True,
            },
        }
        return stats, dictionary
