"""Transform validated training data in complete series batches."""

import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..entity.artifact_entity import DataTransformationArtifact, DataValidationArtifact
from ..entity.config_entity import DataTransformationConfig
from ..exceptions import TransformationError
from ..utils.common import file_hash
from ..utils.logger import get_logger

logger = get_logger(__name__)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return file_hash(path, 1024**2)


def handoff(artifact, paths, cfg):
    # Bind the saved decision to this pipeline invocation before opening any CSV.
    report = artifact.report_path
    require(artifact.status == "passed", "Validation did not pass")
    require(
        report.name == "validation_report.json"
        and report.resolve() == report
        and report.parent.parent.parent == cfg.report_dir
        and report.parent.parent.name == artifact.snapshot_id,
        "Wrong validation report location",
    )
    require(paths.keys() == cfg.files.keys(), "Unexpected training files")
    v = json.loads(report.read_text(encoding="utf8"))
    require(v["status"] == "passed", "Validation did not pass")
    require(v["rule_version"] == cfg.version, "Unexpected rule version")
    sid = v["snapshot_id"]
    require(
        report.parent.name == v["run_id"]
        and report.parent.parent.name == sid
        and report.parent.parent.parent == cfg.report_dir
        and report.resolve() == report,
        "Wrong validation report location",
    )
    require(v["inputs"].keys() == cfg.files.keys(), "Unexpected input set")

    for key, spec in cfg.files.items():
        entry = v["inputs"][key]
        path = cfg.snapshot_root / sid / "training" / spec.name
        require(
            path == paths[key] and path == Path(entry["path"]) and path.resolve() == path,
            f"Wrong path {key}",
        )
        require(
            entry["status"] == "pass" and entry["observed"] == [spec.rows, len(spec.columns)],
            f"Unexpected dimensions {key}",
        )
        require(digest(path) == entry["sha256"], f"Hash mismatch {key}")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            require(next(csv.reader(stream)) == spec.columns, f"Unexpected columns {key}")

    return v


EVENTS = ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]
ATTRS = ["weekday", "wday", "month", "year"] + EVENTS


def lookups(paths, cfg, ids, days, price_batch):
    pair, week = cfg.series_key, cfg.week_key
    keys = pd.read_csv(paths["sales"], usecols=ids, dtype=str, keep_default_na=False)
    require(len(keys) == cfg.files["sales"].rows, "Sales row count")
    pairs = pd.MultiIndex.from_frame(keys[pair])
    require(pairs.is_unique and keys.id.is_unique, "Duplicate series")

    calendar = pd.read_csv(paths["calendar"], dtype={week: str}, keep_default_na=False)
    require(len(calendar) == cfg.files["calendar"].rows, "Calendar row count")
    calendar["date"] = pd.to_datetime(calendar.date, format="%Y-%m-%d")
    calendar[EVENTS] = calendar[EVENTS].replace("", None)
    weeks = pd.Index(calendar[week].unique())
    require(calendar.d.is_unique and set(days) <= set(calendar.d), "Missing or duplicate day")
    hist = calendar.set_index("d").loc[days].reset_index()
    require(hist.date.is_unique and hist.date.is_monotonic_increasing, "Invalid dates")

    # Retain one slot per series and week so duplicates across chunks remain visible.
    prices = np.full((len(keys), len(weeks)), np.nan)
    rows = 0
    with pd.read_csv(
        paths["prices"], dtype=str, keep_default_na=False, chunksize=price_batch
    ) as reader:
        for chunk in reader:
            rows += len(chunk)
            i = pairs.get_indexer(pd.MultiIndex.from_frame(chunk[pair]))
            j = weeks.get_indexer(chunk[week])
            require((i >= 0).all() and (j >= 0).all(), "Unknown price key")
            require(
                not chunk.duplicated(pair + [week]).any() and np.isnan(prices[i, j]).all(),
                "Duplicate price key",
            )
            values = chunk.sell_price.to_numpy(dtype=float)
            require((np.isfinite(values) & (values > 0)).all(), "Invalid price")
            prices[i, j] = values
    require(rows == cfg.files["prices"].rows, "Price row count")
    return keys, hist, weeks.get_indexer(hist[week]), prices


def output_schema(ids, week):
    types = {k: pa.string() for k in ids}
    types.update(
        {
            "d": pa.string(),
            "date": pa.date32(),
            week: pa.string(),
            "sales": pa.int64(),
            "weekday": pa.string(),
            "wday": pa.int8(),
            "month": pa.int8(),
            "year": pa.int16(),
        }
    )
    types.update({k: pa.string() for k in EVENTS})
    types.update(snap=pa.int8(), sell_price=pa.float64())
    return pa.schema(
        [pa.field(k, t, nullable=k in EVENTS + ["sell_price"]) for k, t in types.items()]
    )


def expand(labels, units, hist, weekly, codes, schema, week):
    n, width = units.shape
    # The two index arrays define a series-major grid in chronological day order.
    series = np.repeat(np.arange(n, dtype="int32"), width)
    day = np.tile(np.arange(width, dtype="int32"), n)
    data = {}
    for k in labels:
        data[k] = pc.take(pa.array(labels[k], type=pa.string()), series)
    for k in ["d", "date", week] + ATTRS:
        values = hist[k].dt.date if k == "date" else hist[k]
        data[k] = pc.take(pa.array(values, type=schema.field(k).type), day)
    states, state_index = np.unique(labels.state_id.to_numpy(), return_inverse=True)
    flags = hist[[f"snap_{s}" for s in states]].to_numpy()
    data["snap"] = pa.array(flags[day, state_index[series]], type=pa.int8())
    data["sales"] = pa.array(units.ravel())
    daily = weekly[series, codes[day]]
    require(not (np.isnan(daily) & (units.ravel() > 0)).any(), "Unpriced positive day")
    data["sell_price"] = pa.array(daily, mask=np.isnan(daily))
    return pa.Table.from_pydict(data, schema=schema)


def write_parts(paths, cfg, folder, batch, price_batch):
    columns = cfg.files["sales"].columns
    days = [k for k in columns if k.startswith("d_")]
    ids = columns[: -len(days)]
    week = cfg.week_key
    keys, hist, codes, prices = lookups(paths, cfg, ids, days, price_batch)
    schema = output_schema(ids, week)
    source = np.zeros(len(days), dtype="int64")
    saved = np.zeros_like(source)
    offset = positive = covered = zeros = absent = 0
    parts = []
    with pd.read_csv(
        paths["sales"], dtype={k: str for k in ids}, keep_default_na=False, chunksize=batch
    ) as reader:
        for number, frame in enumerate(reader):
            stop = offset + len(frame)
            labels = frame[ids]
            require(labels.equals(keys.iloc[offset:stop]), "Series order or identity changed")
            raw = frame[days].to_numpy()
            units = raw.astype("int64")
            require(np.array_equal(raw, units) and (units >= 0).all(), "Invalid sales")
            source += units.sum(axis=0)
            table = expand(labels, units, hist, prices[offset:stop], codes, schema, week)
            path = folder / f"part-{number:04d}.parquet"
            pq.write_table(table, path, compression="snappy")
            actual = pq.read_table(path)
            require(
                actual.schema == schema and actual.equals(table) and actual.num_rows == units.size,
                f"Readback mismatch {path}",
            )
            values = actual["sales"].to_numpy().reshape(units.shape)
            require(np.array_equal(values.sum(axis=1), units.sum(axis=1)), "Series totals")
            require(np.array_equal(values, units), "Daily sales changed")
            saved += values.sum(axis=0)
            missing = actual["sell_price"].is_null().to_numpy().reshape(units.shape)
            positive += int((values > 0).sum())
            covered += int(((values > 0) & ~missing).sum())
            zeros += int((values == 0).sum())
            # Every absent listing is constant across the week and has only zero sales.
            first_days = np.unique(codes, return_index=True)[1]
            absent += int(missing[:, first_days].sum())
            parts.append(dict(file=path.name, rows=actual.num_rows, bytes=path.stat().st_size, sha256=digest(path)))
            if number == 0 or (number + 1) % 10 == 0 or stop == len(keys):
                logger.info("Verified %d parts, %d/%d series", number + 1, stop, len(keys))
            offset = stop
            del actual, table, values, frame
    require(offset == len(keys) and np.array_equal(saved, source), "Incomplete daily totals")
    require(
        {p.name for p in folder.glob("*.parquet")} == {p["file"] for p in parts},
        "Part inventory mismatch",
    )
    return dict(
        parts=parts,
        rows=positive + zeros,
        series=offset,
        days=len(days),
        schema=str(schema),
        start_date=str(hist.date.min().date()),
        end_date=str(hist.date.max().date()),
        total_sales=int(saved.sum()),
        zero_days=zeros,
        unlisted_zero_weeks=absent,
        coverage=dict(
            positive_days=positive,
            covered_days=covered,
            ratio=covered / positive if positive else None,
        ),
        output_bytes=sum(p["bytes"] for p in parts),
    )


def utc():
    return datetime.now(timezone.utc).isoformat()


class DataTransformation:
    def __init__(self, config: DataTransformationConfig):
        self.config = config

    def run(
        self, artifact: DataValidationArtifact, paths: dict[str, Path]
    ) -> DataTransformationArtifact:
        run = uuid4().hex
        logger.info(
            "Starting transformation snapshot=%s run=%s validation=%s",
            artifact.snapshot_id,
            run,
            artifact.report_path,
        )
        try:
            return self._transform(artifact, paths, run)
        except Exception as exc:
            error = TransformationError(
                f"Transformation failed for snapshot {artifact.snapshot_id}, run {run}: {exc}"
            )
            logger.error("%s", error)
            raise error from exc

    def _transform(self, artifact, paths, run):
        start, started = time.perf_counter(), utc()
        cfg = self.config.validation
        batch, price_batch = self.config.series_batch_size, cfg.price_batch_size
        report = artifact.report_path
        v = handoff(artifact, paths, cfg)
        folder = self.config.output_dir / v["snapshot_id"] / run
        folder.mkdir(parents=True)
        result = dict(
            snapshot_id=v["snapshot_id"],
            run_id=run,
            validation_report=str(report),
            validation_run=v["run_id"],
            rule_version=v["rule_version"],
            warnings=v["warning_count"],
            inputs=v["inputs"],
            started_utc=started,
            series_batch=batch,
            price_batch=price_batch,
        )
        try:
            result.update(write_parts(paths, cfg, folder, batch, price_batch))
            require(
                result["coverage"] == v["coverage"] and v["rules"]["X01"]["count"] == 0,
                "X01 coverage mismatch",
            )
            require(result["unlisted_zero_weeks"] == v["rules"]["X02"]["count"], "X02 mismatch")
            for k, path in paths.items():
                require(digest(path) == v["inputs"][k]["sha256"], f"Changed input {k}")
            result.update(
                status="completed",
                finished_utc=utc(),
                duration_seconds=round(time.perf_counter() - start, 3),
                checks=dict(
                    series_totals=True,
                    daily_totals=True,
                    cells=True,
                    inventory=True,
                    hashes=True,
                    X01=True,
                    X02=True,
                ),
            )
            final = folder / "transformation_report.json"
            temp = folder / "report.tmp"
            temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
            temp.replace(final)
            logger.info(
                "Transformation completed in %.2fs, rows=%d, report=%s",
                result["duration_seconds"],
                result["rows"],
                final,
            )
            return DataTransformationArtifact(
                v["snapshot_id"], result["status"], final, folder, result["rows"]
            )
        except Exception as exc:
            # The completed report is the release signal. Partial parts remain diagnostic only.
            try:
                (folder / "failure.json").write_text(
                    json.dumps(dict(status="failed", error=str(exc))), encoding="utf8"
                )
            except OSError:
                logger.warning("Unable to save failure details in %s", folder)
            raise
