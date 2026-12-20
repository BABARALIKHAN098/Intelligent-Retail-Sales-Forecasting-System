import csv
import json
import logging
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from ..entity.artifact_entity import DataValidationArtifact
from ..entity.config_entity import DataValidationConfig
from ..exceptions import ValidationError
from ..utils.common import file_hash
from ..utils.logger import get_logger

logger = get_logger(__name__)

units = dict(
    S01="rows",
    S02="rows",
    S03="cells",
    S04="series",
    C01="rows",
    C02="rows",
    C03="rows",
    C04="event slots",
    P01="rows",
    P02="prices",
    P03="rows",
    X01="positive days",
    X02="weeks",
)


def read_text(path, **kwargs):
    return pd.read_csv(path, dtype=str, keep_default_na=False, skip_blank_lines=False, **kwargs)


def clean(frame):
    return frame.apply(lambda s: s.str.strip())


def numbers(raw, sales=False):
    text = raw.str.strip()
    values = pd.to_numeric(text, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    empty = text.eq("").to_numpy()
    nan = text.str.lower().isin(["nan", "+nan", "-nan"]).to_numpy()
    finite = np.isfinite(values)
    reasons = dict(
        missing=empty,
        malformed=np.isnan(values) & ~empty & ~nan,
        nonfinite=np.isinf(values) | nan,
        negative=finite & (values < 0),
    )
    if sales:
        reasons["fractional"] = finite & (values >= 0) & (values != np.floor(values))
    else:
        reasons["zero"] = values == 0
    return values, reasons


class DataValidation:
    def __init__(self, config: DataValidationConfig):
        self.config = config
        self.limit = config.max_examples
        self.pair = config.series_key
        self.week = config.week_key
        self.ids = [k for k in config.files["sales"].columns if not k.startswith("d_")]

    def inspect_inputs(self, r, paths):
        folder = self.config.snapshot_root / r["snapshot_id"] / "training"
        if paths.keys() - self.config.files.keys():
            raise ValueError("Unexpected training inputs")
        for key, spec in self.config.files.items():
            path = paths.get(key)
            info = r["inputs"][key] = dict(
                path=str(path),
                expected=[spec.rows, len(spec.columns)],
                observed=[None, None],
                status="fail",
            )
            try:
                if path is None:
                    raise FileNotFoundError(f"Missing input {key}")
                if path.absolute() != folder / spec.name or path.resolve() != path.absolute():
                    raise ValueError(f"Unexpected path for {key}")
                with path.open(encoding="utf-8-sig", newline="") as f:
                    header = next(csv.reader(f), [])
                info["observed"][1] = len(header)
                info["sha256"] = file_hash(path, 1024**2)
                if header != spec.columns:
                    raise ValueError(f"Unexpected columns in {path.name}")
                info["status"] = "pending"
            except (OSError, ValueError) as exc:
                logger.exception("Cannot validate input %s", key)
                info["error"] = str(exc)
                if isinstance(exc, OSError):
                    r["error"] = str(exc)

    def check_tables(self, r, paths):
        # Continue independent checks when one input is missing.
        available = {k for k, v in r["inputs"].items() if v["status"] == "pending"}
        cfg = self.config
        days = cfg.files["sales"].columns[len(self.ids) :]
        sales = calendar = lookup = None
        if "sales" in available:
            sales = self.sales_keys(r, paths["sales"], cfg.sales_batch_size)
        if "calendar" in available:
            calendar = self.check_calendar(r, paths["calendar"], sales, days)
        if "prices" in available:
            lookup = self.prices(r, paths["prices"], sales, calendar, cfg.price_batch_size)
        if sales is not None:
            self.daily(r, paths["sales"], days, calendar, lookup, cfg.sales_batch_size)
        for key in available:
            info = r["inputs"][key]
            if info["sha256"] != file_hash(paths[key], 1024**2):
                raise ValueError(f"Input changed during validation {key}")
            info["status"] = "pass" if info["observed"] == info["expected"] else "fail"

    def record(self, report, rule, count, examples=(), **details):
        severity = {"S04": "warning", "X02": "information"}.get(rule, "error")
        outcome = (
            "pass"
            if not count
            else {"error": "fail", "warning": "warning", "information": "info"}[severity]
        )
        report["rules"][rule] = dict(
            severity=severity,
            outcome=outcome,
            count=int(count),
            unit=units[rule],
            examples=list(examples)[: self.limit],
            details=details,
        )

    def examples(self, frame, mask, fields):
        return frame.loc[mask, fields].head(self.limit).to_dict("records")

    def sales_keys(self, r, path, batch):
        ids, pair = self.ids, self.pair
        s = pd.concat(
            [clean(part) for part in read_text(path, usecols=ids, chunksize=batch)],
            ignore_index=True,
        )
        r["inputs"]["sales"]["observed"][0] = len(s)
        missing = s.eq("")
        dup_id = s.duplicated("id", keep=False)
        dup_pair = s.duplicated(pair, keep=False)
        bad = missing.any(axis=1) | dup_id | dup_pair
        self.record(
            r,
            "S01",
            bad.sum(),
            self.examples(s, bad, ids),
            missing=missing.sum().to_dict(),
            repeated_ids=int(s.loc[dup_id, "id"].nunique()),
            repeated_pairs=len(s.loc[dup_pair, pair].drop_duplicates()),
        )
        conflicts = {}
        for key, value in [
            ("store_id", "state_id"),
            ("item_id", "dept_id"),
            ("item_id", "cat_id"),
            ("dept_id", "cat_id"),
        ]:
            conflicts[value + " by " + key] = s.groupby(key)[value].transform("nunique").gt(1)
        flags = pd.DataFrame(conflicts)
        bad = flags.any(axis=1)
        self.record(r, "S02", bad.sum(), self.examples(s, bad, ids), mappings=flags.sum().to_dict())
        return s

    def check_calendar(self, r, path, sales, days):
        week = self.week
        c = clean(read_text(path))
        r["inputs"]["calendar"]["observed"][0] = len(c)
        num = pd.to_numeric(c.d.str.extract(r"^d_([1-9]\d*)$", expand=False), errors="coerce")
        date = pd.to_datetime(c.date, format="%Y-%m-%d", errors="coerce")
        missing = sorted(set(days) - set(c.d))
        offsets = date - pd.to_timedelta(num.where(num.between(1, len(c))), unit="D")
        bad = (
            num.isna()
            | num.duplicated(False)
            | date.isna()
            | date.duplicated(False)
            | offsets.isna()
            | offsets.ne(offsets.mode().min())
        )
        self.record(
            r,
            "C01",
            bad.sum(),
            self.examples(c, bad, ["d", "date"]),
            missing_days=missing[: self.limit],
            missing_count=len(missing),
            duplicate_dates=int(date.duplicated(False).sum()),
        )
        if missing:
            r["rules"]["C01"]["outcome"] = "fail"
        wd = pd.to_numeric(c.wday, errors="coerce")
        flags = pd.DataFrame(
            dict(
                date=date.isna(),
                year=date.dt.year.ne(pd.to_numeric(c.year, errors="coerce")),
                month=date.dt.month.ne(pd.to_numeric(c.month, errors="coerce")),
                weekday=date.dt.day_name().ne(c.weekday),
                wday=~wd.isin(range(1, 8))
                | c.weekday.groupby(wd).transform("nunique").gt(1)
                | wd.groupby(c.weekday).transform("nunique").gt(1),
                week=c[week].eq(""),
            )
        )
        bad = flags.any(axis=1)
        self.record(
            r, "C02", bad.sum(), self.examples(c, bad, ["d", "date"]), fields=flags.sum().to_dict()
        )
        if sales is not None:
            snap = sorted(
                {f"snap_{state}" for state in sales.state_id}
                | {k for k in c if k.startswith("snap_")}
            )
            invalid = ~c.reindex(columns=snap).isin(self.config.snap_values)
            bad = invalid.any(axis=1)
            self.record(
                r,
                "C03",
                bad.sum(),
                self.examples(c, bad, ["d"]),
                by_state=invalid.sum().to_dict(),
                missing_columns=sorted(set(snap) - set(c)),
            )
        slots = {i: c[f"event_name_{i}"].eq("") ^ c[f"event_type_{i}"].eq("") for i in (1, 2)}
        self.record(
            r,
            "C04",
            sum(m.sum() for m in slots.values()),
            [dict(day=d, slot=i) for i, m in slots.items() for d in c.loc[m, "d"].head(self.limit)],
            by_slot={str(i): int(m.sum()) for i, m in slots.items()},
        )
        hist = date[c.d.isin(days)]
        r["calendar"] = dict(
            start=str(hist.min()), end=str(hist.max()), later_days=int((date > hist.max()).sum())
        )
        return c

    def prices(self, r, path, sales, calendar, batch):
        pair, week = self.pair, self.week
        # Unmatched keys still participate in duplicate detection.
        pairs = (
            pd.MultiIndex.from_frame(sales[pair].drop_duplicates())
            if sales is not None
            else pd.MultiIndex.from_tuples([], names=pair)
        )
        weeks = pd.Index(calendar[week].unique()) if calendar is not None else pd.Index([])
        count = np.zeros((len(pairs), len(weeks)), dtype=np.int32)
        invalid = np.zeros_like(count, dtype=bool)
        unknown = Counter()
        totals, reasons = Counter(), Counter()
        issues = {key: [] for key in ["P01", "P02", "P03"]}
        fields = pair + [week]
        for part in read_text(path, chunksize=batch):
            p = clean(part)
            totals["rows"] += len(p)
            a = pairs.get_indexer(pd.MultiIndex.from_frame(p[pair]))
            b = weeks.get_indexer(p[week])
            blank = p[fields].eq("").any(axis=1).to_numpy()
            known = (a >= 0) & (b >= 0) & ~blank
            unknown.update(p.loc[~known & ~blank, fields].itertuples(index=False, name=None))
            np.add.at(count, (a[known], b[known]), 1)
            _, flags = numbers(p.sell_price)
            bad = np.logical_or.reduce(list(flags.values()))
            reasons.update({k: int(v.sum()) for k, v in flags.items()})
            invalid[a[known & bad], b[known & bad]] = True
            totals.update(
                missing=int(blank.sum()), pairs=int((a < 0).sum()), weeks=int((b < 0).sum())
            )
            for key, mask in [("P01", blank), ("P02", bad), ("P03", (a < 0) | (b < 0))]:
                totals[key] += int(mask.sum())
                if len(issues[key]) < self.limit:
                    issues[key].extend(self.examples(p, mask, fields))
        dup = count > 1
        extra = [k for k, n in unknown.items() if n > 1]
        for i, j in np.argwhere(dup)[: self.limit]:
            issues["P01"].append(dict(zip(fields, (*pairs[i], weeks[j]))))
        issues["P01"].extend(dict(zip(fields, k)) for k in extra[: self.limit])
        r["inputs"]["prices"]["observed"][0] = totals["rows"]
        self.record(
            r,
            "P01",
            totals["missing"] + count[dup].sum() + sum(unknown[k] for k in extra),
            issues["P01"],
            missing=totals["missing"],
            duplicate_keys=int(dup.sum()) + len(extra),
        )
        self.record(r, "P02", totals["P02"], issues["P02"], reasons=dict(reasons))
        if sales is None or calendar is None:
            return None
        self.record(
            r,
            "P03",
            totals["P03"],
            issues["P03"],
            unknown_pairs=totals["pairs"],
            unknown_weeks=totals["weeks"],
        )
        return pairs, weeks, count, invalid

    def daily(self, r, path, days, cal, lookup, batch):
        pair, week = self.pair, self.week
        can_match = (
            lookup is not None
            and r["rules"]["C01"]["outcome"] == "pass"
            and not cal[week].eq("").any()
            and not r["rules"]["S01"]["count"]
        )
        if can_match:
            pairs, weeks, count, invalid = lookup
            codes = weeks.get_indexer(cal.set_index("d").loc[days, week])
            starts = np.r_[0, np.flatnonzero(np.diff(codes)) + 1]
            weekly = codes[starts]
            can_match = len(weekly) == len(set(weekly))
        bad_cells, zero_series, uncovered, unpriced = [], [], [], []
        reasons = Counter()
        total = Counter()
        for part in read_text(path, chunksize=batch):
            labels = part.id.to_numpy()
            raw = part[days].to_numpy()
            try:
                y = raw.astype(float)
                bad = ~np.isfinite(y) | (y < 0) | (np.floor(y) != y)
                if bad.any():
                    raise ValueError("classify original values")
            except ValueError:
                values, flags = numbers(pd.Series(raw.ravel()), sales=True)
                y = values.reshape(raw.shape)
                bad = np.logical_or.reduce(list(flags.values())).reshape(raw.shape)
                reasons.update({k: int(v.sum()) for k, v in flags.items() if v.any()})
                for i, j in np.argwhere(bad)[: self.limit]:
                    if len(bad_cells) < self.limit:
                        bad_cells.append(dict(series=labels[i], day=days[j]))
            positive = (y > 0) & ~bad
            zero = (y == 0).all(axis=1) & ~bad.any(axis=1)
            total.update(
                positive=int(positive.sum()), valid=int((~bad).sum()), zeros=int(zero.sum())
            )
            zero_series.extend(labels[zero][: max(0, self.limit - len(zero_series))])
            if not can_match:
                continue
            index = pairs.get_indexer(pd.MultiIndex.from_frame(clean(part[pair])))
            n = count[index][:, weekly]
            priced = (n == 1) & ~invalid[index][:, weekly]
            positive_days = np.add.reduceat(positive, starts, axis=1)
            total["covered"] += int(positive_days[priced].sum())
            absent = (n == 0) & (positive_days == 0) & ~np.logical_or.reduceat(bad, starts, axis=1)
            total["absent"] += int(absent.sum())
            for i, j in np.argwhere(absent)[: max(0, self.limit - len(unpriced))]:
                unpriced.append(dict(series=labels[i], week=weeks[weekly[j]]))
            if len(uncovered) < self.limit and (positive_days[~priced] > 0).any():
                for i, j in np.argwhere(
                    positive & ~priced[:, np.cumsum(np.isin(np.arange(len(days)), starts)) - 1]
                )[: self.limit]:
                    uncovered.append(dict(series=labels[i], day=days[j], week=weeks[codes[j]]))
        self.record(
            r,
            "S03",
            sum(reasons.values()),
            bad_cells,
            reasons=dict(reasons),
            valid_days=total["valid"],
        )
        self.record(r, "S04", total["zeros"], zero_series)
        if not can_match:
            r["blocked_reason"] = (
                "Ambiguous series, dates or weeks"
                if lookup is not None
                else "Missing training dependency"
            )
            return
        positive, covered = total["positive"], total["covered"]
        r["coverage"] = dict(
            positive_days=positive,
            covered_days=covered,
            ratio=covered / positive if positive else None,
        )
        self.record(r, "X01", positive - covered, uncovered)
        if not positive:
            r["rules"]["X01"].update(outcome="warning", reason="No positive sales days")
        self.record(r, "X02", total["absent"], unpriced)

    def run(self, snapshot: str, paths: dict[str, Path]) -> DataValidationArtifact:
        config = self.config
        start = time.perf_counter()
        if not snapshot or Path(snapshot).name != snapshot or snapshot in (".", ".."):
            logger.error("Validation rejected an invalid snapshot ID")
            raise ValidationError("Invalid snapshot ID")
        r = dict(
            snapshot_id=snapshot,
            run_id=uuid4().hex,
            rule_version=config.version,
            utc=datetime.now(timezone.utc).isoformat(),
            inputs={},
            rules={},
            coverage=None,
        )
        logger.info("Starting validation snapshot=%s run=%s", snapshot, r["run_id"])
        try:
            self.inspect_inputs(r, paths)
            self.check_tables(r, paths)
        except Exception as exc:
            logger.exception("Validation execution failed for %s", snapshot)
            r["error"] = f"{type(exc).__name__} {exc}"
        # A blocked check has an unknown count. Zero would imply that the check ran.
        for rule, unit in units.items():
            if rule not in r["rules"]:
                r["rules"][rule] = dict(
                    outcome="blocked",
                    unit=unit,
                    count=None,
                    examples=[],
                    severity={"S04": "warning", "X02": "information"}.get(rule, "error"),
                    reason=r.get("error", r.get("blocked_reason", "Missing dependency")),
                )
        failed = any(
            v["outcome"] in ("fail", "blocked") and v["severity"] == "error"
            for v in r["rules"].values()
        ) or any(v["status"] == "fail" for v in r["inputs"].values())
        r["status"] = "error" if "error" in r else "failed" if failed else "passed"
        r["finished_utc"] = datetime.now(timezone.utc).isoformat()
        r["warning_count"] = sum(v["outcome"] == "warning" for v in r["rules"].values())
        r["duration_seconds"] = round(time.perf_counter() - start, 3)
        # Persist failures as well as passes so the pipeline can point to the decision.
        report_path = config.report_dir / snapshot / r["run_id"] / "validation_report.json"
        try:
            report_path.parent.mkdir(parents=True)
            report_path.write_text(json.dumps(r, indent=2, allow_nan=False), encoding="utf8")
        except (OSError, TypeError, ValueError) as exc:
            # An unsaved decision must stop the handoff even when all rules pass.
            error = ValidationError(f"Could not save {report_path} - {exc}")
            logger.error("%s", error)
            raise error from exc
        for rule, check in r["rules"].items():
            level = {
                "warning": logging.WARNING,
                "fail": logging.ERROR,
                "blocked": logging.ERROR,
            }.get(check["outcome"], logging.INFO)
            logger.log(
                level, "%s %s count=%s %s", rule, check["outcome"], check["count"], check["unit"]
            )
        logger.info(
            "Validation %s in %.2fs, warnings=%d, report=%s",
            r["status"],
            r["duration_seconds"],
            r["warning_count"],
            report_path,
        )
        return DataValidationArtifact(snapshot, r["status"], report_path, r["warning_count"])
