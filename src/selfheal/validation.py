"""Automated schema and data-quality checks. Runs before training and fails the pipeline
on corrupted or missing inputs.

    python -m selfheal.validation raw          # raw Sparkov CSVs
    python -m selfheal.validation processed    # monthly feature files

Each check reports how many rows violate it; a check fails when the violating fraction is
above the configured tolerance (default 0). Checks with severity "warning" are diagnostics:
they are reported (under "warnings") but never fail the stage. The report is written to
reports/validation_<stage>.json and the process exits with code 1 if any error check failed.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from selfheal.config import get_config, resolve
from selfheal.features import CATEGORIES, FEATURES, TARGET, VALID_RANGES

RAW_SCHEMA = {
    "trans_date_trans_time": "datetime", "cc_num": "int", "merchant": "str", "category": "str",
    "amt": "float", "first": "str", "last": "str", "gender": "str", "street": "str", "city": "str",
    "state": "str", "zip": "int", "lat": "float", "long": "float", "city_pop": "int", "job": "str",
    "dob": "datetime", "trans_num": "str", "unix_time": "int", "merch_lat": "float",
    "merch_long": "float", "is_fraud": "int",
}
# Columns the model actually needs; nulls here are fatal.
REQUIRED = ["trans_date_trans_time", "category", "amt", "gender", "lat", "long", "city_pop", "dob",
            "merch_lat", "merch_long", "is_fraud", "trans_num"]
# Columns pandas names "Unnamed: <i>" when a CSV header cell is empty (e.g. a saved row index).
UNNAMED = re.compile(r"^Unnamed: \d+$")
# unix_time is diagnostic only: in the Kaggle Sparkov files it is ~7 years behind
# trans_date_trans_time, which is the authoritative timestamp used by the pipeline.
UNIX_TIME_TOLERANCE_DAYS = 1.0


@dataclass
class Check:
    name: str
    violations: int
    rows: int
    passed: bool
    detail: str = ""
    severity: str = "error"                    # "error" fails the stage, "warning" is reported only


class Validator:
    def __init__(self, tolerance: float = 0.0) -> None:
        self.tol = tolerance
        self.checks: list[Check] = []

    def rule(self, name: str, bad: pd.Series | np.ndarray | int, rows: int, detail: str = "") -> None:
        n = int(np.sum(bad)) if not isinstance(bad, int) else bad
        self.checks.append(Check(name, n, rows, n <= self.tol * rows, detail))

    def fatal(self, name: str, ok: bool, detail: str = "") -> None:
        self.checks.append(Check(name, 0 if ok else 1, 1, ok, detail))

    def warn(self, name: str, bad: pd.Series | np.ndarray | int, rows: int, detail: str = "") -> None:
        """Diagnostic check: recorded in the report but never fails the stage."""
        n = int(np.sum(bad)) if not isinstance(bad, int) else bad
        self.checks.append(Check(name, n, rows, n <= self.tol * rows, detail, severity="warning"))

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks if c.severity == "error")

    @property
    def failed(self) -> list[str]:
        return [c.name for c in self.checks if not c.passed and c.severity == "error"]

    @property
    def warnings(self) -> list[str]:
        return [c.name for c in self.checks if not c.passed and c.severity == "warning"]

    def report(self, stage: str, extra: dict | None = None) -> dict:
        return {"stage": stage, "passed": self.passed, "tolerance": self.tol,
                "failed": self.failed, "warnings": self.warnings,
                "checks": [asdict(c) for c in self.checks], **(extra or {})}


def _is_row_index(s: pd.Series) -> bool:
    """True if `s` looks like a saved pandas row index: integers counting 0, 1, 2, ... that may
    restart at 0 where several CSV files were concatenated (as with fraudTrain + fraudTest)."""
    if len(s) == 0 or s.isna().any() or not pd.api.types.is_integer_dtype(s):
        return False
    vals = s.to_numpy()
    step_ok = (np.diff(vals) == 1) | (vals[1:] == 0)
    return bool(vals[0] == 0 and step_ok.all())


def _unnamed_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split "Unnamed: <i>" columns into (harmless row-index artefacts, unexpected columns)."""
    unnamed = [c for c in df.columns if UNNAMED.match(str(c))]
    index_cols = [c for c in unnamed if _is_row_index(df[c])]
    return index_cols, [c for c in unnamed if c not in index_cols]


def unix_time_offset_days(ts: pd.Series, unix_time: pd.Series) -> pd.Series:
    """trans_date_trans_time - unix_time, in days (NaN where either value is unusable)."""
    ut = pd.to_datetime(pd.to_numeric(unix_time, errors="coerce"), unit="s", errors="coerce")
    return (ts - ut).dt.total_seconds() / 86400


def validate_raw(df: pd.DataFrame, tolerance: float = 0.0) -> dict:
    v = Validator(tolerance)
    missing = [c for c in RAW_SCHEMA if c not in df.columns]
    v.fatal("schema: all expected columns present", not missing, f"missing={missing}")
    index_cols, unexpected_unnamed = _unnamed_columns(df)
    v.fatal("schema: no unexpected Unnamed columns", not unexpected_unnamed,
            f"unexpected={unexpected_unnamed}; row-index columns (ignored, dropped in prepare)={index_cols}")
    columns = {"ignored_index_columns": index_cols, "unexpected_unnamed_columns": unexpected_unnamed,
               "extra_columns": [c for c in df.columns if c not in RAW_SCHEMA and not UNNAMED.match(str(c))]}
    if missing:
        return v.report("raw", {"rows": len(df), "columns": columns})
    n = len(df)
    v.fatal("schema: dataset not empty", n > 0)
    for c in REQUIRED:
        v.rule(f"completeness: {c} not null", df[c].isna(), n)
    ts = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")
    dob = pd.to_datetime(df["dob"], errors="coerce")
    v.rule("type: trans_date_trans_time parses as datetime", ts.isna() & df["trans_date_trans_time"].notna(), n)
    v.rule("type: dob parses as datetime", dob.isna() & df["dob"].notna(), n)
    for c, kind in RAW_SCHEMA.items():
        if kind in ("float", "int"):
            v.rule(f"type: {c} is numeric", pd.to_numeric(df[c], errors="coerce").isna() & df[c].notna(), n)
    amt = pd.to_numeric(df["amt"], errors="coerce")
    v.rule("range: 0 < amt < 100000", ~amt.between(0, 1e5, inclusive="neither") & amt.notna(), n)
    v.rule("range: is_fraud in {0,1}", ~df["is_fraud"].isin([0, 1]), n)
    for c, lo, hi in [("lat", -90, 90), ("merch_lat", -90, 90), ("long", -180, 180), ("merch_long", -180, 180)]:
        x = pd.to_numeric(df[c], errors="coerce")
        v.rule(f"range: {lo} <= {c} <= {hi}", ~x.between(lo, hi) & x.notna(), n)
    v.rule("range: city_pop > 0", ~(pd.to_numeric(df["city_pop"], errors="coerce") > 0) & df["city_pop"].notna(), n)
    v.rule("domain: category in known Sparkov categories", ~df["category"].isin(CATEGORIES) & df["category"].notna(), n)
    v.rule("domain: gender in {M,F}", ~df["gender"].isin(["M", "F"]) & df["gender"].notna(), n)
    v.rule("consistency: dob before transaction", (dob >= ts) & dob.notna() & ts.notna(), n)
    v.rule("uniqueness: trans_num unique", df["trans_num"].duplicated(), n)

    # diagnostic only: unix_time is not used by the pipeline, so a disagreement is reported, not fatal
    off = unix_time_offset_days(ts, df["unix_time"])
    known = off.dropna()
    tol = UNIX_TIME_TOLERANCE_DAYS
    authority = ("trans_date_trans_time is the authoritative timestamp used by the pipeline; "
                 "unix_time is not used for features or splits.")
    unix = {"status": "not_comparable", "authoritative_timestamp": "trans_date_trans_time",
            "tolerance_days": tol, "median_offset_days": None, "min_offset_days": None,
            "max_offset_days": None, "mismatch_rate": 0.0}
    if len(known):
        rate = float((known.abs() > tol).mean())
        unix.update(status="mismatch" if rate > 0 else "consistent",
                    median_offset_days=round(float(known.median()), 3),
                    min_offset_days=round(float(known.min()), 3),
                    max_offset_days=round(float(known.max()), 3),
                    mismatch_rate=round(rate, 6))
        if rate > 0:
            med = unix["median_offset_days"]
            detail = (f"WARNING (non-blocking): unix_time differs from trans_date_trans_time by more than "
                      f"+/-{tol:g} day for {rate:.2%} of rows (offset trans_date_trans_time - unix_time: "
                      f"median {med} days (~{med / 365.25:.2f} years), range "
                      f"{unix['min_offset_days']}..{unix['max_offset_days']} days). {authority}")
        else:
            detail = f"unix_time is consistent with trans_date_trans_time within +/-{tol:g} day. {authority}"
    else:
        detail = f"unix_time could not be compared (no parseable values). {authority}"
    unix["message"] = detail
    v.warn(f"diagnostic: unix_time discrepancy vs trans_date_trans_time (tolerance +/-{tol:g} day)",
           off.abs() > tol, n, detail)
    return v.report("raw", {"rows": n, "date_min": str(ts.min()), "date_max": str(ts.max()),
                            "fraud_rate": float(df["is_fraud"].mean()), "columns": columns,
                            "unix_time": unix})


def validate_features(df: pd.DataFrame, tolerance: float = 0.0, name: str = "features") -> Validator:
    v = Validator(tolerance)
    n = len(df)
    missing = [c for c in FEATURES + [TARGET, "ts"] if c not in df.columns]
    v.fatal(f"{name}: feature columns present", not missing, f"missing={missing}")
    if missing:
        return v
    for f in FEATURES:
        v.rule(f"{name}: {f} not null", df[f].isna(), n)
        lo, hi = VALID_RANGES[f]
        x = df[f].astype(float)
        v.rule(f"{name}: {f} in [{lo}, {hi}]", ~x.between(lo, hi) & x.notna(), n)
    v.rule(f"{name}: label is binary", ~df[TARGET].isin([0, 1]), n)
    return v


def validate_processed(months: dict[int, pd.DataFrame], cfg: dict) -> dict:
    vc = cfg["validation"]
    all_checks: list[Check] = []
    per_month = []
    lo, hi = vc["fraud_rate_bounds"]
    keys = sorted(months)
    meta = Validator(0)
    meta.fatal("month indices are 1..N", keys == list(range(1, len(keys) + 1)), f"months={keys}")
    calendar: dict[int, pd.Period] = {}
    for m in keys:
        df = months[m]
        v = validate_features(df, vc["processed_tolerance"], name=f"month_{m:02d}")
        periods = sorted(df["ts"].dt.to_period("M").dropna().unique()) if "ts" in df else []
        v.fatal(f"month_{m:02d}: rows belong to exactly one calendar month", len(periods) == 1,
                f"calendar_months={[str(p) for p in periods]}")
        if len(periods) == 1:
            calendar[m] = periods[0]
        v.fatal(f"month_{m:02d}: >= {vc['min_rows_per_month']} rows", len(df) >= vc["min_rows_per_month"],
                f"rows={len(df)}")
        rate = float(df[TARGET].mean())
        v.fatal(f"month_{m:02d}: fraud rate in [{lo}, {hi}]", lo <= rate <= hi, f"rate={rate:.4%}")
        v.fatal(f"month_{m:02d}: timestamps sorted", bool(df["ts"].is_monotonic_increasing))
        all_checks += v.checks
        per_month.append({"month": m, "calendar_month": str(calendar.get(m, "?")), "rows": len(df),
                          "fraud_rate": round(rate, 5), "passed": v.passed})
    # the month indices are positional, so a missing calendar month would silently shift every
    # later index; check the actual calendar months are consecutive (no gaps, no repeats).
    cal = [calendar[m] for m in keys if m in calendar]
    gaps = [f"{a}->{b}" for a, b in zip(cal, cal[1:]) if b != a + 1]
    span = f"{cal[0]}..{cal[-1]}" if cal else "none"
    meta.fatal("calendar months are consecutive (no gaps or repeats)",
               len(cal) == len(keys) and not gaps, f"span={span}; breaks={gaps}")
    all_checks = meta.checks + all_checks
    failed = [c.name for c in all_checks if not c.passed and c.severity == "error"]
    return {"stage": "processed", "passed": not failed, "failed": failed,
            "warnings": [c.name for c in all_checks if not c.passed and c.severity == "warning"],
            "calendar_span": span, "months": per_month, "checks": [asdict(c) for c in all_checks]}


def assert_valid(df: pd.DataFrame, name: str, tolerance: float = 0.0) -> None:
    """Guard used inside training: raise before fitting on bad inputs."""
    v = validate_features(df, tolerance, name)
    if not v.passed:
        bad = [f"{c.name} ({c.violations} rows)" for c in v.checks if not c.passed and c.severity == "error"]
        raise ValueError(f"Data validation failed for {name}: " + "; ".join(bad))


def _write(report: dict, stage: str) -> Path:
    out = resolve(f"reports/validation_{stage}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    return out


def main() -> None:
    cfg = get_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["raw", "processed"])
    ap.add_argument("--raw", nargs="*", help="raw csv files (default: Sparkov files in raw_dir)")
    a = ap.parse_args()
    if a.stage == "raw":
        paths = [Path(p) for p in a.raw] if a.raw else [resolve(cfg["data"]["raw_dir"]) / f
                                                         for f in cfg["data"]["raw_files"]]
        absent = [str(p) for p in paths if not p.exists()]
        if absent:
            sys.exit(f"raw files missing: {absent} (run `dvc pull` or `python -m selfheal.data.download`)")
        df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
        report = validate_raw(df, cfg["validation"]["raw_tolerance"])
        report["files"] = [str(p.name) for p in paths]
    else:
        from selfheal.data.prepare import load_months
        report = validate_processed(load_months(), cfg)
    out = _write(report, a.stage)
    n_fail = len(report["failed"])
    print(f"[validation:{a.stage}] {'PASSED' if report['passed'] else 'FAILED'} - "
          f"{len(report['checks'])} checks, {n_fail} failed -> {out}")
    for name in report["failed"][:20]:
        print("   x", name)
    for c in report["checks"]:
        if c.get("severity") == "warning" and not c["passed"]:
            print(f"   ! warning (not blocking): {c['name']} - {c['detail']}")
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
