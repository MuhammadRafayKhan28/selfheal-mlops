"""Automated schema and data-quality checks. Runs before training and fails the pipeline
on corrupted or missing inputs.

    python -m selfheal.validation raw          # raw Sparkov CSVs
    python -m selfheal.validation processed    # monthly feature files

Each check reports how many rows violate it; a check fails when the violating fraction is
above the configured tolerance (default 0). The report is written to
reports/validation_<stage>.json and the process exits with code 1 if anything failed.
"""
from __future__ import annotations

import argparse
import json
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


@dataclass
class Check:
    name: str
    violations: int
    rows: int
    passed: bool
    detail: str = ""


class Validator:
    def __init__(self, tolerance: float = 0.0) -> None:
        self.tol = tolerance
        self.checks: list[Check] = []

    def rule(self, name: str, bad: pd.Series | np.ndarray | int, rows: int, detail: str = "") -> None:
        n = int(np.sum(bad)) if not isinstance(bad, int) else bad
        self.checks.append(Check(name, n, rows, n <= self.tol * rows, detail))

    def fatal(self, name: str, ok: bool, detail: str = "") -> None:
        self.checks.append(Check(name, 0 if ok else 1, 1, ok, detail))

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def report(self, stage: str, extra: dict | None = None) -> dict:
        return {"stage": stage, "passed": self.passed, "tolerance": self.tol,
                "failed": [c.name for c in self.checks if not c.passed],
                "checks": [asdict(c) for c in self.checks], **(extra or {})}


def validate_raw(df: pd.DataFrame, tolerance: float = 0.0) -> dict:
    v = Validator(tolerance)
    missing = [c for c in RAW_SCHEMA if c not in df.columns]
    v.fatal("schema: all expected columns present", not missing, f"missing={missing}")
    if missing:
        return v.report("raw", {"rows": len(df)})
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
    return v.report("raw", {"rows": n, "date_min": str(ts.min()), "date_max": str(ts.max()),
                            "fraud_rate": float(df["is_fraud"].mean())})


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
    meta.fatal("months are contiguous 1..N", keys == list(range(1, len(keys) + 1)), f"months={keys}")
    for m in keys:
        df = months[m]
        v = validate_features(df, vc["processed_tolerance"], name=f"month_{m:02d}")
        v.fatal(f"month_{m:02d}: >= {vc['min_rows_per_month']} rows", len(df) >= vc["min_rows_per_month"],
                f"rows={len(df)}")
        rate = float(df[TARGET].mean())
        v.fatal(f"month_{m:02d}: fraud rate in [{lo}, {hi}]", lo <= rate <= hi, f"rate={rate:.4%}")
        v.fatal(f"month_{m:02d}: timestamps sorted", bool(df["ts"].is_monotonic_increasing))
        all_checks += v.checks
        per_month.append({"month": m, "rows": len(df), "fraud_rate": round(rate, 5), "passed": v.passed})
    all_checks = meta.checks + all_checks
    passed = all(c.passed for c in all_checks)
    return {"stage": "processed", "passed": passed, "failed": [c.name for c in all_checks if not c.passed],
            "months": per_month, "checks": [asdict(c) for c in all_checks]}


def assert_valid(df: pd.DataFrame, name: str, tolerance: float = 0.0) -> None:
    """Guard used inside training: raise before fitting on bad inputs."""
    v = validate_features(df, tolerance, name)
    if not v.passed:
        bad = [f"{c.name} ({c.violations} rows)" for c in v.checks if not c.passed]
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
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
