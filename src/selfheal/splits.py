"""Leakage-free, time-ordered train / validation / test splits.

    python -m selfheal.splits

train = months 1-3, val = month 4, test = months 5-6 (configurable), with an embargo gap
before each boundary. Months from `stream_months_from` onward are reserved for the
self-healing replay and never used for training or model selection.

The script *proves* the split is leak-free and writes reports/splits.json:
  * every train timestamp < every val timestamp < every test timestamp (with the gap)
  * no transaction id appears in more than one split
  * no reserved stream month is used
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from selfheal.config import get_config, resolve
from selfheal.data.prepare import load_months
from selfheal.features import TARGET

SPLITS_DIR = "data/splits"


def file_md5(path: str | Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_splits(months: dict[int, pd.DataFrame], cfg: dict) -> tuple[dict[str, pd.DataFrame], dict]:
    s = cfg["splits"]
    gap = pd.Timedelta(days=s["embargo_days"])
    used = s["train_months"] + s["val_months"] + s["test_months"]
    if max(used) >= s["stream_months_from"]:
        raise ValueError("train/val/test months overlap the reserved self-healing stream")
    if not (max(s["train_months"]) < min(s["val_months"]) and max(s["val_months"]) < min(s["test_months"])):
        raise ValueError("splits must be strictly time-ordered: train < val < test")

    def cat(ms):
        return pd.concat([months[m] for m in ms], ignore_index=True).sort_values("ts", kind="stable")

    train, val, test = cat(s["train_months"]), cat(s["val_months"]), cat(s["test_months"])
    n_before = {"train": len(train), "val": len(val)}
    train = train[train["ts"] < val["ts"].min() - gap]
    val = val[val["ts"] < test["ts"].min() - gap]
    splits = {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True),
              "test": test.reset_index(drop=True)}

    checks = {
        "train_before_val": bool(train["ts"].max() < val["ts"].min()),
        "val_before_test": bool(val["ts"].max() < test["ts"].min()),
        "embargo_train_val_days": round((val["ts"].min() - train["ts"].max()).total_seconds() / 86400, 2),
        "embargo_val_test_days": round((test["ts"].min() - val["ts"].max()).total_seconds() / 86400, 2),
        "stream_months_untouched": bool(max(used) < s["stream_months_from"]),
    }
    if "trans_num" in train:
        ids = [set(splits[k]["trans_num"]) for k in ("train", "val", "test")]
        checks["no_transaction_overlap"] = not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    checks["passed"] = all(v for k, v in checks.items() if isinstance(v, bool))
    summary = {
        "config": s,
        "checks": checks,
        "embargo_dropped_rows": {k: n_before[k] - len(splits[k]) for k in n_before},
        "splits": {k: {"rows": len(v), "frauds": int(v[TARGET].sum()), "fraud_rate": round(float(v[TARGET].mean()), 5),
                       "start": str(v["ts"].min()), "end": str(v["ts"].max())} for k, v in splits.items()},
    }
    if "cc_num" in train:
        # informational: same customers appear over time (expected for card fraud; no label leakage)
        seen = set(train["cc_num"])
        summary["test_cards_seen_in_train"] = round(float(test["cc_num"].isin(seen).mean()), 4)
    return splits, summary


def load_splits(d: str | Path = SPLITS_DIR) -> dict[str, pd.DataFrame]:
    d = resolve(str(d))
    return {k: pd.read_parquet(d / f"{k}.parquet") for k in ("train", "val", "test")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=SPLITS_DIR)
    a = ap.parse_args()
    cfg = get_config()
    splits, summary = make_splits(load_months(), cfg)
    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k, df in splits.items():
        p = out / f"{k}.parquet"
        df.to_parquet(p, index=False)
        summary["splits"][k]["md5"] = file_md5(p)
    rep = resolve("reports/splits.json")
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(summary, indent=2, default=str))
    for k, v in summary["splits"].items():
        print(f"  {k:<5} {v['start'][:10]} -> {v['end'][:10]}  rows={v['rows']:>7}  fraud={v['fraud_rate']:.3%}")
    print(f"[splits] leakage checks {'PASSED' if summary['checks']['passed'] else 'FAILED'}: {summary['checks']}")
    sys.exit(0 if summary["checks"]["passed"] else 1)


if __name__ == "__main__":
    main()
