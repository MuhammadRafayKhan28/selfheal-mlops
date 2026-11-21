"""Raw Sparkov CSVs -> one feature parquet per month (data/processed/month_XX.parquet).

    python -m selfheal.data.prepare                 # uses Sparkov files in data/raw
    python -m selfheal.data.prepare --raw data/raw/synthetic.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from selfheal.config import get_config, resolve
from selfheal.features import TARGET, build_features


def _load_raw(paths: list[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])


def _sample_month(df: pd.DataFrame, n: int | None, rng: np.random.Generator) -> pd.DataFrame:
    """Keep all frauds and a random sample of legit rows (n rows total)."""
    if n is None or len(df) <= n:
        return df
    fraud = df[df[TARGET] == 1]
    legit = df[df[TARGET] == 0]
    keep = max(n - len(fraud), 0)
    legit = legit.iloc[rng.choice(len(legit), size=min(keep, len(legit)), replace=False)]
    return pd.concat([fraud, legit]).sort_values("ts")


def prepare(raw_paths: list[Path], out_dir: Path, rows_per_month: int | None, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    raw = _load_raw(raw_paths)
    feats = build_features(raw).sort_values("ts", kind="stable")
    feats["month_key"] = feats["ts"].dt.to_period("M").astype(str)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"months": []}
    for i, (key, g) in enumerate(sorted(feats.groupby("month_key"), key=lambda kv: kv[0]), start=1):
        g = _sample_month(g.drop(columns="month_key"), rows_per_month, rng)
        g = g.sort_values("ts", kind="stable").reset_index(drop=True)
        path = out_dir / f"month_{i:02d}.parquet"
        g.to_parquet(path, index=False)
        manifest["months"].append({"index": i, "month": key, "rows": len(g),
                                   "fraud_rate": round(float(g[TARGET].mean()), 5), "file": path.name})
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_months(processed_dir: str | Path | None = None) -> dict[int, pd.DataFrame]:
    d = resolve(str(processed_dir or get_config()["data"]["processed_dir"]))
    manifest = json.loads((d / "manifest.json").read_text())
    return {m["index"]: pd.read_parquet(d / m["file"]) for m in manifest["months"]}


def main() -> None:
    cfg = get_config()["data"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="*", help="raw csv files (default: Sparkov files in raw_dir)")
    ap.add_argument("--out", default=cfg["processed_dir"])
    ap.add_argument("--rows-per-month", type=int, default=cfg["rows_per_month"])
    a = ap.parse_args()
    raw = [Path(p) for p in a.raw] if a.raw else [resolve(cfg["raw_dir"]) / f for f in cfg["raw_files"]]
    m = prepare(raw, resolve(a.out), a.rows_per_month, cfg["seed"])
    print(f"wrote {len(m['months'])} monthly files to {a.out}")
    for row in m["months"]:
        print(f"  {row['index']:>2} {row['month']}  rows={row['rows']:>6}  fraud={row['fraud_rate']:.3%}")


if __name__ == "__main__":
    main()
