"""Production traffic simulator: replays held-out "future" months through the live API.

    python -m selfheal.closedloop.simulate --api http://<host>:8000 --mode normal --n 10000
    python -m selfheal.closedloop.simulate --api http://<host>:8000 --mode drift  --n 30000

normal  rows from a reserved stream month (Jul 2019 onward), never used in training
drift   same, plus injected real-world shift (selfheal.faults):
          covariate shift - older customers, bigger cities, more weekend traffic
          concept drift   - fraudsters switch tactics (daytime, mid-size amounts, new categories)
After scoring, the true labels are sent to /feedback (labels arrive after the prediction, as in
production), which gives the closed loop labelled data to retrain on.
"""
from __future__ import annotations

import argparse
import time
import uuid

import numpy as np
import pandas as pd
import requests

from selfheal.config import get_config, resolve
from selfheal.faults import apply_faults
from selfheal.features import FEATURES, TARGET


def load_stream_month(month: int) -> pd.DataFrame:
    p = resolve(get_config()["data"]["processed_dir"]) / f"month_{month:02d}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found - run `dvc pull data/processed`")
    return pd.read_parquet(p)


def build_batch(mode: str, n: int, month: int | None = None, seed: int = 0) -> pd.DataFrame:
    month = month or (7 if mode == "normal" else 9)
    if month < get_config()["splits"]["stream_months_from"]:
        raise ValueError("use a reserved stream month (never used for training)")
    df = load_stream_month(month)
    df = df.sample(min(n, len(df)), random_state=seed).sort_values("ts").reset_index(drop=True)
    if mode == "drift":
        df = apply_faults(df, month, {month: ["covariate_shift", "concept_drift"]}, seed=seed).observed
    run = uuid.uuid4().hex[:6]
    df["trans_num"] = [f"{mode}-{run}-{t}" for t in df["trans_num"]]
    return df


def simulate(api: str, mode: str = "normal", n: int = 10000, month: int | None = None, seed: int = 0,
             feedback: bool = True, chunk: int = 1000, progress=None) -> dict:
    df = build_batch(mode, n, month, seed)
    t0 = time.time()
    sent, flagged, errors = 0, 0, 0
    for i in range(0, len(df), chunk):
        part = df.iloc[i:i + chunk]
        payload = {"features": [{**{f: _py(r[f]) for f in FEATURES}, "trans_num": r["trans_num"]}
                                for r in part.to_dict("records")], "source": f"sim-{mode}"}
        try:
            r = requests.post(f"{api}/predict/batch", json=payload, timeout=180)
            r.raise_for_status()
            flagged += sum(p["is_fraud"] for p in r.json()["predictions"])
            sent += len(part)
        except requests.RequestException:
            errors += 1
        if progress:
            progress(sent, len(df))
    if feedback:
        for i in range(0, len(df), 5000):
            part = df.iloc[i:i + 5000]
            requests.post(f"{api}/feedback", json={"labels": [{"trans_num": t, "is_fraud": int(y)} for t, y in
                                                             zip(part["trans_num"], part[TARGET])]}, timeout=180)
    return {"mode": mode, "month": month or (7 if mode == "normal" else 9), "sent": sent, "flagged": int(flagged),
            "true_frauds": int(df[TARGET].sum()), "request_errors": errors, "labels_sent": bool(feedback),
            "seconds": round(time.time() - t0, 1)}


def _py(v):
    return v.item() if isinstance(v, np.generic) else v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--mode", choices=["normal", "drift"], default="normal")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--month", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-feedback", action="store_true")
    a = ap.parse_args()
    print(simulate(a.api, a.mode, a.n, a.month, a.seed, not a.no_feedback,
                   progress=lambda s, t: print(f"\r{s}/{t} sent", end="", flush=True)))


if __name__ == "__main__":
    main()
