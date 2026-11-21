"""Sparkov-schema synthetic generator.

Used for unit tests, CI and offline development when the Kaggle dataset is not
downloaded. Same columns as fraudTrain.csv / fraudTest.csv, 24 months (2019-2020),
with seasonality and a slow natural shift of fraud patterns during 2020.

    python -m selfheal.data.synthetic --rows-per-month 20000 --out data/raw/synthetic.csv
"""
from __future__ import annotations

import argparse
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from selfheal.features import CATEGORIES

CAT_PROBS = np.array([7, 9, 10, 4, 10, 6, 9, 9, 5, 6, 7, 8, 9, 3], dtype=float)
CAT_AMT_MU = np.array([3.6, 3.7, 4.1, 3.9, 4.3, 3.5, 4.0, 3.8, 3.9, 3.7, 3.4, 4.2, 4.1, 4.5])
# Fraud propensity by category (2019); drifts towards online categories in 2020.
FRAUD_W_2019 = np.array([-1, -1, -0.5, 0.2, 1.4, -1, -1, -0.8, 1.0, 0.3, -0.8, 1.5, 0.6, -0.5])
FRAUD_W_2020 = np.array([-1, -0.6, -0.5, 1.2, 0.8, -1, -1, -0.8, 1.6, 0.3, -0.5, 1.8, 0.2, 0.2])


def _customers(rng: np.random.Generator, n: int) -> pd.DataFrame:
    lat = rng.uniform(26, 48, n)
    lon = rng.uniform(-122, -70, n)
    return pd.DataFrame({
        "cc_num": rng.integers(10**15, 10**16 - 1, n),
        "first": rng.choice(["Alex", "Sam", "Jordan", "Taylor", "Chris", "Pat"], n),
        "last": rng.choice(["Smith", "Lee", "Khan", "Garcia", "Brown", "Wong"], n),
        "gender": rng.choice(["M", "F"], n),
        "street": [f"{rng.integers(1, 999)} Main St" for _ in range(n)],
        "city": rng.choice(["Springfield", "Riverton", "Lakeside", "Fairview"], n),
        "state": rng.choice(["NY", "CA", "TX", "PA", "OH", "FL"], n),
        "zip": rng.integers(10000, 99999, n),
        "lat": lat,
        "long": lon,
        "city_pop": np.exp(rng.normal(8.5, 2.0, n)).astype(int) + 50,
        "job": rng.choice(["Engineer", "Teacher", "Nurse", "Designer", "Clerk"], n),
        "dob": pd.to_datetime("1950-01-01") + pd.to_timedelta(rng.integers(0, 365 * 52, n), unit="D"),
    })


def generate(rows_per_month: int = 20000, seed: int = 7, n_customers: int = 2000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cust = _customers(rng, n_customers)
    frames = []
    months = pd.period_range("2019-01", "2020-12", freq="M")
    for i, month in enumerate(months):
        n = rows_per_month
        start = month.start_time
        secs = rng.integers(0, int((month.end_time - start).total_seconds()), n)
        # daytime-heavy hour profile
        hours = rng.choice(24, n, p=_hour_profile())
        ts = start.normalize() + pd.to_timedelta(secs // 86400, unit="D") + pd.to_timedelta(hours, unit="h") \
            + pd.to_timedelta(rng.integers(0, 3600, n), unit="s")
        probs = CAT_PROBS.copy()
        if month.month in (11, 12):           # holiday shopping season
            probs[[11, 12, 3]] *= 1.6
        cat_idx = rng.choice(len(CATEGORIES), n, p=probs / probs.sum())
        amt = np.round(np.exp(rng.normal(CAT_AMT_MU[cat_idx], 0.9)), 2)
        c = cust.iloc[rng.integers(0, n_customers, n)].reset_index(drop=True)
        night = (hours < 6) | (hours >= 22)
        # slow drift of fraud behaviour across 2020
        mix = np.clip((i - 12) / 12, 0, 1)
        w = (1 - mix) * FRAUD_W_2019 + mix * FRAUD_W_2020
        online = np.isin(cat_idx, [3, 8, 11])            # *_net categories
        big = amt > 2.2 * np.exp(CAT_AMT_MU[cat_idx])     # unusually large for the category
        # non-linear interactions (trees should beat a linear model, as on the real data)
        logit = (-6.4 + 0.6 * w[cat_idx] + 2.6 * (night & online) + 2.2 * big + 1.4 * (big & night)
                 - 1.5 * (big & ~online & ~night))
        is_fraud = rng.random(n) < 1 / (1 + np.exp(-logit))
        amt = np.where(is_fraud, np.round(amt * rng.uniform(1.0, 3.0, n), 2), amt)
        far = np.where(is_fraud, 1.6, 1.0)
        frames.append(pd.DataFrame({
            "trans_date_trans_time": ts.strftime("%Y-%m-%d %H:%M:%S"),
            **{k: c[k] for k in ["cc_num"]},
            "merchant": "fraud_" + pd.Series(rng.choice(["Kub", "Lind", "Rau", "Bins"], n)),
            "category": np.array(CATEGORIES)[cat_idx],
            "amt": amt,
            **{k: c[k] for k in ["first", "last", "gender", "street", "city", "state", "zip",
                                  "lat", "long", "city_pop", "job"]},
            "dob": c["dob"].dt.strftime("%Y-%m-%d"),
            "trans_num": [uuid.UUID(int=int(x)).hex for x in rng.integers(0, 2**62, n)],
            # seconds since epoch, independent of the datetime resolution (pandas 3 defaults to us)
            "unix_time": (ts - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1),
            "merch_lat": c["lat"] + rng.normal(0, 0.5 * far, n),
            "merch_long": c["long"] + rng.normal(0, 0.5 * far, n),
            "is_fraud": is_fraud.astype(int),
        }))
    return pd.concat(frames, ignore_index=True)


def _hour_profile() -> np.ndarray:
    p = np.array([1, 1, 1, 1, 1, 2, 3, 5, 6, 7, 7, 7, 8, 8, 7, 7, 7, 7, 7, 6, 5, 4, 2, 2], dtype=float)
    return p / p.sum()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-per-month", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/raw/synthetic.csv")
    a = ap.parse_args()
    df = generate(a.rows_per_month, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df):,} rows ({df.is_fraud.mean():.2%} fraud) -> {a.out}")


if __name__ == "__main__":
    main()
