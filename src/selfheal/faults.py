"""Fault injection: the scripted incidents the recovery controller must handle.

Fault types
-----------
covariate_shift  persistent  inputs shift (customer base changes) - often *harmless*
concept_drift    persistent  fraudsters change tactics - model genuinely degrades
corrupted_batch  one month   broken upstream feed: bad values, missing fields, noisy labels
bad_deploy       one month   a broken release is promoted (feature columns mis-wired)

A schedule is {month_index: [fault, ...]}; persistent faults stay active from that month on.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from selfheal.features import CAT_INDEX, TARGET, UNKNOWN_CATEGORY

PERSISTENT = {"covariate_shift", "concept_drift"}
FAULTS = ["covariate_shift", "concept_drift", "corrupted_batch", "bad_deploy"]
NEW_FRAUD_CATS = [CAT_INDEX[c] for c in ("gas_transport", "food_dining", "health_fitness", "entertainment")]


@dataclass
class BatchFaults:
    observed: pd.DataFrame      # what the pipeline sees (features + labels that arrive later)
    truth: pd.DataFrame         # clean features + true labels (used only to score outcomes)
    corrupted: bool
    bad_deploy: bool
    active: list[str]


def active_faults(schedule: dict[int, list[str]], month: int) -> list[str]:
    act = []
    for m, faults in schedule.items():
        for f in faults:
            if (f in PERSISTENT and m <= month) or m == month:
                act.append(f)
    return sorted(set(act))


def covariate_shift(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["city_pop_log"] = df["city_pop_log"] + 1.5
    df["age"] = (df["age"] + 9).clip(upper=99)
    df["dow"] = np.where(np.random.default_rng(1).random(len(df)) < 0.3, 5, df["dow"])  # more weekend traffic
    return df


def concept_drift(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    y = df[TARGET].values.copy()
    old = np.where(y == 1)[0]
    y[rng.choice(old, size=int(0.7 * len(old)), replace=False)] = 0        # old tactic fades
    pool = np.where(df["category"].isin(NEW_FRAUD_CATS) & df["amt_log"].between(3.0, 5.0)
                    & (df["is_night"] == 0) & (y == 0))[0]
    n_new = int(min(len(pool), max(1.4 * len(old), 1)))
    new = rng.choice(pool, size=n_new, replace=False) if n_new else np.array([], dtype=int)
    y[new] = 1
    df[TARGET] = y
    # new tactic: card-testing at distant merchants
    df.loc[df.index[new], "dist_km"] = df.loc[df.index[new], "dist_km"] * 1.8 + 40
    return df


def corrupt(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    n = len(df)
    m = rng.random(n) < 0.15
    df.loc[m, "amt_log"] = df.loc[m, "amt_log"] * 10           # unit bug (cents vs dollars, log-scale blowup)
    m = rng.random(n) < 0.10
    df.loc[m, "dist_km"] = np.nan                                # missing geo
    m = rng.random(n) < 0.10
    df.loc[m, "category"] = UNKNOWN_CATEGORY                     # unmapped category codes
    m = rng.random(n) < 0.04
    df.loc[m, TARGET] = 1 - df.loc[m, TARGET]                    # label feed noise
    return df


def apply_faults(batch: pd.DataFrame, month: int, schedule: dict[int, list[str]],
                 seed: int = 0) -> BatchFaults:
    rng = np.random.default_rng(seed * 1000 + month)
    act = active_faults(schedule, month)
    truth = batch
    if "covariate_shift" in act:
        truth = covariate_shift(truth)
    if "concept_drift" in act:
        truth = concept_drift(truth, rng)
    observed = corrupt(truth, rng) if "corrupted_batch" in act else truth
    return BatchFaults(observed=observed, truth=truth, corrupted="corrupted_batch" in act,
                       bad_deploy="bad_deploy" in act, active=act)


def random_schedule(rng: np.random.Generator, first: int = 4, last: int = 24) -> dict[int, list[str]]:
    """A random incident timeline for one benchmark episode."""
    sched: dict[int, list[str]] = {}
    months = list(range(first + 1, last + 1))

    def put(f: str, lo: int, hi: int) -> None:
        free = [m for m in months if lo <= m <= hi and not sched.get(m)]
        if free:
            sched.setdefault(int(rng.choice(free)), []).append(f)

    if rng.random() < 0.8:
        put("concept_drift", first + 3, last - 4)
    if rng.random() < 0.7:
        put("covariate_shift", first + 1, last - 2)
    for _ in range(rng.integers(1, 3)):
        put("corrupted_batch", first + 1, last)
    for _ in range(rng.integers(1, 3)):
        put("bad_deploy", first + 1, last)
    return dict(sorted(sched.items()))
