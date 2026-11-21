"""Workload model: LightGBM fraud scorer + the metadata the recovery system needs."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score

from selfheal.config import get_config
from selfheal.features import FEATURES, TARGET, to_matrix


@dataclass
class ModelBundle:
    """A trained model plus everything monitoring needs to judge it later."""
    model: lgb.LGBMClassifier
    trained_on: list[int]                      # month indices used for training
    reference: pd.DataFrame                    # sample of training features (drift reference)
    ref_scores: np.ndarray                     # model scores on the holdout (prediction-drift reference)
    ref_prauc: float                           # holdout PR-AUC at training time
    importance: dict[str, float]               # normalised gain importance
    train_seconds: float
    version: str | None = None
    broken: bool = False                       # simulated bad deployment (feature mis-wiring)
    meta: dict = field(default_factory=dict)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = to_matrix(df)
        if self.broken:
            # A broken release: columns wired in the wrong order (a classic deployment bug).
            X = X.copy()
            X["amt_log"], X["city_pop_log"] = X["city_pop_log"].values, X["amt_log"].values
            X["hour"], X["age"] = X["age"].clip(0, 23).values, X["hour"].values
        return self.model.predict_proba(X)[:, 1]


def _params(cfg: dict) -> dict:
    m = cfg["model"]
    return dict(n_estimators=m["n_estimators"], learning_rate=m["learning_rate"],
                num_leaves=m["num_leaves"], min_child_samples=m["min_child_samples"],
                scale_pos_weight=m["scale_pos_weight"], subsample=0.8, subsample_freq=1,
                colsample_bytree=0.9, n_jobs=m.get("n_jobs", 2), verbose=-1, random_state=cfg["data"]["seed"],
                deterministic=True, force_row_wise=True)


def clean_for_training(df: pd.DataFrame) -> pd.DataFrame:
    """Basic hygiene applied before every fit (drop rows with missing features/labels)."""
    return df.dropna(subset=FEATURES + [TARGET])


def train(frames: dict[int, pd.DataFrame], cfg: dict | None = None, holdout: float = 0.2,
          seed: int = 0, val: pd.DataFrame | None = None, params: dict | None = None) -> ModelBundle:
    """Fit LightGBM. Validation is time-ordered: either the given `val` frame (later months)
    or the most recent `holdout` fraction of rows by timestamp - never a random split."""
    cfg = cfg or get_config()
    df = pd.concat([clean_for_training(f) for f in frames.values()], ignore_index=True)
    if val is None:
        df = df.sort_values("ts", kind="stable").reset_index(drop=True)
        cut = int(len(df) * (1 - holdout))
        tr, va = df.iloc[:cut], df.iloc[cut:]
    else:
        tr, va = df, clean_for_training(val)
    t0 = time.perf_counter()
    model = lgb.LGBMClassifier(**{**_params(cfg), **(params or {})})
    model.fit(to_matrix(tr), tr[TARGET])
    secs = time.perf_counter() - t0
    scores = model.predict_proba(to_matrix(va))[:, 1]
    gain = model.booster_.feature_importance("gain")
    imp = dict(zip(FEATURES, (gain / max(gain.sum(), 1e-9)).round(4).tolist()))
    ref = tr[FEATURES].sample(min(5000, len(tr)), random_state=seed).reset_index(drop=True)
    return ModelBundle(model=model, trained_on=sorted(frames), reference=ref, ref_scores=scores,
                       ref_prauc=float(average_precision_score(va[TARGET], scores)),
                       importance=imp, train_seconds=secs)


def evaluate(bundle: ModelBundle, df: pd.DataFrame, threshold: float | None = None) -> dict:
    threshold = threshold if threshold is not None else get_config()["model"]["decision_threshold"]
    df = df.dropna(subset=[TARGET])
    s = bundle.predict_proba(df)
    y = df[TARGET].values
    pred = (s >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y, s)) if y.sum() else float("nan"),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "n": int(len(df)),
    }
