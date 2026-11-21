"""Baselines logged before the primary LightGBM model.

RuleBaseline        hand-written fraud rule: unusually large amount for the merchant category,
                    boosted at night. Its only "fitting" is the per-category 95th percentile of
                    amount, computed on the training split.
LogisticBaseline    classical model: one-hot category + standardised numeric features,
                    class-balanced logistic regression.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from selfheal.features import FEATURES, TARGET

NUMERIC = [f for f in FEATURES if f != "category"]


class RuleBaseline:
    name = "rule_based"

    def fit(self, df: pd.DataFrame) -> "RuleBaseline":
        amt = np.expm1(df["amt_log"])
        self.q95 = amt.groupby(df["category"]).quantile(0.95).to_dict()
        self.global_q95 = float(amt.quantile(0.95))
        return self

    def params(self) -> dict:
        return {"rule": "score = 0.7*min(amt/q95_category, 3)/3 + 0.3*is_night"}

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        amt = np.expm1(df["amt_log"])
        q = df["category"].map(self.q95).fillna(self.global_q95)
        return 0.7 * np.clip(amt / q, 0, 3) / 3 + 0.3 * df["is_night"].values


class LogisticBaseline:
    name = "logistic_regression"

    def __init__(self, C: float = 1.0) -> None:
        self.C = C
        self.pipe = Pipeline([
            ("prep", ColumnTransformer([
                ("num", StandardScaler(), NUMERIC),
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["category"]),
            ])),
            ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=2000)),
        ])

    def params(self) -> dict:
        return {"C": self.C, "class_weight": "balanced", "features": ",".join(FEATURES)}

    def fit(self, df: pd.DataFrame) -> "LogisticBaseline":
        self.pipe.fit(df[FEATURES], df[TARGET])
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict_proba(df[FEATURES])[:, 1]


def best_f1_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """Pick the decision threshold on the *validation* split (never on test)."""
    qs = np.unique(np.quantile(s, np.linspace(0.90, 0.9995, 200)))
    f1s = [f1_score(y, s >= q, zero_division=0) for q in qs]
    return float(qs[int(np.argmax(f1s))])


def metrics(y: np.ndarray, s: np.ndarray, threshold: float, prefix: str) -> dict:
    p = s >= threshold
    return {
        f"{prefix}_pr_auc": float(average_precision_score(y, s)),
        f"{prefix}_roc_auc": float(roc_auc_score(y, s)),
        f"{prefix}_precision": float(precision_score(y, p, zero_division=0)),
        f"{prefix}_recall": float(recall_score(y, p, zero_division=0)),
        f"{prefix}_f1": float(f1_score(y, p, zero_division=0)),
    }
