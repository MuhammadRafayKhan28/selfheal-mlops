"""Health signals -> the context vector the recovery controller decides on.

Fast PSI-based drift is used inside the decision loop (it runs thousands of times in the
benchmark). The same statistics are cross-checked with Evidently in
`monitoring/evidently_report.py`, which produces the human-readable reports.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from selfheal.features import FEATURES, UNKNOWN_CATEGORY, VALID_RANGES

DISCRETE = {"hour", "dow", "is_night", "gender", "category"}
EPS = 1e-4

CONTEXT_FEATURES = [
    "bias", "drift_share", "imp_weighted_psi", "quality_issue", "pred_psi",
    "perf_drop", "label_available", "recent_deploy", "months_since_retrain",
]


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10, discrete: bool = False) -> float:
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    if discrete:
        cats = np.union1d(np.unique(ref), np.unique(cur))
        r = np.array([(ref == c).mean() for c in cats])
        c = np.array([(cur == c).mean() for c in cats])
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            return 0.0
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(ref, edges)[0] / len(ref)
        c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def quality_issues(df: pd.DataFrame) -> dict:
    X = df[FEATURES]
    missing = float(X.isna().any(axis=1).mean())
    out_of_range = np.zeros(len(X), dtype=bool)
    for f, (lo, hi) in VALID_RANGES.items():
        v = X[f].values.astype(float)
        out_of_range |= (v < lo) | (v > hi)
    unknown_cat = float((X["category"] == UNKNOWN_CATEGORY).mean())
    oor = float(out_of_range.mean())
    return {"missing_rate": missing, "out_of_range_rate": oor, "unknown_category_rate": unknown_cat,
            "issue_rate": float(min(1.0, missing + oor))}


@dataclass
class HealthReport:
    feature_psi: dict[str, float]
    drifted_features: list[str]
    drift_share: float
    imp_weighted_psi: float
    quality: dict
    pred_psi: float
    positive_rate: float
    ref_positive_rate: float
    last_pr_auc: float | None              # performance on the most recent *labelled* month
    ref_pr_auc: float
    perf_drop: float
    recent_deploy: bool
    months_since_retrain: int
    extra: dict = field(default_factory=dict)

    def context(self) -> np.ndarray:
        return np.array([
            1.0,
            self.drift_share,
            min(self.imp_weighted_psi, 2.0) / 2.0,
            min(self.quality["issue_rate"] * 5.0, 1.0),
            min(self.pred_psi, 2.0) / 2.0,
            float(np.clip(self.perf_drop, -0.5, 1.0)),
            0.0 if self.last_pr_auc is None else 1.0,
            1.0 if self.recent_deploy else 0.0,
            min(self.months_since_retrain, 12) / 12.0,
        ])

    def to_dict(self) -> dict:
        d = asdict(self)
        d["context"] = dict(zip(CONTEXT_FEATURES, self.context().round(4).tolist()))
        return d


def health_report(bundle, batch: pd.DataFrame, scores: np.ndarray, *, last_pr_auc: float | None,
                  recent_deploy: bool, months_since_retrain: int, psi_threshold: float = 0.2,
                  bins: int = 10, threshold: float = 0.5) -> HealthReport:
    ref = bundle.reference
    fpsi = {f: psi(ref[f].values.astype(float), batch[f].values.astype(float), bins, f in DISCRETE)
            for f in FEATURES}
    drifted = [f for f, v in fpsi.items() if v > psi_threshold]
    imp = bundle.importance
    wpsi = sum(fpsi[f] * imp.get(f, 0.0) for f in FEATURES)
    ref_scores = bundle.ref_scores
    perf_drop = 0.0 if last_pr_auc is None else (bundle.ref_prauc - last_pr_auc) / max(bundle.ref_prauc, 1e-6)
    return HealthReport(
        feature_psi={k: round(v, 4) for k, v in fpsi.items()},
        drifted_features=drifted,
        drift_share=len(drifted) / len(FEATURES),
        imp_weighted_psi=float(wpsi),
        quality=quality_issues(batch),
        pred_psi=psi(np.log(np.clip(ref_scores, 1e-6, 1)), np.log(np.clip(scores, 1e-6, 1)), bins),
        positive_rate=float((scores >= threshold).mean()),
        ref_positive_rate=float((ref_scores >= threshold).mean()),
        last_pr_auc=last_pr_auc,
        ref_pr_auc=bundle.ref_prauc,
        perf_drop=float(perf_drop),
        recent_deploy=recent_deploy,
        months_since_retrain=months_since_retrain,
    )
