"""Per-prediction explanations.

LightGBM computes exact TreeSHAP values natively (`pred_contrib=True`), so no extra SHAP
dependency is needed. Contributions are in log-odds: positive pushes towards fraud.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from selfheal.features import CATEGORIES, FEATURES, to_matrix

DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
LABELS = {
    "amt_log": "Transaction amount", "hour": "Hour of day", "dow": "Day of week", "is_night": "Night-time (22:00-06:00)",
    "age": "Cardholder age", "city_pop_log": "City population", "gender": "Gender",
    "dist_km": "Distance to merchant", "category": "Merchant category",
}


def readable(feature: str, value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "missing"
    if feature == "amt_log":
        return f"${math.expm1(value):,.2f}"
    if feature == "city_pop_log":
        return f"{math.expm1(value):,.0f}"
    if feature == "dow":
        return DOW[int(value)] if 0 <= int(value) < 7 else str(value)
    if feature == "category":
        return CATEGORIES[int(value)] if 0 <= int(value) < len(CATEGORIES) else "unknown"
    if feature == "gender":
        return "M" if int(value) == 1 else "F"
    if feature == "is_night":
        return "yes" if int(value) else "no"
    if feature == "dist_km":
        return f"{value:,.1f} km"
    if feature == "hour":
        return f"{int(value):02d}:00"
    return f"{value:g}" if isinstance(value, float) else str(value)


def shap_values(bundle, df: pd.DataFrame) -> np.ndarray:
    """(n, n_features + 1) array: per-feature contributions + base value (last column)."""
    return np.asarray(bundle.model.predict(to_matrix(df), pred_contrib=True))


def confidence(p: float, threshold: float) -> tuple[str, float]:
    """Confidence in the decision = distance from the threshold in log-odds."""
    lo = lambda x: math.log(max(min(x, 1 - 1e-9), 1e-9) / (1 - max(min(x, 1 - 1e-9), 1e-9)))  # noqa: E731
    margin = abs(lo(p) - lo(threshold))
    level = "high" if margin >= 2.0 else "medium" if margin >= 0.75 else "low"
    return level, round(margin, 3)


def explain_row(bundle, row: dict, contrib: np.ndarray, p: float, threshold: float, top: int = 9) -> dict:
    items = [{"feature": f, "label": LABELS[f], "value": readable(f, row[f]),
              "contribution": round(float(c), 4)} for f, c in zip(FEATURES, contrib[:-1])]
    items.sort(key=lambda d: abs(d["contribution"]), reverse=True)
    level, margin = confidence(p, threshold)
    up = [d for d in items if d["contribution"] > 0][:3]
    down = [d for d in items if d["contribution"] < 0][:2]
    text = "Flagged as FRAUD" if p >= threshold else "Looks legitimate"
    if up:
        text += ". Main risk drivers: " + ", ".join(f"{d['label'].lower()} ({d['value']})" for d in up)
    if down:
        text += ". Reassuring: " + ", ".join(f"{d['label'].lower()} ({d['value']})" for d in down)
    return {"base_value": round(float(contrib[-1]), 4), "shap": items[:top], "confidence": level,
            "confidence_margin": margin, "summary": text + "."}
