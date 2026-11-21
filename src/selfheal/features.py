"""Feature engineering shared by training, serving, monitoring and the simulator."""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = [
    "entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos",
    "health_fitness", "home", "kids_pets", "misc_net", "misc_pos", "personal_care",
    "shopping_net", "shopping_pos", "travel",
]
UNKNOWN_CATEGORY = len(CATEGORIES)
CAT_INDEX = {c: i for i, c in enumerate(CATEGORIES)}

FEATURES = [
    "amt_log", "hour", "dow", "is_night", "age", "city_pop_log", "gender", "dist_km", "category",
]
CATEGORICAL = ["category"]
TARGET = "is_fraud"

# Valid ranges used by the data-quality checks (anything outside is a quality issue).
VALID_RANGES = {
    "amt_log": (0.0, 11.0),          # up to ~$60k
    "hour": (0, 23),
    "dow": (0, 6),
    "is_night": (0, 1),
    "age": (10, 110),
    "city_pop_log": (0.0, 16.0),
    "gender": (0, 1),
    "dist_km": (0.0, 500.0),
    "category": (0, UNKNOWN_CATEGORY - 1),
}


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn Sparkov-schema rows into model features. Keeps the timestamp and label if present."""
    ts = pd.to_datetime(raw["trans_date_trans_time"])
    dob = pd.to_datetime(raw["dob"])
    out = pd.DataFrame(index=raw.index)
    out["amt_log"] = np.log1p(raw["amt"].astype(float))
    out["hour"] = ts.dt.hour
    out["dow"] = ts.dt.dayofweek
    out["is_night"] = ((out["hour"] < 6) | (out["hour"] >= 22)).astype(int)
    out["age"] = ((ts - dob).dt.days / 365.25).round(1)
    out["city_pop_log"] = np.log1p(raw["city_pop"].astype(float))
    out["gender"] = (raw["gender"] == "M").astype(int)
    out["dist_km"] = haversine_km(raw["lat"], raw["long"], raw["merch_lat"], raw["merch_long"])
    out["category"] = raw["category"].map(CAT_INDEX).fillna(UNKNOWN_CATEGORY).astype(int)
    out["ts"] = ts
    # identifiers: never used as features, kept for leakage checks and traceability
    for col in ("trans_num", "cc_num"):
        if col in raw:
            out[col] = raw[col].values
    if TARGET in raw:
        out[TARGET] = raw[TARGET].astype(int)
    return out


def features_from_request(payload: dict) -> dict:
    """Single API request (raw transaction) -> feature dict."""
    df = build_features(pd.DataFrame([payload]))
    return df[FEATURES].iloc[0].to_dict()


def to_matrix(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].copy()
    X["category"] = X["category"].astype("category").cat.set_categories(range(UNKNOWN_CATEGORY + 1))
    return X
