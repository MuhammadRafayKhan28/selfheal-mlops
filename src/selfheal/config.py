"""Config loader: YAML file + SELFHEAL__SECTION__KEY environment overrides."""
from __future__ import annotations

import os
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"

ACTIONS = ["retain", "retrain", "quarantine", "rollback"]


def _coerce(value: str, current: Any) -> Any:
    if isinstance(current, bool):
        return value.lower() in {"1", "true", "yes"}
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    if current is None:
        try:
            return yaml.safe_load(value)
        except yaml.YAMLError:
            return value
    return value


def load_config(path: str | os.PathLike | None = None) -> dict:
    path = Path(path or os.environ.get("SELFHEAL_CONFIG", DEFAULT_CONFIG))
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg = deepcopy(cfg)
    for key, value in os.environ.items():
        if not key.startswith("SELFHEAL__"):
            continue
        parts = key[len("SELFHEAL__"):].lower().split("__")
        node = cfg
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _coerce(value, node.get(parts[-1]))
    # MLflow standard env var wins
    if os.environ.get("MLFLOW_TRACKING_URI"):
        cfg["mlflow"]["tracking_uri"] = os.environ["MLFLOW_TRACKING_URI"]
    return cfg


@lru_cache(maxsize=1)
def get_config() -> dict:
    return load_config()


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
