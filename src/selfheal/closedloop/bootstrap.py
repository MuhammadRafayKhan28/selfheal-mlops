"""Seed a fresh MLflow server with the Deliverable-1 champion.

The production stack runs its own MLflow server. On first start it is empty, so the worker
registers the DVC-versioned `models/champion.pkl` (the model registered in Deliverable 1) as
version 1 with alias `champion`, carrying over its benchmark tags.

    python -m selfheal.closedloop.bootstrap
"""
from __future__ import annotations

import json
import logging
import pickle

from selfheal.config import get_config, resolve
from selfheal.registry import has_champion, mlflow_registry

log = logging.getLogger("selfheal.bootstrap")


def bootstrap(cfg: dict | None = None) -> str:
    cfg = cfg or get_config()
    reg = mlflow_registry(cfg)
    if has_champion(reg):
        return reg.champion_version()
    bundle = pickle.loads(resolve(cfg["api"]["model_path"]).read_bytes())
    bench = {}
    bp = resolve(cfg["gate"]["benchmark"])
    if bp.exists():
        bench = json.loads(bp.read_text())
    tags = {"reason": "bootstrap from Deliverable 1 champion (models/champion.pkl, DVC)",
            "trigger": "bootstrap", "origin_run_id": bundle.meta.get("selected_run", ""),
            "test_pr_auc": bench.get("test_pr_auc", ""), "threshold": bundle.meta.get("threshold", "")}
    v = reg.register(bundle, tags=tags, run_name="bootstrap-d1-champion",
                     metrics={"benchmark_test_pr_auc": float(bench["test_pr_auc"])} if bench else None)
    reg.promote(v)
    log.info("registered D1 champion as %s v%s", cfg["mlflow"]["model_name"], v)
    return v


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("champion version:", bootstrap())
