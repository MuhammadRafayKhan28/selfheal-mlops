"""Closed-loop recovery flow: drift alert -> decide -> retrain -> champion vs challenger ->
safe promotion (with post-deployment check) or rollback.

Steps
  1. collect the most recent labelled production rows (feedback store)
  2. build a HealthReport (drift, data quality, live PR-AUC vs. reference) and let the recovery
     controller choose retain / retrain / quarantine / rollback
     (trained contextual-bandit policy if present, wrapped in the rule-based safety fallback)
  3. retrain: challenger trained on the older 70% of the window (time order); the newest 30% is
     the arena where champion and challenger are compared on identical rows
  4. challenger registered in MLflow (alias `challenger`); promoted to `champion` only if it beats
     the champion in the arena
  5. post-deployment check through the live API: correct version served, no errors, live scores
     match the registered model, live PR-AUC not worse than the old champion -> else automatic
     rollback to the previous champion
Every run is written to the audit log (UI) and to MLflow.
"""
from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import average_precision_score

from selfheal.baselines import best_f1_threshold, metrics
from selfheal.config import ACTIONS, get_config, resolve
from selfheal.controller.policies import LinUCB, RuleBased, SafeController, load_policy
from selfheal.features import FEATURES, TARGET
from selfheal.model import train
from selfheal.monitoring.context import health_report
from selfheal.registry import mlflow_registry
from selfheal.serving.store import Store

log = logging.getLogger("selfheal.closedloop")
API_URL = os.environ.get("API_URL", "http://localhost:8000")
_run_lock = threading.Lock()


# ----------------------------------------------------------------------------- helpers
def load_controller(cfg: dict):
    c = cfg["controller"]
    path = resolve(f"models/controller_{c['algorithm']}.json")
    if path.exists():
        bandit = load_policy(path)
        return SafeController(bandit, c["fallback_min_updates"], c["fallback_max_width"]), f"safe_{bandit.name}"
    return RuleBased(), "rule_based (no trained bandit found)"


def api_headers(cfg: dict) -> dict:
    tok = cfg["api"].get("admin_token") or ""
    return {"x-admin-token": tok} if tok else {}


def reload_api(cfg: dict, expect: str | None = None, timeout: float = 60) -> str | None:
    """Ask the API to re-read the registry and wait until it serves `expect`."""
    t0 = time.time()
    served = None
    while time.time() - t0 < timeout:
        try:
            requests.post(f"{API_URL}/admin/reload", headers=api_headers(cfg), timeout=60)
            served = requests.get(f"{API_URL}/model", timeout=10).json().get("version")
            if expect is None or str(served) == str(expect):
                return served
        except requests.RequestException as e:
            log.warning("API reload failed: %s", e)
        time.sleep(2)
    return served


def _thr(bundle, default: float) -> float:
    return float(bundle.meta.get("threshold", default))


def _ap(y, s) -> float:
    return float(average_precision_score(y, s)) if int(np.sum(y)) else float("nan")


# ----------------------------------------------------------------------------- post-deploy
def post_deploy_check(cfg: dict, version: str, arena: pd.DataFrame, challenger, old_champion) -> dict:
    cl = cfg["closed_loop"]
    sample = arena.sample(min(cl["post_check_rows"], len(arena)), random_state=0)  # spread over the arena period
    out = {"version_served": None, "errors": 0, "requests": 0, "max_score_diff": None, "live_pr_auc": None}
    out["version_served"] = reload_api(cfg, expect=version)
    scores = []
    for i in range(0, len(sample), 1000):
        chunk = sample.iloc[i:i + 1000]
        payload = {"features": [{**{f: _py(r[f]) for f in FEATURES}, "trans_num": f"postcheck-{version}-{r['trans_num']}"}
                                for _, r in chunk.iterrows()], "source": "post_check"}
        out["requests"] += 1
        try:
            r = requests.post(f"{API_URL}/predict/batch", json=payload, timeout=120)
            r.raise_for_status()
            scores += [p["fraud_probability"] for p in r.json()["predictions"]]
        except requests.RequestException:
            out["errors"] += 1
    if scores and len(scores) == len(sample):
        local = challenger.predict_proba(sample)
        out["max_score_diff"] = round(float(np.max(np.abs(np.array(scores) - local))), 6)
        out["live_pr_auc"] = round(_ap(sample[TARGET].values, np.array(scores)), 4)
    baseline_pr_auc = round(_ap(sample[TARGET].values, old_champion.predict_proba(sample)), 4)
    out["old_champion_pr_auc_same_rows"] = baseline_pr_auc
    err_rate = out["errors"] / max(out["requests"], 1)
    checks = {
        "serves_new_version": str(out["version_served"]) == str(version),
        "error_rate_ok": err_rate <= cl["max_error_rate"],
        "scores_match_registry": out["max_score_diff"] is not None and out["max_score_diff"] <= cl["score_tolerance"],
        "live_pr_auc_not_worse": out["live_pr_auc"] is not None and out["live_pr_auc"] >= baseline_pr_auc - 1e-9,
    }
    out["checks"] = checks
    out["passed"] = all(checks.values())
    return out


# ----------------------------------------------------------------------------- the flow
def recovery_run(trigger: str = "manual", force_action: str | None = None, sabotage: bool = False,
                 force_promote: bool = False, cfg: dict | None = None) -> dict:
    """One pass of the closed loop. Thread-safe: concurrent calls return immediately."""
    if not _run_lock.acquire(blocking=False):
        return {"outcome": "skipped_already_running", "trigger": trigger}
    try:
        return _recovery_run(trigger, force_action, sabotage, force_promote, cfg or get_config())
    finally:
        _run_lock.release()


def _recovery_run(trigger, force_action, sabotage, force_promote, cfg) -> dict:
    cl = cfg["closed_loop"]
    store = Store(resolve(cfg["api"]["store_path"]))
    reg = mlflow_registry(cfg)
    before = reg.champion_version()
    champ = reg.get(before)
    t0 = time.time()
    res: dict = {"trigger": trigger, "champion_before": before, "started": t0}

    def finish(action: str, outcome: str, after: str | None = None) -> dict:
        res.update(action=action, outcome=outcome, champion_after=after or before,
                   duration_s=round(time.time() - t0, 1))
        store.log_decision(trigger, action, outcome, before, res["champion_after"], res)
        _log_mlflow(cfg, res)
        log.info("closed loop: %s -> %s (%s)", action, outcome, res["champion_after"])
        return res

    data = store.labeled(cl["window_rows"])
    n, frauds = len(data), int(data[TARGET].sum()) if len(data) else 0
    res.update(labeled_rows=n, labeled_frauds=frauds)
    if n < cl["min_labeled_rows"] or frauds < cl["min_frauds"]:
        return finish("none", "skipped_insufficient_labels")

    # ---- 1. health + controller decision
    scores = champ.predict_proba(data)
    live = _ap(data[TARGET].values, scores)
    rep = health_report(champ, data, scores, last_pr_auc=live, recent_deploy=False, months_since_retrain=0,
                        psi_threshold=cfg["drift"]["psi_threshold"])
    policy, pname = load_controller(cfg)
    a, info = policy.act(rep.context(), rep)
    action = force_action or ACTIONS[a]
    res.update(controller=pname, controller_choice=ACTIONS[a], controller_info=_jsonable(info),
               live_pr_auc=round(live, 4), reference_pr_auc=round(champ.ref_prauc, 4),
               perf_drop=round(rep.perf_drop, 4), drift_share=round(rep.drift_share, 4),
               drifted_features=rep.drifted_features, quality_issue_rate=round(rep.quality["issue_rate"], 4))
    if force_action:
        res["forced_action"] = force_action

    if action == "retain":
        return finish("retain", "kept_champion")
    if action == "quarantine":
        return finish("quarantine", "batch_quarantined_no_training")
    if action == "rollback":
        v = reg.rollback()
        if v is None:
            return finish("rollback", "no_previous_champion")
        res["served_after_reload"] = reload_api(cfg, expect=v)
        return finish("rollback", "rolled_back", v)

    # ---- 2. retrain challenger (time-ordered split of the labelled window)
    data = data.sort_values("row_id").reset_index(drop=True)
    cut = int(len(data) * (1 - cl["holdout_frac"]))
    train_df, arena = data.iloc[:cut].copy(), data.iloc[cut:].copy()
    if arena[TARGET].sum() < 5 or train_df[TARGET].sum() < 10:
        return finish("retrain", "skipped_too_few_frauds_for_fair_comparison")
    if sabotage:   # demo: a broken training job (labels shuffled) -> gate must reject / rollback
        train_df[TARGET] = np.random.default_rng(0).permutation(train_df[TARGET].values)
        res["sabotaged_training_labels"] = True
    chal = train({0: train_df}, cfg, holdout=0.2)
    inner_val = train_df.sort_values("ts", kind="stable").iloc[int(len(train_df) * 0.8):]
    chal_thr = best_f1_threshold(inner_val[TARGET].values, chal.ref_scores) if inner_val[TARGET].sum() else 0.5
    chal.meta.update(threshold=chal_thr, trigger=trigger, trained_rows=len(train_df))
    chal.trained_on = [0]

    # ---- 3. champion vs challenger on the same, newer rows
    y = arena[TARGET].values
    m_champ = metrics(y, champ.predict_proba(arena), _thr(champ, 0.5), "arena")
    m_chal = metrics(y, chal.predict_proba(arena), chal_thr, "arena")
    res["arena"] = {"rows": len(arena), "frauds": int(y.sum()),
                    "champion": {k: round(v, 4) for k, v in m_champ.items()},
                    "challenger": {k: round(v, 4) for k, v in m_chal.items()}}
    fixed = resolve("data/splits/test.parquet")
    if fixed.exists():   # informational: the D1 fixed benchmark set
        ft = pd.read_parquet(fixed)
        res["fixed_test_pr_auc"] = {"champion": round(_ap(ft[TARGET].values, champ.predict_proba(ft)), 4),
                                    "challenger": round(_ap(ft[TARGET].values, chal.predict_proba(ft)), 4)}

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "training_window.parquet"
        train_df[FEATURES + [TARGET, "ts"]].to_parquet(p, index=False)
        v = reg.register(chal, run_name=f"closedloop-{trigger.split(':')[0]}-retrain",
                         tags={"trigger": trigger, "reason": "closed-loop retraining", "trained_rows": len(train_df),
                               "arena_pr_auc": round(m_chal["arena_pr_auc"], 4),
                               "champion_arena_pr_auc": round(m_champ["arena_pr_auc"], 4), "status": "challenger"},
                         metrics={k: v for k, v in m_chal.items()},
                         artifacts={str(p): "data"})
    reg.set_challenger(v)
    res["challenger_version"] = v
    wins = m_chal["arena_pr_auc"] >= m_champ["arena_pr_auc"] + cl["promote_margin"]
    res["challenger_wins"] = bool(wins)

    if not wins and not force_promote:
        reg.clear_challenger()
        reg.client.set_model_version_tag(reg.name, v, "status", "rejected")
        return finish("retrain", "rejected_kept_champion")

    # ---- 4. promote + post-deployment check, rollback on failure
    reg.promote(v)
    if force_promote and not wins:
        res["forced_promotion"] = True
    chk = post_deploy_check(cfg, v, arena, chal, champ)
    res["post_deploy_check"] = chk
    if chk["passed"]:
        return finish("retrain", "promoted", v)
    back = reg.rollback()
    res["served_after_rollback"] = reload_api(cfg, expect=back)
    return finish("retrain", "promoted_then_rolled_back", back)


def manual_rollback(cfg: dict | None = None, trigger: str = "manual_rollback") -> dict:
    cfg = cfg or get_config()
    store = Store(resolve(cfg["api"]["store_path"]))
    reg = mlflow_registry(cfg)
    before = reg.champion_version()
    v = reg.rollback()
    res = {"trigger": trigger, "champion_before": before, "action": "rollback",
           "outcome": "rolled_back" if v else "no_previous_champion", "champion_after": v or before}
    if v:
        res["served_after_reload"] = reload_api(cfg, expect=v)
    store.log_decision(trigger, "rollback", res["outcome"], before, res["champion_after"], res)
    _log_mlflow(cfg, res)
    return res


# ----------------------------------------------------------------------------- logging
def _log_mlflow(cfg: dict, res: dict) -> None:
    try:
        import mlflow
        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        mlflow.set_experiment(cfg["mlflow"]["experiment"] + "-closedloop")
        with mlflow.start_run(run_name=f"{res.get('action')}-{res.get('outcome')}"):
            mlflow.set_tags({"trigger": res.get("trigger"), "action": res.get("action"), "outcome": res.get("outcome"),
                             "champion_before": res.get("champion_before"), "champion_after": res.get("champion_after")})
            flat = {}
            for k in ("live_pr_auc", "reference_pr_auc", "perf_drop", "drift_share", "labeled_rows"):
                if isinstance(res.get(k), (int, float)):
                    flat[k] = res[k]
            for who in ("champion", "challenger"):
                for k, v in res.get("arena", {}).get(who, {}).items():
                    flat[f"{who}_{k}"] = v
            mlflow.log_metrics(flat)
            mlflow.log_dict(_jsonable(res), "decision.json")
    except Exception as e:  # never fail the loop because of logging
        log.warning("MLflow logging failed: %s", e)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.generic,)):
        return x.item()
    if isinstance(x, (np.ndarray,)):
        return x.tolist()
    return x


def _py(v):
    return v.item() if isinstance(v, np.generic) else v


_ = LinUCB  # re-exported for type checkers
