"""Closed-loop worker service.

    uvicorn selfheal.closedloop.worker:app --host 0.0.0.0 --port 8100

  POST /hooks/alertmanager   Alertmanager webhook: a firing drift alert starts the recovery flow
  POST /retrain              manual trigger (optional: force_action, sabotage, force_promote)
  POST /rollback             manual rollback to the previous champion
  POST /simulate             replay normal or drifted production traffic through the API
  GET  /status               current job, last results, registry versions, audit log
  GET  /metrics              Prometheus metrics (runs, outcomes, champion version, live PR-AUC)
"""
from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest
from pydantic import BaseModel
from sklearn.metrics import average_precision_score

from selfheal.closedloop.bootstrap import bootstrap
from selfheal.closedloop.flow import API_URL, manual_rollback, recovery_run
from selfheal.closedloop.simulate import simulate
from selfheal.config import get_config, resolve
from selfheal.features import TARGET
from selfheal.registry import mlflow_registry
from selfheal.serving.store import Store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("selfheal.worker")
CFG = get_config()
store = Store(resolve(CFG["api"]["store_path"]))

RUNS = Counter("selfheal_closedloop_runs_total", "Closed-loop runs", ["trigger", "action", "outcome"])
ALERTS = Counter("selfheal_alerts_received_total", "Alerts received from Alertmanager", ["alertname", "status"])
CHAMP = Gauge("selfheal_champion_version", "Champion version in the registry")
RUNNING = Gauge("selfheal_closedloop_running", "1 while a recovery run is in progress")
LAST = Gauge("selfheal_closedloop_last_run_timestamp_seconds", "Finish time of the last run")
LIVE_AP = Gauge("selfheal_live_pr_auc", "PR-AUC of served predictions on recently labelled traffic")
LIVE_N = Gauge("selfheal_live_labeled_rows", "Labelled rows used for live PR-AUC")

state = {"job": None, "last_result": None, "last_simulation": None, "last_run_finished": 0.0, "bootstrapped": None}


def _bootstrap_loop():
    for _ in range(60):
        try:
            state["bootstrapped"] = bootstrap(CFG)
            CHAMP.set(float(state["bootstrapped"]))
            return
        except Exception as e:
            log.info("waiting for MLflow (%s)", e)
            time.sleep(5)


def _live_perf_loop():
    while True:
        try:
            df = store.labeled(5000)
            if len(df) >= 200 and df[TARGET].sum() > 0:
                LIVE_AP.set(float(average_precision_score(df[TARGET].values, df["served_score"].values)))
                LIVE_N.set(len(df))
            CHAMP.set(float(mlflow_registry(CFG).champion_version()))
        except Exception as e:
            log.debug("live perf skipped: %s", e)
        time.sleep(15)


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=_bootstrap_loop, daemon=True).start()
    threading.Thread(target=_live_perf_loop, daemon=True).start()
    yield


app = FastAPI(title="Self-Healing MLOps - closed-loop worker", lifespan=lifespan)


def _start(trigger: str, **kw) -> dict:
    if state["job"]:
        return {"started": False, "reason": f"already running: {state['job']}"}

    def run():
        state["job"] = trigger
        RUNNING.set(1)
        try:
            res = recovery_run(trigger=trigger, **kw)
        except Exception as e:  # surfaced in /status and the UI
            log.exception("recovery run failed")
            res = {"trigger": trigger, "action": "error", "outcome": f"error: {e}"}
            store.log_decision(trigger, "error", res["outcome"], None, None, res)
        state["last_result"] = res
        state["last_run_finished"] = time.time()
        RUNS.labels(trigger=trigger.split(":")[0], action=res.get("action", "?"), outcome=res.get("outcome", "?")).inc()
        LAST.set(time.time())
        RUNNING.set(0)
        state["job"] = None

    threading.Thread(target=run, daemon=True).start()
    return {"started": True, "trigger": trigger}


@app.post("/hooks/alertmanager")
async def alertmanager(request: Request):
    body = await request.json()
    started = []
    for a in body.get("alerts", []):
        name, status = a.get("labels", {}).get("alertname", "?"), a.get("status", "?")
        ALERTS.labels(alertname=name, status=status).inc()
        if status != "firing" or a.get("labels", {}).get("action") != "recover":
            continue
        cool = CFG["closed_loop"]["cooldown_s"] - (time.time() - state["last_run_finished"])
        if cool > 0:
            started.append({"alert": name, "started": False, "reason": f"cooldown {cool:.0f}s"})
            continue
        started.append({"alert": name, **_start(f"drift_alert:{name}")})
    return {"received": len(body.get("alerts", [])), "actions": started}


class RetrainRequest(BaseModel):
    force_action: Literal["retain", "retrain", "quarantine", "rollback"] | None = None
    sabotage: bool = False
    force_promote: bool = False


@app.post("/retrain")
def retrain(req: RetrainRequest):
    trig = "manual" + ("_sabotage" if req.sabotage else "")
    return _start(trig, force_action=req.force_action or "retrain", sabotage=req.sabotage,
                  force_promote=req.force_promote)


@app.post("/evaluate")
def evaluate_only():
    """Let the controller decide (no forced action) - what the drift alert does."""
    return _start("manual_controller")


@app.post("/rollback")
def rollback():
    res = manual_rollback(CFG)
    state["last_result"] = res
    RUNS.labels(trigger="manual_rollback", action="rollback", outcome=res["outcome"]).inc()
    return res


class SimRequest(BaseModel):
    mode: Literal["normal", "drift"] = "normal"
    n: int = 10000
    month: int | None = None
    seed: int = 0
    feedback: bool = True


@app.post("/simulate")
def simulate_traffic(req: SimRequest):
    if state.get("sim_running"):
        return {"started": False, "reason": "simulation already running"}

    def run():
        state["sim_running"] = True
        state["last_simulation"] = {"mode": req.mode, "status": "running", "sent": 0, "total": req.n}

        def prog(s, t):
            state["last_simulation"].update(sent=s, total=t)
        try:
            out = simulate(API_URL, req.mode, req.n, req.month, req.seed, req.feedback, progress=prog)
            state["last_simulation"] = {**out, "status": "done"}
        except Exception as e:
            state["last_simulation"] = {"mode": req.mode, "status": f"error: {e}"}
        state["sim_running"] = False

    threading.Thread(target=run, daemon=True).start()
    return {"started": True, **req.model_dump()}


@app.get("/status")
def status():
    try:
        reg = mlflow_registry(CFG)
        versions = reg.versions()
        champ, chal = reg.champion_version(), reg.challenger_version()
    except Exception as e:
        versions, champ, chal = [], None, f"registry unavailable: {e}"
    return {"job": state["job"], "simulation": state["last_simulation"], "last_result": _clean(state["last_result"]),
            "champion": champ, "challenger": chal, "versions": versions[-15:],
            "decisions": [_clean(d) for d in store.decisions(20)], "counts": store.counts(),
            "cooldown_s": max(0, CFG["closed_loop"]["cooldown_s"] - (time.time() - state["last_run_finished"]))}


@app.get("/health")
def health():
    return {"status": "ok", "api": API_URL, "bootstrapped_champion": state["bootstrapped"]}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    if isinstance(x, float) and (np.isnan(x) or np.isinf(x)):
        return None
    if isinstance(x, np.generic):
        return x.item()
    return x


_ = os
