"""Production inference service (FastAPI).

    uvicorn selfheal.serving.api:app --host 0.0.0.0 --port 8000

Endpoints
  POST /predict            one raw transaction -> fraud probability, decision, confidence, SHAP explanation
  POST /predict/batch      many transactions (raw or engineered features)
  POST /feedback           delayed ground-truth labels (joined on trans_num)
  GET  /model              champion version and metadata
  GET  /monitoring/drift   live input/prediction drift vs. the champion's training reference
  GET  /monitoring/report  Evidently drift report (HTML) of the live window
  GET  /metrics            Prometheus metrics (latency, errors, predictions, drift)
  POST /admin/reload       re-read the registry's champion alias
"""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from selfheal.config import get_config, resolve
from selfheal.features import CATEGORIES, FEATURES, build_features
from selfheal.serving.drift import DriftMonitor
from selfheal.serving.explain import explain_row, shap_values
from selfheal.serving.model_provider import ModelProvider
from selfheal.serving.store import Store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("selfheal.api")
CFG = get_config()

# ----------------------------------------------------------------------------- metrics
REQS = Counter("selfheal_http_requests_total", "HTTP requests", ["endpoint", "method", "status"])
LAT = Histogram("selfheal_http_request_duration_seconds", "Request latency", ["endpoint"],
                buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10))
ERRS = Counter("selfheal_http_errors_total", "Server-side errors (5xx)", ["endpoint"])
PREDS = Counter("selfheal_predictions_total", "Predictions served", ["model_version", "decision"])
SCORE = Histogram("selfheal_fraud_score", "Distribution of fraud probabilities",
                  buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0))
MODEL = Gauge("selfheal_model_info", "Currently served model version", ["version"])
LOADED = Gauge("selfheal_model_loaded_timestamp_seconds", "When the current model was loaded")
DRIFT_SHARE = Gauge("selfheal_drift_share", "Share of features whose PSI exceeds the threshold")
FEAT_PSI = Gauge("selfheal_feature_psi", "PSI of each input feature vs. training reference", ["feature"])
PRED_PSI = Gauge("selfheal_prediction_psi", "PSI of the score distribution vs. reference")
DRIFT_N = Gauge("selfheal_drift_window_size", "Predictions in the drift window")
DRIFT_ALERT = Gauge("selfheal_drift_alert", "1 if the live window is in drift-alert state")
POS_RATE = Gauge("selfheal_positive_rate", "Share of window predictions flagged as fraud")
FEEDBACK = Counter("selfheal_feedback_labels_total", "Ground-truth labels received")

provider = ModelProvider(CFG)
dc = CFG["drift"]
monitor = DriftMonitor(dc["window"], dc["min_samples"], dc["every"], dc["psi_threshold"], dc["alert_share"])
store = Store(resolve(CFG["api"]["store_path"]))


def _on_swap(bundle) -> None:
    monitor.reset(bundle)
    MODEL.clear()
    MODEL.labels(version=str(bundle.version)).set(1)
    LOADED.set(time.time())
    _export_drift(monitor.last)


provider.listeners.append(_on_swap)


def _export_drift(d: dict) -> None:
    DRIFT_SHARE.set(d["drift_share"])
    PRED_PSI.set(d["prediction_psi"])
    DRIFT_N.set(d["n"])
    DRIFT_ALERT.set(1 if d["alert"] else 0)
    POS_RATE.set(d["positive_rate"])
    for f, v in d["feature_psi"].items():
        FEAT_PSI.labels(feature=f).set(v)


@asynccontextmanager
async def lifespan(_: FastAPI):
    provider.load()
    provider.start_polling(CFG["api"]["reload_poll_s"])
    yield


app = FastAPI(title="Self-Healing MLOps - Fraud Scoring API", version="2.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def metrics_mw(request: Request, call_next):
    route = request.url.path
    if route in ("/metrics",):
        return await call_next(request)
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        ERRS.labels(endpoint=route).inc()
        REQS.labels(endpoint=route, method=request.method, status="500").inc()
        raise
    LAT.labels(endpoint=route).observe(time.perf_counter() - t0)
    REQS.labels(endpoint=route, method=request.method, status=str(response.status_code)).inc()
    if response.status_code >= 500:
        ERRS.labels(endpoint=route).inc()
    return response


# ----------------------------------------------------------------------------- schemas
class Transaction(BaseModel):
    """A raw card transaction in Sparkov format."""
    trans_date_trans_time: str = Field(..., examples=["2020-07-14 02:41:11"])
    category: str = Field(..., examples=["shopping_net"])
    amt: float = Field(..., gt=0, lt=100000, examples=[912.55])
    gender: Literal["M", "F"] = "F"
    dob: str = Field(..., examples=["1961-05-20"])
    lat: float = Field(..., ge=-90, le=90, examples=[40.32])
    long: float = Field(..., ge=-180, le=180, examples=[-75.21])
    city_pop: int = Field(..., gt=0, examples=[2500])
    merch_lat: float = Field(..., ge=-90, le=90, examples=[41.10])
    merch_long: float = Field(..., ge=-180, le=180, examples=[-76.05])
    trans_num: str | None = None


class FeatureRow(BaseModel):
    """Already-engineered features (used by the traffic simulator and batch jobs)."""
    amt_log: float
    hour: int
    dow: int
    is_night: int
    age: float
    city_pop_log: float
    gender: int
    dist_km: float
    category: int
    trans_num: str | None = None


class BatchRequest(BaseModel):
    transactions: list[Transaction] | None = None
    features: list[FeatureRow] | None = None
    source: str = "batch"
    explain: bool = False


class Label(BaseModel):
    trans_num: str
    is_fraud: int = Field(..., ge=0, le=1)


class FeedbackRequest(BaseModel):
    labels: list[Label]


def admin(x_admin_token: str | None = Header(default=None)):
    tok = CFG["api"].get("admin_token") or ""
    if tok and x_admin_token != tok:
        raise HTTPException(401, "admin token required")


# ----------------------------------------------------------------------------- core
def _rows_from(req_tx: list[Transaction] | None, req_ft: list[FeatureRow] | None) -> list[dict]:
    if req_tx:
        raw = pd.DataFrame([t.model_dump() for t in req_tx])
        if raw["trans_num"].isna().any():
            raw.loc[raw["trans_num"].isna(), "trans_num"] = [uuid.uuid4().hex for _ in range(raw["trans_num"].isna().sum())]
        bad = sorted(set(raw["category"]) - set(CATEGORIES))
        if bad:
            raise HTTPException(422, f"unknown category {bad}; expected one of {CATEGORIES}")
        feats = build_features(raw)
        rows = feats[FEATURES + ["trans_num"]].to_dict("records")
    elif req_ft:
        rows = [r.model_dump() for r in req_ft]
        for r in rows:
            r["trans_num"] = r["trans_num"] or uuid.uuid4().hex
    else:
        raise HTTPException(422, "provide 'transactions' or 'features'")
    return rows


def _score(rows: list[dict], source: str, explain: bool):
    b = provider.bundle
    if b is None:
        raise HTTPException(503, "model not loaded")
    df = pd.DataFrame(rows)
    p = b.predict_proba(df)
    thr = provider.threshold
    dec = (p >= thr).astype(int)
    version = str(b.version)
    for s, d in zip(p, dec):
        PREDS.labels(model_version=version, decision="fraud" if d else "legit").inc()
        SCORE.observe(float(s))
    store.log_predictions(rows, p, dec, version, source)
    if monitor.add(rows, p, thr):
        _export_drift(monitor.last)
    contrib = shap_values(b, df) if explain else None
    return b, p, dec, thr, contrib


# ----------------------------------------------------------------------------- routes
@app.get("/")
def root():
    return {"service": "selfheal fraud scoring", "docs": "/docs", "model_version": _version()}


def _version():
    return None if provider.bundle is None else str(provider.bundle.version)


@app.get("/health")
def health():
    ok = provider.bundle is not None
    return {"status": "ok" if ok else "loading", "model_version": _version(), "counts": store.counts()}


@app.get("/model")
def model_info():
    b = provider.bundle
    if b is None:
        raise HTTPException(503, "model not loaded")
    return {"version": str(b.version), "source": provider.source, "threshold": provider.threshold,
            "trained_on": b.trained_on, "validation_pr_auc": round(b.ref_prauc, 4),
            "feature_importance": b.importance, "loaded_at": provider.loaded_at,
            "meta": {k: v for k, v in b.meta.items() if isinstance(v, (str, int, float, bool))}}


@app.post("/predict")
def predict(tx: Transaction):
    t0 = time.perf_counter()
    rows = _rows_from([tx], None)
    b, p, dec, thr, contrib = _score(rows, "ui", explain=True)
    ex = explain_row(b, rows[0], contrib[0], float(p[0]), thr)
    return {"trans_num": rows[0]["trans_num"], "fraud_probability": round(float(p[0]), 6),
            "is_fraud": bool(dec[0]), "threshold": round(thr, 6), "model_version": str(b.version),
            **ex, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}


@app.post("/predict/batch")
def predict_batch(req: BatchRequest):
    rows = _rows_from(req.transactions, req.features)
    if len(rows) > CFG["api"]["max_batch"]:
        raise HTTPException(413, f"batch too large (max {CFG['api']['max_batch']})")
    b, p, dec, thr, contrib = _score(rows, req.source, req.explain)
    preds = [{"trans_num": r["trans_num"], "fraud_probability": round(float(s), 6), "is_fraud": bool(d)}
             for r, s, d in zip(rows, p, dec)]
    if req.explain:
        for i, pr in enumerate(preds):
            pr["explanation"] = explain_row(b, rows[i], contrib[i], float(p[i]), thr, top=5)
    return {"model_version": str(b.version), "threshold": thr, "n": len(preds), "predictions": preds}


@app.post("/feedback")
def feedback(req: FeedbackRequest):
    n = store.add_feedback([(l.trans_num, l.is_fraud) for l in req.labels])
    FEEDBACK.inc(len(req.labels))
    return {"received": len(req.labels), "matched": n}


@app.get("/monitoring/drift")
def drift():
    d = dict(monitor.last)
    d["thresholds"] = {"psi": dc["psi_threshold"], "alert_share": dc["alert_share"], "min_samples": dc["min_samples"]}
    d["counts"] = store.counts()
    return d


@app.post("/monitoring/drift/recompute")
def drift_recompute():
    d = monitor.compute(provider.threshold if provider.bundle else 0.5)
    _export_drift(d)
    return d


@app.get("/monitoring/report", response_class=HTMLResponse)
def drift_report():
    from selfheal.monitoring.evidently_report import run_evidently
    cur = monitor.window_frame()
    if len(cur) < 50 or provider.bundle is None:
        return HTMLResponse("<h3>Not enough live traffic yet for a drift report.</h3>")
    out = resolve("state/reports/live_drift.html")
    run_evidently(provider.bundle.reference, cur, out)
    return HTMLResponse(out.read_text())


@app.get("/monitoring/recent")
def recent(limit: int = 50):
    return store.recent(min(limit, 500))


@app.post("/admin/reload", dependencies=[Depends(admin)])
def reload():
    changed = provider.refresh()
    return {"changed": changed, "model_version": _version()}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def _np(x):
    return x.item() if isinstance(x, np.generic) else x
