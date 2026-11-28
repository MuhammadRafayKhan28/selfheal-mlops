"""Self-Healing MLOps - operator UI (Streamlit).

    streamlit run ui/app.py

Tabs: score a transaction (with SHAP explanation) | live monitoring | closed loop & registry
"""
from __future__ import annotations

import datetime as dt
import os
import time

import altair as alt
import pandas as pd
import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000")
WORKER = os.environ.get("WORKER_URL", "http://localhost:8100")
PUB = {
    "api": os.environ.get("API_PUBLIC_URL", "http://localhost:8000"),
    "grafana": os.environ.get("GRAFANA_PUBLIC_URL", "http://localhost:3000"),
    "prometheus": os.environ.get("PROMETHEUS_PUBLIC_URL", "http://localhost:9090"),
    "mlflow": os.environ.get("MLFLOW_PUBLIC_URL", "http://localhost:5000"),
}
CATEGORIES = ["entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos", "health_fitness", "home",
              "kids_pets", "misc_net", "misc_pos", "personal_care", "shopping_net", "shopping_pos", "travel"]

st.set_page_config(page_title="Self-Healing MLOps", page_icon="🛡️", layout="wide")


def get(url, **kw):
    try:
        r = requests.get(url, timeout=kw.pop("timeout", 15), **kw)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"Could not reach {url}: {e}")
        return None


def post(url, payload=None, timeout=60):
    try:
        r = requests.post(url, json=payload or {}, timeout=timeout)
        if r.status_code >= 400:
            st.error(f"{r.status_code}: {r.text[:400]}")
            return None
        return r.json()
    except Exception as e:
        st.error(f"Could not reach {url}: {e}")
        return None


# ----------------------------------------------------------------------------- header
model = get(f"{API}/model", timeout=5) or {}
c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
c1.title("🛡️ Self-Healing Fraud Scoring")
c1.caption("LightGBM fraud scorer, served by FastAPI, watched by a closed-loop recovery controller.")
c2.metric("Champion model", f"v{model.get('version', '?')}")
c3.metric("Decision threshold", f"{model.get('threshold', 0):.3f}")
c4.markdown(f"[API docs]({PUB['api']}/docs) · [Grafana]({PUB['grafana']}) · [Prometheus]({PUB['prometheus']}/alerts)"
            f" · [MLflow]({PUB['mlflow']})")

tab_score, tab_mon, tab_loop = st.tabs(["🔎 Score a transaction", "📈 Live monitoring", "🔁 Closed loop & registry"])

# ----------------------------------------------------------------------------- scoring
PRESETS = {
    "Everyday grocery purchase": dict(amt=54.20, category="grocery_pos", hour=14, dist=25.0, age=41, city_pop=48000),
    "Suspicious late-night online purchase": dict(amt=1189.99, category="shopping_net", hour=2, dist=95.0, age=67,
                                                  city_pop=900),
    "Large travel booking": dict(amt=780.00, category="travel", hour=11, dist=60.0, age=35, city_pop=320000),
}
with tab_score:
    left, right = st.columns([1, 1.25])
    with left:
        st.subheader("Transaction")
        preset = st.selectbox("Start from an example", list(PRESETS))
        p = PRESETS[preset]
        with st.form("tx"):
            a1, a2 = st.columns(2)
            amt = a1.number_input("Amount ($)", 0.01, 50000.0, float(p["amt"]), step=10.0)
            category = a2.selectbox("Merchant category", CATEGORIES, CATEGORIES.index(p["category"]))
            d1, d2 = st.columns(2)
            date = d1.date_input("Date", dt.date(2020, 7, 14))
            hour = d2.slider("Hour of day", 0, 23, int(p["hour"]))
            e1, e2 = st.columns(2)
            age = e1.slider("Cardholder age", 18, 95, int(p["age"]))
            gender = e2.radio("Gender", ["F", "M"], horizontal=True)
            f1, f2 = st.columns(2)
            dist = f1.slider("Distance home → merchant (km)", 0.0, 150.0, float(p["dist"]))
            city_pop = f2.number_input("City population", 10, 3_000_000, int(p["city_pop"]), step=1000)
            submitted = st.form_submit_button("Score transaction", type="primary", use_container_width=True)
    with right:
        if submitted:
            lat, lon = 40.0, -75.0
            payload = {
                "trans_date_trans_time": f"{date} {hour:02d}:17:00", "category": category, "amt": amt,
                "gender": gender, "dob": str(dt.date(date.year - age, 6, 15)), "lat": lat, "long": lon,
                "city_pop": int(city_pop), "merch_lat": lat + dist / 111.0, "merch_long": lon,
            }
            res = post(f"{API}/predict", payload)
            if res:
                st.session_state["last_pred"] = res
        res = st.session_state.get("last_pred")
        if res:
            st.subheader("Model decision")
            m1, m2, m3 = st.columns(3)
            m1.metric("Fraud probability", f"{res['fraud_probability']:.1%}")
            m2.metric("Decision", "🚨 FRAUD" if res["is_fraud"] else "✅ Legit")
            m3.metric("Confidence", res["confidence"].upper(), help=f"Log-odds distance from the threshold: "
                                                                    f"{res['confidence_margin']}")
            st.info(res["summary"])
            df = pd.DataFrame(res["shap"])
            df["direction"] = df["contribution"].apply(lambda v: "towards fraud" if v > 0 else "towards legit")
            df["feature (value)"] = df["label"] + " = " + df["value"]
            chart = alt.Chart(df).mark_bar().encode(
                x=alt.X("contribution:Q", title="SHAP contribution (log-odds)"),
                y=alt.Y("feature (value):N", sort=alt.EncodingSortField("contribution", op="max", order="descending"),
                        title=None, axis=alt.Axis(labelLimit=320)),
                color=alt.Color("direction:N", scale=alt.Scale(domain=["towards fraud", "towards legit"],
                                                               range=["#d62728", "#2ca02c"]), legend=alt.Legend(orient="bottom")),
                tooltip=["label", "value", "contribution"]).properties(height=320)
            st.altair_chart(chart, use_container_width=True)
            st.caption(f"Exact TreeSHAP values from LightGBM. Base value (average log-odds): {res['base_value']}. "
                       f"Model v{res['model_version']} · {res['latency_ms']} ms · id {res['trans_num'][:12]}")
        else:
            st.info("Fill in the transaction and press **Score transaction**.")

# ----------------------------------------------------------------------------- monitoring
with tab_mon:
    top = st.columns([1, 1, 1, 1, 1])
    if top[4].button("↻ Refresh", key="ref_mon"):
        post(f"{API}/monitoring/drift/recompute")
    d = get(f"{API}/monitoring/drift") or {}
    if d:
        if d.get("alert"):
            st.error(f"🚨 DRIFT ALERT: {len(d['drifted_features'])} of 9 features drifted "
                     f"({', '.join(d['drifted_features'])}). Prometheus fires `FeatureDrift` → Alertmanager → "
                     f"closed-loop worker.")
        elif d.get("ready"):
            st.success("No significant input drift in the live window.")
        else:
            st.warning(f"Collecting traffic: {d['n']} / {d['thresholds']['min_samples']} predictions needed.")
        top[0].metric("Drift share", f"{d['drift_share']:.0%}", help="share of features with PSI > threshold")
        top[1].metric("Prediction PSI", f"{d['prediction_psi']:.3f}")
        top[2].metric("Flag rate (window)", f"{d['positive_rate']:.2%}")
        top[3].metric("Window size", d["n"])
        psi = pd.DataFrame({"feature": list(d["feature_psi"]), "psi": list(d["feature_psi"].values())})
        psi["drifted"] = psi["psi"] > d["thresholds"]["psi"]
        bars = alt.Chart(psi).mark_bar().encode(
            x=alt.X("feature:N", sort="-y"), y=alt.Y("psi:Q", title="PSI vs training reference"),
            color=alt.Color("drifted:N", scale=alt.Scale(domain=[False, True], range=["#4c78a8", "#d62728"])),
            tooltip=["feature", "psi"])
        rule = alt.Chart(pd.DataFrame({"y": [d["thresholds"]["psi"]]})).mark_rule(strokeDash=[4, 4]).encode(y="y")
        st.altair_chart((bars + rule).properties(height=300), use_container_width=True)
        cnt = d.get("counts", {})
        st.caption(f"Predictions logged: {cnt.get('predictions')} · labelled by feedback: {cnt.get('labeled')} "
                   f"({cnt.get('labeled_frauds')} frauds) · model v{d.get('model_version')}")
        st.markdown(f"Full dashboards: **[Grafana]({PUB['grafana']})** (latency, error rate, drift, live PR-AUC) · "
                    f"**[Prometheus alerts]({PUB['prometheus']}/alerts)** · "
                    f"**[Evidently drift report]({PUB['api']}/monitoring/report)**")

# ----------------------------------------------------------------------------- closed loop
with tab_loop:
    s = get(f"{WORKER}/status") or {}
    st.subheader("1 · Generate production traffic")
    t1, t2, t3 = st.columns([1, 1, 2])
    n_norm = t1.number_input("Normal rows", 1000, 50000, 8000, step=1000)
    if t1.button("Send normal traffic", use_container_width=True):
        post(f"{WORKER}/simulate", {"mode": "normal", "n": int(n_norm)})
    n_drift = t2.number_input("Drifted rows", 5000, 50000, 20000, step=1000)
    if t2.button("Send DRIFTED traffic", type="primary", use_container_width=True):
        post(f"{WORKER}/simulate", {"mode": "drift", "n": int(n_drift)})
    sim = s.get("simulation") or {}
    t3.markdown("**Last simulation**")
    t3.json(sim or {"status": "none yet"}, expanded=False)
    t3.caption("Drifted traffic = reserved future month + covariate shift (older customers, bigger cities, more "
               "weekend traffic) + concept drift (fraudsters change tactics). Labels are sent afterwards via /feedback.")

    st.subheader("2 · Recovery actions")
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("🧠 Let controller decide", use_container_width=True,
                 help="What the drift alert triggers: controller chooses retain/retrain/quarantine/rollback"):
        post(f"{WORKER}/evaluate")
    if b2.button("🔁 Force retrain", use_container_width=True):
        post(f"{WORKER}/retrain", {"force_action": "retrain"})
    if b3.button("💣 Bad model demo", use_container_width=True,
                 help="Trains on shuffled labels and forces promotion: the post-deployment check must roll back"):
        post(f"{WORKER}/retrain", {"sabotage": True, "force_promote": True})
    if b4.button("⏪ Roll back champion", use_container_width=True):
        post(f"{WORKER}/rollback")
    job = s.get("job")
    st.info(f"⏳ Running: {job}" if job else f"Idle · cooldown {s.get('cooldown_s', 0):.0f}s · "
                                              f"champion v{s.get('champion')} · challenger {s.get('challenger') or '-'}")
    if st.button("↻ Refresh status"):
        st.rerun()

    lr = s.get("last_result") or {}
    if lr:
        st.subheader("3 · Last decision")
        o1, o2, o3, o4 = st.columns(4)
        o1.metric("Trigger", lr.get("trigger", "-"))
        o2.metric("Action", lr.get("action", "-"))
        o3.metric("Outcome", lr.get("outcome", "-"))
        o4.metric("Champion", f"v{lr.get('champion_before')} → v{lr.get('champion_after')}")
        ar = lr.get("arena")
        if ar:
            comp = pd.DataFrame([{"model": f"champion v{lr['champion_before']}", **ar["champion"]},
                                 {"model": f"challenger v{lr.get('challenger_version')}", **ar["challenger"]}])
            comp = comp.melt("model", var_name="metric", value_name="value")
            comp["metric"] = comp["metric"].str.replace("arena_", "")
            st.altair_chart(alt.Chart(comp).mark_bar().encode(
                x=alt.X("metric:N", title=None), xOffset="model:N", y="value:Q", color="model:N",
                tooltip=["model", "metric", "value"]).properties(height=260), use_container_width=True)
            st.caption(f"Champion vs challenger on the same {ar['rows']} newest labelled rows ({ar['frauds']} frauds).")
        if lr.get("post_deploy_check"):
            st.write("Post-deployment check:", lr["post_deploy_check"]["checks"])
        with st.expander("Full decision record"):
            st.json(lr)

    st.subheader("Model registry")
    vers = pd.DataFrame(s.get("versions") or [])
    if len(vers):
        cols = [c for c in ["version", "status", "champion", "challenger", "trigger", "arena_pr_auc",
                            "champion_arena_pr_auc", "test_pr_auc", "reason"] if c in vers]
        st.dataframe(vers[cols].iloc[::-1], use_container_width=True, hide_index=True)
    st.subheader("Audit log")
    dec = pd.DataFrame(s.get("decisions") or [])
    if len(dec):
        dec["time"] = pd.to_datetime(dec["ts"], unit="s").dt.strftime("%H:%M:%S")
        st.dataframe(dec[["time", "trigger", "action", "outcome", "champion_before", "champion_after"]],
                     use_container_width=True, hide_index=True)

_ = time
