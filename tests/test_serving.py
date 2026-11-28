"""Serving API: predictions, explanations, feedback, drift detection, metrics."""
import importlib
import pickle

import pytest

from selfheal.faults import covariate_shift
from selfheal.features import FEATURES

TX = {"trans_date_trans_time": "2020-07-14 02:41:11", "category": "shopping_net", "amt": 912.55, "gender": "F",
      "dob": "1961-05-20", "lat": 40.32, "long": -75.21, "city_pop": 2500, "merch_lat": 41.10, "merch_long": -76.05}


@pytest.fixture(scope="module")
def client(months, tmp_path_factory):
    from fastapi.testclient import TestClient

    from selfheal import config
    from selfheal.model import train

    d = tmp_path_factory.mktemp("api")
    bundle = train({m: months[m] for m in (1, 2, 3)})
    bundle.meta["threshold"] = 0.5
    (d / "champion.pkl").write_bytes(pickle.dumps(bundle))
    mp = pytest.MonkeyPatch()
    mp.setenv("SELFHEAL__API__MODEL_SOURCE", "file")
    mp.setenv("SELFHEAL__API__MODEL_PATH", str(d / "champion.pkl"))
    mp.setenv("SELFHEAL__API__STORE_PATH", str(d / "predictions.db"))
    mp.setenv("SELFHEAL__DRIFT__MIN_SAMPLES", "300")
    mp.setenv("SELFHEAL__DRIFT__EVERY", "300")
    config.get_config.cache_clear()
    import sys

    from prometheus_client import REGISTRY
    if "selfheal.serving.api" in sys.modules:      # re-import with the test config
        for c in list(REGISTRY._collector_to_names):
            if any(n.startswith("selfheal_") for n in REGISTRY._collector_to_names[c]):
                REGISTRY.unregister(c)
        api = importlib.reload(sys.modules["selfheal.serving.api"])
    else:
        api = importlib.import_module("selfheal.serving.api")
    with TestClient(api.app) as c:
        yield c
    mp.undo()
    config.get_config.cache_clear()


def test_predict_returns_explanation(client):
    r = client.post("/predict", json=TX)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["fraud_probability"] <= 1
    assert body["confidence"] in {"high", "medium", "low"}
    assert len(body["shap"]) == len(FEATURES)
    assert body["summary"]


def test_invalid_inputs_rejected(client):
    assert client.post("/predict", json={**TX, "category": "bogus"}).status_code == 422
    assert client.post("/predict", json={**TX, "amt": -5}).status_code == 422


def test_batch_feedback_and_drift(client, months):
    normal = months[7].sample(1500, random_state=0)
    rows = normal[FEATURES + ["trans_num"]].to_dict("records")
    assert client.post("/predict/batch", json={"features": rows, "source": "test"}).status_code == 200
    fb = client.post("/feedback", json={"labels": [{"trans_num": t, "is_fraud": int(y)}
                                                   for t, y in zip(normal.trans_num, normal.is_fraud)]}).json()
    assert fb["matched"] == len(normal)
    calm = client.post("/monitoring/drift/recompute").json()
    assert not calm["alert"]

    shifted = covariate_shift(months[9].sample(3000, random_state=1))
    shifted["trans_num"] = "s-" + shifted["trans_num"].astype(str)
    client.post("/predict/batch", json={"features": shifted[FEATURES + ["trans_num"]].to_dict("records")})
    hot = client.post("/monitoring/drift/recompute").json()
    assert hot["alert"] and {"age", "city_pop_log"} <= set(hot["drifted_features"])


def test_metrics_exposed(client):
    text = client.get("/metrics").text
    for name in ("selfheal_http_request_duration_seconds", "selfheal_predictions_total", "selfheal_drift_share",
                 "selfheal_feature_psi", "selfheal_model_info"):
        assert name in text
