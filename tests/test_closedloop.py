"""Closed loop: drifted labelled traffic -> retrain -> challenger beats champion -> promotion;
a broken training job is rejected and the champion is kept."""
import pickle

import pytest

from selfheal.faults import apply_faults
from selfheal.features import FEATURES


@pytest.fixture()
def loop(months, tmp_path, monkeypatch):
    from selfheal import config
    from selfheal.closedloop import flow
    from selfheal.model import train
    from selfheal.serving.store import Store

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.setenv("SELFHEAL__API__STORE_PATH", str(tmp_path / "pred.db"))
    monkeypatch.setenv("SELFHEAL__API__MODEL_PATH", str(tmp_path / "champion.pkl"))
    monkeypatch.setenv("SELFHEAL__CLOSED_LOOP__MIN_LABELED_ROWS", "2000")
    monkeypatch.setenv("SELFHEAL__CLOSED_LOOP__MIN_FRAUDS", "15")
    config.get_config.cache_clear()
    cfg = config.get_config()

    champ = train({m: months[m] for m in (1, 2, 3)})
    champ.meta["threshold"] = 0.5
    (tmp_path / "champion.pkl").write_bytes(pickle.dumps(champ))
    from selfheal.closedloop.bootstrap import bootstrap
    assert bootstrap(cfg) == "1"

    # drifted production traffic with delayed labels
    store = Store(tmp_path / "pred.db")
    drifted = apply_faults(months[9], 9, {9: ["covariate_shift", "concept_drift"]}, seed=0).observed
    rows = drifted[FEATURES + ["trans_num"]].to_dict("records")
    p = champ.predict_proba(drifted)
    store.log_predictions(rows, p, (p >= 0.5).astype(int), "1", "test")
    store.add_feedback(list(zip(drifted.trans_num.astype(str), drifted.is_fraud)))

    # no live API in unit tests: the post-deployment check is exercised in the integration run
    monkeypatch.setattr(flow, "post_deploy_check", lambda *a, **k: {"passed": True, "checks": {}})
    monkeypatch.setattr(flow, "reload_api", lambda *a, **k: None)
    yield flow, cfg
    config.get_config.cache_clear()


def test_drift_retrain_promotes_challenger(loop):
    flow, cfg = loop
    res = flow.recovery_run("test_drift", cfg=cfg)
    assert res["action"] == "retrain"          # controller chose retraining (live PR-AUC collapsed)
    assert res["outcome"] == "promoted"
    assert res["arena"]["challenger"]["arena_pr_auc"] > res["arena"]["champion"]["arena_pr_auc"]
    assert res["champion_after"] == "2"


def test_broken_training_is_rejected(loop):
    flow, cfg = loop
    res = flow.recovery_run("test_sabotage", force_action="retrain", sabotage=True, cfg=cfg)
    assert res["outcome"] == "rejected_kept_champion"
    assert res["champion_after"] == res["champion_before"] == "1"


def test_manual_rollback(loop):
    flow, cfg = loop
    flow.recovery_run("test_drift", cfg=cfg)
    res = flow.manual_rollback(cfg)
    assert res["outcome"] == "rolled_back" and res["champion_after"] == "1"
