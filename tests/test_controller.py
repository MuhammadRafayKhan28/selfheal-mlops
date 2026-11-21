"""Recovery controller sanity checks (preliminary for later deliverables)."""
import numpy as np

from selfheal.controller.policies import LinUCB, RuleBased, SafeController
from selfheal.monitoring.context import CONTEXT_FEATURES, psi


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 5000)) < 0.05
    assert psi(a, rng.normal(1.5, 1, 5000)) > 0.5


def test_linucb_learns_best_arm():
    p = LinUCB(alpha=0.3)
    rng = np.random.default_rng(0)
    for _ in range(400):
        x = np.r_[1.0, rng.random(len(CONTEXT_FEATURES) - 1)]
        a, _ = p.act(x)
        best = 1 if x[1] > 0.5 else 0          # retrain when drift is high, else retain
        p.update(x, a, 1.0 if a == best else 0.0)
    x_hi = np.r_[1.0, 0.9, np.zeros(len(CONTEXT_FEATURES) - 2)]
    x_lo = np.r_[1.0, 0.1, np.zeros(len(CONTEXT_FEATURES) - 2)]
    assert p.act(x_hi, explore=False)[0] == 1
    assert p.act(x_lo, explore=False)[0] == 0


def test_safe_controller_falls_back_when_untrained():
    class R:  # minimal HealthReport stand-in
        quality = {"issue_rate": 0.2}
        recent_deploy, pred_psi, perf_drop = False, 0.0, 0.0
    a, info = SafeController(LinUCB(), min_updates=30).act(np.ones(len(CONTEXT_FEATURES)), R())
    assert info["fallback"] and a == RuleBased().act(None, R())[0]
