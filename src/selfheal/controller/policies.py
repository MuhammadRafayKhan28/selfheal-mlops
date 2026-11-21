"""Recovery policies.

Learning controllers (core contribution)
    LinUCB            disjoint linear UCB contextual bandit
    LinearThompson    Bayesian linear-regression Thompson sampling
    SafeController    wraps a learned bandit; falls back to RuleBased while it is uncertain

Baselines
    FixedThreshold    retrain whenever drift share > threshold (the usual industry rule)
    Periodic          retrain every N months
    RuleBased         hand-written expert rules (also the safety fallback)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from selfheal.config import ACTIONS
from selfheal.monitoring.context import CONTEXT_FEATURES, HealthReport

RETAIN, RETRAIN, QUARANTINE, ROLLBACK = range(4)
D = len(CONTEXT_FEATURES)


class Policy:
    name = "policy"
    learns = False

    def act(self, x: np.ndarray, report: HealthReport, explore: bool = True) -> tuple[int, dict]:
        raise NotImplementedError

    def update(self, x: np.ndarray, action: int, reward: float) -> None:
        pass


# --------------------------------------------------------------------------- baselines
class FixedThreshold(Policy):
    name = "fixed_threshold"

    def __init__(self, drift_share: float = 0.3) -> None:
        self.t = drift_share

    def act(self, x, report, explore=True):
        a = RETRAIN if report.drift_share > self.t else RETAIN
        return a, {"rule": f"drift_share {report.drift_share:.2f} {'>' if a else '<='} {self.t}"}


class Periodic(Policy):
    name = "periodic"

    def __init__(self, every: int = 3) -> None:
        self.every = every

    def act(self, x, report, explore=True):
        a = RETRAIN if report.months_since_retrain >= self.every else RETAIN
        return a, {"rule": f"months_since_retrain={report.months_since_retrain}"}


class RuleBased(Policy):
    name = "rule_based"

    def act(self, x, report, explore=True):
        if report.quality["issue_rate"] > 0.05:
            return QUARANTINE, {"rule": "data-quality issues > 5%"}
        if report.recent_deploy and report.pred_psi > 0.5:
            return ROLLBACK, {"rule": "prediction distribution jumped right after a deploy"}
        if report.perf_drop > 0.15:
            return RETRAIN, {"rule": "labelled PR-AUC dropped > 15%"}
        return RETAIN, {"rule": "healthy"}


# --------------------------------------------------------------------------- bandits
class LinUCB(Policy):
    name = "linucb"
    learns = True

    def __init__(self, alpha: float = 0.6, ridge: float = 1.0, n_actions: int = 4, d: int = D) -> None:
        self.alpha = alpha
        self.A = np.stack([np.eye(d) * ridge for _ in range(n_actions)])
        self.b = np.zeros((n_actions, d))
        self.n = np.zeros(n_actions, dtype=int)

    def _stats(self, x):
        Ainv = np.linalg.inv(self.A)
        theta = np.einsum("aij,aj->ai", Ainv, self.b)
        mean = theta @ x
        width = np.sqrt(np.einsum("i,aij,j->a", x, Ainv, x))
        return mean, width

    def act(self, x, report=None, explore=True):
        mean, width = self._stats(x)
        score = mean + (self.alpha * width if explore else 0.0)
        a = int(np.argmax(score))
        return a, {"expected_reward": dict(zip(ACTIONS, mean.round(4).tolist())),
                   "uncertainty": dict(zip(ACTIONS, (self.alpha * width).round(4).tolist())),
                   "width": float(self.alpha * width[a])}

    def update(self, x, action, reward):
        self.A[action] += np.outer(x, x)
        self.b[action] += reward * x
        self.n[action] += 1

    def to_dict(self) -> dict:
        return {"type": self.name, "alpha": self.alpha, "A": self.A.tolist(), "b": self.b.tolist(),
                "n": self.n.tolist(), "context_features": CONTEXT_FEATURES, "actions": ACTIONS}

    @classmethod
    def from_dict(cls, d: dict) -> "LinUCB":
        p = cls(alpha=d["alpha"])
        p.A, p.b, p.n = np.array(d["A"]), np.array(d["b"]), np.array(d["n"])
        return p


class LinearThompson(LinUCB):
    name = "thompson"

    def __init__(self, v: float = 0.3, ridge: float = 1.0, n_actions: int = 4, d: int = D, seed: int = 0) -> None:
        super().__init__(alpha=v, ridge=ridge, n_actions=n_actions, d=d)
        self.rng = np.random.default_rng(seed)

    def act(self, x, report=None, explore=True):
        mean, width = self._stats(x)
        if explore:
            Ainv = np.linalg.inv(self.A)
            theta = np.einsum("aij,aj->ai", Ainv, self.b)
            samples = np.array([self.rng.multivariate_normal(theta[a], self.alpha ** 2 * Ainv[a]) @ x
                                for a in range(len(theta))])
        else:
            samples = mean
        a = int(np.argmax(samples))
        return a, {"expected_reward": dict(zip(ACTIONS, mean.round(4).tolist())),
                   "uncertainty": dict(zip(ACTIONS, (self.alpha * width).round(4).tolist())),
                   "width": float(self.alpha * width[a])}

    @classmethod
    def from_dict(cls, d: dict) -> "LinearThompson":
        p = cls(v=d["alpha"])
        p.A, p.b, p.n = np.array(d["A"]), np.array(d["b"]), np.array(d["n"])
        return p


class SafeController(Policy):
    """Deployed controller: bandit decides, rule-based policy takes over when it is unsure."""
    learns = True

    def __init__(self, bandit: LinUCB, min_updates: int = 30, max_width: float = 0.25) -> None:
        self.bandit = bandit
        self.fallback = RuleBased()
        self.min_updates = min_updates
        self.max_width = max_width
        self.name = f"safe_{bandit.name}"

    def act(self, x, report, explore=False):
        a, info = self.bandit.act(x, report, explore=explore)
        if self.bandit.n[a] < self.min_updates or info["width"] > self.max_width:
            fa, finfo = self.fallback.act(x, report)
            return fa, {**info, "fallback": True, "bandit_choice": ACTIONS[a], **finfo}
        return a, {**info, "fallback": False}

    def update(self, x, action, reward):
        self.bandit.update(x, action, reward)


# --------------------------------------------------------------------------- persistence
def save_policy(policy: LinUCB, path: str | Path, meta: dict | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({**policy.to_dict(), "meta": meta or {}}, indent=1))


def load_policy(path: str | Path) -> LinUCB:
    d = json.loads(Path(path).read_text())
    return (LinearThompson if d["type"] == "thompson" else LinUCB).from_dict(d)


def make_policy(name: str, cfg: dict, seed: int = 0) -> Policy:
    c, r = cfg["controller"], cfg["recovery"]
    return {
        "fixed_threshold": lambda: FixedThreshold(r["fixed_threshold_drift_share"]),
        "periodic": lambda: Periodic(r["periodic_every_months"]),
        "rule_based": lambda: RuleBased(),
        "linucb": lambda: LinUCB(c["alpha"], c["ridge"]),
        "thompson": lambda: LinearThompson(c["thompson_v"], c["ridge"], seed=seed),
    }[name]()
