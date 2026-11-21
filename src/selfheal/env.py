"""Month-by-month simulator of the production system, used to train and benchmark policies.

Timeline at step t (one month):
  1. batch t arrives (unlabelled); labels for month t-1 arrive (label delay = 1 month)
  2. scheduled faults are applied (drift, corruption, broken release)
  3. monitoring builds a HealthReport -> context vector
  4. the policy picks retain / retrain / quarantine / rollback; the action is executed
     (retraining goes through the acceptance gate)
  5. the resulting champion serves batch t; its outcome is scored on the true labels
  6. the reward reaches the policy one step later, when the labels would arrive
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from selfheal.config import ACTIONS
from selfheal.controller.policies import Policy
from selfheal.faults import apply_faults
from selfheal.model import ModelBundle, train
from selfheal.monitoring.context import health_report
from selfheal.recovery import retrain_with_gate, training_window
from selfheal.registry import InMemoryRegistry

_RETRAIN_CACHE: dict = {}
_INITIAL_CACHE: dict = {}
_FAULT_CACHE: dict = {}
_PRED_CACHE: dict = {}


def _faulted(months, t, schedule, seed):
    """Faulted batches are deterministic per (seed, month, active faults) -> reuse across policies."""
    from selfheal.faults import active_faults
    key = (id(months), seed, t, tuple(active_faults(schedule, t)))
    if key not in _FAULT_CACHE:
        _FAULT_CACHE[key] = apply_faults(months[t], t, schedule, seed)
    return _FAULT_CACHE[key]


def _scores(bundle: ModelBundle, df: pd.DataFrame) -> np.ndarray:
    key = (id(bundle.model), bundle.broken, id(df))
    if key not in _PRED_CACHE:
        if len(_PRED_CACHE) > 20000:
            _PRED_CACHE.clear()
        _PRED_CACHE[key] = bundle.predict_proba(df)
    return _PRED_CACHE[key]


def _evaluate(bundle: ModelBundle, df: pd.DataFrame, threshold: float = 0.5) -> dict:
    from sklearn.metrics import average_precision_score
    s = _scores(bundle, df)
    y = df["is_fraud"].values
    ok = ~np.isnan(y.astype(float))
    s, y = s[ok], y[ok].astype(int)
    tp = int(((s >= threshold) & (y == 1)).sum())
    return {"pr_auc": float(average_precision_score(y, s)) if y.sum() else float("nan"),
            "recall": tp / max(int(y.sum()), 1)}


@dataclass
class StepLog:
    month: int
    faults: list[str]
    action: str
    reward: float
    pr_auc: float
    recall: float
    retain_pr_auc: float
    unnecessary: bool
    poisoned: bool
    compute_s: float
    champion: str
    champion_broken: bool
    gate: dict | None
    context: list[float]
    info: dict = field(default_factory=dict)


class RecoveryEnv:
    def __init__(self, months: dict[int, pd.DataFrame], cfg: dict, schedule: dict[int, list[str]],
                 seed: int = 0) -> None:
        self.months, self.cfg, self.schedule, self.seed = months, cfg, schedule, seed
        self.k = cfg["data"]["initial_train_months"]
        self.last = max(months)
        r = cfg["recovery"]
        self.cost, self.pen_unnec, self.pen_poison = r["cost"], r["unnecessary_penalty"], r["poison_penalty"]

    def _initial(self) -> ModelBundle:
        key = (id(self.months), self.k)
        if key not in _INITIAL_CACHE:
            _INITIAL_CACHE[key] = train({m: self.months[m] for m in range(1, self.k + 1)}, self.cfg, seed=0)
        return dataclasses.replace(_INITIAL_CACHE[key], meta={})

    def _retrain(self, buffer, months, champion, faults_by_month):
        key = (id(self.months), self.seed, tuple(months), tuple(tuple(faults_by_month[m]) for m in months),
               champion.version if champion.broken else "ok", champion.trained_on.__repr__())
        if key not in _RETRAIN_CACHE:
            cand, gate = retrain_with_gate(buffer, months, champion, self.cfg, seed=self.seed)
            _RETRAIN_CACHE[key] = (cand, gate)
        cand, gate = _RETRAIN_CACHE[key]
        return dataclasses.replace(cand, meta={}, version=None), dict(gate)

    def run(self, policy: Policy, learn: bool = True, explore: bool = True) -> list[StepLog]:
        reg = InMemoryRegistry()
        reg.promote(reg.register(self._initial(), {"reason": "initial"}))
        buffer = {m: self.months[m] for m in range(1, self.k + 1)}
        faults_by_month = {m: [] for m in buffer}
        quarantined: set[int] = set()
        months_since_retrain = 0
        last_pr_auc = None
        pending = None
        logs: list[StepLog] = []
        W = self.cfg["model"]["train_window_months"]

        for t in range(self.k + 1, self.last + 1):
            bf = _faulted(self.months, t, self.schedule, self.seed)
            recent_deploy = False
            if bf.bad_deploy:
                broken = dataclasses.replace(reg.champion(), broken=True, meta={}, version=None)
                reg.promote(reg.register(broken, {"reason": "release"}))
                recent_deploy = True
            before = reg.champion()
            scores = _scores(before, bf.observed)
            report = health_report(before, bf.observed, scores, last_pr_auc=last_pr_auc,
                                   recent_deploy=recent_deploy, months_since_retrain=months_since_retrain,
                                   psi_threshold=self.cfg["monitoring"]["psi_threshold"])
            x = report.context()
            # delayed reward from the previous decision arrives with this month's labels
            if pending and learn:
                policy.update(*pending)
            a, info = policy.act(x, report, explore=explore)

            compute, gate = 0.0, None
            if a == 1:  # retrain
                win = training_window(buffer, quarantined, t, W)
                cand, gate = self._retrain(buffer, win, before, faults_by_month)
                compute = cand.train_seconds
                if gate["passed"]:
                    reg.promote(reg.register(cand, {"reason": "retrain"}))
                months_since_retrain = 0
            elif a == 3:  # rollback
                reg.rollback()
            if a == 2:
                quarantined.add(t)
            buffer[t] = bf.observed
            faults_by_month[t] = bf.active

            served = reg.champion()
            out = _evaluate(served, bf.truth)
            base = out if served is before else _evaluate(before, bf.truth)
            gain = out["pr_auc"] - base["pr_auc"]
            unnecessary = (a == 2 and not bf.corrupted) or (a in (1, 3) and gain < 0.01)
            poisoned = bf.corrupted and a != 2
            reward = (out["pr_auc"] - self.cost[ACTIONS[a]] - self.pen_unnec * unnecessary
                      - self.pen_poison * poisoned)
            pending = (x, a, reward)
            # what monitoring will see next month: PR-AUC on the (possibly noisy) labels that arrive
            last_pr_auc = _evaluate(served, bf.observed)["pr_auc"]
            months_since_retrain += 1
            logs.append(StepLog(t, bf.active, ACTIONS[a], round(reward, 4), round(out["pr_auc"], 4),
                                round(out["recall"], 4), round(base["pr_auc"], 4), bool(unnecessary),
                                bool(poisoned), round(compute, 3), served.version or "", served.broken, gate,
                                x.round(4).tolist(), {k: v for k, v in info.items() if k != "width"}))
        if pending and learn:
            policy.update(*pending)
        return logs


def recovery_times(logs: list[StepLog], schedule: dict[int, list[str]]) -> list[int]:
    """Months from each harmful incident until service is healthy again.

    bad_deploy: until the champion is no longer the broken release.
    concept_drift: until PR-AUC is back to >= 90% of the 3-month pre-incident average.
    """
    by_month = {l.month: l for l in logs}
    out = []
    for m, faults in schedule.items():
        if m not in by_month:
            continue
        for f in faults:
            if f == "bad_deploy":
                later = [l.month for l in logs if l.month >= m and not l.champion_broken]
                out.append((later[0] - m) if later else (logs[-1].month - m + 1))
            elif f == "concept_drift":
                pre = [by_month[i].pr_auc for i in range(m - 3, m) if i in by_month]
                if not pre:
                    continue
                target = 0.9 * np.mean(pre)
                later = [l.month for l in logs if l.month > m and l.pr_auc >= target]
                out.append((later[0] - m) if later else (logs[-1].month - m + 1))
    return out
