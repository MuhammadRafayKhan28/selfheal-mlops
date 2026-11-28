"""Online input + prediction drift monitor for the serving API.

Keeps the most recent predictions in memory and compares them with the champion's training
reference using PSI (the same statistic the recovery controller uses). Results are exported as
Prometheus gauges; Prometheus alert rules turn them into drift alerts.
"""
from __future__ import annotations

import threading
from collections import deque

import numpy as np
import pandas as pd

from selfheal.features import FEATURES
from selfheal.monitoring.context import DISCRETE, psi, quality_issues


class DriftMonitor:
    def __init__(self, window: int, min_samples: int, every: int, psi_threshold: float, alert_share: float):
        self.window, self.min_samples, self.every = window, min_samples, every
        self.psi_threshold, self.alert_share = psi_threshold, alert_share
        self._rows: deque = deque(maxlen=window)
        self._scores: deque = deque(maxlen=window)
        self._since = 0
        self._lock = threading.Lock()
        self.bundle = None
        self.last: dict = self._empty()

    def _empty(self) -> dict:
        return {"n": 0, "ready": False, "drift_share": 0.0, "feature_psi": {f: 0.0 for f in FEATURES},
                "drifted_features": [], "prediction_psi": 0.0, "alert": False, "positive_rate": 0.0,
                "quality_issue_rate": 0.0, "model_version": None}

    def reset(self, bundle) -> None:
        """New champion -> new reference, start a fresh window."""
        with self._lock:
            self.bundle = bundle
            self._rows.clear()
            self._scores.clear()
            self._since = 0
            self.last = {**self._empty(), "model_version": bundle.version}

    def add(self, rows: list[dict], scores, threshold: float) -> bool:
        with self._lock:
            for r, s in zip(rows, scores):
                self._rows.append([r[f] for f in FEATURES])
                self._scores.append(float(s))
            self._since += len(rows)
            due = self._since >= self.every and len(self._rows) >= self.min_samples
        if due:
            self.compute(threshold)
        return due

    def compute(self, threshold: float = 0.5) -> dict:
        with self._lock:
            if self.bundle is None or not self._rows:
                return self.last
            cur = pd.DataFrame(list(self._rows), columns=FEATURES).astype(float)
            scores = np.array(self._scores)
            self._since = 0
        ref = self.bundle.reference
        fpsi = {f: round(psi(ref[f].values.astype(float), cur[f].values, 10, f in DISCRETE), 4) for f in FEATURES}
        drifted = [f for f, v in fpsi.items() if v > self.psi_threshold]
        share = len(drifted) / len(FEATURES)
        ref_s = np.log(np.clip(self.bundle.ref_scores, 1e-6, 1))
        p_psi = round(psi(ref_s, np.log(np.clip(scores, 1e-6, 1)), 10), 4)
        ready = len(cur) >= self.min_samples
        self.last = {
            "n": len(cur), "ready": ready, "drift_share": round(share, 4), "feature_psi": fpsi,
            "drifted_features": drifted, "prediction_psi": p_psi,
            "alert": bool(ready and share >= self.alert_share),
            "positive_rate": round(float((scores >= threshold).mean()), 5),
            "quality_issue_rate": round(quality_issues(cur)["issue_rate"], 5),
            "model_version": self.bundle.version,
        }
        return self.last

    def window_frame(self) -> pd.DataFrame:
        with self._lock:
            return pd.DataFrame(list(self._rows), columns=FEATURES)
