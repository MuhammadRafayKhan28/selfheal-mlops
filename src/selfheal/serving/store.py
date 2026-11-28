"""Prediction + feedback store (SQLite, shared by the API and the closed-loop worker).

Every prediction is logged with its features, score and model version. Ground-truth labels
arrive later through /feedback (card fraud labels are delayed in reality) and are joined on
`trans_num`. The worker retrains from the labelled rows and records every decision in
`decisions` (the audit log shown in the UI).
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

import pandas as pd

from selfheal.features import FEATURES, TARGET

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    trans_num TEXT,
    model_version TEXT,
    score REAL,
    decision INTEGER,
    features TEXT,
    label INTEGER,
    source TEXT
);
CREATE INDEX IF NOT EXISTS idx_pred_trans ON predictions(trans_num);
CREATE INDEX IF NOT EXISTS idx_pred_label ON predictions(label);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    trigger TEXT,
    action TEXT,
    outcome TEXT,
    champion_before TEXT,
    champion_after TEXT,
    details TEXT
);
"""


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(SCHEMA)
            c.execute("PRAGMA journal_mode=WAL")

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=30)
        c.execute("PRAGMA busy_timeout=30000")
        return c

    # ------------------------------------------------------------------ predictions
    def log_predictions(self, rows: list[dict], scores, decisions, model_version: str, source: str) -> None:
        now = time.time()
        data = [(now, r.get("trans_num"), model_version, float(s), int(d),
                 json.dumps({f: _py(r[f]) for f in FEATURES}), None, source)
                for r, s, d in zip(rows, scores, decisions)]
        with self._lock, self._conn() as c:
            c.executemany("INSERT INTO predictions (ts, trans_num, model_version, score, decision, features, label,"
                          " source) VALUES (?,?,?,?,?,?,?,?)", data)

    def add_feedback(self, labels: list[tuple[str, int]]) -> int:
        with self._lock, self._conn() as c:
            cur = c.executemany("UPDATE predictions SET label=? WHERE trans_num=?",
                                [(int(y), str(t)) for t, y in labels])
            return cur.rowcount

    def labeled(self, limit: int) -> pd.DataFrame:
        """Most recent `limit` labelled rows, returned oldest-first (time order)."""
        with self._conn() as c:
            rows = c.execute("SELECT id, ts, trans_num, features, label, model_version, score FROM predictions "
                             "WHERE label IS NOT NULL ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        if not rows:
            return pd.DataFrame(columns=FEATURES + [TARGET, "ts", "trans_num"])
        rows = rows[::-1]
        feats = pd.DataFrame([json.loads(r[3]) for r in rows])
        feats[TARGET] = [int(r[4]) for r in rows]
        feats["ts"] = pd.to_datetime([r[1] for r in rows], unit="s")
        feats["trans_num"] = [r[2] for r in rows]
        feats["model_version"] = [r[5] for r in rows]
        feats["served_score"] = [r[6] for r in rows]
        feats["row_id"] = [r[0] for r in rows]
        return feats

    def counts(self) -> dict:
        with self._conn() as c:
            n, lab, fr = c.execute("SELECT COUNT(*), COUNT(label), COALESCE(SUM(label),0) FROM predictions").fetchone()
        return {"predictions": n, "labeled": lab, "labeled_frauds": int(fr)}

    def recent(self, limit: int = 50) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT ts, trans_num, model_version, score, decision, label, source FROM predictions "
                             "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        keys = ["ts", "trans_num", "model_version", "score", "decision", "label", "source"]
        return [dict(zip(keys, r)) for r in rows]

    # ------------------------------------------------------------------ audit log
    def log_decision(self, trigger: str, action: str, outcome: str, before: str | None, after: str | None,
                     details: dict) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO decisions (ts, trigger, action, outcome, champion_before, champion_after, details)"
                      " VALUES (?,?,?,?,?,?,?)", (time.time(), trigger, action, outcome, before, after,
                                                 json.dumps(details, default=str)))

    def decisions(self, limit: int = 50) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT ts, trigger, action, outcome, champion_before, champion_after, details "
                             "FROM decisions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        keys = ["ts", "trigger", "action", "outcome", "champion_before", "champion_after", "details"]
        out = [dict(zip(keys, r)) for r in rows]
        for d in out:
            d["details"] = json.loads(d["details"] or "{}")
        return out


def _py(v):
    try:
        return v.item()
    except AttributeError:
        return v
