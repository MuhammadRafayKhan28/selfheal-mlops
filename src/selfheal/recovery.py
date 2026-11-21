"""Recovery actions shared by the simulator and the production flow."""
from __future__ import annotations

import numpy as np
import pandas as pd

from selfheal.model import ModelBundle, evaluate, train


def training_window(buffer: dict[int, pd.DataFrame], quarantined: set[int], upto: int, window: int) -> list[int]:
    """Latest `window` labelled, non-quarantined months strictly before `upto`."""
    months = sorted(m for m in buffer if m < upto and m not in quarantined)
    return months[-window:]


def retrain_with_gate(buffer: dict[int, pd.DataFrame], months: list[int], champion: ModelBundle,
                      cfg: dict, seed: int = 0) -> tuple[ModelBundle, dict]:
    """Train a candidate on `months`; the last 30% (by time) of the newest month is the acceptance-gate set.

    Returns (candidate, gate) where gate = {passed, candidate_pr_auc, champion_pr_auc}.
    """
    newest = months[-1]
    df = buffer[newest].sort_values("ts", kind="stable")
    # time-ordered gate: the last 30% of the newest labelled month is never trained on
    is_gate = np.arange(len(df)) >= int(0.7 * len(df))
    frames = {m: buffer[m] for m in months[:-1]}
    frames[newest] = df[~is_gate]
    gate_df = df[is_gate]
    cand = train(frames, cfg, seed=seed)
    c = evaluate(cand, gate_df)["pr_auc"]
    ch = evaluate(champion, gate_df)["pr_auc"]
    passed = bool(c >= ch - cfg["recovery"]["acceptance_margin"])
    return cand, {"passed": passed, "candidate_pr_auc": round(c, 4), "champion_pr_auc": round(ch, 4),
                  "gate_rows": int(len(gate_df)), "trained_on": months}
