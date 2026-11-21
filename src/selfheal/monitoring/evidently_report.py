"""Evidently AI reports (data drift + data quality) for each monitored batch.

Produces an HTML report for humans and a compact JSON summary that is attached to
incidents and pushed to Prometheus.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from selfheal.features import FEATURES


def run_evidently(reference: pd.DataFrame, current: pd.DataFrame, out_html: str | Path | None = None) -> dict:
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset, DataSummaryPreset

    definition = DataDefinition(
        numerical_columns=["amt_log", "age", "city_pop_log", "dist_km"],
        categorical_columns=["hour", "dow", "is_night", "gender", "category"],
    )
    ref = Dataset.from_pandas(reference[FEATURES].reset_index(drop=True), data_definition=definition)
    cur = Dataset.from_pandas(current[FEATURES].reset_index(drop=True), data_definition=definition)
    snapshot = Report([DataDriftPreset(), DataSummaryPreset()]).run(cur, ref)
    if out_html:
        Path(out_html).parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(out_html))
    return summarize(snapshot.dict())


def summarize(snap: dict) -> dict:
    """Pull the drifted-column count/share and per-column drift scores out of a snapshot."""
    out = {"drifted_columns": None, "drift_share": None, "column_drift": {}}
    for m in snap.get("metrics", []):
        name = str(m.get("metric_name", ""))
        val = m.get("value")
        if name.startswith("DriftedColumnsCount") and isinstance(val, dict):
            out["drifted_columns"] = val.get("count")
            out["drift_share"] = val.get("share")
        elif name.startswith("ValueDrift(column="):
            col = name.split("column=")[1].split(",")[0].rstrip(")")
            out["column_drift"][col] = round(float(val), 4) if isinstance(val, (int, float)) else val
    return out
