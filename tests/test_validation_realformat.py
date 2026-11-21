"""Checks added for the real Kaggle Sparkov files: saved row-index columns ("Unnamed: 0"),
the unix_time discrepancy (diagnostic only) and calendar-month continuity."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from selfheal.config import get_config
from selfheal.data.prepare import _load_raw
from selfheal.validation import _is_row_index, validate_processed, validate_raw

UNNAMED_RULE = "schema: no unexpected Unnamed columns"
CALENDAR_RULE = "calendar months are consecutive (no gaps or repeats)"
SEVEN_YEARS_S = 2557 * 86400        # the offset seen in the Kaggle files (2019 dates vs 2012 unix_time)


def _two_kaggle_style_csvs(raw: pd.DataFrame, d: Path) -> list[Path]:
    """Write the data like the Kaggle files: two CSVs, each with its own saved index (restarts at 0)."""
    half = len(raw) // 2
    paths = [d / "fraudTrain.csv", d / "fraudTest.csv"]
    raw.iloc[:half].reset_index(drop=True).to_csv(paths[0], index=True)
    raw.iloc[half:].reset_index(drop=True).to_csv(paths[1], index=True)
    return paths


# ------------------------------------------------------------------ Unnamed columns
def test_row_index_detection():
    assert _is_row_index(pd.Series([0, 1, 2, 3]))
    assert _is_row_index(pd.Series([0, 1, 2, 0, 1]))          # restarts where files were concatenated
    assert not _is_row_index(pd.Series([1, 2, 3]))            # does not start at 0
    assert not _is_row_index(pd.Series([0, 2, 4]))            # not consecutive
    assert not _is_row_index(pd.Series([0.0, 1.0, np.nan]))   # has nulls
    assert not _is_row_index(pd.Series(["0", "1"]))           # not integers
    assert not _is_row_index(pd.Series([], dtype="int64"))


def test_kaggle_index_column_is_accepted_and_reported(raw, tmp_path):
    paths = _two_kaggle_style_csvs(raw, tmp_path)
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)   # exactly what main() does
    assert "Unnamed: 0" in df.columns and df["Unnamed: 0"].duplicated().any()
    rep = validate_raw(df)
    assert rep["passed"], rep["failed"]
    assert rep["columns"]["ignored_index_columns"] == ["Unnamed: 0"]
    assert rep["columns"]["unexpected_unnamed_columns"] == []


def test_prepare_drops_index_column(raw, tmp_path):
    paths = _two_kaggle_style_csvs(raw, tmp_path)
    loaded = _load_raw(paths)
    assert not any(c.startswith("Unnamed") for c in loaded.columns)
    assert len(loaded) == len(raw)


@pytest.mark.parametrize("name,values", [
    ("Unnamed: 23", lambda n: np.full(n, np.nan)),                   # trailing comma in the header row
    ("Unnamed: 0", lambda n: np.random.default_rng(0).integers(0, 9, n)),  # unnamed, but not an index
])
def test_unexpected_unnamed_column_fails(raw, name, values):
    rep = validate_raw(raw.assign(**{name: values(len(raw))}))
    assert not rep["passed"] and UNNAMED_RULE in rep["failed"]
    assert rep["columns"]["unexpected_unnamed_columns"] == [name]


def test_extra_named_column_is_reported_not_fatal(raw):
    rep = validate_raw(raw.assign(source_system="core-banking"))
    assert rep["passed"]
    assert rep["columns"]["extra_columns"] == ["source_system"]


# ------------------------------------------------------------------ unix_time diagnostic
def test_consistent_unix_time_has_no_warning(raw):
    rep = validate_raw(raw)
    assert rep["passed"] and rep["warnings"] == []
    u = rep["unix_time"]
    assert abs(u["median_offset_days"]) <= 1 and u["status"] == "consistent"
    assert u["message"].startswith("unix_time is consistent") and "WARNING" not in u["message"]
    assert u["authoritative_timestamp"] == "trans_date_trans_time"


def test_unix_time_offset_is_warning_not_failure(raw):
    rep = validate_raw(raw.assign(unix_time=raw["unix_time"] - SEVEN_YEARS_S))
    assert rep["passed"], "a unix_time discrepancy alone must not reject the dataset"
    assert rep["failed"] == []
    assert len(rep["warnings"]) == 1 and rep["warnings"][0].startswith("diagnostic: unix_time")
    u = rep["unix_time"]
    assert u["median_offset_days"] == pytest.approx(2557, abs=0.01)
    assert u["mismatch_rate"] == 1.0 and u["status"] == "mismatch"
    assert u["authoritative_timestamp"] == "trans_date_trans_time"
    check = next(c for c in rep["checks"] if c["name"] == rep["warnings"][0])
    assert check["severity"] == "warning" and not check["passed"]
    assert check["detail"] == u["message"]


def test_unix_time_warning_message_is_not_contradictory(raw):
    rep = validate_raw(raw.assign(unix_time=raw["unix_time"] - SEVEN_YEARS_S))
    name = rep["warnings"][0]
    msg = rep["unix_time"]["message"]
    # the label of a raised warning must not claim the two timestamps agree
    assert "agree" not in name.lower() and "consistent" not in name.lower()
    assert "discrepancy" in name and "+/-1 day" in name
    assert msg.startswith("WARNING (non-blocking): unix_time differs from trans_date_trans_time by more than +/-1 day")
    assert "for 100.00% of rows" in msg and "median 2557.0 days (~7.00 years)" in msg
    assert "trans_date_trans_time is the authoritative timestamp used by the pipeline" in msg


def test_real_errors_still_fail_alongside_unix_warning(raw):
    bad = raw.assign(unix_time=raw["unix_time"] - SEVEN_YEARS_S, amt=-raw["amt"])
    rep = validate_raw(bad)
    assert not rep["passed"] and "range: 0 < amt < 100000" in rep["failed"] and rep["warnings"]


# ------------------------------------------------------------------ calendar-month continuity
def _renumber(frames: list[pd.DataFrame]) -> dict[int, pd.DataFrame]:
    return {i: f for i, f in enumerate(frames, start=1)}


def test_processed_reports_calendar_span(months):
    rep = validate_processed(months, get_config())
    assert rep["passed"]
    assert all(m["calendar_month"] != "?" for m in rep["months"])
    first, last = rep["calendar_span"].split("..")
    assert (pd.Period(last) - pd.Period(first)).n == len(months) - 1


def test_missing_calendar_month_detected(months):
    # dropping month 5 and renumbering keeps indices 1..N-1 contiguous: only the calendar check sees it
    keys = sorted(months)
    gappy = _renumber([months[k] for k in keys if k != 5])
    rep = validate_processed(gappy, get_config())
    assert not rep["passed"] and CALENDAR_RULE in rep["failed"]
    assert "month indices are 1..N" not in rep["failed"]


def test_repeated_calendar_month_detected(months):
    keys = sorted(months)
    dup = _renumber([months[k] for k in keys[:3]] + [months[keys[2]]] + [months[k] for k in keys[3:]])
    rep = validate_processed(dup, get_config())
    assert CALENDAR_RULE in rep["failed"]


def test_month_file_spanning_two_calendar_months_detected(months):
    mixed = dict(months)
    mixed[2] = pd.concat([months[2], months[3].head(50)], ignore_index=True)
    rep = validate_processed(mixed, get_config())
    assert "month_02: rows belong to exactly one calendar month" in rep["failed"]


# ------------------------------------------------------------------ reproduce.sh environment
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_reproduce_check_env_uses_one_interpreter_for_stages():
    out = subprocess.run(["bash", str(ROOT / "reproduce.sh"), "--check-env"], capture_output=True, text=True,
                         timeout=300)
    assert out.returncode == 0, out.stderr
    py = next(line for line in out.stdout.splitlines() if line.startswith("using Python:")).split()[2]
    stage_py = out.stdout.strip().splitlines()[-1].split(": ", 1)[1]
    assert Path(stage_py).parent == Path(py).parent, out.stdout
    if (ROOT / ".venv").is_dir() and any((ROOT / ".venv" / s).exists() for s in ("bin/python", "Scripts/python.exe")):
        assert "/.venv/" in py.replace("\\", "/"), "the project's .venv must win over system Python"


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_reproduce_rejects_bad_interpreter_override():
    env = {**__import__("os").environ, "SELFHEAL_PYTHON": "/nonexistent/python"}
    out = subprocess.run(["bash", str(ROOT / "reproduce.sh"), "--check-env"], capture_output=True, text=True,
                         timeout=120, env=env)
    assert out.returncode != 0 and "not a runnable Python" in out.stderr
