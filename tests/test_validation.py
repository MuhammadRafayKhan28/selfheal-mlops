"""The checks must pass on clean data and catch corrupted or missing inputs."""
import numpy as np
import pytest

from selfheal.config import get_config
from selfheal.faults import corrupt
from selfheal.validation import assert_valid, validate_features, validate_processed, validate_raw


def test_clean_raw_passes(raw):
    assert validate_raw(raw)["passed"]


def test_missing_column_fails(raw):
    rep = validate_raw(raw.drop(columns=["amt"]))
    assert not rep["passed"] and "schema: all expected columns present" in rep["failed"]


@pytest.mark.parametrize("mutate,rule", [
    (lambda d: d.assign(amt=d.amt.where(d.index % 50 != 0, np.nan)), "completeness: amt not null"),
    (lambda d: d.assign(amt=-d.amt), "range: 0 < amt < 100000"),
    (lambda d: d.assign(is_fraud=d.is_fraud.replace(1, 7)), "range: is_fraud in {0,1}"),
    (lambda d: d.assign(category=d.category.replace("travel", "travl")), "domain: category in known Sparkov categories"),
    (lambda d: d.assign(trans_date_trans_time="not a date"), "type: trans_date_trans_time parses as datetime"),
    (lambda d: d.assign(lat=d.lat + 200), "range: -90 <= lat <= 90"),
])
def test_corruptions_are_caught(raw, mutate, rule):
    rep = validate_raw(mutate(raw.copy()))
    assert not rep["passed"] and rule in rep["failed"]


def test_duplicate_transactions_caught(raw):
    import pandas as pd
    rep = validate_raw(pd.concat([raw, raw.head(5)], ignore_index=True))
    assert "uniqueness: trans_num unique" in rep["failed"]


def test_processed_checks(months):
    assert validate_processed(months, get_config())["passed"]


def test_corrupted_batch_blocked_before_training(months):
    bad = corrupt(months[2], np.random.default_rng(0))
    assert not validate_features(bad).passed
    with pytest.raises(ValueError, match="Data validation failed"):
        assert_valid(bad, "train")
