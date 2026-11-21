"""Splits must be strictly time-ordered, embargoed and disjoint."""
import copy

import pytest

from selfheal.config import get_config
from selfheal.splits import make_splits


def test_time_ordered_and_disjoint(months):
    splits, summary = make_splits(months, get_config())
    assert summary["checks"]["passed"]
    assert splits["train"].ts.max() < splits["val"].ts.min() < splits["test"].ts.min()
    gap = get_config()["splits"]["embargo_days"]
    assert summary["checks"]["embargo_train_val_days"] >= gap
    assert summary["checks"]["no_transaction_overlap"]


def test_rejects_overlap_with_stream(months):
    cfg = copy.deepcopy(get_config())
    cfg["splits"]["test_months"] = [7]
    with pytest.raises(ValueError):
        make_splits(months, cfg)


def test_rejects_unordered(months):
    cfg = copy.deepcopy(get_config())
    cfg["splits"]["train_months"], cfg["splits"]["val_months"] = [4], [1]
    with pytest.raises(ValueError):
        make_splits(months, cfg)
