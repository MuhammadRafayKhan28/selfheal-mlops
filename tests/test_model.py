"""Training is deterministic and beats chance; baselines run."""
import numpy as np

from selfheal.baselines import LogisticBaseline, RuleBaseline
from selfheal.config import get_config
from selfheal.model import evaluate, train
from selfheal.splits import make_splits


def test_deterministic_training(months):
    splits, _ = make_splits(months, get_config())
    a = train({0: splits["train"]}, val=splits["val"])
    b = train({0: splits["train"]}, val=splits["val"])
    assert a.ref_prauc == b.ref_prauc
    assert np.allclose(a.predict_proba(splits["test"]), b.predict_proba(splits["test"]))


def test_model_beats_base_rate(months):
    splits, _ = make_splits(months, get_config())
    m = train({0: splits["train"]}, val=splits["val"])
    assert evaluate(m, splits["test"])["pr_auc"] > 3 * splits["test"].is_fraud.mean()


def test_baselines(months):
    splits, _ = make_splits(months, get_config())
    for b in (RuleBaseline(), LogisticBaseline()):
        s = b.fit(splits["train"]).predict_proba(splits["test"])
        assert len(s) == len(splits["test"]) and np.isfinite(s).all()
