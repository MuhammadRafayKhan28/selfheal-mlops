import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(scope="session")
def raw():
    from selfheal.data.synthetic import generate
    return generate(rows_per_month=3000, seed=11, n_customers=400)


@pytest.fixture(scope="session")
def months(raw, tmp_path_factory):
    from selfheal.data.prepare import load_months, prepare
    d = tmp_path_factory.mktemp("processed")
    raw_csv = d / "raw.csv"
    raw.to_csv(raw_csv, index=False)
    prepare([raw_csv], d, None, 0)
    return load_months(d)
