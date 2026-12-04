import pytest

from illiquid_valuation.data import UniverseConfig, make_universe
from illiquid_valuation.split import time_split


@pytest.fixture(scope="module")
def df():
    return make_universe(UniverseConfig(n_bonds=200, n_days=400, seed=2))


def test_splits_are_strictly_ordered_in_time(df):
    tr, ca, te = time_split(df)
    assert tr["day"].max() < ca["day"].min()
    assert ca["day"].max() < te["day"].min()


def test_splits_partition_the_data(df):
    tr, ca, te = time_split(df)
    assert len(tr) + len(ca) + len(te) == len(df)


def test_roughly_requested_proportions_of_time(df):
    tr, ca, te = time_split(df, train=0.5, calib=0.25)
    span = df["day"].nunique()
    assert abs(tr["day"].nunique() / span - 0.5) < 0.05
    assert abs(ca["day"].nunique() / span - 0.25) < 0.05


@pytest.mark.parametrize("train,calib", [(0, 0.5), (0.5, 0), (0.6, 0.5), (1.0, 0.1)])
def test_rejects_bad_fractions(df, train, calib):
    with pytest.raises(ValueError):
        time_split(df, train, calib)
