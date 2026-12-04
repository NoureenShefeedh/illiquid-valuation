import numpy as np
import pandas as pd
import pytest
from scipy import stats

from illiquid_valuation.data import ShockConfig, UniverseConfig, make_universe

COLS = {
    "day", "bond_id", "rating_idx", "sector_idx", "tenor", "coupon", "liquidity",
    "benchmark_yield", "true_spread", "true_yield", "yield_obs", "price_obs",
    "true_price", "days_since_last_trade",
}


@pytest.fixture(scope="module")
def df():
    return make_universe(UniverseConfig(n_bonds=400, n_days=500, seed=3))


def test_schema_and_no_nans(df):
    assert COLS <= set(df.columns)
    assert not df[list(COLS)].isna().any().any()
    assert len(df) > 1000


def test_deterministic_for_fixed_seed():
    a = make_universe(UniverseConfig(n_bonds=50, n_days=100, seed=11))
    b = make_universe(UniverseConfig(n_bonds=50, n_days=100, seed=11))
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_differs():
    a = make_universe(UniverseConfig(n_bonds=50, n_days=100, seed=1))
    b = make_universe(UniverseConfig(n_bonds=50, n_days=100, seed=2))
    assert not a["yield_obs"].equals(b["yield_obs"])


def test_time_ordered(df):
    assert df["day"].is_monotonic_increasing


def test_remaining_tenor_stays_positive(df):
    assert (df["tenor"] >= 1.0).all()


def test_staleness_matches_previous_trade(df):
    for _, g in df.groupby("bond_id"):
        gaps = g["day"].diff().fillna(g["day"]).astype(int).to_numpy()
        assert (g["days_since_last_trade"].to_numpy() == gaps).all()


def test_worse_rating_means_wider_spread(df):
    med = df.groupby("rating_idx")["true_spread"].median()
    assert med.is_monotonic_increasing


def test_illiquid_bonds_are_noisier(df):
    err = (df["yield_obs"] - df["true_yield"]).abs()
    low = err[df["liquidity"] < df["liquidity"].quantile(0.25)].mean()
    high = err[df["liquidity"] > df["liquidity"].quantile(0.75)].mean()
    assert low > 1.5 * high


def test_noise_is_fat_tailed(df):
    z = (df["yield_obs"] - df["true_yield"]) / df["noise_scale"]
    assert abs(z.std() - 1.0) < 0.25  # unit-variance scaling is correct
    assert stats.kurtosis(z.to_numpy()) > 3.0  # Gaussian would be ~0


def test_price_consistent_with_yield(df):
    hi_y = df["yield_obs"] > df["true_yield"]
    assert (df.loc[hi_y, "price_obs"] < df.loc[hi_y, "true_price"]).all()


def test_illiquid_bonds_trade_less(df):
    counts = df.groupby("bond_id").size()
    liq = df.groupby("bond_id")["liquidity"].first().loc[counts.index]
    assert np.corrcoef(counts, liq)[0, 1] > 0.5


def test_shock_widens_stressed_spreads_and_lifts_benchmark():
    shock = ShockConfig(day=250)
    d = make_universe(UniverseConfig(n_bonds=400, n_days=500, seed=5, shock=shock))
    base = make_universe(UniverseConfig(n_bonds=400, n_days=500, seed=5))
    post = d["day"] >= 250
    assert d.loc[post, "benchmark_yield"].mean() > base.loc[base["day"] >= 250, "benchmark_yield"].mean() + 0.01
    stressed = d["sector_idx"].isin(shock.stressed_sectors) & (d["rating_idx"] >= shock.min_rating_idx)
    pre_s = d.loc[~post & stressed, "true_spread"].mean()
    post_s = d.loc[post & stressed, "true_spread"].mean()
    assert post_s > 1.3 * pre_s
    # The shock must not touch history: all random draws are made in the same
    # order, so every pre-shock row is bit-identical to the no-shock universe.
    pre_d = d[d["day"] < 250].reset_index(drop=True)
    pre_b = base[base["day"] < 250].reset_index(drop=True)
    pd.testing.assert_frame_equal(pre_d, pre_b)


@pytest.mark.parametrize("bad", [dict(n_days=800), dict(n_bonds=0), dict(n_days=1)])
def test_rejects_bad_config(bad):
    with pytest.raises(ValueError):
        make_universe(UniverseConfig(**bad))
