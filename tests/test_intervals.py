import numpy as np
import pandas as pd
import pytest

from illiquid_valuation.bond import price_from_yield
from illiquid_valuation.data import UniverseConfig, make_universe
from illiquid_valuation.intervals import METHODS, ConformalValuer, gaussian_interval
from illiquid_valuation.model import CompsSpreadModel
from illiquid_valuation.split import time_split


@pytest.fixture(scope="module")
def parts():
    d = make_universe(UniverseConfig(n_bonds=300, n_days=500, seed=9))
    return time_split(d)


def fitted(parts, method, alpha=0.10):
    tr, ca, _ = parts
    m = CompsSpreadModel().fit(tr)
    return ConformalValuer(m, alpha=alpha, method=method).fit_scale(tr).calibrate(ca)


@pytest.mark.parametrize("method", METHODS)
def test_interval_is_ordered_and_contains_point(parts, method):
    v = fitted(parts, method)
    te = parts[2]
    lo, hi = v.predict_yield_interval(te)
    pt = v.model.predict_yield(te)
    assert np.all(lo < hi) and np.all(lo <= pt) and np.all(pt <= hi)


@pytest.mark.parametrize("method", METHODS)
def test_price_interval_brackets_point_price(parts, method):
    v = fitted(parts, method)
    te = parts[2]
    p_lo, p_hi = v.predict_price_interval(te)
    p = v.predict_price(te)
    assert np.all(p_lo < p_hi) and np.all(p_lo <= p + 1e-9) and np.all(p <= p_hi + 1e-9)


def test_price_interval_is_asymmetric_from_convexity(parts):
    v = fitted(parts, "split")
    te = parts[2]
    p_lo, p_hi = v.predict_price_interval(te)
    p = v.predict_price(te)
    assert np.mean((p_hi - p) > (p - p_lo)) > 0.99  # upside > downside


def test_yield_and_price_coverage_events_are_identical(parts):
    """Monotone map: y_obs in yield interval  <=>  price_obs in price interval."""
    v = fitted(parts, "normalized_mondrian")
    te = parts[2]
    lo, hi = v.predict_yield_interval(te)
    in_y = (te["yield_obs"] >= lo) & (te["yield_obs"] <= hi)
    p_lo, p_hi = v.predict_price_interval(te)
    in_p = (te["price_obs"] >= p_lo) & (te["price_obs"] <= p_hi)
    assert (in_y.to_numpy() == in_p.to_numpy()).mean() > 0.9995


def test_normalized_is_narrower_for_easy_bonds(parts):
    v = fitted(parts, "normalized")
    te = parts[2]
    lo, hi = v.predict_yield_interval(te)
    w = pd.Series(hi - lo)
    easy = w[(te["rating_idx"] == 0) & (te["liquidity"] > 0.5)].mean()
    hard = w[(te["rating_idx"] == 5) & (te["liquidity"] < 0.3)].mean()
    assert easy < 0.6 * hard


def test_bad_arguments(parts):
    m = CompsSpreadModel().fit(parts[0])
    with pytest.raises(ValueError):
        ConformalValuer(m, method="nope")
    with pytest.raises(ValueError):
        ConformalValuer(m, alpha=1.5)
    with pytest.raises(RuntimeError):  # calibrate before fit_scale
        ConformalValuer(m).calibrate(parts[1])


def test_too_small_calibration_set_refuses_instead_of_guessing(parts):
    tr, ca, te = parts
    m = CompsSpreadModel().fit(tr)
    v = ConformalValuer(m, alpha=0.05, method="split").fit_scale(tr).calibrate(ca.head(5))
    with pytest.raises(RuntimeError):
        v.predict_yield_interval(te)


def test_mondrian_small_group_falls_back_to_global(parts):
    tr, ca, te = parts
    m = CompsSpreadModel().fit(tr)
    v = ConformalValuer(m, method="mondrian", min_group=10**9).fit_scale(tr).calibrate(ca)
    assert v._q_group == {}  # nothing qualifies
    lo, hi = v.predict_yield_interval(te)
    assert np.allclose(hi - lo, 2 * v._q_global)


def test_gaussian_baseline_symmetric():
    lo, hi = gaussian_interval(np.array([0.1, 0.2]), np.array([-0.01, 0.01, 0.02, -0.02]), 0.1)
    assert np.allclose((lo + hi) / 2, [0.1, 0.2]) and np.all(hi > lo)


# ---- the guarantee itself, in the regime where its assumptions hold ----------

def _random_split_cov(seed, method, alpha=0.10):
    d = make_universe(UniverseConfig(n_bonds=300, n_days=500, seed=seed))
    idx = np.random.default_rng(seed).permutation(len(d))
    n = len(d)
    tr, ca, te = (d.iloc[idx[: n // 2]], d.iloc[idx[n // 2 : 3 * n // 4]], d.iloc[idx[3 * n // 4 :]])
    m = CompsSpreadModel().fit(tr)
    v = ConformalValuer(m, alpha=alpha, method=method).fit_scale(tr).calibrate(ca)
    lo, hi = v.predict_yield_interval(te)
    cov = (te["yield_obs"].to_numpy() >= lo) & (te["yield_obs"].to_numpy() <= hi)
    by_rating = pd.Series(cov).groupby(te["rating_idx"].to_numpy()).mean()
    return cov.mean(), by_rating.min()


@pytest.mark.parametrize("method", METHODS)
def test_marginal_coverage_on_exchangeable_data(method):
    covs = [_random_split_cov(s, method)[0] for s in range(12)]
    assert 0.88 <= np.mean(covs) <= 0.92


def test_mondrian_fixes_conditional_coverage_that_split_misses():
    split_worst = np.mean([_random_split_cov(s, "split")[1] for s in range(12)])
    mond_worst = np.mean([_random_split_cov(s, "mondrian")[1] for s in range(12)])
    assert mond_worst > 0.85  # every rating bucket close to nominal
    assert mond_worst > split_worst + 0.15  # while plain split is far off in some bucket
