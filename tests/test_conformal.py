import math

import numpy as np
import pytest

from illiquid_valuation.conformal import conformal_quantile, symmetric_interval


def test_quantile_uses_finite_sample_rank():
    scores = np.arange(1, 10, dtype=float)  # n = 9
    # k = ceil(10 * 0.9) = 9 -> 9th smallest
    assert conformal_quantile(scores, 0.10) == 9.0


def test_quantile_infinite_when_calibration_too_small():
    assert math.isinf(conformal_quantile(np.array([1.0, 2.0, 3.0]), 0.05))


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
def test_quantile_rejects_bad_alpha(alpha):
    with pytest.raises(ValueError):
        conformal_quantile(np.ones(10), alpha)


def test_quantile_rejects_nan_and_empty():
    with pytest.raises(ValueError):
        conformal_quantile(np.array([1.0, np.nan]), 0.1)
    with pytest.raises(ValueError):
        conformal_quantile(np.array([]), 0.1)


def test_interval_contains_point_estimate():
    pred = np.linspace(90, 110, 50)
    resid = np.random.default_rng(0).normal(size=200)
    lo, hi = symmetric_interval(pred, resid, 0.1)
    assert np.all(lo <= pred) and np.all(pred <= hi)


def test_marginal_coverage_on_exchangeable_data():
    """Mean coverage over many seeds must sit in the theoretical band
    [1 - alpha, 1 - alpha + 1/(n + 1)] up to Monte-Carlo error."""
    alpha, n_cal, n_test, trials = 0.10, 500, 2000, 200
    covs = []
    for seed in range(trials):
        rng = np.random.default_rng(seed)
        cal = rng.standard_t(df=3, size=n_cal)
        test = rng.standard_t(df=3, size=n_test)
        q = conformal_quantile(np.abs(cal), alpha)
        covs.append(np.mean(np.abs(test) <= q))
    mean_cov = float(np.mean(covs))
    assert 1 - alpha - 0.005 <= mean_cov <= 1 - alpha + 1 / (n_cal + 1) + 0.005
