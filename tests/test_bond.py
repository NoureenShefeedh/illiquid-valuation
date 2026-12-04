import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from illiquid_valuation.bond import price_from_yield, yield_from_price


def test_par_bond_prices_at_100():
    assert price_from_yield(0.07, 0.07, 5.0, freq=2) == pytest.approx(100.0, abs=1e-9)


def test_zero_coupon_closed_form():
    p = price_from_yield(0.06, 0.0, 4.0, freq=2)
    assert p == pytest.approx(100.0 / (1.03**8), rel=1e-12)


def test_zero_yield_is_sum_of_cashflows():
    assert price_from_yield(0.0, 0.05, 3.0, freq=2) == pytest.approx(115.0, abs=1e-9)


def test_premium_and_discount():
    assert price_from_yield(0.05, 0.08, 5.0) > 100.0
    assert price_from_yield(0.10, 0.08, 5.0) < 100.0


@settings(deadline=None, max_examples=200)
@given(
    y=st.floats(0.001, 0.4),
    coupon=st.floats(0.0, 0.2),
    tenor=st.floats(0.5, 30.0),
)
def test_price_strictly_decreasing_in_yield(y, coupon, tenor):
    assert price_from_yield(y, coupon, tenor) > price_from_yield(y + 0.001, coupon, tenor)


@settings(deadline=None, max_examples=200)
@given(
    y=st.floats(0.005, 0.4),
    coupon=st.floats(0.0, 0.2),
    tenor=st.floats(1.0, 30.0),
)
def test_yield_price_roundtrip(y, coupon, tenor):
    p = price_from_yield(y, coupon, tenor)
    assert float(yield_from_price(p, coupon, tenor)) == pytest.approx(y, abs=1e-9)


def test_convexity_makes_price_interval_asymmetric():
    """Equal yield moves give a larger price gain than loss (convexity)."""
    y, c, t = 0.07, 0.07, 10.0
    up = price_from_yield(y - 0.01, c, t) - price_from_yield(y, c, t)
    down = price_from_yield(y, c, t) - price_from_yield(y + 0.01, c, t)
    assert up > down


def test_yield_from_price_nan_outside_range():
    assert np.isnan(yield_from_price(1e6, 0.05, 5.0))
    assert np.isnan(yield_from_price(-5.0, 0.05, 5.0))


def test_vectorised_matches_scalar():
    ys = np.array([0.04, 0.07, 0.12])
    vec = price_from_yield(ys, 0.06, 7.0)
    assert np.allclose(vec, [float(price_from_yield(v, 0.06, 7.0)) for v in ys])
