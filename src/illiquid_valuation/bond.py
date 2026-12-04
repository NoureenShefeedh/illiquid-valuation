"""Fixed-coupon bond math (face 100, settlement on a coupon date).

Assumption: clean price == dirty price (no accrued interest) and time to
maturity may be fractional. This is a deliberate simplification: the project
is about calibrated *uncertainty*, not day-count conventions.

Invariant: price is strictly decreasing in yield, so a valid interval on yield
maps exactly to a valid (asymmetric, convexity-aware) interval on price.
"""

from __future__ import annotations

import numpy as np

FACE = 100.0


def price_from_yield(y, coupon, tenor, freq: int = 2):
    """Price per 100 face. `coupon` and `y` are annual decimals (0.07 = 7%)."""
    y, coupon, tenor = np.broadcast_arrays(
        np.asarray(y, float), np.asarray(coupon, float), np.asarray(tenor, float)
    )
    r = y / freq
    n = tenor * freq
    c = coupon * FACE / freq
    tiny = np.abs(r) < 1e-12
    r_safe = np.where(tiny, 1.0, r)
    v_n = (1.0 + r_safe) ** (-n)
    annuity = np.where(tiny, n, (1.0 - v_n) / r_safe)
    v_n = np.where(tiny, 1.0, v_n)
    return c * annuity + FACE * v_n


def yield_from_price(price, coupon, tenor, freq: int = 2, lo=-0.05, hi=1.5, iters=100):
    """Invert price -> yield by vectorised bisection (monotone, so always safe).

    Returns NaN where the price is outside the achievable range [P(hi), P(lo)].
    """
    price, coupon, tenor = np.broadcast_arrays(
        np.asarray(price, float), np.asarray(coupon, float), np.asarray(tenor, float)
    )
    lo_a = np.full(price.shape, lo, dtype=float)
    hi_a = np.full(price.shape, hi, dtype=float)
    p_lo = price_from_yield(lo_a, coupon, tenor, freq)
    p_hi = price_from_yield(hi_a, coupon, tenor, freq)
    valid = (price <= p_lo) & (price >= p_hi)
    for _ in range(iters):
        mid = 0.5 * (lo_a + hi_a)
        too_high_price = price_from_yield(mid, coupon, tenor, freq) > price
        lo_a = np.where(too_high_price, mid, lo_a)
        hi_a = np.where(too_high_price, hi_a, mid)
    out = 0.5 * (lo_a + hi_a)
    return np.where(valid, out, np.nan)
