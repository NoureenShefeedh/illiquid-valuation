"""Split conformal prediction primitives.

The finite-sample quantile is the ceil((n + 1) * (1 - alpha))-th smallest
calibration score. A plain empirical (1 - alpha) quantile slightly
under-covers; this one guarantees marginal coverage >= 1 - alpha under
exchangeability.
"""

from __future__ import annotations

import math

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Return the finite-sample-corrected (1 - alpha) conformal quantile.

    Returns +inf when the calibration set is too small to support the
    requested level (the only valid interval is then unbounded).
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    scores = np.asarray(scores, dtype=float)
    n = scores.size
    if n == 0:
        raise ValueError("need at least one calibration score")
    if np.isnan(scores).any():
        raise ValueError("calibration scores contain NaN")
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return math.inf
    return float(np.partition(scores, k - 1)[k - 1])


def symmetric_interval(
    point: np.ndarray, residual_scores: np.ndarray, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    """Interval point +/- q where q is the conformal quantile of |residuals|."""
    q = conformal_quantile(np.abs(residual_scores), alpha)
    point = np.asarray(point, dtype=float)
    return point - q, point + q
