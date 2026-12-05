"""Online (adaptive) conformal recalibration for drifting markets.

Split conformal assumes calibration and test points are exchangeable. Spreads
drift, so residuals grow after the calibration window and the static interval
under-covers. Trades arrive daily, so each day's realised yields are fed back:

  1. Rolling windows: nonconformity scores are kept in per-group deques, so the
     quantile always reflects the most recent `window` observations.
  2. Adaptive conformal inference (Gibbs & Candes, 2021): the working miscoverage
     level is updated after each day,

         alpha_{t+1} = alpha_t + gamma * (alpha - miss_rate_t)

     so persistent under-coverage lowers alpha_t (wider intervals) and
     over-coverage raises it. The guarantee is on LONG-RUN average coverage,
     not on any single day; recovery lags a shock by roughly 1/gamma days.

Intervals for day t are computed using only information from days < t.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from .conformal import conformal_quantile
from .intervals import ConformalValuer

ALPHA_MIN, ALPHA_MAX = 1e-3, 0.999


def online_intervals(
    valuer: ConformalValuer,
    calib: pd.DataFrame,
    test: pd.DataFrame,
    gamma: float = 0.02,
    window: int = 400,
    adapt: bool = True,
    return_alpha_path: bool = False,
):
    """Walk the test set day by day; return yield-space (lo, hi) in test order.

    `valuer` must already have fit_scale(train) called. `calib` seeds the
    rolling windows (it precedes `test` in time).
    """
    if gamma < 0:
        raise ValueError("gamma must be >= 0")
    if window < 10:
        raise ValueError("window must be >= 10")
    if not test["day"].is_monotonic_increasing:
        raise ValueError("test must be time-ordered")

    alpha = valuer.alpha
    a_t = alpha
    mondrian = valuer._mondrian

    cs = np.abs(valuer._resid(calib)) / valuer._scale(calib)
    cg = valuer._groups(calib) if mondrian else np.zeros(len(calib), int)
    glob = deque(cs, maxlen=window * 5)
    groups: dict[int, deque] = {}
    for k in np.unique(cg):
        groups[int(k)] = deque(cs[cg == k], maxlen=window)

    point = valuer.model.predict_yield(test)
    scale = valuer._scale(test)
    gtest = valuer._groups(test) if mondrian else np.zeros(len(test), int)
    y = test["yield_obs"].to_numpy(float)
    lo = np.empty(len(test))
    hi = np.empty(len(test))
    path = []

    day_arr = test["day"].to_numpy()
    starts = np.flatnonzero(np.r_[True, day_arr[1:] != day_arr[:-1]])
    ends = np.r_[starts[1:], len(test)]
    for s, e in zip(starts, ends):
        a_eff = float(np.clip(a_t, ALPHA_MIN, ALPHA_MAX))
        q_glob = conformal_quantile(np.fromiter(glob, float), a_eff)
        qs = {}
        for k in np.unique(gtest[s:e]):
            dq = groups.get(int(k))
            q = np.inf
            if mondrian and dq is not None and len(dq) >= valuer.min_group:
                q = conformal_quantile(np.fromiter(dq, float), a_eff)
            qs[int(k)] = q if np.isfinite(q) else q_glob
        q_row = np.array([qs[int(k)] for k in gtest[s:e]]) if mondrian else np.full(e - s, q_glob)
        half = q_row * scale[s:e]
        lo[s:e], hi[s:e] = point[s:e] - half, point[s:e] + half

        # day closes: observe realised yields, update windows and alpha
        miss = ((y[s:e] < lo[s:e]) | (y[s:e] > hi[s:e])).mean()
        new_scores = np.abs(y[s:e] - point[s:e]) / scale[s:e]
        glob.extend(new_scores)
        for k, sc in zip(gtest[s:e], new_scores):
            groups.setdefault(int(k), deque(maxlen=window)).append(sc)
        if adapt:
            a_t = a_t + gamma * (alpha - miss)
        path.append(a_t)

    if return_alpha_path:
        return lo, hi, np.array(path)
    return lo, hi
