"""Conformal valuation intervals in YIELD space, mapped exactly to PRICE space.

Why yield space: price is strictly decreasing in yield, so an interval
[y_lo, y_hi] on yield maps to the price interval [P(y_hi), P(y_lo)] with the
same coverage event, for free. The price interval is asymmetric (convexity).

Methods (all split conformal; calibration data is disjoint from training):
  split      one global absolute-residual quantile
  normalized scores |r| / s(x), s(x) a learned difficulty scale  -> adaptive width
  mondrian   a separate quantile per group (rating x liquidity tercile)
             -> coverage holds *within* each group, not just on average
  normalized_mondrian   both

Guarantee (marginal, or per-group for Mondrian) holds under exchangeability of
calibration and test points. Time drift breaks exchangeability; that gap is
measured, not hidden (see evaluate.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .bond import price_from_yield
from .conformal import conformal_quantile
from .model import N_RATINGS, CompsSpreadModel

METHODS = ("split", "normalized", "mondrian", "normalized_mondrian")
YIELD_LO, YIELD_HI = -0.05, 1.5  # same bounds as bond.yield_from_price
N_LIQ_BINS = 3


def yield_to_price_interval(y_lo, y_hi, coupon, tenor):
    """Exact monotone map: lower price comes from the upper yield."""
    y_lo = np.clip(y_lo, YIELD_LO, YIELD_HI)
    y_hi = np.clip(y_hi, YIELD_LO, YIELD_HI)
    return price_from_yield(y_hi, coupon, tenor), price_from_yield(y_lo, coupon, tenor)


def gaussian_interval(point, calib_resid, alpha):
    """Naive baseline: point +/- z * std(calibration residuals)."""
    z = stats.norm.ppf(1.0 - alpha / 2.0)
    s = float(np.std(calib_resid))
    return point - z * s, point + z * s


def _scale_features(df: pd.DataFrame) -> np.ndarray:
    oh = np.eye(N_RATINGS)[df["rating_idx"].to_numpy(int)]
    illiq = (1.0 - df["liquidity"].to_numpy(float))[:, None]
    stale = np.log1p(df["days_since_last_trade"].to_numpy(float))[:, None]
    tenor = df["tenor"].to_numpy(float)[:, None] / 10.0
    return np.hstack([oh, illiq, stale, tenor])


@dataclass
class ConformalValuer:
    model: CompsSpreadModel
    alpha: float = 0.10
    method: str = "mondrian"
    min_group: int = 30
    _w: np.ndarray | None = field(default=None, init=False, repr=False)
    _liq_edges: np.ndarray | None = field(default=None, init=False, repr=False)
    _q_global: float = field(default=float("nan"), init=False)
    _q_group: dict = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")

    # ----------------------------------------------------------- internals
    @property
    def _normalized(self) -> bool:
        return self.method.startswith("normalized")

    @property
    def _mondrian(self) -> bool:
        return self.method.endswith("mondrian")

    def _resid(self, df: pd.DataFrame) -> np.ndarray:
        return df["yield_obs"].to_numpy(float) - self.model.predict_yield(df)

    def _scale(self, df: pd.DataFrame) -> np.ndarray:
        if not self._normalized:
            return np.ones(len(df))
        return np.exp(_scale_features(df) @ self._w)

    def _groups(self, df: pd.DataFrame) -> np.ndarray:
        liq_bin = np.searchsorted(self._liq_edges, df["liquidity"].to_numpy(float))
        return df["rating_idx"].to_numpy(int) * N_LIQ_BINS + liq_bin

    # ----------------------------------------------------------------- fit
    def fit_scale(self, train: pd.DataFrame) -> "ConformalValuer":
        """Learn difficulty s(x) and liquidity bin edges from TRAIN data only."""
        self._liq_edges = np.quantile(
            train["liquidity"], np.linspace(0, 1, N_LIQ_BINS + 1)[1:-1]
        )
        if self._normalized:
            r = np.abs(self._resid(train)) + 1e-6
            X = _scale_features(train)
            self._w, *_ = np.linalg.lstsq(X, np.log(r), rcond=None)
        return self

    def calibrate(self, calib: pd.DataFrame) -> "ConformalValuer":
        if self._liq_edges is None:
            raise RuntimeError("call fit_scale(train) before calibrate")
        scores = np.abs(self._resid(calib)) / self._scale(calib)
        self._q_global = conformal_quantile(scores, self.alpha)
        self._q_group = {}
        if self._mondrian:
            g = self._groups(calib)
            for key in np.unique(g):
                s = scores[g == key]
                if len(s) >= self.min_group:
                    q = conformal_quantile(s, self.alpha)
                    if np.isfinite(q):
                        self._q_group[int(key)] = q
        return self

    # ------------------------------------------------------------- predict
    def predict_yield_interval(self, df: pd.DataFrame):
        if not np.isfinite(self._q_global) and not self._q_group:
            raise RuntimeError("calibration set too small for this alpha")
        point = self.model.predict_yield(df)
        q = np.full(len(df), self._q_global)
        if self._mondrian:
            g = self._groups(df)
            q = np.array([self._q_group.get(int(k), self._q_global) for k in g])
        half = q * self._scale(df)
        return point - half, point + half

    def predict_price_interval(self, df: pd.DataFrame):
        lo, hi = self.predict_yield_interval(df)
        return yield_to_price_interval(lo, hi, df["coupon"].to_numpy(), df["tenor"].to_numpy())

    def predict_price(self, df: pd.DataFrame) -> np.ndarray:
        return price_from_yield(
            np.clip(self.model.predict_yield(df), YIELD_LO, YIELD_HI),
            df["coupon"].to_numpy(),
            df["tenor"].to_numpy(),
        )
