"""Abstention: refuse to price when the interval is too wide to be useful.

A valid interval can still be worthless (after a shock ACI keeps coverage by
inflating widths to ~300 bps). The honest production behaviour is then to say
"cannot price reliably" instead of emitting a number with a huge band.

Rule: abstain when the PRICE interval is wider than `max_price_width` points
per 100 face (risk teams think in price), or when it is not finite.

risk_coverage() quantifies the trade-off: rank bonds by interval width, accept
the most certain fraction, and report error on what is accepted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AbstentionPolicy:
    max_price_width: float = 3.0

    def __post_init__(self) -> None:
        if not self.max_price_width > 0:
            raise ValueError("max_price_width must be positive")

    def accept_mask(self, price_lo, price_hi) -> np.ndarray:
        lo, hi = np.asarray(price_lo, float), np.asarray(price_hi, float)
        width = hi - lo
        return np.isfinite(width) & (width <= self.max_price_width)

    def quote(self, df: pd.DataFrame, valuer) -> pd.DataFrame:
        """Point price, price interval and a PRICE / ABSTAIN verdict per row."""
        lo, hi = valuer.predict_price_interval(df)
        point = valuer.predict_price(df)
        ok = self.accept_mask(lo, hi)
        return pd.DataFrame(
            {
                "point_price": point,
                "price_lo": lo,
                "price_hi": hi,
                "width": hi - lo,
                "verdict": np.where(ok, "PRICE", "ABSTAIN"),
            },
            index=df.index,
        )


def risk_coverage(y_obs, point, lo, hi, y_true=None, fractions=None, score=None) -> pd.DataFrame:
    """Selective-prediction curve. `score` defaults to interval width (low = certain).

    For each fraction f, keep the f most-certain rows and report RMSE (bps),
    interval coverage and mean width among the kept rows. NOTE: coverage among
    accepted rows is a *selective* coverage and is not covered by the conformal
    guarantee; it is reported empirically.
    """
    y_obs, point, lo, hi = (np.asarray(a, float) for a in (y_obs, point, lo, hi))
    n = len(y_obs)
    if n == 0:
        raise ValueError("empty input")
    score = (hi - lo) if score is None else np.asarray(score, float)
    fractions = np.linspace(0.1, 1.0, 10) if fractions is None else np.asarray(fractions, float)
    if np.any(fractions <= 0) or np.any(fractions > 1):
        raise ValueError("fractions must be in (0, 1]")
    order = np.argsort(score, kind="stable")
    rows = []
    for f in fractions:
        k = max(1, int(np.ceil(f * n)))
        idx = order[:k]
        row = {
            "fraction_priced": float(f),
            "rmse_obs_bps": float(np.sqrt(np.mean((y_obs[idx] - point[idx]) ** 2)) * 1e4),
            "coverage": float(np.mean((y_obs[idx] >= lo[idx]) & (y_obs[idx] <= hi[idx]))),
            "width_bps": float(np.mean(hi[idx] - lo[idx]) * 1e4),
        }
        if y_true is not None:
            yt = np.asarray(y_true, float)
            row["rmse_true_bps"] = float(np.sqrt(np.mean((yt[idx] - point[idx]) ** 2)) * 1e4)
        rows.append(row)
    return pd.DataFrame(rows)
