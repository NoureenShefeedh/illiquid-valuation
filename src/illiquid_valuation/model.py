"""Comparables spread model with empirical-Bayes shrinkage.

Formulation. A bond's yield is the (observable) benchmark yield plus a credit
spread. We predict the spread and add it back:

    spread_it = x_i' beta + b_i + e_it

  * x_i' beta : the "comparables" part. Rating-specific level and tenor slope,
                sector effect and a liquidity term, shared by all peers.
  * b_i       : a bond-specific effect, ~ N(0, sigma_b^2).
  * e_it      : trade noise, variance sigma_e^2.

b_i is estimated by random-effects shrinkage:

    b_i_hat = n_i / (n_i + k) * mean_t(resid_it),   k = sigma_e^2 / sigma_b^2

so a bond with many trades is priced mostly off its own history, while a bond
with few (or no) trades collapses to its peers' prediction (b_i_hat -> 0).
sigma_e^2 and sigma_b^2 come from the within/between decomposition of the
training residuals (method of moments). Variance is a simplification under
fat-tailed noise; conformal calibration on top is what corrects for that.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

N_RATINGS = 6
N_SECTORS = 5


SPECS = ("full", "rating_only", "constant")


def _design(df: pd.DataFrame, spec: str = "full") -> np.ndarray:
    r = df["rating_idx"].to_numpy(int)
    s = df["sector_idx"].to_numpy(int)
    tenor = df["tenor"].to_numpy(float)
    rating_oh = np.eye(N_RATINGS)[r]
    if spec == "constant":
        return np.ones((len(df), 1))
    if spec == "rating_only":
        return rating_oh
    sector_oh = np.eye(N_SECTORS)[s][:, 1:]  # drop one level (rating cols carry the intercept)
    liq = (1.0 - df["liquidity"].to_numpy(float))[:, None]
    return np.hstack([rating_oh, rating_oh * tenor[:, None], sector_oh, liq])


class CompsSpreadModel:
    """Fit on observed trades; predict spread and yield for any bond-date."""

    def __init__(self, spec: str = "full", bond_effects: bool = True) -> None:
        """`spec`/`bond_effects` exist so tests can deliberately MISSPECIFY the
        model and show conformal coverage survives (only width grows)."""
        if spec not in SPECS:
            raise ValueError(f"spec must be one of {SPECS}")
        self.spec = spec
        self.use_bond_effects = bond_effects
        self.beta_: np.ndarray | None = None
        self.bond_effect_: dict[int, float] = {}
        self.sigma_e2_: float = float("nan")
        self.sigma_b2_: float = float("nan")
        self.k_: float = float("nan")

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame) -> "CompsSpreadModel":
        if len(train) < 50:
            raise ValueError("need at least 50 training trades")
        y = (train["yield_obs"] - train["benchmark_yield"]).to_numpy(float)
        X = _design(train, self.spec)
        self.beta_, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ self.beta_

        r = pd.Series(resid, index=train.index)
        g = r.groupby(train["bond_id"])
        n = g.size().to_numpy(float)
        mean_r = g.mean().to_numpy(float)
        ids = g.size().index.to_numpy(int)

        # within-bond variance (needs >= 2 trades per bond to contribute)
        within_ss = float(((r - g.transform("mean")) ** 2).sum())
        dof = float((n - 1.0).sum())
        self.sigma_e2_ = within_ss / dof if dof > 0 else float(np.var(resid))

        # between-bond variance of means, net of sampling noise
        between = float(np.var(mean_r) - np.mean(self.sigma_e2_ / n))
        self.sigma_b2_ = max(between, 1e-12)
        self.k_ = self.sigma_e2_ / self.sigma_b2_

        shrunk = n / (n + self.k_) * mean_r
        self.bond_effect_ = (
            {int(i): float(b) for i, b in zip(ids, shrunk)} if self.use_bond_effects else {}
        )
        self.raw_bond_mean_ = {int(i): float(m) for i, m in zip(ids, mean_r)}
        return self

    # -------------------------------------------------------------- predict
    def _check(self) -> None:
        if self.beta_ is None:
            raise RuntimeError("model is not fitted")

    def peer_spread(self, df: pd.DataFrame) -> np.ndarray:
        """Comparables-only prediction (what a never-traded bond would get)."""
        self._check()
        return _design(df, self.spec) @ self.beta_

    def bond_effect(self, df: pd.DataFrame) -> np.ndarray:
        self._check()
        return df["bond_id"].map(self.bond_effect_).fillna(0.0).to_numpy(float)

    def predict_spread(self, df: pd.DataFrame) -> np.ndarray:
        return self.peer_spread(df) + self.bond_effect(df)

    def predict_yield(self, df: pd.DataFrame) -> np.ndarray:
        return df["benchmark_yield"].to_numpy(float) + self.predict_spread(df)
