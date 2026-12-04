"""Synthetic illiquid-bond universe with KNOWN ground truth.

Why synthetic: real illiquid prices are unavailable, and we want to *prove*
calibration. Every row carries the noiseless `true_yield`, so coverage can be
checked against ground truth, and regimes (thin data, shocks) are on demand.

Stylised facts built in (not tuned to real data; state this in the write-up):
  * spreads rise with worse rating and with tenor
  * illiquid bonds carry a liquidity premium AND noisier trades
  * trade noise is fat-tailed (Student-t, df=3) and heteroskedastic
  * each bond has a slowly drifting latent spread (so stale trades mislead)
  * optional regime shock: benchmark jumps, stressed credits widen and get noisier

Units: yields and spreads are annual decimals (0.01 = 100 bps). Time in days.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .bond import price_from_yield

RATINGS = ["AAA", "AA", "A", "BBB", "BB", "B"]
RATING_SPREAD_BPS = np.array([40.0, 70.0, 110.0, 180.0, 320.0, 520.0])
RATING_NOISE_MULT = np.array([0.6, 0.7, 0.85, 1.0, 1.5, 2.2])
SECTORS = ["FIN", "INFRA", "CORP", "NBFC", "REALTY"]
SECTOR_SPREAD_BPS = np.array([0.0, -10.0, 5.0, 25.0, 45.0])
T_DF = 3  # Student-t degrees of freedom for trade noise
MAX_DAYS = 730  # tenors are drawn >= 3y so remaining life stays >= 1y


@dataclass(frozen=True)
class ShockConfig:
    day: int
    benchmark_jump: float = 0.015  # +150 bps parallel move in the benchmark
    spread_widen: float = 0.6  # stressed credits: spread *= 1 + this
    noise_mult: float = 2.0
    stressed_sectors: tuple[int, ...] = (3, 4)  # NBFC, REALTY
    min_rating_idx: int = 3  # BBB and below


@dataclass(frozen=True)
class UniverseConfig:
    n_bonds: int = 300
    n_days: int = 500
    seed: int = 7
    shock: ShockConfig | None = None


def _benchmark_curve(rng: np.random.Generator, n_days: int, shock: ShockConfig | None):
    """Level path (random walk) + tenor slope. Returns level[t]."""
    steps = rng.normal(0.0, 0.0003, n_days)
    level = 0.07 + np.cumsum(steps)
    if shock is not None and shock.day < n_days:
        level = level.copy()
        level[shock.day :] += shock.benchmark_jump
    return level


def _benchmark_yield(level_t, tenor):
    # Concave slope: +~150 bps from short to long end.
    return level_t + 0.015 * (1.0 - np.exp(-np.asarray(tenor) / 3.0))


def make_universe(cfg: UniverseConfig = UniverseConfig()) -> pd.DataFrame:
    """Return a time-ordered panel of observed trades, one row per trade.

    Columns: day, bond_id, rating_idx, sector_idx, tenor (remaining years),
    coupon, liquidity (0 illiquid .. 1 liquid), days_since_last_trade,
    benchmark_yield, true_spread, true_yield, yield_obs, price_obs, true_price.
    """
    if cfg.n_days > MAX_DAYS:
        raise ValueError(f"n_days must be <= {MAX_DAYS}")
    if cfg.n_bonds < 1 or cfg.n_days < 2:
        raise ValueError("need n_bonds >= 1 and n_days >= 2")
    rng = np.random.default_rng(cfg.seed)
    nb, nd = cfg.n_bonds, cfg.n_days

    rating = rng.choice(len(RATINGS), nb, p=[0.05, 0.12, 0.25, 0.30, 0.18, 0.10])
    sector = rng.integers(0, len(SECTORS), nb)
    tenor0 = rng.uniform(3.0, 12.0, nb)
    liquidity = rng.beta(1.5, 2.5, nb)  # most bonds are fairly illiquid
    p_trade = 0.01 + 0.35 * liquidity**1.5  # daily trade probability

    level = _benchmark_curve(rng, nd, cfg.shock)

    # Latent bond-specific spread: slow random walk, unobserved by any model.
    latent = np.cumsum(rng.normal(0.0, 0.00004, (nd, nb)), axis=0)
    latent += rng.normal(0.0, 0.0010, nb)  # persistent bond effect (~10 bps)

    base_spread = (
        RATING_SPREAD_BPS[rating] * (1.0 + 0.05 * tenor0)
        + SECTOR_SPREAD_BPS[sector]
        + 60.0 * (1.0 - liquidity)  # liquidity premium
    ) * 1e-4

    trades = rng.random((nd, nb)) < p_trade  # (day, bond)
    day_idx, bond_idx = np.nonzero(trades)  # sorted by day then bond

    tenor = tenor0[bond_idx] - day_idx / 365.0
    spread = base_spread[bond_idx] + latent[day_idx, bond_idx]
    noise_scale = (
        (3.0 + 25.0 * (1.0 - liquidity[bond_idx])) * RATING_NOISE_MULT[rating[bond_idx]] * 1e-4
    )

    if cfg.shock is not None:
        sh = cfg.shock
        post = day_idx >= sh.day
        stressed = np.isin(sector[bond_idx], sh.stressed_sectors) & (
            rating[bond_idx] >= sh.min_rating_idx
        )
        hit = post & stressed
        spread = np.where(hit, spread * (1.0 + sh.spread_widen), spread)
        noise_scale = np.where(hit, noise_scale * sh.noise_mult, noise_scale)

    bench = _benchmark_yield(level[day_idx], tenor)
    true_yield = bench + spread
    noise = rng.standard_t(T_DF, size=true_yield.size) / np.sqrt(T_DF / (T_DF - 2.0))
    yield_obs = true_yield + noise * noise_scale

    # Coupon set at issue (day 0 yield, rounded to 50 bps), fixed afterwards.
    issue_yield = _benchmark_yield(level[0], tenor0) + base_spread
    coupon_all = np.round(issue_yield * 200.0) / 200.0
    coupon = coupon_all[bond_idx]

    df = pd.DataFrame(
        {
            "day": day_idx,
            "bond_id": bond_idx,
            "rating_idx": rating[bond_idx],
            "sector_idx": sector[bond_idx],
            "tenor": tenor,
            "coupon": coupon,
            "liquidity": liquidity[bond_idx],
            "benchmark_yield": bench,
            "true_spread": spread,
            "true_yield": true_yield,
            "yield_obs": yield_obs,
            "noise_scale": noise_scale,  # ground truth, for tests only
        }
    )
    df["price_obs"] = price_from_yield(df["yield_obs"], df["coupon"], df["tenor"])
    df["true_price"] = price_from_yield(df["true_yield"], df["coupon"], df["tenor"])

    # Staleness: days since this bond's previous trade (first trade -> since day 0).
    prev_day = df.groupby("bond_id")["day"].shift(1)
    df["days_since_last_trade"] = (df["day"] - prev_day.fillna(0)).astype(int)
    return df.reset_index(drop=True)
