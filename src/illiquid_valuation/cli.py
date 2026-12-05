"""Command-line interface: quote one bond, or browse a demo set.

    python -m illiquid_valuation quote --rating BBB --sector NBFC --tenor 5 \
        --coupon 0.08 --liquidity 0.2 --days-since-trade 20
    python -m illiquid_valuation demo

Setup used for quoting ("production-like" snapshot):
  * point model fitted on the training period of the sample universe;
  * conformal scores calibrated on the MOST RECENT labelled trades (calibration
    plus test window), the practical static stand-in for the rolling window;
  * benchmark curve read off the latest days of the universe.
The abstention rule is applied on the PRICE interval width.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .abstain import AbstentionPolicy
from .data import RATINGS, SECTORS, UniverseConfig, _benchmark_yield, make_universe
from .intervals import ConformalValuer
from .model import CompsSpreadModel
from .split import time_split


def build_valuer(alpha: float = 0.10, seed: int = 7, held_out: bool = False):
    """held_out=False: calibrate on the most recent labelled trades (for live quoting).
    held_out=True : calibrate on the calibration split only, so test rows are truly unseen."""
    df = make_universe(UniverseConfig(seed=seed))
    train, calib, test = time_split(df)
    model = CompsSpreadModel().fit(train)
    pool = calib if held_out else pd.concat([calib, test], ignore_index=True)
    valuer = ConformalValuer(model, alpha, "normalized_mondrian").fit_scale(train).calibrate(pool)
    return valuer, df, test


def benchmark_now(df: pd.DataFrame, tenor: float) -> float:
    """Benchmark yield for `tenor` from the latest 10 days of the universe."""
    last = df[df["day"] >= df["day"].max() - 10]
    level = float(np.median(last["benchmark_yield"] - (_benchmark_yield(0.0, last["tenor"]))))
    return float(_benchmark_yield(level, tenor))


def quote_text(rating: str, sector: str, tenor: float, coupon: float, liquidity: float,
               days_since_trade: int = 30, alpha: float = 0.10, max_price_width: float = 3.0,
               benchmark_yield: float | None = None) -> str:
    rating, sector = rating.upper(), sector.upper()
    if rating not in RATINGS:
        raise ValueError(f"rating must be one of {RATINGS}")
    if sector not in SECTORS:
        raise ValueError(f"sector must be one of {SECTORS}")
    if not 1.0 <= tenor <= 12.0:
        raise ValueError("tenor must be within 1-12 years (the range the model was fitted on)")
    if not 0.0 <= liquidity <= 1.0:
        raise ValueError("liquidity must be within [0, 1]")
    if not 0.0 <= coupon < 0.5:
        raise ValueError("coupon must be an annual decimal such as 0.08")
    if days_since_trade < 0:
        raise ValueError("days-since-trade must be >= 0")

    valuer, df, _ = build_valuer(alpha)
    bench = benchmark_now(df, tenor) if benchmark_yield is None else benchmark_yield
    row = pd.DataFrame(
        [{
            "bond_id": -1,  # never traded in the sample: priced off peers
            "rating_idx": RATINGS.index(rating),
            "sector_idx": SECTORS.index(sector),
            "tenor": tenor, "coupon": coupon, "liquidity": liquidity,
            "days_since_last_trade": days_since_trade,
            "benchmark_yield": bench,
        }]
    )
    q = AbstentionPolicy(max_price_width).quote(row, valuer).iloc[0]
    ylo, yhi = valuer.predict_yield_interval(row)
    yhat = float(valuer.model.predict_yield(row)[0])
    lines = [
        f"Bond      : {rating} / {sector}, {tenor:g}y, coupon {coupon:.2%}, liquidity {liquidity:.2f}, "
        f"last trade {days_since_trade}d ago",
        f"Benchmark : {bench:.2%} at {tenor:g}y",
        f"Yield     : {yhat:.2%}  (spread {(yhat - bench) * 1e4:.0f} bps)   "
        f"{1 - alpha:.0%} interval [{ylo[0]:.2%}, {yhi[0]:.2%}]",
        f"Price     : {q.point_price:.2f}   {1 - alpha:.0%} interval [{q.price_lo:.2f}, {q.price_hi:.2f}]   "
        f"width {q.width:.2f} pts",
    ]
    if q.verdict == "PRICE":
        lines.append(f"Verdict   : PRICE (interval within the {max_price_width:g}-point limit)")
    else:
        lines.append(
            f"Verdict   : ABSTAIN - interval is {q.width:.2f} pts wide (limit {max_price_width:g}); "
            "too uncertain to quote reliably"
        )
    return "\n".join(lines)


def demo_table(n: int = 12, alpha: float = 0.10, max_price_width: float = 3.0, seed: int = 7) -> pd.DataFrame:
    """A spread of real test-window trades: quote vs what actually printed."""
    # held_out=True: the valuer never saw these test-window trades, so "inside"
    # is a genuine out-of-sample check (static intervals, so expect ~86% not 90%
    # under drift; the benchmark of record is `make run`, not this table).
    valuer, _, test = build_valuer(alpha, seed, held_out=True)
    pick = test.sort_values("liquidity").iloc[np.linspace(0, len(test) - 1, n).astype(int)]
    q = AbstentionPolicy(max_price_width).quote(pick, valuer)
    out = pd.DataFrame(
        {
            "rating": [RATINGS[i] for i in pick["rating_idx"]],
            "tenor": pick["tenor"].round(1).to_numpy(),
            "liquidity": pick["liquidity"].round(2).to_numpy(),
            "price": q["point_price"].round(2).to_numpy(),
            "lo": q["price_lo"].round(2).to_numpy(),
            "hi": q["price_hi"].round(2).to_numpy(),
            "verdict": q["verdict"].to_numpy(),
            "traded_at": pick["price_obs"].round(2).to_numpy(),
        }
    )
    out["inside"] = (out["traded_at"] >= out["lo"]) & (out["traded_at"] <= out["hi"])
    return out
