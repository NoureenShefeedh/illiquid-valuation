"""Latency / throughput benchmarks with the environment stated explicitly.

All timings are wall-clock `time.perf_counter`, median of `repeats` runs after a
warm-up, single process. Numbers are specific to the machine printed in the
header; the point is the SHAPE (what scales linearly, what is overhead-bound).
"""

from __future__ import annotations

import os
import platform
import statistics
import time

import numpy as np
import pandas as pd
import scipy

from .abstain import AbstentionPolicy
from .bond import price_from_yield, yield_from_price
from .data import UniverseConfig, make_universe
from .evaluate import ACI_GAMMA, ACI_WINDOW
from .intervals import ConformalValuer
from .model import CompsSpreadModel
from .online import online_intervals
from .split import time_split


def environment() -> dict:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "platform": f"{platform.system()} {platform.machine()}",
        "cpu_count": os.cpu_count(),
    }


def _median_time(fn, repeats=5):
    fn()  # warm-up
    ts = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def _replicate(df: pd.DataFrame, n: int, seed=0) -> pd.DataFrame:
    idx = np.random.default_rng(seed).integers(0, len(df), n)
    return df.iloc[idx].reset_index(drop=True)


def run(sizes=(1_000, 10_000, 100_000), latency_calls=500) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = make_universe(UniverseConfig(seed=7))
    tr, ca, te = time_split(d)

    t0 = time.perf_counter()
    model = CompsSpreadModel().fit(tr)
    fit_s = time.perf_counter() - t0
    valuer = ConformalValuer(model, 0.10, "normalized_mondrian").fit_scale(tr)
    t0 = time.perf_counter()
    valuer.calibrate(ca)
    cal_s = time.perf_counter() - t0
    policy = AbstentionPolicy()

    rows = [
        {"stage": "fit comparables model (train rows=%d)" % len(tr), "batch": 1, "seconds": fit_s, "per_item_us": np.nan},
        {"stage": "calibrate conformal (calib rows=%d)" % len(ca), "batch": 1, "seconds": cal_s, "per_item_us": np.nan},
    ]
    for n in sizes:
        big = _replicate(te, n)
        y = big["yield_obs"].to_numpy()
        cpn, ten = big["coupon"].to_numpy(), big["tenor"].to_numpy()
        for stage, fn in (
            ("price_from_yield", lambda: price_from_yield(y, cpn, ten)),
            ("yield_from_price (bisection)", lambda: yield_from_price(price_from_yield(y, cpn, ten), cpn, ten)),
            ("quote: point + interval + verdict", lambda: policy.quote(big, valuer)),
        ):
            s = _median_time(fn, repeats=3 if n >= 100_000 else 5)
            rows.append({"stage": stage, "batch": n, "seconds": s, "per_item_us": s / n * 1e6})

    # online ACI over the whole test window (day-by-day, as in production)
    s = _median_time(lambda: online_intervals(valuer, ca, te, gamma=ACI_GAMMA, window=ACI_WINDOW), repeats=3)
    rows.append({"stage": "online ACI over test window (%d days)" % te["day"].nunique(),
                 "batch": len(te), "seconds": s, "per_item_us": s / len(te) * 1e6})
    thr = pd.DataFrame(rows)

    # single-bond latency distribution (what an API call would pay)
    one = [te.iloc[[i % len(te)]] for i in range(latency_calls)]
    lat = []
    for row in one:
        t = time.perf_counter()
        policy.quote(row, valuer)
        lat.append((time.perf_counter() - t) * 1e3)
    lat = np.array(lat[20:])  # drop warm-up
    latency = pd.DataFrame(
        {"p50_ms": [np.percentile(lat, 50)], "p95_ms": [np.percentile(lat, 95)],
         "p99_ms": [np.percentile(lat, 99)], "max_ms": [lat.max()], "calls": [len(lat)]}
    )
    return thr, latency
