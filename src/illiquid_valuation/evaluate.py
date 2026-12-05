"""Out-of-sample evaluation: coverage, width and conditional coverage.

Everything is measured on the TEST split (strictly later in time than both the
training and calibration data) against the OBSERVED yield, i.e. what an
independent trade at that time would actually print.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import ShockConfig, UniverseConfig, make_universe
from .intervals import ConformalValuer, METHODS, gaussian_interval
from .model import CompsSpreadModel
from .online import online_intervals
from .split import time_split

# Chosen on held-out seeds 100-109, never on the evaluation seeds.
ACI_GAMMA = 0.05
ACI_WINDOW = 400

ALL_METHODS = ("gaussian",) + METHODS + ("online_rolling", "online_aci")


def _metrics(y, lo, hi, rating):
    covered = (y >= lo) & (y <= hi)
    by_rating = pd.Series(covered).groupby(rating).mean()
    return {
        "coverage": float(covered.mean()),
        "width_bps": float(np.mean(hi - lo) * 1e4),
        "worst_rating_cov": float(by_rating.min()),
    }


def run_trial(seed: int, alpha: float = 0.10, shock: ShockConfig | None = None,
              n_bonds: int = 300, n_days: int = 500) -> list[dict]:
    df = make_universe(UniverseConfig(n_bonds=n_bonds, n_days=n_days, seed=seed, shock=shock))
    train, calib, test = time_split(df)
    model = CompsSpreadModel().fit(train)
    y = test["yield_obs"].to_numpy()
    rating = test["rating_idx"].to_numpy()
    rows = []

    point_cal = model.predict_yield(calib)
    lo, hi = gaussian_interval(model.predict_yield(test), calib["yield_obs"].to_numpy() - point_cal, alpha)
    rows.append({"seed": seed, "method": "gaussian", **_metrics(y, lo, hi, rating)})

    for m in METHODS:
        v = ConformalValuer(model, alpha=alpha, method=m).fit_scale(train).calibrate(calib)
        lo, hi = v.predict_yield_interval(test)
        rows.append({"seed": seed, "method": m, **_metrics(y, lo, hi, rating)})

    # Online variants share one fitted valuer (normalized + Mondrian).
    v = ConformalValuer(model, alpha=alpha, method="normalized_mondrian").fit_scale(train)
    for name, adapt in (("online_rolling", False), ("online_aci", True)):
        lo, hi = online_intervals(v, calib, test, gamma=ACI_GAMMA, window=ACI_WINDOW, adapt=adapt)
        rows.append({"seed": seed, "method": name, **_metrics(y, lo, hi, rating)})
    return rows


def run_experiment(seeds, alpha: float = 0.10, shock: ShockConfig | None = None, **kw) -> pd.DataFrame:
    rows = [r for s in seeds for r in run_trial(s, alpha, shock, **kw)]
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    g = results.groupby("method")[["coverage", "width_bps", "worst_rating_cov"]]
    out = g.mean()
    out["coverage_sd"] = results.groupby("method")["coverage"].std()
    return out.loc[[m for m in ALL_METHODS if m in out.index]]
