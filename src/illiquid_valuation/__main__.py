"""Smoke demo: conformal vs naive Gaussian intervals on fat-tailed data.

Placeholder end-to-end run; replaced by the full pipeline as modules land.
"""

from __future__ import annotations

import numpy as np

from .conformal import symmetric_interval

ALPHA = 0.10
SEED = 7


def one_trial(seed: int) -> tuple[float, float, float, float]:
    rng = np.random.default_rng(seed)
    n = 6000
    x = rng.uniform(0, 10, n)
    y = 2.0 * x + rng.standard_t(df=3, size=n)  # fat-tailed noise

    fit, cal, test = slice(0, 2000), slice(2000, 4000), slice(4000, n)
    slope, intercept = np.polyfit(x[fit], y[fit], 1)
    pred = slope * x + intercept
    resid = y - pred

    lo, hi = symmetric_interval(pred[test], resid[cal], ALPHA)
    conf_cov = float(np.mean((y[test] >= lo) & (y[test] <= hi)))
    conf_width = float(np.mean(hi - lo))

    sigma = float(np.std(resid[fit]))
    z = 1.645  # Gaussian 90% two-sided
    gauss_cov = float(np.mean(np.abs(y[test] - pred[test]) <= z * sigma))
    return conf_cov, conf_width, gauss_cov, 2 * z * sigma


def main() -> None:
    trials = np.array([one_trial(SEED + s) for s in range(50)])
    conf_cov, conf_w, gauss_cov, gauss_w = trials.mean(axis=0)
    print(f"target coverage         : {1 - ALPHA:.3f}  (mean of 50 seeds)")
    print(f"conformal    cov / width: {conf_cov:.3f} / {conf_w:.2f}")
    print(f"naive gauss  cov / width: {gauss_cov:.3f} / {gauss_w:.2f}")


if __name__ == "__main__":
    main()
