"""End-to-end run on sample data: `make run`.

Compares a naive Gaussian band against four split-conformal variants and two
online (adaptive) variants, out of sample in time, with and without a shock.
Writes results to outputs/results.csv.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import ShockConfig
from .evaluate import run_experiment, summarize
from .experiments import abstention_curve, cold_start, misspecification, policy_summary

SEEDS = range(20)
SCENARIOS = {
    "calm market": None,
    "shock at day 400 (inside the test window)": ShockConfig(day=400),
}


def main() -> None:
    pd.set_option("display.width", 160)
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    frames = []
    for alpha in (0.10, 0.05):
        for name, shock in SCENARIOS.items():
            res = run_experiment(SEEDS, alpha=alpha, shock=shock)
            table = summarize(res)
            print(f"\n=== {name} | target coverage {1 - alpha:.0%} | {len(SEEDS)} seeds ===")
            print(table.round(3).to_string())
            frames.append(table.assign(scenario=name, target=1 - alpha).reset_index())
    pd.concat(frames).to_csv(out / "results.csv", index=False)

    s = range(10)
    mis = misspecification(s)
    print(f"\n=== misspecification: does coverage survive a wrong model? (90% target, {len(s)} seeds) ===")
    print(mis.round(3).to_string())
    mis.to_csv(out / "misspecification.csv")

    cold = cold_start(s)
    print("\n=== thin data: each bond keeps only its earliest k training trades ===")
    print(cold.round(3).to_string())
    cold.to_csv(out / "cold_start.csv")

    print("\n=== abstention: price only the most-certain fraction (risk-coverage) ===")
    for name, shock in SCENARIOS.items():
        curve = abstention_curve(s, shock=shock)
        print(f"-- {name}")
        print(curve.round(3).to_string())
        curve.to_csv(out / f"risk_coverage_{'shock' if shock else 'calm'}.csv")

    print("\n=== concrete policy: abstain if price interval wider than 3.0 points ===")
    pol = pd.DataFrame({name: policy_summary(s, shock=shock) for name, shock in SCENARIOS.items()})
    print(pol.round(3).to_string())
    pol.to_csv(out / "policy_summary.csv")
    print(f"\nwrote results to {out}/")


if __name__ == "__main__":
    main()
