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
    print(f"\nwrote {out / 'results.csv'}")


if __name__ == "__main__":
    main()
