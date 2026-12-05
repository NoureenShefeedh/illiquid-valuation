"""Entry point.

    python -m illiquid_valuation            # full experiment suite + figures (`make run`)
    python -m illiquid_valuation quote ...  # price one bond with a calibrated interval
    python -m illiquid_valuation demo       # quotes for a spread of sample bonds
    python -m illiquid_valuation bench      # latency / throughput benchmarks
"""

from __future__ import annotations

import argparse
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


def run_all(figures: bool = True) -> None:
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

    if figures:
        from .plots import make_all

        make_all(out / "figures")
        print(f"\nwrote figures to {out / 'figures'}/")
    print(f"wrote results to {out}/")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="illiquid_valuation", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="full experiment suite (default)")
    r.add_argument("--no-figures", action="store_true")
    q = sub.add_parser("quote", help="price one bond")
    q.add_argument("--rating", required=True)
    q.add_argument("--sector", required=True)
    q.add_argument("--tenor", type=float, required=True, help="years to maturity")
    q.add_argument("--coupon", type=float, required=True, help="annual decimal, e.g. 0.08")
    q.add_argument("--liquidity", type=float, required=True, help="0 illiquid .. 1 liquid")
    q.add_argument("--days-since-trade", type=int, default=30)
    q.add_argument("--alpha", type=float, default=0.10)
    q.add_argument("--max-price-width", type=float, default=3.0)
    q.add_argument("--benchmark-yield", type=float, default=None)
    sub.add_parser("demo", help="quotes for sample bonds")
    sub.add_parser("bench", help="latency and throughput")
    args = p.parse_args(argv)

    if args.cmd in (None, "run"):
        run_all(figures=not getattr(args, "no_figures", False))
    elif args.cmd == "quote":
        from .cli import quote_text

        try:
            print(quote_text(args.rating, args.sector, args.tenor, args.coupon, args.liquidity,
                             args.days_since_trade, args.alpha, args.max_price_width, args.benchmark_yield))
        except ValueError as e:
            p.error(str(e))
    elif args.cmd == "demo":
        from .cli import demo_table

        pd.set_option("display.width", 160)
        print(demo_table().to_string(index=False))
    elif args.cmd == "bench":
        from . import bench

        pd.set_option("display.width", 160)
        pd.set_option("display.max_colwidth", 60)
        print("environment:", bench.environment())
        thr, lat = bench.run()
        print(thr.round(4).to_string(index=False))
        print("\nsingle-bond quote latency (pandas path):")
        print(lat.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
