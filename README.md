# Illiquid Asset Valuation & Uncertainty Calibration

[![ci](https://github.com/NoureenShefeedh/illiquid-valuation/actions/workflows/ci.yml/badge.svg)](https://github.com/NoureenShefeedh/illiquid-valuation/actions/workflows/ci.yml)

Yubi Engineering Campus Challenge, **Problem 2**. Prices bonds that rarely trade
and returns a **point price, a conformal interval with a stated coverage target,
and a verdict**: `PRICE` or `ABSTAIN` when the interval is too wide to be useful.

> "98.4" is not a valuation. "98.4, 90% interval [97.1, 99.9], safe to quote" is.

## Run it (one command)

```bash
make install && make run        # Python 3.13; ~30 s; writes outputs/ and outputs/figures/
```

Container (pinned `python:3.13-slim`, same result):

```bash
docker build -t yubi-illiquid-valuation . && docker run --rm yubi-illiquid-valuation
```

Windows without `make`:

```powershell
pip install -r requirements.txt
$env:PYTHONPATH="src"; python -m illiquid_valuation
```

Tests (111: unit, edge-case, invariant, statistical): `make test`

## Try it

```bash
python -m illiquid_valuation quote --rating BBB --sector NBFC --tenor 5 --coupon 0.08 --liquidity 0.2 --days-since-trade 20
```
```
Price     : 87.89   90% interval [86.61, 89.20]   width 2.59 pts
Verdict   : PRICE (interval within the 3-point limit)
```

Other commands: `demo` (sample quotes vs what actually traded), `bench` (latency and throughput), `run` (default).

## Execution flow

```
 synthetic universe (known truth)        data.py   300 bonds x 500 days, fat tails, drift, optional shock
        |
 time-ordered split  train | calib | test   split.py   strictly disjoint in time (no leakage)
        |
 comparables spread model + shrinkage    model.py   spread = peers + shrunk bond effect
        |
 conformal interval in YIELD space       intervals.py   split / normalized / Mondrian (rating x liquidity)
        |   exact monotone map
 price interval [P(y_hi), P(y_lo)]       bond.py
        |
 online recalibration (ACI)              online.py   rolling windows + adaptive alpha, uses only past labels
        |
 abstention policy                       abstain.py  ABSTAIN if price interval > 3 points
```

| Module | Role |
|---|---|
| `conformal.py` | finite-sample quantile, rank ceil((n+1)(1-alpha)) |
| `evaluate.py`, `experiments.py` | multi-seed out-of-sample evaluation; misspecification, thin-data, abstention studies |
| `plots.py`, `bench.py`, `cli.py` | figures, benchmarks, command-line interface |

## Headline results (synthetic data, 20 seeds, 90% target)

| Method | Coverage | Worst rating bucket | Width (bps) |
|---|---|---|---|
| Gaussian band (baseline) | 0.896 | 0.617 | 62.9 |
| Static split conformal | 0.866 | 0.544 | 55.6 |
| **Online ACI (normalized + Mondrian)** | **0.896** | **0.866** | 59.9 |

After a shock at day 400: static 0.718, Gaussian 0.740, **ACI 0.893** (at the cost of ~296 bps width, which is why abstention exists).

![calibration](docs/figures/calibration_curve.png)
![shock recovery](docs/figures/shock_recovery.png)

More in `docs/figures/` and `SUBMISSION.md`. Full tables are printed by `make run`.

## What this does NOT claim

* Data are **synthetic** (real illiquid prices are unavailable). Stylised facts are built in, not fitted to market data.
* Conformal guarantees are **marginal** (per Mondrian group at best), not per bond, and need exchangeability. Under drift plain split conformal under-covers (0.866 vs 0.90); ACI restores *long-run average* coverage with a lag (~17 days after a shock).
* Clean price equals dirty price (settlement on a coupon date); no day-count or calendar conventions.
* With only 1-2 trades per bond, shrinkage prevents the damage of trusting a single print but is slightly worse than ignoring it (see `cold_start`).

## Layout

```
src/illiquid_valuation/   library + CLI          tests/   unit, edge-case, invariant tests
docs/figures/             committed figures      .github/workflows/ci.yml   tests + Docker build on push
SUBMISSION.md             technical write-up     Dockerfile, requirements.txt (all pinned)
```
