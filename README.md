# Yubi Challenge: Illiquid Asset Valuation & Uncertainty Calibration

Prices non-actively-traded fixed-income instruments and returns a point
estimate **plus** a conformal prediction interval with a finite-sample
coverage guarantee, and abstains when the interval is too wide to be useful.

## Run (one command)

```bash
make run          # local, needs `make install` once (Python 3.13)
# or, fully containerised:
make docker-run   # builds and runs the pinned image
```

Tests (unit, edge-case, invariant):

```bash
make test
```

All dependencies are pinned in `requirements.txt`; the Docker image is
`python:3.13-slim`. Random seeds are fixed, so runs are reproducible.

## Architecture / execution flow

> Filled in as modules land. Planned pipeline:

1. `data` : synthetic bond universe with known ground-truth prices
   (fat tails, heteroskedastic noise, regime shocks)
2. `model` : comparables-based spread model with shrinkage toward peers
3. `conformal` : split + normalized + group-conditional (Mondrian) intervals
4. `online` : adaptive conformal inference for distribution shift
5. `abstain` : refuse to price when the interval is too wide
6. `evaluate` : coverage, width, CRPS/pinball, calibration plots

## Layout

```
src/illiquid_valuation/   core library
tests/                    unit, edge-case and invariant tests
SUBMISSION.md             technical write-up (<= 800 words)
Dockerfile                pinned production image
```
