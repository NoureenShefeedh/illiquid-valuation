PY ?= python

.PHONY: install test run demo bench quote docker-run

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest

# One-command end-to-end run on sample data: all experiments + figures
# (writes outputs/*.csv and outputs/figures/*.png; target < 3 minutes).
run:
	PYTHONPATH=src $(PY) -m illiquid_valuation

demo:
	PYTHONPATH=src $(PY) -m illiquid_valuation demo

bench:
	PYTHONPATH=src $(PY) -m illiquid_valuation bench

# Example: price one bond with a calibrated interval and an abstain/price verdict.
quote:
	PYTHONPATH=src $(PY) -m illiquid_valuation quote --rating BBB --sector NBFC \
		--tenor 5 --coupon 0.08 --liquidity 0.2 --days-since-trade 20

docker-run:
	docker build -t yubi-illiquid-valuation .
	docker run --rm yubi-illiquid-valuation
