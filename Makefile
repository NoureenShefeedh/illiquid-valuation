PY ?= python

.PHONY: install test run docker-run

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest

# One-command end-to-end run on sample data (target: < 3 minutes).
run:
	PYTHONPATH=src $(PY) -m illiquid_valuation

docker-run:
	docker build -t yubi-illiquid-valuation .
	docker run --rm yubi-illiquid-valuation
