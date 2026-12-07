.PHONY: install test lint data experiments-quick experiments-full figures docker clean

PYTHON = python3
PIP    = $(PYTHON) -m pip
ROOT   = $(shell pwd)

install:
	$(PIP) install -e ".[dev,solvers,notebooks]"

test:
	$(PYTHON) -m pytest tests/ -v --cov=learned_density --cov-report=term-missing

lint:
	$(PYTHON) -m black --check src/ tests/ experiments/
	$(PYTHON) -m ruff check src/ tests/ experiments/
	$(PYTHON) -m mypy src/

format:
	$(PYTHON) -m black src/ tests/ experiments/
	$(PYTHON) -m ruff check --fix src/ tests/ experiments/

data:
	$(PYTHON) scripts/prepare_greenhouse_data.py \
		--raw data/raw \
		--interim data/interim \
		--processed data/processed

experiments-quick:
	$(PYTHON) experiments/run_all.py --quick --seed 0

experiments-full:
	$(PYTHON) experiments/run_all.py --full --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19

figures:
	$(PYTHON) experiments/run_all.py --figures-only

docker:
	docker build -t learned-density-coverage:latest .

docker-run:
	docker run --rm -v $(ROOT)/results:/app/results learned-density-coverage:latest

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf dist/ build/ .coverage coverage.xml .mypy_cache .pytest_cache
	rm -rf results/figures/* results/tables/* results/logs/*
