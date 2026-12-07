SHELL := /bin/bash
PY ?= .venv/bin/python
export OPENBLAS_NUM_THREADS := 1

.PHONY: help setup data als two-tower index eval ope all figures test lint serve clean

help:
	@echo "setup      create .venv and install CPU torch + package"
	@echo "all        prepare data, train ALS + two-tower, build index, evaluate, run OPE"
	@echo "figures    render reports/figures/*.png"
	@echo "serve      run the FastAPI recommender on :8000"
	@echo "test lint  run pytest / ruff"

setup:
	uv venv .venv --python 3.12
	uv pip install --python $(PY) torch --index-url https://download.pytorch.org/whl/cpu
	uv pip install --python $(PY) -e ".[dev]"

data:
	$(PY) -m pipelines.prepare_data

als:
	$(PY) -m pipelines.train_als

two-tower:
	$(PY) -m pipelines.train_two_tower

index:
	$(PY) -m pipelines.build_index

eval:
	$(PY) -m pipelines.evaluate

ope:
	$(PY) -m pipelines.run_ope

all: data als two-tower index eval ope

figures:
	$(PY) -m experiments.make_figures

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src pipelines experiments tests

serve:
	$(PY) -m uvicorn retrievallab.serving.api:app --host 0.0.0.0 --port 8000

clean:
	rm -rf artifacts data/processed reports/results.json
