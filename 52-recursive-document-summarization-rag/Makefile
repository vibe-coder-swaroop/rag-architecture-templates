PY ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
V ?= t52

.PHONY: bootstrap data test lint typecheck eval run up down clean gate

bootstrap:
	$(PY) -m venv $(VENV)
	$(BIN)/pip install -U pip
	$(BIN)/pip install -e ".[dev]"
	$(BIN)/python data/synthetic/generate.py
	@echo "bootstrap complete"

data:
	$(BIN)/python data/synthetic/generate.py

test:
	$(BIN)/pytest -q

lint:
	$(BIN)/ruff check core variants tests data

typecheck:
	$(BIN)/mypy core variants

eval:
	$(BIN)/python -m core.evals.runner --variant $(V)

run:
	$(BIN)/uvicorn variants.t52_recursive_summary.main:app --port 8052

up:
	docker compose -f deploy/docker-compose.yml --profile $(V) up --build

down:
	docker compose -f deploy/docker-compose.yml --profile $(V) down -v

gate: lint typecheck test
	$(BIN)/python -m core.evals.runner --variant all

clean:
	rm -rf $(VENV) .pytest_cache **/__pycache__ data/generated evals/*.jsonl
