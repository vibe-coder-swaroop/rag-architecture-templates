.DEFAULT_GOAL := help
PY ?= python3

.PHONY: help install install-dev test lint format typecheck serve ingest demo clean

help: ## Show this help.
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install: ## Install runtime dependencies.
	$(PY) -m pip install -r requirements.txt

install-dev: ## Install runtime + dev dependencies.
	$(PY) -m pip install -r requirements-dev.txt

test: ## Run the test suite.
	$(PY) -m pytest

lint: ## Lint with ruff.
	$(PY) -m ruff check src tests

format: ## Auto-format with ruff.
	$(PY) -m ruff format src tests

typecheck: ## Type-check with mypy.
	$(PY) -m mypy

serve: ## Run the API on :8000.
	$(PY) -m naive_rag serve

ingest: ## Index ./data/sample-docs (override with DOCS=path).
	$(PY) -m naive_rag ingest $(or $(DOCS),./data/sample-docs)

demo: ## Ingest the sample docs and ask a question. Fully offline.
	RAG_OFFLINE=true $(PY) -m naive_rag ingest ./data/sample-docs --reset
	RAG_OFFLINE=true $(PY) -m naive_rag query "What is the refund policy?"

clean: ## Remove caches and generated data.
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info src/*.egg-info data/chroma
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
