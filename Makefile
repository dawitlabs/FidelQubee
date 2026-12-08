.PHONY: help install install-train check lint format typecheck test test-cov clean env-report

UV ?= uv
NICE ?= nice -n 19

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n",$$1,$$2}'

install: ## Install core + metrics + dev tooling (no PyTorch)
	$(UV) sync --extra eval --group dev

check: lint format typecheck test ## Run every gate CI runs

lint: ## Lint with ruff
	$(UV) run ruff check src tests scripts

format: ## Verify formatting without rewriting
	$(UV) run ruff format --check src tests scripts

format-fix: ## Rewrite formatting in place
	$(UV) run ruff format src tests scripts

typecheck: ## Strict type check with mypy
	$(UV) run mypy

test: ## Run unit tests (integration tests deselected)
	$(NICE) $(UV) run pytest -m "not integration"

test-cov: ## Unit tests with coverage
	$(NICE) $(UV) run pytest -m "not integration" --cov --cov-report=term-missing

env-report: ## Regenerate the measured environment report
	$(UV) run python scripts/environment_report.py

clean: ## Remove caches and build output
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist htmlcov .coverage
	find . -type d -name __pycache__ -not -path './.git/*' -exec rm -rf {} +

install-train: ## Install the CPU training stack (never `uv sync --extra train`)
	@echo "uv sync --extra train pulls the CUDA torch build and several GB of"
	@echo "nvidia-* wheels onto a machine with no GPU. Installing CPU wheels."
	$(UV) pip install --index-strategy unsafe-best-match \
		--extra-index-url https://download.pytorch.org/whl/cpu \
		"torch>=2.15.0" "transformers>=5.26.0" "peft>=0.22.0" \
		"accelerate>=1.16.0" "sentencepiece>=0.2.3" "tensorboard>=2.22.0" \
		"sacrebleu>=2.6.0" "protobuf>=7.36.2"
