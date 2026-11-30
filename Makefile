# Shortcuts for common tasks. Run from the repo root, e.g. `make test`.
# Recipe lines must be indented with a TAB, not spaces.

# Base command for the tracking stack; every Docker target reuses it.
COMPOSE := docker compose -f deploy/docker-compose.yml

# Config for `make run`. ?= sets it only if not given, so `make run CONFIG=configs/x.yaml` wins.
CONFIG ?= configs/hello.yaml

# These targets are commands, not files, so make always runs them.
.PHONY: install lint test test-all run eval eval-compare eval-all up down logs

install: ## Create .venv and install every dependency from uv.lock
	uv sync

lint: ## Ruff lint, then check formatting (fix formatting with `uv run ruff format .`)
	uv run ruff check . && uv run ruff format --check .

test: ## Fast offline unit tests (marked tests are skipped by default)
	uv run pytest

test-all: ## Every test, marked ones included: -m "" replaces the default marker filter
	uv run pytest -m ""

run: ## Run one experiment: make run CONFIG=configs/hello.yaml
	uv run atlas run --config $(CONFIG)

# Variant evaluation: make eval VARIANT=v1 [LIMIT=200]; make eval-compare VARIANTS=V0,V1,V2
VARIANT ?= v1
VARIANTS ?= V0,V1

eval: ## Evaluate configs/variants/$(VARIANT).yaml (add LIMIT=N for a quick run)
	uv run atlas eval variant --variant $(VARIANT) $(if $(LIMIT),--limit $(LIMIT),)

eval-all: ## Every variant (V0-V5) with the same seeds/limit, then the comparison table
	uv run atlas eval all --skip-existing $(if $(LIMIT),--limit $(LIMIT),)

eval-compare: ## Comparison table of the latest run per variant -> eval/reports/comparison.md
	uv run atlas eval compare --variants $(VARIANTS)

up: ## Start Postgres + MLflow in the background (-d = detached)
	$(COMPOSE) up -d

down: ## Stop and remove the containers (the pgdata volume is kept)
	$(COMPOSE) down

logs: ## Follow service logs (Ctrl-C to stop)
	$(COMPOSE) logs -f
