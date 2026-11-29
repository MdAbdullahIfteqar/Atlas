# Shortcuts for common tasks. Run from the repo root, e.g. `make test`.
# Recipe lines must be indented with a TAB, not spaces.

# Base command for the tracking stack; every Docker target reuses it.
COMPOSE := docker compose -f deploy/docker-compose.yml

# These targets are commands, not files, so make always runs them.
.PHONY: up down logs lint test

lint: ## Ruff lint
	uv run ruff check .

test: ## Fast offline unit tests (marked tests are skipped by default)
	uv run pytest

up: ## Start Postgres + MLflow in the background (-d = detached)
	$(COMPOSE) up -d

down: ## Stop and remove the containers (the pgdata volume is kept)
	$(COMPOSE) down

logs: ## Follow service logs (Ctrl-C to stop)
	$(COMPOSE) logs -f
