COMPOSE := docker compose -f deploy/docker-compose.yml

.PHONY: up down logs lint test

lint: ## Ruff lint
	uv run ruff check .

test: ## Fast offline unit tests (marked tests are skipped by default)
	uv run pytest

up: ## Start Postgres + MLflow in the background
	$(COMPOSE) up -d

down: ## Stop the stack (named volumes are kept)
	$(COMPOSE) down

logs: ## Follow service logs
	$(COMPOSE) logs -f
