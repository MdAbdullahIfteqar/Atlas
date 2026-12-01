# Shortcuts for common tasks. Run from the repo root, e.g. `make test`.
# Recipe lines must be indented with a TAB, not spaces.

# Base command for the tracking stack; every Docker target reuses it.
COMPOSE := docker compose -f deploy/docker-compose.yml

# Config for `make run`. ?= sets it only if not given, so `make run CONFIG=configs/x.yaml` wins.
CONFIG ?= configs/hello.yaml

# These targets are commands, not files, so make always runs them.
.PHONY: install lint test test-all run eval eval-compare eval-all up down logs \n	build-images stack-up stack-down stack-smoke docker docker-deps docker-logs docker-ps kind-up helm-install helm-test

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

# ---- Stage 12: the full stack (deploy/compose.full.yml) ----
# With an NVIDIA GPU (nvidia-smi on the PATH), Ollama runs on it: deploy/compose.ollama-gpu.yml.
# Force the CPU with `make docker OLLAMA_GPU=`.
# Windows: make runs $(shell) through cmd.exe (no `command -v`, no /dev/null), and a 32-bit
# make.exe sees System32 redirected to SysWOW64, so check the file itself; Sysnative is the
# real System32 as a 32-bit process sees it.
ifeq ($(OS),Windows_NT)
WINDIR_ := $(subst \,/,$(SystemRoot))
HAS_NVIDIA := $(wildcard $(WINDIR_)/System32/nvidia-smi.exe $(WINDIR_)/Sysnative/nvidia-smi.exe)
else
HAS_NVIDIA := $(shell command -v nvidia-smi 2>/dev/null)
endif
OLLAMA_GPU ?= $(if $(HAS_NVIDIA),-f deploy/compose.ollama-gpu.yml,)
STACK := docker compose -f deploy/compose.full.yml $(OLLAMA_GPU)
PROFILES ?= --profile cpu --profile milvus

build-images: ## Build the api, embed, rerank and mcp images
	$(STACK) build api embed rerank mcp-retrieval

stack-up: ## Start the full stack (PROFILES="--profile gpu --profile milvus" for vLLM)
	$(STACK) $(PROFILES) up -d

stack-down: ## Stop the full stack (volumes are kept)
	$(STACK) $(PROFILES) down

stack-smoke: ## Wait for /readyz, then one /v1/ask that must return a decision
	bash scripts/smoke.sh http://localhost:8000

# One command for everything: rebuild the light images (api, mcp: they carry the app code),
# start every service, load Milvus on the first run, pull the Ollama model, then wait until the
# API answers. embed/rerank (12 GB each, torch + CUDA) are built only when missing: `up` builds
# a missing image; `make build-images` rebuilds them on purpose.
docker: ## Build and start the whole stack, then wait until http://localhost:8000 is ready
	$(STACK) build api mcp-retrieval
	$(STACK) $(PROFILES) up -d
	bash scripts/stack_wait.sh http://localhost:8000

# Everything except the API, with ports published on 127.0.0.1 (deploy/compose.deps.yml), so
# the API runs on the host: VS Code "Atlas: API server (Docker services)", or the env vars that
# scripts/stack_wait.sh prints. Naming the services starts only those (and their dependencies).
DEPS := embed rerank redis postgres mlflow mcp-retrieval mcp-notes ollama ollama-pull milvus milvus-load
docker-deps: ## Start every container except api, published on localhost, then wait for them
	$(STACK) -f deploy/compose.deps.yml $(PROFILES) up -d $(DEPS)
	bash scripts/stack_wait.sh deps

docker-logs: ## Follow the stack's logs (Ctrl-C to stop)
	$(STACK) $(PROFILES) logs -f --tail 50

docker-ps: ## The stack's containers and their health
	$(STACK) $(PROFILES) ps

# ---- Stage 12: Kubernetes on kind (deploy/kind, deploy/helm/atlas) ----
HELM_VALUES ?= -f deploy/helm/atlas/values.yaml

kind-up: ## Create the 3-node kind cluster, load images, install ingress-nginx, configs, secrets
	bash scripts/kind_up.sh

helm-install: ## Install or upgrade the Atlas chart (HELM_VALUES to add values-prod.yaml)
	helm dependency update deploy/helm/atlas
	helm upgrade --install atlas deploy/helm/atlas $(HELM_VALUES) --wait --timeout 15m

helm-test: ## Run the chart's test pod (/readyz + one /v1/ask)
	helm test atlas --timeout 10m
