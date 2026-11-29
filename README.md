# Atlas

## Overview

Atlas is a staged project that grows a small local open LLM into a distributed RAG system with
fine-tuned models and tool-using agents. It is built in 14 stages, each tagged in git, so every
stage can be checked out, run and tested on its own.

## Setup

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/)
   (Windows: `winget install --id astral-sh.uv -e`).
2. Install dependencies (uv creates `.venv` with Python 3.11, pinned in `.python-version`):

   ```bash
   uv sync
   ```

3. Create your local env file and fill in the keys you need:

   ```bash
   cp .env.example .env
   ```

## Running tests

`make test` (same as `uv run pytest`) runs only the fast, offline unit tests; `make lint` runs ruff. Tests that need more are marked and
skipped by default. Select them with `-m`:

| Command | Runs tests that need |
|---|---|
| `uv run pytest -m integration` | Docker services |
| `uv run pytest -m gpu` | a GPU |
| `uv run pytest -m network` | internet access or API keys |
| `uv run pytest -m slow` | small model downloads or more than 10 s |

## Stage 0 — Project skeleton and tracking

### Repo skeleton

- **What it does:** creates the folder layout, `pyproject.toml`, lint and pytest config, and `CLAUDE.md`.
- **Run:** `uv sync`
- **Test:** `uv run pytest tests/test_smoke.py`
- **Expected:** `3 passed`

### MLflow tracking stack

- **What it does:** runs an MLflow 3.18 tracking server backed by Postgres 16 in Docker, so
  every experiment in later stages logs to one place. Run artifacts are saved in
  `deploy/mlartifacts/`; the database lives in the `atlas_pgdata` volume and survives restarts.
- **Run:** start Docker Desktop, then `make up`. Open http://localhost:5000 for the MLflow UI.
  `make logs` follows the logs; `make down` stops the stack and keeps the data.
- **Test:**
  - `uv run pytest tests/test_deploy.py` checks the compose file, Makefile and `.env.example`
    (no Docker needed).
  - `uv run pytest -m integration` checks the running stack (needs `make up` first).
- **Expected:**
  - `docker compose -f deploy/docker-compose.yml ps` shows `postgres` as `running (healthy)` and
    `mlflow` as `running` on port 5000.
  - `uv run pytest tests/test_deploy.py` → `8 passed, 2 deselected`.
  - `uv run pytest -m integration` → `2 passed`.

> The backend URI is `postgresql+psycopg2://…`, not plain `postgresql://…`. The SQLAlchemy 2.1
> in the MLflow image maps the plain form to the `psycopg` v3 driver, which isn't installed.

### Config

- **What it does:** loads one typed config object per experiment (model, backend, prompt, seed,
  optional retrieval settings) from YAML via `atlas.config.load_config`, validated with Pydantic.
- **Example** ([configs/hello.yaml](configs/hello.yaml)):

  ```yaml
  experiment_name: hello
  llm:
    backend: fake
    model: fake-1
  prompt_id: v001_baseline
  ```

  Fields left out take their defaults: `seed: 42`, `llm.temperature: 0.0`, `llm.max_tokens: 512`.
- **Environment variables:** any string can use `${VAR}` or `${VAR:-default}`, for example
  `base_url: "${OLLAMA_URL:-http://localhost:11434}"`. `${VAR}` with no default fails if the
  variable is unset.
- **Overrides:** dotted `key=value` pairs are applied after interpolation and before validation.
  Values are parsed as YAML, so `0.5` becomes a float, `7` an int and `true` a bool:

  ```python
  from atlas.config import load_config

  cfg = load_config("configs/hello.yaml", ["llm.temperature=0.5", "seed=7"])
  ```

  On the command line this will be `--set llm.temperature=0.5`, wired in Commit 06.
- **Test:** `uv run pytest tests/test_config.py`
- **Expected:** `4 passed`

### Prompt registry

- **What it does:** keeps prompts in versioned YAML files under `prompts/`. Each loaded prompt
  carries a content hash (the first 12 hex characters of the SHA-256 of system + template), so
  every result can be traced to the exact wording that produced it.
- **File format** ([prompts/v001_baseline.yaml](prompts/v001_baseline.yaml)):

  ```yaml
  id: v001_baseline        # unique across all files; same as the file name
  version: 1.0.0           # major.minor.patch
  description: Baseline biomedical QA prompt, the question with no extra instructions.
  system: You are a helpful biomedical research assistant.   # optional
  template: "{question}"   # user message; {name} placeholders are filled by render()
  ```

  Write literal braces in a template as `{{` and `}}`.
- **Naming rule:** files are named `vNNN_name.yaml` (for example `v002_cot.yaml`), and the file
  name matches the `id`. Never edit a released prompt: add a new version instead, so earlier
  results stay comparable.
- **Use it:**

  ```python
  from atlas.prompts import list_prompts, load_prompt

  list_prompts()                       # ['v001_baseline']
  p = load_prompt("v001_baseline")
  p.hash                               # 12-character content hash, logged with each run
  p.render(question="What is insulin?")
  # [{'role': 'system', 'content': 'You are a helpful biomedical research assistant.'},
  #  {'role': 'user', 'content': 'What is insulin?'}]
  ```

  A missing placeholder raises `KeyError` naming it; two files with the same `id` raise
  `ValueError`.
- **Test:** `uv run pytest tests/test_prompts.py`
- **Expected:** `4 passed`

## Stage 1 — Local LLM

## Stage 2 — Ingestion and chunking

## Stage 3 — RAG v1

## Stage 4 — Hybrid search and vector DB bake-off

## Stage 5 — Eval harness

## Stage 6 — LoRA

## Stage 7 — QLoRA

## Stage 8 — Comparison and serving

## Stage 9 — Tools and guardrails

## Stage 10 — MCP

## Stage 11 — LangGraph agent

## Stage 12 — Distributed deployment

## Stage 13 — Harness engineering
