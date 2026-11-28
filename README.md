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

`uv run pytest` runs only the fast, offline unit tests. Tests that need more are marked and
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
