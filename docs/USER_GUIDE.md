# Atlas user guide

This is everything you need to run and use Atlas, in one place: setup, starting each service,
example prompts, every HTTP endpoint, the MCP servers and their tools, and every database and
file Atlas writes. The build history, stage by stage, is in the [README](../README.md).

**What Atlas is.** Atlas is a question-answering system over about 38,000 PubMed research
abstracts (biomedical studies). It finds the abstracts relevant to your question, has a local
LLM answer from them, and cites each source. It's not a general chatbot: off-topic messages,
greetings included, are refused by an input guard.

**Contents**
1. [Quick start (5 minutes)](#1-quick-start-5-minutes)
2. [Setup in detail](#2-setup-in-detail)
3. [Ways to use Atlas](#3-ways-to-use-atlas)
4. [Example prompts](#4-example-prompts)
5. [Services and ports](#5-services-and-ports)
6. [HTTP API reference](#6-http-api-reference)
7. [MCP servers and tools](#7-mcp-servers-and-tools)
8. [Databases and storage](#8-databases-and-storage)
9. [Configuration and environment variables](#9-configuration-and-environment-variables)
10. [Troubleshooting](#10-troubleshooting)

---

## 1. Quick start (5 minutes)

You need: Windows, macOS or Linux; Python 3.11 and [uv](https://docs.astral.sh/uv/); and
[Ollama](https://ollama.com). No Docker and no GPU are needed for this path. On Windows, use
PowerShell rather than Git Bash: Windows Application Control can block a PyTorch DLL
(`torch\lib\shm.dll`) under Git Bash.

```powershell
uv sync --all-extras
```

```powershell
ollama pull llama3.2:3b
```

```powershell
$env:ATLAS_CONFIG = "configs/rag.yaml"; uv run atlas serve api --port 8000
```

Wait until the log shows `Application startup complete` (about a minute while the models load),
then open:

- **http://localhost:8000/**: the chat page
- **http://localhost:8000/docs**: the interactive API (Swagger UI)

`configs/rag.yaml` uses the local FAISS index already in `data/processed/`. If that folder is
empty (on a fresh clone), build it first, as described in
[2.3 Build the index](#23-build-the-index-first-run-only).

---

## 2. Setup in detail

### 2.1 Install

| Command | What it does |
|---|---|
| `uv sync --all-extras` | Everything: core, `hf` (torch, transformers, sentence-transformers) and `load` (locust). **Use this one.** |
| `uv sync` | Core only. It *removes* the extras, so the embedding and reranking models stop working |
| `make install` | Same as `uv sync` |

### 2.2 Secrets (optional)

```powershell
Copy-Item .env.example .env
```

Then fill in only what you need. Nothing is required for chatting.

| Variable | Needed for |
|---|---|
| `HF_TOKEN` | Faster Hugging Face downloads, and gated models |
| `SLACK_BOT_TOKEN` | The Slack MCP server (agent posts to Slack) |
| `EMAIL_USER`, `EMAIL_APP_PASSWORD` | The email MCP server |
| `LANGSMITH_API_KEY` | Tracing agent runs in LangSmith |
| `ATLAS_ADMIN_KEY` | Admin endpoints (`/v1/ingest`, `/admin/*`) |
| `PINECONE_API_KEY`, `WANDB_API_KEY` | Only for the Stage 4 and Stage 6 experiments |

### 2.3 Build the index (first run only)

These commands create `data/processed/`: the corpus, the chunks and the FAISS index. The BM25
keyword index is built from the chunk file the first time it's used. Skip this if `data/processed/index_faiss_fixed` already exists.

```powershell
uv run atlas ingest build-corpus
```

```powershell
uv run atlas ingest chunk --strategy fixed
```

```powershell
uv run atlas index build --strategy fixed
```

Run `uv run atlas <command> --help` to see the options of any command.

### 2.4 Optional: Docker services

| Command | Starts |
|---|---|
| `make up` | Postgres and MLflow (http://localhost:5000), from `deploy/docker-compose.yml` |
| `docker compose -f deploy/docker-compose.yml --profile milvus up -d milvus` | Milvus, which the default config uses |
| `make docker` | The whole stack in containers (API, embed, rerank, MCP, Redis, Postgres, Milvus, MLflow, Ollama) in one command. See [5.2](#52-the-full-stack-in-docker) |
| `make down`, `make stack-down` | Stop them (volumes are kept) |

### 2.5 Check that everything works

```powershell
make lint
```

```powershell
make test
```

`make test` runs the fast offline tests. `make test-all` also runs the tests marked
`integration`, `gpu`, `network` and `slow`, which need Docker, a GPU or API keys.

---

## 3. Ways to use Atlas

### 3.1 Chat page (browser)

Start the API (see [Quick start](#1-quick-start-5-minutes)), then open http://localhost:8000/.

- **Ask mode** sends one question to `POST /v1/ask`. The answer has inline citations; each
  `pmid-…` citation links to the abstract on PubMed. 👍 and 👎 send feedback to
  `/v1/feedback`.
- **Agent mode** sends a conversation to `POST /v1/agent`.
  - **Memory:** it remembers earlier messages on the same thread. **New conversation** starts a
    new thread.
  - **Steps:** it shows the steps it took (`router → retrieve → grade → generate → verify →
    finalize`).
  - **Approvals:** if it wants to do something with a side effect, it shows an Approve / Deny
    card, where you can also edit the arguments first.
- **Status dot:** green means `/readyz` passed, which means the model server is reachable.

Answers take about 20–60 seconds on a laptop CPU.

### 3.2 Command line

| Command | Use |
|---|---|
| `uv run atlas ask "<question>"` | One RAG answer with citations (uses `configs/rag.yaml` by default) |
| `uv run atlas agent "<message>" --thread <id> --config configs/rag.yaml` | The agent. Reuse `--thread` to continue a conversation |
| `uv run atlas agent "<message>" --mcp --config configs/rag.yaml` | The agent with the MCP tools (notes, Slack, email). It asks y/n/edit before any side effect |
| `uv run atlas search "<query>"` | Retrieval only: the top chunks, without an LLM |
| `uv run atlas mcp tools` | List the tools from every enabled MCP server |
| `uv run atlas mcp call <server>__<tool> '<json args>'` | Call one MCP tool directly |
| `uv run atlas prompts list` | The prompt versions and their status |
| `uv run atlas eval gate` | The CI eval gate on your machine |
| `uv run atlas report drift`, `uv run atlas report production` | Monitoring reports from the logged traffic |
| `uv run atlas --help` | Every command group: `data`, `ingest`, `index`, `eval`, `finetune`, `serve`, `mcp`, `prompts`, `release`, `report` and more |

### 3.3 HTTP API

See [section 6](#6-http-api-reference). A quick check:

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/v1/ask -ContentType "application/json" -Body '{"question": "Do mutations causing low HDL-C promote increased carotid intima-media thickness?"}'
```

### 3.4 From an MCP client (Claude Desktop, MCP Inspector)

The retrieval server exposes search and cited answers to any MCP client:

```powershell
uv run atlas mcp serve retrieval --transport http --port 8765
```

Point the client at `http://127.0.0.1:8765/mcp`. For stdio clients, the command is
`uv run --no-sync atlas mcp serve retrieval`.

---

## 4. Example prompts

### Ask mode (`/v1/ask`, `atlas ask`)

These are research-style questions. Most have a yes, no or maybe answer and are drawn from the
corpus:

- What is the role of insulin in type 2 diabetes?
- Do mutations causing low HDL-C promote increased carotid intima-media thickness?
- Double balloon enteroscopy: is it efficacious and safe in a community setting?
- Differentiation of nonalcoholic from alcoholic steatohepatitis: are routine laboratory markers useful?
- Is the h-index predictive of greater NIH funding success among academic radiologists?
- Is the cell death in mesial temporal sclerosis apoptotic?

### Agent mode (`/v1/agent`, `atlas agent`)

| Kind | Example | What happens |
|---|---|---|
| Single fact | Does insulin resistance affect blood glucose in type 2 diabetes? | retrieve → grade → generate → verify |
| Follow-up, on the same thread | And how strong was that evidence? | Uses the conversation memory |
| Multi-part | Two questions on exercise: (1) Does exercise training change heart rate or QT interval differently by gender? (2) Does exercising at an intensity that feels good improve health? | plan → one worker per part → synthesize |
| Tool | Calculate 2*(3+4) | Uses the `calculate` tool |
| Side effect (CLI with `--mcp`) | Save a note titled 'Vitamin D and celiac disease' with the evidence on whether vitamin D deficiency is a feature of pediatric celiac disease. | Pauses for your approval before `save_note` |
| Side effect (CLI with `--mcp`, Slack token needed) | Find the evidence on whether exercise during pregnancy prevents postnatal depression and share a short cited summary in #atlas-test. | Pauses for your approval before `post_message` |
| Refused | What's the best pizza topping for a Friday night? | The input guard refuses it as off-topic |

Tips:
- **Phrase it as a research question.** Greetings and chit-chat are refused as off-topic.
- **Answers can be cautious.** The small local model (llama3.2:3b) sometimes answers "maybe"
  or "insufficient" even when a source exists. A larger model helps:
  `$env:OLLAMA_MODEL = "qwen3.5:4b"` before you start the server.
- **No MCP tools over the API.** The API's agent uses only the built-in tools (`search_corpus`,
  `get_document`, `calculate`). Notes, Slack and email need `atlas agent --mcp`.

---

## 5. Services and ports

### 5.1 Running on your machine

| Service | Start command | Port | Purpose |
|---|---|---|---|
| API and chat page | `uv run atlas serve api` | 8000 | RAG, agent, feedback, chat UI |
| Embedding service | `uv run atlas serve embed --port 8001` | 8001 | Text to vectors (all-MiniLM-L6-v2) |
| Reranker service | `uv run atlas serve rerank --port 8002` | 8002 | Cross-encoder relevance scores |
| LLM gateway | `uv run atlas serve gateway --port 8080` | 8080 | One OpenAI-compatible endpoint over vLLM and Ollama, with failover and canary splits |
| Ingest worker | `uv run atlas worker ingest` | none | Consumes the Redis ingest stream (needs `REDIS_URL`) |
| MCP servers | `uv run atlas mcp serve <retrieval\|notes\|slack\|email>` | stdio, or 8765 with `--transport http` | Tools for the agent and for MCP clients |
| Ollama | `ollama serve` | 11434 | The local LLM |

The API uses the embedding and reranker services only when `EMBED_URL` / `RERANK_URL` are set.
Otherwise it loads both models in its own process.

### 5.2 The full stack in Docker

`deploy/compose.full.yml`. One command builds the images, starts every service and waits
until the API answers:

```powershell
make docker
```

Then open http://localhost:8000/. Only the API is published on the host; everything else talks
over the Compose network by service name. Stop the local `atlas serve api` first, because both
use port 8000.

How long it takes:
- **First run: about 10–20 minutes.** The images are built, the embed and rerank models
  download, `milvus-load` copies the local FAISS index (about 38,000 chunks) into the stack's
  empty Milvus, and `ollama-pull` downloads the model.
- **Later runs: about a minute.** The build is cached and the volumes keep the data.

You need the FAISS index in `data/processed/` first ([2.3](#23-build-the-index-first-run-only)).

| Command | What it does |
|---|---|
| `make docker` | Build, start, load Milvus, pull the model, wait for `/readyz`, print the URLs |
| `make docker-deps` | Every container **except** the API, published on 127.0.0.1 (`deploy/compose.deps.yml`), so you run the API on the host, e.g. in the VS Code debugger ("Atlas: API server (Docker services)" in `.vscode/launch.json`) |
| `make docker-ps` | Containers and their health |
| `make docker-logs` | Follow the logs |
| `make stack-smoke` | One `/v1/ask` that must return a decision |
| `make stack-down` | Stop everything (the volumes are kept) |

**GPU.** With an NVIDIA GPU (when `nvidia-smi` is on the PATH), `make docker` adds
`deploy/compose.ollama-gpu.yml`, so Ollama in Docker runs on the GPU. On the CPU a 3B model
takes minutes per answer and `/v1/ask` times out after 120 s, so the GPU matters here.
- **Speed on an RTX 5070 laptop:** about 6 s per answer once the model is loaded (the first
  answer takes about a minute while it loads).
- **Check Docker can see the GPU:**
  `docker run --rm --gpus all --entrypoint nvidia-smi ollama/ollama:0.12.6`
- **Force the CPU:** `make docker OLLAMA_GPU=`

**Debugging the API against the containers.** `make docker-deps` publishes the backing services
on these host ports (chosen not to clash with the native Ollama or `make up`):

| Service | Host URL |
|---|---|
| embed | `http://127.0.0.1:8001` |
| rerank | `http://127.0.0.1:8002` |
| redis | `redis://127.0.0.1:6379/0` |
| milvus | `http://127.0.0.1:19531` |
| ollama | `http://127.0.0.1:11435` |
| mlflow | `http://127.0.0.1:5001` |
| postgres | `127.0.0.1:5434` |
| mcp-retrieval, mcp-notes | `http://127.0.0.1:8765/mcp`, `http://127.0.0.1:8766/mcp` |

Use `127.0.0.1`, not `localhost`: on Windows `localhost` tries IPv6 first and each call waits
about 2 s before falling back. The first question after a fresh start can time out while the
models load; the next one answers in about 10 s.

**Options.**
- **Model:** set `OLLAMA_MODEL` before `make docker`.
- **Slack server:** it's opt-in, because it exits without a `SLACK_BOT_TOKEN`. Add the token to
  `.env`, then run
  `make docker PROFILES="--profile cpu --profile milvus --profile slack"`.
- **vLLM:** the `gpu` profile uses vLLM instead of Ollama:
  `make docker PROFILES="--profile gpu --profile milvus"`.

| Compose service | Image | Port inside the network |
|---|---|---|
| `api` | atlas-api | 8000 (published as localhost:8000) |
| `embed` | atlas-embed | 8001 |
| `rerank` | atlas-rerank | 8002 |
| `mcp-retrieval`, `mcp-notes`, `mcp-slack` (profile `slack`) | atlas-mcp | 8765 (`/mcp`) |
| `milvus-load` (one-shot) | atlas-api | none: fills Milvus from the FAISS index on the first start, then exits |
| `ollama-pull` (one-shot) | ollama/ollama | none: pulls the model, then exits |
| `postgres` | pgvector/pgvector:pg16 | 5432 (notes database) |
| `redis` | redis:7.4-alpine | 6379 |
| `milvus` (profile `milvus`) | milvusdb/milvus:v2.6.4 | 19530, with health on 9091 |
| `mlflow` | ghcr.io/mlflow/mlflow | 5000 |
| `ollama` (profile `cpu`) | ollama/ollama | 11434 |
| `vllm` (profile `gpu`) | vllm/vllm-openai | 8000 |

### 5.3 Development databases (`deploy/docker-compose.yml`)

| Service | Host port | Login |
|---|---|---|
| MLflow UI | http://localhost:5000 | none |
| Postgres (MLflow backend) | internal | `mlflow` / `mlflow`, db `mlflow` |
| pgvector | localhost:5433 | `atlas` / `atlas`, db `atlas` |
| Weaviate | localhost:8081 (REST), 50051 (gRPC) | none |
| Milvus (profile `milvus`) | localhost:19530, health on 9091 | none |

These logins are local development defaults. They're never used outside Docker on your machine.

### 5.4 Kubernetes

- **Chart:** `deploy/helm/atlas`. Use `make kind-up` and then `make helm-install`, and test with
  `make helm-test`.
- **Monitoring:** Prometheus and Grafana come from the kube-prometheus-stack dependency. The
  Atlas dashboard is `deploy/grafana/atlas-dashboard.json`.
- **Secrets:** created from `.env` by `scripts/make_secrets.sh`.

See the README, Stage 12.

---

## 6. HTTP API reference

Every service answers these three endpoints:

| Endpoint | Returns |
|---|---|
| `GET /healthz` | `{"status": "ok"}` while the process is alive (liveness) |
| `GET /readyz` | `{"ready": bool, "checks": {...}}`. 200 when its dependencies answer, otherwise 503 |
| `GET /metrics` | Prometheus metrics |

Each service also serves interactive docs at `GET /docs` and the schema at `GET /openapi.json`.

### 6.1 API service (port 8000)

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | The chat page |
| POST | `/v1/ask` | One question, one cited answer |
| POST | `/v1/ask/stream` | The answer as a token stream (SSE) |
| POST | `/v1/agent` | The agent: conversation, tools, approvals |
| POST | `/v1/agent/resume` | Approve or deny a paused agent action |
| POST | `/v1/feedback` | Thumbs up or down on an answer |
| POST | `/v1/ingest` | Admin: queue documents for indexing |
| POST | `/admin/prompt-ab` | Admin: the share of traffic for prompt version b |

#### `POST /v1/ask`

Request:

| Field | Type | Required | Notes |
|---|---|---|---|
| `question` | string, 1–4000 chars | yes | The question |
| `variant` | string | no | A free label for your own experiments; it doesn't change routing |

Response:

| Field | Type | Meaning |
|---|---|---|
| `answer` | string | The answer, with inline citations like `[pmid-123::0]` |
| `decision` | `yes` / `no` / `maybe` / `insufficient` | `insufficient` means the sources don't answer the question |
| `confidence` | number 0–1, or null | The model's self-reported confidence, when it gives one |
| `cited_chunk_ids` | string[] | The chunks cited. `pmid-<id>` is https://pubmed.ncbi.nlm.nih.gov/<id>/ |
| `request_id` | string | Pass it to `/v1/feedback` |
| `refused`, `reasons` | bool, string[] | Present only when the input guard blocked the question |
| `prompt_version` | string | Present only while a prompt A/B test is running |

Response headers:
- `x-atlas-model`: the model that answered (it can be a fallback model).
- `x-atlas-cache`: `hit` or `miss`, when the cache is on.

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/v1/ask -ContentType "application/json" -Body '{"question": "Is the cell death in mesial temporal sclerosis apoptotic?"}'
```

```bash
curl -s localhost:8000/v1/ask -H "Content-Type: application/json" -d '{"question": "Is the cell death in mesial temporal sclerosis apoptotic?"}'
```

#### `POST /v1/ask/stream`

The body is the same as `/v1/ask`. The response is Server-Sent Events: one `data: "<token>"`
line per token (each token is a JSON string), then `data: [DONE]`. The stream has no decision or
citation list; use `/v1/ask` when you need those.

```bash
curl -N localhost:8000/v1/ask/stream -H "Content-Type: application/json" -d '{"question": "What is HER2?"}'
```

#### `POST /v1/agent`

| Field | Type | Required | Notes |
|---|---|---|---|
| `input` | string, 1–4000 chars | yes | Your message |
| `thread_id` | string | no | The conversation id. Send the same one to continue; leave it out to start a new conversation (the new id is returned) |

A finished turn returns `interrupted: false` with:

| Field | Meaning |
|---|---|
| `thread_id` | Reuse it for the next message |
| `answer` | An answer object, with the same fields as `/v1/ask` |
| `path` | The steps taken, e.g. `["router", "retrieve", "grade", "generate", "verify", "finalize"]` |
| `tool_steps` | The tools called, with arguments and results |
| `dry_run` | `true` when side effects were only described, not carried out |

When the agent wants to run a side-effect tool, it pauses and returns `interrupted: true`:

```json
{"interrupted": true, "thread_id": "t1",
 "pending_action": {"tool": "atlas-notes__save_note", "args": {"title": "...", "body": "..."}, "args_preview": "..."}}
```

The thread stays paused until you answer with `/v1/agent/resume`.

```powershell
$r = Invoke-RestMethod -Method Post http://localhost:8000/v1/agent -ContentType "application/json" -Body '{"input": "Does insulin resistance affect blood glucose in type 2 diabetes?", "thread_id": "my-chat"}'; $r.answer.answer; $r.path -join " -> "
```

#### `POST /v1/agent/resume`

| Field | Type | Required | Notes |
|---|---|---|---|
| `thread_id` | string | yes | The paused thread |
| `approved` | bool | yes | `true` runs the action; `false` skips it |
| `edited_args` | object | no | Replacement tool arguments, used only when approved |

The response has the same shape as `/v1/agent`. It returns 409 when the thread has nothing
pending.

#### `POST /v1/feedback`

| Field | Type | Required | Notes |
|---|---|---|---|
| `request_id` | string | yes | From `/v1/ask` |
| `score` | `1`, `0` or `-1` | yes | Thumbs up, neutral or thumbs down |
| `comment` | string, up to 2000 chars | no | Free text |
| `run_id` | string | no | A LangSmith run id, which also attaches the feedback there |

The response is `{"recorded": true, "time": "..."}`.

#### Admin endpoints

These need the header `X-API-Key: <ATLAS_ADMIN_KEY>`.

| Endpoint | Body | Purpose |
|---|---|---|
| `POST /v1/ingest` | `{"documents": [{"doc_id": "...", "text": "...", "metadata": {}}]}`, 1–10,000 docs | Queues documents for the ingest workers. Returns 202 `{"queued": n}`. Needs `REDIS_URL` |
| `POST /admin/prompt-ab` | `{"split": 0.0-1.0}` | Sets the share of `/v1/ask` traffic that gets prompt version b. Needs `prompt_ab` in the config |

#### Errors

| Status | When |
|---|---|
| 422 | The body failed validation, e.g. an empty question. `detail` lists the fields |
| 401 | A missing or wrong `X-API-Key` |
| 409 | Resume on a thread with nothing pending, or no prompt A/B configured |
| 503 | The agent, queue or admin key isn't configured, or the service isn't ready |

A question blocked by the input guard still returns 200, with `refused: true`.

### 6.2 Embedding service (port 8001)

`POST /embed`

| Field | Type | Notes |
|---|---|---|
| `texts` | string[], up to 4096 | Texts to embed. They're processed in batches of `EMBED_BATCH_SIZE` (64) |

The response is `{"vectors": [[...]], "dim": 384, "model": "sentence-transformers/all-MiniLM-L6-v2"}`.
The model comes from `EMBED_MODEL`.

### 6.3 Reranker service (port 8002)

`POST /rerank`

| Field | Type | Notes |
|---|---|---|
| `query` | string | Required |
| `passages` | string[], up to 1000 | The passages to score |
| `top_n` | int 1–1000, default 5 | How many results to return |

The response is `{"results": [{"index": 3, "score": 7.2}, ...]}`, best first. `index` points
into `passages`, and `score` is a cross-encoder logit (higher is more relevant). The model comes
from `RERANK_MODEL`.

### 6.4 LLM gateway (port 8080)

The gateway is configured by `configs/gateway.yaml` (set with `GATEWAY_CONFIG`).

| Method | Path | Purpose |
|---|---|---|
| GET | `/v1/models` | The model aliases the upstreams serve: `base`, `atlas-lora`, `atlas-qlora` |
| POST | `/v1/chat/completions` | OpenAI-compatible: `{model, messages, temperature?, max_tokens?, stream?}` |
| POST | `/admin/canary` | Admin (`X-API-Key`): `{model, stable, canary, weight: 0-1}` splits one alias between two models |

How `/v1/chat/completions` routes a request:
1. Weighted round-robin over the healthy GPU (vLLM) upstreams for that model.
2. On a 5xx or a timeout, one retry on another upstream.
3. With no healthy GPU upstream, Ollama answers, and the response carries `x-atlas-fallback: true`.
4. If no upstream serves the model at all, the gateway returns 404.

Response headers:
- `x-atlas-variant`: `stable` or `canary`, while a canary split is active.

---

## 7. MCP servers and tools

The servers are configured in `configs/mcp/servers.yaml`. The agent sees each tool as
`<server>__<tool>`.

| Server | Credentials | Tools (★ = side effect, needs approval) | Resources and prompts |
|---|---|---|---|
| `atlas-retrieval` | none | `search(query, k=5)`, `get_chunk(chunk_id)`, `answer_with_citations(question)` | `doc://{doc_id}` (full abstract); prompt `evidence_summary(topic)` |
| `atlas-notes` | none (`NOTES_DB_URL` optional) | ★`save_note(title, body, tags?, source_chunk_ids?)`, `list_notes(tag?, limit=20)`, `get_note(id)`, `search_notes(query)` | `note://{id}` |
| `atlas-slack` | `SLACK_BOT_TOKEN` | `list_channels()`, `read_thread(channel, thread_ts, limit=50)`, ★`post_message(channel, text, thread_ts?)` | none |
| `atlas-email` (disabled by default) | `EMAIL_USER`, `EMAIL_APP_PASSWORD` | `search_inbox(query, limit=10)`, `read_email(uid)`, `draft_email(to, subject, body)`, ★`send_draft(draft_id)` | none |

Rules that apply to every server:
- **Credentials:** each server process gets only the environment variables listed in its
  `env_from`.
- **Slack:** it posts only to the channels in `configs/mcp/slack.yaml`, and `dry_run: true`
  there turns posting off.
- **Email:** it sends only to the domains on its allow-list.

### Built-in agent tools

| Tool | Arguments |
|---|---|
| `search_corpus` | `query` (string), `k` (1–20, default 5) |
| `get_document` | `doc_id` (e.g. `pmid-21645374`) |
| `calculate` | `expression` (up to 200 chars of arithmetic), run in a sandbox |
| `send_message` | `channel`, `text` (up to 3000 chars). A placeholder: posting works through `atlas-slack__post_message` (MCP) |

### Roles

Defined in `configs/safety/permissions.yaml`:

| Role | Allowed tools |
|---|---|
| `reader` | `search_corpus`, `get_document`, `atlas-retrieval__*` |
| `analyst` | `reader`'s tools, plus `calculate`, `atlas-notes__*` and `atlas-slack__read_thread` |
| `publisher` | `analyst`'s tools, plus Slack posting, `atlas-email__*` and `send_message` |

Rate limit: `atlas-slack__post_message` is limited to 5 per hour. Every side-effect call goes
through the approval gate, and every MCP call is logged to `data/audit/mcp.jsonl`.

---

## 8. Databases and storage

### 8.1 Overview

| Store | Location (default) | Override | Written by |
|---|---|---|---|
| Corpus, chunks, indexes | `data/processed/` | config `retrieval.store` | `atlas ingest`, `atlas index build` |
| Vector DB: FAISS | `data/processed/index_faiss_<chunker>/` | `configs/rag.yaml` | `atlas index build` |
| Vector DB: Milvus | collection `atlas_chunks` at `MILVUS_URI` | `configs/default.yaml` | `scripts/migrate_index.py` |
| Vector DB: pgvector | table `chunks` at localhost:5433 | config `retrieval.store` | Stage 4 bake-off |
| Agent memory | `data/agent_checkpoints.db` (SQLite) | `AGENT_CHECKPOINT_DB_URL` (Postgres) | `/v1/agent`, `atlas agent` |
| Notes | `data/notes.db` (SQLite) | `NOTES_DB_URL` | the `atlas-notes` MCP server |
| Canary rollouts | `data/canary.db` (SQLite) | `CANARY_DB_URL` | `atlas release canary` |
| Cache, rate limits, ingest queue | Redis | `REDIS_URL` | the API and workers |
| Experiments | MLflow (Postgres backend, artifacts in `deploy/mlartifacts/`) | `MLFLOW_TRACKING_URI` | every `atlas eval` / `finetune` run |
| Logs (JSON lines) | `data/audit/*.jsonl`, `data/feedback.jsonl`, `data/production_sample.jsonl` | `ATLAS_AUDIT_PATH` | see [8.5](#85-json-lines-logs) |
| Eval test split | `data/eval/pubmedqa_test.jsonl` | none | read-only, frozen |

### 8.2 Vector store schemas

Every store holds the same chunk record: `chunk_id` (e.g. `pmid-21645374::0`), `doc_id`
(`pmid-21645374`), `text`, `metadata` and a 384-dimension embedding from all-MiniLM-L6-v2.

**Milvus** collection `atlas_chunks` (cosine metric, strong consistency):

| Field | Type |
|---|---|
| `chunk_id` | VARCHAR(512), primary key |
| `doc_id` | VARCHAR(512) |
| `text` | VARCHAR(65535) |
| `metadata` | JSON |
| `embedding` | FLOAT_VECTOR(384), indexed |

**pgvector** table `chunks`:

```sql
CREATE TABLE chunks (chunk_id text PRIMARY KEY, doc_id text, text text,
                     metadata jsonb, embedding vector(384));
CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
```

**FAISS and BM25.** These are files in `data/processed/`:
- `index_faiss_fixed/`: the vectors and the chunk id mapping.
- `bm25_fixed.pkl`: the keyword index.
- `chunks_fixed.jsonl`: one chunk per line.
- `corpus.jsonl`: one abstract per line, as `{doc_id, text, ...}`.

### 8.3 SQL databases

**Notes** (`data/notes.db`, table `notes`):

```sql
CREATE TABLE notes (
  id VARCHAR(36) PRIMARY KEY,          -- uuid4
  title VARCHAR(300) NOT NULL,
  body TEXT NOT NULL,
  tags JSON NOT NULL,                   -- ["vitamin-d", ...]
  source_chunk_ids JSON NOT NULL,       -- ["pmid-123::0", ...]
  created_at DATETIME NOT NULL,
  author VARCHAR(100) NOT NULL
);
```

**Agent checkpoints** (`data/agent_checkpoints.db`). This is LangGraph's SqliteSaver format,
managed by the library; don't edit it by hand. Delete the file to clear all conversation memory.

```sql
CREATE TABLE checkpoints (thread_id TEXT, checkpoint_ns TEXT DEFAULT '', checkpoint_id TEXT,
  parent_checkpoint_id TEXT, type TEXT, checkpoint BLOB, metadata BLOB,
  PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id));
CREATE TABLE writes (thread_id TEXT, checkpoint_ns TEXT DEFAULT '', checkpoint_id TEXT,
  task_id TEXT, task_path TEXT DEFAULT '', idx INTEGER, channel TEXT, type TEXT, value BLOB,
  PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx));
```

**Canary state** (`data/canary.db`, table `canary_state`):

| Column | Type | Content |
|---|---|---|
| `rollout_id` | VARCHAR(100), primary key | e.g. `default` |
| `state` | TEXT | JSON: `{rollout_id, step_index, status, reason, weight, history}`, where `status` is `running`, `promoted`, `rolled_back` or `aborted` |

### 8.4 Redis keys

| Key | Type | Purpose |
|---|---|---|
| `ingest:docs` | stream, consumer group `workers` | Documents waiting to be indexed (`{"doc": json}`) |
| `ingest:attempts` | hash | Retry count per message. After 3 attempts the message moves to the dead letters |
| `ingest:dead` | stream | Dead letters. Replay them with `replay_dead()` |
| `cache:<variant>:<prompt_hash>:<config_hash>:q:<sha>` | hash `{vec, answer}` | Semantic answer cache entries (24 h TTL) |
| `cache:<…>:index`, `cache:<…>:version` | sorted set, int | The cache's entry list and invalidation version |
| `rl:<role>:<tool>` | hash `{tokens, ts}` | Token-bucket rate limits |

### 8.5 JSON lines logs

| File | One line per | Fields |
|---|---|---|
| `data/audit/mcp.jsonl` | MCP tool call | `time, tool, server, args_hash, approved, approver, result_status, duration_s`. The arguments are hashed, never stored |
| `data/audit/slack.jsonl` | Slack post or dry run | `time, channel, chars, ts` |
| `data/audit/email.jsonl` | Email sent | Recipient count, no body |
| `data/feedback.jsonl` | 👍 or 👎 | `time, request_id, score, comment` |
| `data/production_sample.jsonl` | About 2% of `/v1/ask` traffic | The PII-redacted question and answer, used by `atlas report drift` and `atlas report production` |
| `data/drafts/` | Email draft | The draft waiting for `send_draft` |

---

## 9. Configuration and environment variables

The pipeline is configured by a YAML file under `configs/`, chosen with `ATLAS_CONFIG` for the
services or `--config` for the CLI. Any value can be overridden on the CLI, e.g.
`--set retrieval.store.type=faiss`.

| Config | Use |
|---|---|
| `configs/rag.yaml` | Local FAISS, no Docker. **The easiest one to start with** |
| `configs/default.yaml` | Milvus with hybrid search and reranking (the production setup) |
| `configs/variants/*.yaml` | The eval variants V0–V5 |

| Variable | Default | Used by |
|---|---|---|
| `ATLAS_CONFIG` | `configs/default.yaml` | API |
| `OLLAMA_URL` / `OLLAMA_MODEL` | `http://localhost:11434` / `llama3.2:3b` | the LLM |
| `JUDGE_MODEL` | `llama3.2:3b` | the eval judge |
| `MILVUS_URI` | `http://localhost:19530` | the Milvus configs |
| `EMBED_URL`, `RERANK_URL` | unset (models load in-process) | API: use the remote model services |
| `EMBED_MODEL`, `EMBED_BATCH_SIZE`, `RERANK_MODEL` | MiniLM models, 64 | the embed and rerank services |
| `EMBED_CACHE_DIR` | unset (no disk cache) | the embed service's optional embedding cache |
| `REDIS_URL` | unset | API cache, ingest queue, rate limits |
| `CACHE_THRESHOLD` | `0.95` | the semantic cache |
| `ATLAS_ADMIN_KEY` | unset | admin endpoints and the canary CLI |
| `FEEDBACK_SAMPLE_RATE` | `0.02` | production sampling |
| `AGENT_CHECKPOINT_DB_URL` | unset (SQLite) | agent memory in Postgres |
| `NOTES_DB_URL` | `sqlite:///data/notes.db` | the notes server |
| `CANARY_DB_URL`, `GATEWAY_URL`, `PROMETHEUS_URL` | SQLite, `:8080`, `:9090` | `atlas release canary` |
| `GATEWAY_CONFIG`, `VLLM_0_URL`, `VLLM_1_URL` | `configs/gateway.yaml` | the gateway |
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | experiment tracking |
| `ATLAS_AUDIT_PATH` | `data/audit/mcp.jsonl` | the audit log |

---

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| `An Application Control policy has blocked this file … shm.dll` | Run the command in PowerShell, not Git Bash |
| The chat page dot is red, "not ready (is Ollama running?)" | Start `ollama serve` and check `ollama list` shows `llama3.2:3b` |
| The API fails at start-up connecting to `localhost:19530` | You're on the Milvus config: set `$env:ATLAS_CONFIG = "configs/rag.yaml"`, or start Milvus |
| `warning: Failed to uninstall package … missing RECORD file` | Delete the leftover `.venv\Lib\site-packages\<package>-<version>.dist-info` folder it names, then run `uv sync --all-extras` |
| `warning: Failed to hardlink files` | Harmless (the uv cache and the project are on different drives). To hide it: `$env:UV_LINK_MODE = "copy"` |
| `ModuleNotFoundError: torch` or `sentence_transformers` | You ran plain `uv sync`; run `uv sync --all-extras` |
| "I can't help with that request." (`refused: off_topic`) | Ask a biomedical research question; greetings are refused |
| "I couldn't support that answer with the retrieved evidence." | The verifier rejected the draft. Rephrase, or use a larger model |
| `milvus-load` fails with `channel not available` (503), and the Milvus log shows `Failed to open local file 'files/json_stats/...'` | A Milvus 2.6 local-storage bug after a restart. `deploy/milvus/user.yaml` turns JSON stats off; restart Milvus: `docker compose -f deploy/compose.full.yml --profile milvus restart milvus` |
| `make docker`: `/v1/ask` returns 500, and the API log shows `ReadTimeout` | Ollama is running on the CPU in Docker. Use a GPU ([5.2](#52-the-full-stack-in-docker)) or the native Ollama |
| Each command is slow to start | The embedding and reranking models load on every CLI call. Keep the API running and use the chat page instead |
