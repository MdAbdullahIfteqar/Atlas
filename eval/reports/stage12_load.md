# Stage 12: load test and node-drain drill

| users | p50 (ms) | p95 (ms) | req/s | errors | cache hit | $ per 1k queries |
|---|---|---|---|---|---|---|
| 10 | 24000 | 29000 | 0.44 | 0.00% | – | 2.896 |
| 50 | 69000 | 97000 | 0.26 | 0.00% | – | 5.010 |
| 100 | – | – | 0.00 | – | – | – (no request completed) |

Cluster cost: $4.60/h (2 GPU x $2.0/h + 3 CPU x $0.2/h).

## Context

Single-machine run, not a cluster: the API (`atlas serve api`, one uvicorn process) on a laptop
with an RTX 5070 Laptop GPU, Ollama `llama3.2:3b`, Milvus standalone, local embed/rerank models,
no Redis (no semantic cache). 2 minutes per level (not 5), after one warm-up request (69 s,
loading models and the BM25 index). One warm request alone takes ~7 s. Ollama answers one
request at a time, so throughput is capped near 0.4-0.5 req/s and extra users only queue: at
100 users no request finished inside the 2-minute window. The $ per 1k column applies the cloud
cost model (configs/cost.yaml) to this throughput, so it overstates what a real GPU cluster with
vLLM batching would cost. The node-drain drill needs a Kubernetes cluster and was not run.
