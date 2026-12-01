# Atlas — rules for every change
- Python 3.11, uv for dependencies (`uv add <pkg>`), package code in `atlas/`, tests in `tests/` mirroring `atlas/`.
- Every new public function/class gets type hints and a one-line docstring.
- Heavy libraries (torch, transformers, vllm, faiss, chromadb, pymilvus, weaviate, pinecone, ragas, deepeval, trulens) are imported lazily inside functions/constructors, so `import atlas` stays fast.
- Config comes from YAML via `atlas.config.load_config`; never hard-code model names, URLs or keys. Secrets come from `.env`.
- Tests: pytest. Default tests are fast, offline unit tests. Mark anything else:
  `@pytest.mark.integration` (needs Docker services), `@pytest.mark.gpu` (needs a GPU),
  `@pytest.mark.network` (needs internet/API keys), `@pytest.mark.slow` (downloads small models, >10 s).
- Unit tests never call real LLMs or the network: use `FakeLLM`, respx/httpx mocks, tiny fixtures in `tests/fixtures/`.
- The eval test split in `data/eval/` is read-only. Never train on it, never edit it.
- Every experiment run logs to MLflow through `atlas.tracking.start_run`.
- Keep changes scoped to the commit described. Don't refactor unrelated code.
- After changes, run `make lint` and `make test` and fix failures before finishing.
- Any tool or MCP call with side effects (sending messages, emails, writing notes) must go through atlas.safety.approval.ApprovalGate. No exceptions, including in tests (tests use an auto-approve or auto-deny gate explicitly).
- Never put real tokens in tests or fixtures; Slack and email tests use mocks unless marked network.
- Every tool has a Pydantic argument model; tool arguments from the LLM are validated before execution.
- MCP servers get credentials per server: each stdio server receives only the env vars listed in its `env_from` in configs/mcp/servers.yaml (plus PATH and the like). Never pass one server's tokens to another, and never log raw tool arguments (the audit log stores a hash).
- Every service reads config from env vars (12-factor); no config baked into images.
- Every service exposes GET /healthz (liveness) and GET /readyz (readiness) and Prometheus metrics at /metrics.
- Kubernetes manifests live in deploy/k8s (Helm chart in deploy/helm/atlas); test locally on kind before any real cluster.
- Never commit secrets to manifests; use Kubernetes Secrets created from .env by a script.
