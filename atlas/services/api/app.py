"""The Atlas API: RAG answers, the agent with approvals, streaming, health and metrics.

    uv run atlas serve api --port 8000

Endpoints (every parameter, with examples: docs/USER_GUIDE.md; interactive: GET /docs):
    GET  /                  the chat page (static/chat.html) - ask questions in the browser
    POST /v1/ask            {question, variant?}       -> AtlasAnswer + request_id
    POST /v1/ask/stream     {question}                 -> SSE: data: <token> ... data: [DONE]
    POST /v1/agent          {input, thread_id}         -> answer, or {interrupted, pending_action}
    POST /v1/agent/resume   {thread_id, approved, edited_args?} -> the final answer
    GET  /healthz /readyz /metrics

Config from env (12-factor): ATLAS_CONFIG (configs/default.yaml), plus whatever the config
interpolates (OLLAMA_URL, MILVUS_URI, ...), EMBED_URL / RERANK_URL for the remote model
services, REDIS_URL. Heavy objects (retriever, models, agent graph) are built once at
start-up; tests pass an ApiDeps instead.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import hmac
import json
import uuid
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import Response  # module level: FastAPI resolves handler annotations by name
from pydantic import BaseModel, Field

from atlas.services.common import ServiceMetrics, add_ops_routes, env

REFUSAL = "I can't help with that request."
# The chat page at GET / (one self-contained HTML file, shipped inside the package).
CHAT_PAGE = Path(__file__).with_name("static") / "chat.html"


@dataclass
class ApiDeps:
    """What the endpoints call. Every part is replaceable in tests."""

    ask: Callable[[str], dict[str, Any]]  # question -> AtlasAnswer-shaped dict
    stream: Callable[[str], Iterator[str]] | None = None  # question -> tokens
    graph: Any = None  # the agent graph (with a checkpointer and an InterruptGate)
    input_guard: Any = None  # Stage 9 InputGuard
    checks: dict[str, Callable[[], bool]] = field(default_factory=dict)  # readiness checks
    enqueue: Callable[[list[dict[str, Any]]], int] | None = None  # ingestion queue (Redis)
    cache: Any = None  # SemanticCache for /v1/ask (Redis); None = off
    # Prompt A/B (Stage 13): prompt_ab = {id, a, b, split}; ask_with_prompt(question, "id@ver").
    prompt_ab: dict[str, Any] | None = None
    ask_with_prompt: Callable[[str, str], dict[str, Any]] | None = None
    model_info: Callable[[], str | None] | None = None  # which model answered (fallback chain)


class AskRequest(BaseModel):
    """A question for the RAG pipeline."""

    question: str = Field(min_length=1, max_length=4000, description="The question (1-4000 chars).")
    variant: str | None = Field(
        default=None, description="Optional label for the client's experiment; not used to route."
    )


class AgentRequest(BaseModel):
    """A message for the agent on a thread."""

    input: str = Field(min_length=1, max_length=4000, description="Your message (1-4000 chars).")
    thread_id: str = Field(
        default_factory=lambda: uuid.uuid4().hex,
        description="Conversation id. Reuse it to keep memory; omit for a new conversation.",
    )


class IngestDoc(BaseModel):
    """One document to ingest."""

    doc_id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    """Documents for the ingestion queue."""

    documents: list[IngestDoc] = Field(min_length=1, max_length=10_000)


class FeedbackRequest(BaseModel):
    """Thumbs up (1) or down (-1) on an answer."""

    request_id: str = Field(min_length=1, description="The request_id from /v1/ask.")
    score: int = Field(ge=-1, le=1, description="1 = thumbs up, -1 = thumbs down, 0 = neutral.")
    comment: str = Field(default="", max_length=2000, description="Optional free text.")
    run_id: str | None = Field(
        default=None, description="Optional LangSmith run id; the feedback is attached there too."
    )


class PromptABRequest(BaseModel):
    """Admin: the share of requests that get prompt version b (Stage 13)."""

    split: float = Field(ge=0.0, le=1.0)


class ResumeRequest(BaseModel):
    """A human decision on the pending action."""

    thread_id: str = Field(description="The thread whose action is pending.")
    approved: bool = Field(description="true runs the action, false skips it.")
    edited_args: dict[str, Any] | None = Field(
        default=None, description="Optional replacement arguments (only used when approved)."
    )


def _answer_dict(ans: Any) -> dict[str, Any]:
    """A RagAnswer (or a dict) as an AtlasAnswer-shaped dict."""
    if isinstance(ans, dict):
        return ans
    if getattr(ans, "structured", None) is not None:
        return ans.structured.model_dump()
    return {
        "answer": ans.answer_text,
        "decision": ans.decision or "insufficient",
        "confidence": None,
        "cited_chunk_ids": list(ans.cited_ids),
    }


def _http_ok(url: str) -> Callable[[], bool]:
    """A readiness check: GET url answers 2xx within 2 s."""

    def check() -> bool:
        import httpx

        return httpx.get(url, timeout=2.0).is_success

    return check


def deps_from_env() -> ApiDeps:
    """Build everything from ATLAS_CONFIG and the environment (done once, at start-up)."""
    from atlas.agents.factory import build_deps
    from atlas.agents.graph import build_agent_graph
    from atlas.agents.memory import InterruptGate, build_checkpointer
    from atlas.config import load_config
    from atlas.rag.pipeline import build_rag
    from atlas.retrieve.pipeline import build_retriever

    cfg = load_config(env("ATLAS_CONFIG", "configs/default.yaml") or "configs/default.yaml")
    retriever = build_retriever(cfg)
    agent = build_deps(cfg, gate=InterruptGate())
    agent.retriever = retriever
    rag = build_rag(cfg, retriever=retriever, llm=agent.llm)
    ab_rags: dict[str, Any] = {}
    if cfg.prompt_ab:  # one pipeline per prompt version; each is traced with its prompt_id
        for version in (cfg.prompt_ab["a"], cfg.prompt_ab["b"]):
            ref = f"{cfg.prompt_ab['id']}@{version}"
            ab_cfg = cfg.model_copy(update={"prompt_id": ref})
            ab_rags[ref] = build_rag(ab_cfg, retriever=retriever, llm=agent.llm)

    def stream(question: str) -> Iterator[str]:
        from atlas.agents.nodes.answer import format_context
        from atlas.agents.nodes.retrieval import _hit_dict
        from atlas.agents.nodes.router import prompt_messages

        docs = [
            _hit_dict(h) for h in retriever.retrieve(question, (cfg.retrieval or {}).get("k", 5))
        ]
        msgs = prompt_messages(cfg.prompt_id, context=format_context(docs), question=question)
        yield from agent.llm.stream(msgs)

    checks: dict[str, Callable[[], bool]] = {
        "llm": _http_ok(
            cfg.llm.base_url.rstrip("/")
            + ("/api/tags" if cfg.llm.backend == "ollama" else "/models")
        )
    }
    if env("REDIS_URL"):
        import redis

        from atlas.ingest.queue import enqueue_documents

        client = redis.Redis.from_url(env("REDIS_URL") or "")
        checks["redis"] = lambda: bool(client.ping())
        enqueue = lambda docs: enqueue_documents(client, docs)  # noqa: E731
        from atlas.cache.semantic import SemanticCache
        from atlas.prompts import load_prompt
        from atlas.retrieve.pipeline import DEFAULT_EMBED, _make_embedder

        embed_model = (cfg.retrieval or {}).get("embed", {}).get("model", DEFAULT_EMBED)
        cache = SemanticCache(
            client,
            _make_embedder(embed_model),
            variant=cfg.variant or "default",
            prompt_hash=load_prompt(cfg.prompt_id).hash,
            retrieval_cfg=cfg.retrieval,
            threshold=float(env("CACHE_THRESHOLD", "0.95") or 0.95),
        )
    else:
        enqueue, cache = None, None
    store = (cfg.retrieval or {}).get("store", {})
    if store.get("type") == "milvus":
        checks["vector_store"] = _http_ok(store["uri"].replace(":19530", ":9091") + "/healthz")
    return ApiDeps(
        ask=lambda q: _answer_dict(rag(q)),
        stream=stream,
        graph=build_agent_graph(agent, checkpointer=build_checkpointer()),
        input_guard=agent.input_guard,
        checks=checks,
        enqueue=enqueue,
        cache=cache,
        prompt_ab=cfg.prompt_ab or None,
        model_info=lambda: (
            getattr(agent.llm, "last_model", None) or getattr(agent.llm, "model", None)
        ),
        ask_with_prompt=(lambda q, ref: _answer_dict(ab_rags[ref](q))) if ab_rags else None,
    )


def create_app(deps: ApiDeps | None = None) -> Any:
    """The FastAPI app (deps built from env at start-up when not given)."""
    from fastapi import FastAPI, Header, HTTPException
    from fastapi.responses import StreamingResponse

    state: dict[str, Any] = {"deps": deps}
    # /readyz reads this dict on every request, so checks added at start-up are included.
    checks: dict[str, Callable[[], bool]] = {"deps": lambda: state["deps"] is not None}
    checks.update(deps.checks if deps else {})

    @asynccontextmanager
    async def lifespan(app: Any) -> Any:
        if state["deps"] is None:
            state["deps"] = deps_from_env()
            checks.update(state["deps"].checks)
        yield

    app = FastAPI(
        title="atlas-api",
        description="Atlas RAG and agent API. Chat page: GET /. Guide: docs/USER_GUIDE.md.",
        lifespan=lifespan,
    )
    metrics = ServiceMetrics("api")

    @app.get("/", include_in_schema=False)
    def chat_page() -> Any:
        """The browser chat page (a static file that calls the endpoints below)."""
        from fastapi.responses import HTMLResponse

        return HTMLResponse(CHAT_PAGE.read_text(encoding="utf-8"))

    guard_hits = metrics.counter("atlas_guard_triggers_total", "Guard triggers.", ["reason"])
    tokens = metrics.counter("atlas_tokens_total", "Tokens used.", ["kind"])
    interrupts = metrics.counter("atlas_agent_interrupts_total", "Approvals requested.", ["tool"])
    add_ops_routes(app, metrics, checks)

    def guarded(question: str) -> tuple[str, dict[str, Any] | None]:
        """(question to use, refusal or None) after the input guard."""
        guard = state["deps"].input_guard
        if guard is None:
            return question, None
        result = guard.check(question)
        for reason in result.reasons:
            guard_hits.labels(reason).inc()
        if not result.allowed:
            return question, {
                "answer": REFUSAL,
                "decision": "insufficient",
                "confidence": 0.0,
                "cited_chunk_ids": [],
                "refused": True,
                "reasons": result.reasons,
            }
        return result.redacted_text or question, None

    cache_lookups = metrics.counter("atlas_cache_lookups_total", "Semantic cache.", ["result"])
    prompt_ab = metrics.counter("atlas_prompt_ab_total", "Prompt A/B assignments.", ["prompt"])
    tool_calls = metrics.counter("atlas_tool_calls_total", "Agent tool calls.", ["tool", "status"])
    feedback_total = metrics.counter("atlas_feedback_total", "User feedback.", ["score"])
    from prometheus_client import Histogram

    approval_wait = Histogram(
        "atlas_approval_wait_seconds",
        "Time from approval request to decision.",
        registry=metrics.registry,
    )
    pending_since: dict[str, float] = {}  # thread -> when its approval was requested
    from atlas.observability.feedback import ProductionSampler, record_feedback

    sampler = ProductionSampler(float(env("FEEDBACK_SAMPLE_RATE", "0.02") or 0.02))

    @app.post("/v1/ask")
    def ask(req: AskRequest, response: Response) -> dict[str, Any]:
        request_id = uuid.uuid4().hex
        question, refusal = guarded(req.question)
        if refusal:
            return {**refusal, "request_id": request_id}
        cache = state["deps"].cache
        if cache is not None:
            hit = cache.lookup(question)
            cache_lookups.labels("hit" if hit else "miss").inc()
            response.headers["x-atlas-cache"] = "hit" if hit else "miss"
            if hit:
                return {**hit, "request_id": request_id}
        deps = state["deps"]
        if deps.prompt_ab and deps.ask_with_prompt is not None:
            from atlas.prompts import ab_choice

            ref = ab_choice(deps.prompt_ab, request_id)  # same id -> same version, every time
            prompt_ab.labels(ref).inc()
            answer = dict(deps.ask_with_prompt(question, ref))
            answer["prompt_version"] = ref
        else:
            answer = dict(deps.ask(question))
        if cache is not None:  # only verified, informative answers are stored (see store())
            cache.store(question, answer, verified=not answer.get("refused"))
        for kind in ("prompt_tokens", "completion_tokens"):
            if answer.get(kind):
                tokens.labels(kind).inc(answer[kind])
        sampler.maybe_record(request_id, question, answer)  # ~2%, PII redacted
        info = deps.model_info() if deps.model_info else None
        if info:
            response.headers["x-atlas-model"] = info
        return {**answer, "request_id": request_id}

    @app.post("/v1/ask/stream")
    def ask_stream(req: AskRequest) -> Any:
        question, refusal = guarded(req.question)
        stream = state["deps"].stream

        def events() -> Iterator[str]:
            if refusal:
                yield f"data: {json.dumps(REFUSAL)}\n\n"
            else:
                source = (
                    stream(question) if stream else iter([state["deps"].ask(question)["answer"]])
                )
                for token in source:
                    yield f"data: {json.dumps(token)}\n\n"  # JSON keeps newlines in tokens safe
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    def _agent_reply(out: dict[str, Any], thread_id: str) -> dict[str, Any]:
        import time

        for step in out.get("tool_steps") or []:
            status = (
                "denied"
                if step.get("approved") is False
                else ("error" if step.get("error") else "ok")
            )
            tool_calls.labels(step.get("name", "?"), status).inc()
        if "__interrupt__" in out:
            pending_since[thread_id] = time.monotonic()
            pending = out["__interrupt__"][0].value
            interrupts.labels(pending.get("tool", "?")).inc()
            return {"interrupted": True, "thread_id": thread_id, "pending_action": pending}
        from atlas.safety.permissions import dry_run_enabled

        return {
            "interrupted": False,
            "thread_id": thread_id,
            "dry_run": dry_run_enabled(),  # side effects were only described, not done
            "answer": out.get("answer"),
            "path": out.get("path", []),
            "tool_steps": out.get("tool_steps", []),
        }

    @app.post("/v1/agent")
    def agent(req: AgentRequest) -> dict[str, Any]:
        from atlas.agents.graph import run_agent

        graph = state["deps"].graph
        if graph is None:
            raise HTTPException(503, "agent not configured")
        _, refusal = guarded(req.input)
        if refusal:
            return {"interrupted": False, "thread_id": req.thread_id, "answer": refusal}
        cfg = {"configurable": {"thread_id": req.thread_id}}
        return _agent_reply(run_agent(graph, req.input, cfg), req.thread_id)

    @app.post("/v1/ingest", status_code=202)
    def ingest(req: IngestRequest, x_api_key: str | None = Header(default=None)) -> dict[str, Any]:
        """Admin only (X-API-Key must equal ATLAS_ADMIN_KEY): queue documents for the workers."""
        expected = env("ATLAS_ADMIN_KEY")
        if not expected:
            raise HTTPException(503, "ingestion disabled: ATLAS_ADMIN_KEY is not set")
        if not x_api_key or not hmac.compare_digest(x_api_key, expected):
            raise HTTPException(401, "invalid or missing X-API-Key")
        if state["deps"].enqueue is None:
            raise HTTPException(503, "ingestion queue not configured (REDIS_URL)")
        queued = state["deps"].enqueue([d.model_dump() for d in req.documents])
        return {"queued": queued}

    @app.post("/admin/prompt-ab")
    def set_prompt_ab(req: PromptABRequest, x_api_key: str | None = Header(default=None)) -> dict:
        """Canary for a prompt version: the share of requests that get version b."""
        expected = env("ATLAS_ADMIN_KEY")
        if not expected or not x_api_key or not hmac.compare_digest(x_api_key, expected):
            raise HTTPException(401, "invalid or missing X-API-Key")
        deps = state["deps"]
        if not deps.prompt_ab:
            raise HTTPException(409, "no prompt_ab configured")
        deps.prompt_ab = {**deps.prompt_ab, "split": req.split}
        return {"ok": True, "prompt_ab": deps.prompt_ab}

    @app.post("/v1/feedback")
    def feedback(req: FeedbackRequest) -> dict[str, Any]:
        """Thumbs up/down: data/feedback.jsonl, a metric, and LangSmith when run_id is given."""
        feedback_total.labels(str(req.score)).inc()
        entry = record_feedback(req.request_id, req.score, req.comment, req.run_id)
        return {"recorded": True, "time": entry["time"]}

    @app.post("/v1/agent/resume")
    def resume(req: ResumeRequest) -> dict[str, Any]:
        from langgraph.types import Command

        graph = state["deps"].graph
        cfg = {"configurable": {"thread_id": req.thread_id}}
        if graph is None or not graph.get_state(cfg).next:
            raise HTTPException(409, f"thread {req.thread_id!r} has no pending action")
        decision = {"approved": req.approved, "edited_args": req.edited_args}
        import time

        if req.thread_id in pending_since:
            approval_wait.observe(time.monotonic() - pending_since.pop(req.thread_id))
        return _agent_reply(graph.invoke(Command(resume=decision), cfg), req.thread_id)

    return app
