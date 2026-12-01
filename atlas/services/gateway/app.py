"""LLM gateway: one OpenAI-compatible endpoint in front of several model servers.

    uv run atlas serve gateway --port 8080       # GATEWAY_CONFIG=configs/gateway.yaml

Upstreams (from the config): {name, base_url, models, tier: gpu|cpu, weight, model_map?}.
model_map renames a model for one upstream (Ollama calls "base" llama3.2:3b).

Routing for POST /v1/chat/completions {model, ...}:
    1. Candidates: healthy GPU upstreams that serve the model, picked by smooth weighted
       round-robin (weights 2:1 -> A A B A A B ...).
    2. On a 5xx or a timeout, retry once on another candidate.
    3. No healthy GPU upstream for the model -> the CPU tier (Ollama), with the response
       header x-atlas-fallback: true.
    4. No upstream at all serves the model -> 404.
Health: GET <base_url>/models every HEALTH_INTERVAL_S (5 s) in the background; a failure marks
the upstream unhealthy until a check passes again. Streaming (SSE) bodies pass through
unchanged. Metrics per upstream: requests, errors, latency, fallbacks.

A small hand-written proxy (LiteLLM's proxy can do this too) keeps the routing rules visible
and testable.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import asyncio
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from fastapi import Header, Request  # module level: FastAPI resolves handler annotations
from pydantic import BaseModel, Field

from atlas.services.common import ServiceMetrics, add_ops_routes, env

RETRYABLE = {500, 502, 503, 504}
_SSL: Any = None  # one TLS context for every client: building one costs ~0.1 s


def _ssl_context() -> Any:
    global _SSL
    if _SSL is None:
        import ssl

        _SSL = ssl.create_default_context()
    return _SSL


@dataclass
class Upstream:
    """One model server."""

    name: str
    base_url: str  # ends with /v1
    models: list[str]
    tier: str = "gpu"
    weight: int = 1
    model_map: dict[str, str] = field(default_factory=dict)
    healthy: bool = True
    current: int = 0  # smooth weighted round-robin state


class Router:
    """Picks upstreams: smooth weighted round-robin over healthy GPU ones, CPU as fallback."""

    def __init__(self, upstreams: list[Upstream]) -> None:
        self.upstreams = upstreams
        self._lock = threading.Lock()

    def serves(self, model: str) -> bool:
        """Does any upstream (healthy or not) serve this model?"""
        return any(model in u.models for u in self.upstreams)

    def pick(self, model: str, exclude: set[str] = frozenset()) -> tuple[Upstream | None, bool]:  # type: ignore[assignment]
        """(upstream, is_fallback). Smooth WRR (nginx's algorithm): each pick adds every
        candidate's weight to its counter, takes the largest, and subtracts the total from it."""
        with self._lock:
            for tier, fallback in (("gpu", False), ("cpu", True)):
                cands = [
                    u
                    for u in self.upstreams
                    if u.tier == tier and u.healthy and model in u.models and u.name not in exclude
                ]
                if cands:
                    total = sum(u.weight for u in cands)
                    for u in cands:
                        u.current += u.weight
                    best = max(cands, key=lambda u: u.current)
                    best.current -= total
                    return best, fallback
        return None, False

    def check_health(self, client: Any = None, timeout_s: float = 2.0) -> dict[str, bool]:
        """GET <base_url>/models on every upstream; returns and stores name -> healthy."""
        import httpx

        http = client or httpx.Client(timeout=timeout_s)
        for u in self.upstreams:
            try:
                u.healthy = http.get(f"{u.base_url}/models").is_success
            except httpx.HTTPError:
                u.healthy = False
        return {u.name: u.healthy for u in self.upstreams}


class CanaryRequest(BaseModel):
    """Admin: the canary split for one model alias (Stage 13)."""

    model: str  # the alias clients request
    stable: str
    canary: str
    weight: float = Field(ge=0.0, le=1.0)


def load_upstreams(path: str | Path) -> list[Upstream]:
    """Upstreams from the gateway YAML (${VAR:-default} values come from the environment)."""
    from atlas.config import interpolate_env

    data = interpolate_env(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    return [Upstream(**u) for u in data["upstreams"]]


def create_app(router: Router | None = None, health_interval_s: float | None = None) -> Any:
    """The gateway app. Health checks run in the background unless health_interval_s is 0."""
    import httpx
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse, Response, StreamingResponse
    from starlette.background import BackgroundTask

    if router is None:
        router = Router(load_upstreams(env("GATEWAY_CONFIG", "configs/gateway.yaml") or ""))
    interval = (
        float(env("HEALTH_INTERVAL_S", "5") or 5)
        if health_interval_s is None
        else health_interval_s
    )
    timeout = float(env("UPSTREAM_TIMEOUT_S", "120") or 120)

    @asynccontextmanager
    async def lifespan(app: Any) -> Any:
        task = None
        if interval > 0:

            async def loop() -> None:
                while True:
                    await asyncio.to_thread(router.check_health)
                    await asyncio.sleep(interval)

            task = asyncio.create_task(loop())
        yield
        if task:
            task.cancel()

    app = FastAPI(title="atlas-gateway", lifespan=lifespan)
    app.state.router = router
    metrics = ServiceMetrics("gateway")
    up_requests = metrics.counter(
        "atlas_gateway_upstream_requests_total", "Upstream calls.", ["upstream", "status"]
    )
    up_errors = metrics.counter(
        "atlas_gateway_upstream_errors_total", "5xx/timeouts.", ["upstream"]
    )
    fallbacks = metrics.counter("atlas_gateway_fallback_total", "CPU-tier fallbacks.", ["model"])
    from prometheus_client import Histogram

    up_latency = Histogram(
        "atlas_gateway_upstream_latency_seconds",
        "Upstream latency.",
        ["upstream"],
        registry=metrics.registry,
    )
    add_ops_routes(app, metrics, {"upstream": lambda: any(u.healthy for u in router.upstreams)})

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        names = sorted({m for u in router.upstreams for m in u.models})
        return {"object": "list", "data": [{"id": m, "object": "model"} for m in names]}

    # Canary aliases (Stage 13): {alias: {"stable": model, "canary": model, "weight": 0..1}}.
    # A request for the alias goes to the canary model with probability `weight`.
    canaries: dict[str, dict[str, Any]] = {}
    variant_requests = metrics.counter(
        "atlas_gateway_variant_requests_total",
        "Requests per canary variant.",
        ["alias", "variant", "status"],
    )

    @app.post("/admin/canary")
    def set_canary(req: CanaryRequest, x_api_key: str | None = Header(default=None)) -> dict:
        """Set the canary share for an alias (X-API-Key must equal ATLAS_ADMIN_KEY)."""
        import hmac

        expected = env("ATLAS_ADMIN_KEY")
        if not expected or not x_api_key or not hmac.compare_digest(x_api_key, expected):
            raise HTTPException(401, "invalid or missing X-API-Key")
        canaries[req.model] = req.model_dump()
        return {"ok": True, **canaries[req.model]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Any:
        import random

        body = await request.json()
        model = body.get("model", "")
        variant = None
        if model in canaries:  # weighted stable/canary split for this alias
            c = canaries[model]
            variant = "canary" if random.random() < c["weight"] else "stable"
            model = c[variant]
            body = {**body, "model": model}
        if not router.serves(model):
            raise HTTPException(404, f"no upstream serves model {model!r}; see GET /v1/models")
        tried: set[str] = set()
        client = httpx.AsyncClient(timeout=timeout, verify=_ssl_context())
        handed_off = False  # a streaming response closes the client when it's done
        try:
            for _attempt in range(2):  # the first try plus one retry elsewhere
                upstream, fallback = router.pick(model, tried)
                if upstream is None:
                    break
                tried.add(upstream.name)
                if fallback:
                    fallbacks.labels(model).inc()
                payload = {**body, "model": upstream.model_map.get(model, model)}
                url = f"{upstream.base_url}/chat/completions"
                start = time.perf_counter()
                try:
                    resp = await client.send(
                        client.build_request("POST", url, json=payload), stream=True
                    )
                except httpx.HTTPError:
                    up_errors.labels(upstream.name).inc()
                    up_requests.labels(upstream.name, "timeout").inc()
                    continue
                up_requests.labels(upstream.name, str(resp.status_code)).inc()
                up_latency.labels(upstream.name).observe(time.perf_counter() - start)
                if resp.status_code in RETRYABLE:
                    up_errors.labels(upstream.name).inc()
                    await resp.aclose()
                    continue
                headers = {
                    "x-atlas-upstream": upstream.name,
                    "x-atlas-fallback": "true" if fallback else "false",
                }
                if variant:
                    headers["x-atlas-variant"] = variant
                    variant_requests.labels(
                        body.get("model", ""), variant, str(resp.status_code)
                    ).inc()
                if body.get("stream"):  # pass the SSE bytes through as they arrive

                    async def close(r: Any = resp) -> None:
                        await r.aclose()
                        await client.aclose()

                    handed_off = True
                    return StreamingResponse(
                        resp.aiter_raw(),
                        status_code=resp.status_code,
                        media_type="text/event-stream",
                        headers=headers,
                        background=BackgroundTask(close),
                    )
                content = await resp.aread()
                await resp.aclose()
                media = resp.headers.get("content-type", "application/json")
                return Response(content, resp.status_code, headers, media_type=media)
        finally:
            if not handed_off:
                await client.aclose()
        error = {"error": f"all upstreams failed for {model!r}", "tried": sorted(tried)}
        return JSONResponse(error, status_code=503)

    return app
