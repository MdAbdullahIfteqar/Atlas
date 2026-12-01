"""What every Atlas service shares: env config, /healthz, /readyz and Prometheus /metrics.

    metrics = ServiceMetrics("embed")
    add_ops_routes(app, metrics, checks={"model": lambda: model_loaded})

/healthz  liveness: the process answers (never checks dependencies, so a slow database
          doesn't get the pod restarted).
/readyz   readiness: every check returns True, else 503 with the failing names (Kubernetes
          stops sending traffic until it's ready again).
/metrics  Prometheus text format. Each service has its own CollectorRegistry, so several app
          instances (as in tests) never clash over metric names.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)


def env(name: str, default: str | None = None) -> str | None:
    """A config value from the environment (12-factor: nothing baked into images)."""
    return os.environ.get(name, default)


class ServiceMetrics:
    """Request count and latency per endpoint, plus any extra counters a service registers."""

    def __init__(self, service: str) -> None:
        self.service = service
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "atlas_requests_total",
            "Requests handled.",
            ["service", "endpoint", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "atlas_request_latency_seconds",
            "Request latency.",
            ["service", "endpoint"],
            registry=self.registry,
        )

    def counter(self, name: str, doc: str, labels: list[str]) -> Counter:
        """Register another counter on this service's registry."""
        return Counter(name, doc, labels, registry=self.registry)

    def observe(self, endpoint: str, status: int, seconds: float) -> None:
        """Record one request."""
        self.requests.labels(self.service, endpoint, str(status)).inc()
        self.latency.labels(self.service, endpoint).observe(seconds)


def add_ops_routes(
    app: Any, metrics: ServiceMetrics, checks: dict[str, Callable[[], bool]] | None = None
) -> None:
    """/healthz, /readyz, /metrics, and a middleware timing every request."""
    from fastapi import Request, Response
    from fastapi.responses import JSONResponse

    @app.middleware("http")
    async def timing(request: Request, call_next: Any) -> Any:
        start = time.perf_counter()
        response = await call_next(request)
        if request.url.path not in ("/metrics", "/healthz", "/readyz"):
            metrics.observe(request.url.path, response.status_code, time.perf_counter() - start)
        return response

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> Any:
        results = {}
        for name, check in (checks or {}).items():
            try:
                results[name] = bool(check())
            except Exception:  # a failing check means not ready, not a 500
                results[name] = False
        ok = all(results.values())
        return JSONResponse({"ready": ok, "checks": results}, status_code=200 if ok else 503)

    # `-> Any`, not `-> Response`: with postponed annotations FastAPI resolves the return type
    # by name in this module, where Response is only a local import, so /openapi.json (and
    # /docs) failed with "not fully defined". response_class keeps the schema accurate.
    @app.get("/metrics", response_class=Response)
    def prometheus() -> Any:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)
