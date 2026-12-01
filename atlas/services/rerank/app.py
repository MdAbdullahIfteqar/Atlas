"""Reranker service: POST /rerank {query, passages, top_n} -> {results: [{index, score}]}.

    uv run atlas serve rerank --port 8002        # RERANK_MODEL from env

Scores are cross-encoder logits (higher = more relevant), sorted best first.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Any

from pydantic import BaseModel, Field

from atlas.services.common import ServiceMetrics, add_ops_routes, env

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RerankRequest(BaseModel):
    """A query and the passages to score."""

    query: str = Field(min_length=1)
    passages: list[str] = Field(max_length=1000)
    top_n: int = Field(default=5, ge=1, le=1000)


def create_app(scorer: Any = None) -> Any:
    """The app; scorer(query, passages) -> scores. Built from env at start-up when not given."""
    from fastapi import FastAPI

    state: dict[str, Any] = {"scorer": scorer}

    @asynccontextmanager
    async def lifespan(app: Any) -> Any:
        if state["scorer"] is None:
            from atlas.retrieve.rerank import CrossEncoderReranker

            ce = CrossEncoderReranker(
                model_name=env("RERANK_MODEL", DEFAULT_MODEL) or DEFAULT_MODEL
            )
            state["scorer"] = lambda q, ps: ce.model.predict(
                [(q, p) for p in ps], show_progress_bar=False
            )
        yield

    app = FastAPI(title="atlas-rerank", lifespan=lifespan)
    add_ops_routes(app, ServiceMetrics("rerank"), {"model": lambda: state["scorer"] is not None})

    @app.post("/rerank")
    def rerank(req: RerankRequest) -> dict[str, Any]:
        scores = (
            [float(s) for s in state["scorer"](req.query, req.passages)] if req.passages else []
        )
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[: req.top_n]
        return {"results": [{"index": i, "score": scores[i]} for i in order]}

    return app


class RemoteReranker:
    """Same interface as CrossEncoderReranker (rerank(query, hits, top_n), score), over HTTP."""

    def __init__(self, base_url: str, timeout_s: float = 30.0, client: Any = None) -> None:
        import httpx

        self._client = client or httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s)

    def _call(self, query: str, passages: list[str], top_n: int) -> list[dict[str, Any]]:
        resp = self._client.post(
            "/rerank", json={"query": query, "passages": passages, "top_n": max(top_n, 1)}
        )
        resp.raise_for_status()
        return resp.json()["results"]

    def score(self, query: str, texts: list[str]) -> list[float]:
        """A score per text, in the input order (used by the agent's grader)."""
        results = self._call(query, list(texts), len(texts))
        by_index = {r["index"]: r["score"] for r in results}
        return [by_index[i] for i in range(len(texts))]

    def rerank(self, query: str, hits: Any, top_n: int = 5) -> list[Any]:
        """Hits re-sorted by the service's scores; the first-stage score kept in metadata."""
        if not hits:
            return []
        results = self._call(query, [h.text for h in hits], top_n)
        return [
            replace(
                hits[r["index"]],
                score=float(r["score"]),
                metadata={**hits[r["index"]].metadata, "first_stage_score": hits[r["index"]].score},
            )
            for r in results
        ]
