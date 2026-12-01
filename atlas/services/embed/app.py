"""Embedding service: POST /embed {texts} -> {vectors, dim, model}.

    uv run atlas serve embed --port 8001     # env: EMBED_MODEL, EMBED_BATCH_SIZE, EMBED_CACHE_DIR

The model loads once at start-up (lifespan); requests are split into batches of
EMBED_BATCH_SIZE (64) so one huge request can't exhaust GPU memory.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from pydantic import BaseModel, Field

from atlas.services.common import ServiceMetrics, add_ops_routes, env

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbedRequest(BaseModel):
    """Texts to embed."""

    texts: list[str] = Field(min_length=0, max_length=4096)


def create_app(embedder: Any = None) -> Any:
    """The FastAPI app; pass an embedder in tests, else one is built from env at start-up."""
    from fastapi import FastAPI

    state: dict[str, Any] = {"embedder": embedder}
    batch = int(env("EMBED_BATCH_SIZE", "64") or 64)

    @asynccontextmanager
    async def lifespan(app: Any) -> Any:
        if state["embedder"] is None:  # heavy: build once, not per request
            from atlas.embed.st import Embedder

            # No disk cache unless EMBED_CACHE_DIR is set: the service is stateless, and its
            # image has no writable /app/data (the default cache location), which crashed
            # start-up in Docker.
            state["embedder"] = Embedder(
                model_name=env("EMBED_MODEL", DEFAULT_MODEL),
                cache_dir=env("EMBED_CACHE_DIR") or None,
            )
        yield

    app = FastAPI(title="atlas-embed", lifespan=lifespan)
    metrics = ServiceMetrics("embed")
    add_ops_routes(app, metrics, {"model": lambda: state["embedder"] is not None})

    @app.post("/embed")
    def embed(req: EmbedRequest) -> dict[str, Any]:
        model = state["embedder"]
        vectors: list[list[float]] = []
        for i in range(0, len(req.texts), batch):
            vectors += model.encode(req.texts[i : i + batch]).tolist()
        return {
            "vectors": vectors,
            "dim": int(model.dim),
            "model": getattr(model, "model_name", "unknown"),
        }

    return app


class RemoteEmbedder:
    """Same interface as atlas.embed.st.Embedder (encode, encode_query, dim), over HTTP."""

    def __init__(self, base_url: str, timeout_s: float = 30.0, client: Any = None) -> None:
        import httpx

        self.base_url = base_url.rstrip("/")
        self._client = client or httpx.Client(base_url=self.base_url, timeout=timeout_s)
        self._dim: int | None = None
        self.model_name = f"remote:{self.base_url}"

    def encode(self, texts: Any) -> Any:
        """(len(texts), dim) float32 array."""
        import numpy as np

        resp = self._client.post("/embed", json={"texts": list(texts)})
        resp.raise_for_status()
        body = resp.json()
        self._dim = body["dim"]
        if not body["vectors"]:
            return np.zeros((0, body["dim"]), dtype=np.float32)
        return np.asarray(body["vectors"], dtype=np.float32)

    def encode_query(self, text: str) -> Any:
        """One query -> 1-D vector."""
        return self.encode([text])[0]

    @property
    def dim(self) -> int:
        """Vector length (asks the service once)."""
        if self._dim is None:
            self.encode(["dim probe"])
        return int(self._dim or 0)
