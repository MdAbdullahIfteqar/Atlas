"""Two-stage retrieval: fetch many candidates cheaply, then re-score the best few precisely.

    reranker = CrossEncoderReranker()                     # cross-encoder/ms-marco-MiniLM-L-6-v2
    retriever = RerankingRetriever(hybrid, reranker, candidates=50, top_n=5)

A bi-encoder (the embedder) encodes query and chunk separately, so it's fast but approximate.
A cross-encoder reads the query and the chunk together and outputs one relevance score: much
more accurate, but it must run once per (query, chunk) pair. So only the first stage's top
`candidates` are reranked. Needs `uv sync --extra hf`.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from atlas.stores.base import Hit

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # small (90 MB), trained on MS MARCO


class CrossEncoderReranker:
    """Re-scores (query, chunk) pairs with a sentence-transformers CrossEncoder."""

    def __init__(
        self, model_name: str = DEFAULT_RERANKER, batch_size: int = 32, device: str | None = None
    ) -> None:
        self.model_name, self.batch_size, self.device = model_name, batch_size, device
        self._model: Any = None  # loaded on first use
        # Guards the lazy load: concurrent first requests (API thread pool) must not each
        # load their own copy (that ran a server out of memory in the Stage 12 load test).
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()  # see rerank()

    @property
    def model(self) -> Any:
        """The CrossEncoder, loaded once."""
        if self._model is None:
            with self._load_lock:
                if self._model is None:  # another thread may have loaded it meanwhile
                    from sentence_transformers import CrossEncoder  # lazy: imports torch

                    self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def rerank(self, query: str, hits: Sequence[Hit], top_n: int = 5) -> list[Hit]:
        """Hits re-sorted by cross-encoder score (a logit; higher = more relevant), top_n kept.

        The first-stage score is kept in metadata["first_stage_score"] for comparison.
        """
        if not hits:
            return []
        model = self.model
        with self._infer_lock:  # the tokenizer isn't safe for concurrent use: one call at a time
            scores = model.predict(
                [(query, h.text) for h in hits], batch_size=self.batch_size, show_progress_bar=False
            )
        rescored = [
            replace(h, score=float(s), metadata={**h.metadata, "first_stage_score": h.score})
            for h, s in zip(hits, scores, strict=True)
        ]
        return sorted(rescored, key=lambda h: -h.score)[:top_n]


class RerankingRetriever:
    """Wraps any retriever: take `candidates` hits from it, return the reranker's top_n."""

    def __init__(
        self, base: Any, reranker: CrossEncoderReranker, candidates: int = 50, top_n: int = 5
    ) -> None:
        self.base, self.reranker = base, reranker
        self.candidates, self.top_n = candidates, top_n

    def retrieve(self, query: str, k: int | None = None) -> list[Hit]:
        """Rerank the base retriever's candidates; returns min(k, top_n) hits."""
        n = self.top_n if k is None else min(k, self.top_n)
        return self.reranker.rerank(query, self.base.retrieve(query, self.candidates), top_n=n)
