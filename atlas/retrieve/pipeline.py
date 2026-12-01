"""Config-driven retrieval: one YAML block decides store, mode and reranking.

    retrieval:
      chunker: fixed                     # which chunks_<chunker>.jsonl / index to use
      store: {type: faiss}               # any registered store; faiss loads its saved index
      embed: {model: sentence-transformers/all-MiniLM-L6-v2}
      mode: hybrid                       # dense | bm25 | hybrid
      k_each: 50                         # hybrid: candidates from each retriever
      rrf_k: 60                          # hybrid: RRF damping constant
      weights: [1.0, 1.0]                # hybrid: [dense, bm25]
      rerank: {enabled: true, model: cross-encoder/ms-marco-MiniLM-L-6-v2, candidates: 50, top_n: 5}
      k: 5                               # chunks given to the LLM

build_retriever(cfg) returns an object with retrieve(query, k), so the RAG chain (LangChain or
LlamaIndex) never needs to know how retrieval was built.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from typing import Any

from atlas.config import AtlasConfig
from atlas.retrieve.hybrid import HybridRetriever
from atlas.retrieve.rerank import RerankingRetriever
from atlas.retrieve.semantic import SemanticRetriever

MODES = ("dense", "bm25", "hybrid")
DEFAULT_EMBED = "sentence-transformers/all-MiniLM-L6-v2"


# The component makers below are module-level functions so tests can replace them
# (monkeypatch) and build pipelines without loading any model or database.


def _make_embedder(model: str, url: str | None = None) -> Any:
    """The query/chunk embedder: local, or the embed service when a URL is set (Stage 12)."""
    import os

    url = url or os.environ.get("EMBED_URL")
    if url:
        from atlas.services.embed.app import RemoteEmbedder

        return RemoteEmbedder(url)
    from atlas.embed.st import Embedder

    return Embedder(model_name=model)


def _make_store(store_cfg: dict[str, Any], chunker: str, embedder: Any) -> Any:
    """The vector store: FAISS loads its saved index; others are filled once if empty."""
    if store_cfg.get("type", "faiss") == "faiss":
        from atlas.retrieve.indexes import load_semantic_retriever

        return load_semantic_retriever(chunker).store
    from atlas.jsonl import read_jsonl
    from atlas.retrieve.indexes import ensure_chunks
    from atlas.stores.factory import get_store

    store = get_store(store_cfg)
    if store.count() == 0:  # first use: embed the chunks and load them
        chunks = read_jsonl(ensure_chunks(chunker))
        store.add(chunks, embedder.encode([c["text"] for c in chunks]))
    return store


def _make_bm25(chunker: str) -> Any:
    """The BM25 retriever over the same chunks."""
    from atlas.retrieve.indexes import load_bm25_retriever

    return load_bm25_retriever(chunker)


def _make_reranker(model: str, url: str | None = None) -> Any:
    """The cross-encoder reranker: local, or the rerank service when a URL is set (Stage 12)."""
    import os

    url = url or os.environ.get("RERANK_URL")
    if url:
        from atlas.services.rerank.app import RemoteReranker

        return RemoteReranker(url)
    from atlas.retrieve.rerank import CrossEncoderReranker

    return CrossEncoderReranker(model_name=model)


def build_retriever(cfg: AtlasConfig) -> Any:
    """Build the retriever cfg.retrieval describes; ValueError for an unknown mode."""
    r = cfg.retrieval or {}
    mode = r.get("mode", "dense")
    if mode not in MODES:
        raise ValueError(f"retrieval.mode must be one of {', '.join(MODES)}, got {mode!r}")
    chunker = r.get("chunker", "fixed")

    def dense() -> SemanticRetriever:
        embed = r.get("embed", {})
        model = embed.get("model", DEFAULT_EMBED)
        # Pass url only when set: keeps the one-argument call that tests stub out.
        embedder = (
            _make_embedder(model, embed["url"]) if embed.get("url") else _make_embedder(model)
        )
        return SemanticRetriever(embedder, _make_store(r.get("store", {}), chunker, embedder))

    if mode == "dense":
        retriever: Any = dense()
    elif mode == "bm25":
        retriever = _make_bm25(chunker)
    else:
        retriever = HybridRetriever(
            dense(),
            _make_bm25(chunker),
            k_each=r.get("k_each", 50),
            rrf_k=r.get("rrf_k", 60),
            weights=tuple(r.get("weights", (1.0, 1.0))),
        )

    rerank = r.get("rerank", {})
    if rerank.get("enabled", False):
        ce_model = rerank.get("model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        retriever = RerankingRetriever(
            retriever,
            _make_reranker(ce_model, rerank["url"])
            if rerank.get("url")
            else _make_reranker(ce_model),
            candidates=rerank.get("candidates", 50),
            top_n=rerank.get("top_n", 5),
        )
    from atlas.observability.langsmith import traced

    # The whole retrieval step becomes one LangSmith "retriever" run.
    retriever.retrieve = traced(
        retriever.retrieve, f"retrieve.{mode}", "retriever", {"mode": mode, "chunker": chunker}
    )
    return retriever
