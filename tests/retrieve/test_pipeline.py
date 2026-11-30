"""Tests for atlas.retrieve.pipeline (Commit 35), with every component stubbed (no models)."""

from pathlib import Path

import pytest

from atlas.config import load_config
from atlas.rag.pipeline import build_rag
from atlas.retrieve import pipeline
from atlas.retrieve.hybrid import HybridRetriever
from atlas.retrieve.rerank import RerankingRetriever
from atlas.retrieve.semantic import SemanticRetriever
from atlas.stores.base import Hit

RECIPES = Path(__file__).resolve().parents[2] / "configs" / "retrieval"


class StubRetriever:
    """Returns n fixed hits, whatever the query."""

    def __init__(self, n: int = 20) -> None:
        self.n = n

    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        return [Hit(f"d{i}::0", f"d{i}", 1.0 / (i + 1), f"text {i}") for i in range(self.n)][:k]

    def search(self, vec: object, k: int = 5, where: object = None) -> list[Hit]:
        return self.retrieve("", k)


class StubEmbedder:
    def encode_query(self, text: str) -> list[float]:
        return [0.0]


class StubReranker:
    """Keeps the incoming order, cut to top_n."""

    def rerank(self, query: str, hits: list[Hit], top_n: int = 5) -> list[Hit]:
        return list(hits)[:top_n]


@pytest.fixture(autouse=True)
def stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace every component maker, so no model, index or database is touched."""
    monkeypatch.setattr(pipeline, "_make_embedder", lambda model: StubEmbedder())
    monkeypatch.setattr(pipeline, "_make_store", lambda cfg, chunker, emb: StubRetriever())
    monkeypatch.setattr(pipeline, "_make_bm25", lambda chunker: StubRetriever())
    monkeypatch.setattr(pipeline, "_make_reranker", lambda model: StubReranker())


def test_dense_without_rerank() -> None:
    """mode=dense with reranking off gives a plain SemanticRetriever."""
    cfg = load_config(RECIPES / "dense.yaml")
    assert isinstance(pipeline.build_retriever(cfg), SemanticRetriever)


def test_hybrid_with_rerank() -> None:
    """mode=hybrid + rerank: RerankingRetriever wrapping a HybridRetriever, settings passed on."""
    cfg = load_config(
        RECIPES / "hybrid_rerank.yaml",
        ["retrieval.rerank.candidates=30", "retrieval.rerank.top_n=4"],
    )
    retriever = pipeline.build_retriever(cfg)
    assert isinstance(retriever, RerankingRetriever)
    assert isinstance(retriever.base, HybridRetriever)
    assert (retriever.candidates, retriever.top_n) == (30, 4)


def test_invalid_mode_lists_valid_ones() -> None:
    """An unknown mode raises ValueError naming the valid modes."""
    cfg = load_config(RECIPES / "dense.yaml", ["retrieval.mode=sparse"])
    with pytest.raises(ValueError, match="dense, bm25, hybrid"):
        pipeline.build_retriever(cfg)


def test_rag_chain_gets_at_most_top_n_contexts() -> None:
    """The RAG chain built from hybrid_rerank.yaml passes at most top_n chunks to the LLM."""
    cfg = load_config(
        RECIPES / "hybrid_rerank.yaml",
        ["llm.backend=fake", "llm.extra={responses: ['Answer: yes']}", "retrieval.k=10"],
    )
    answer = build_rag(cfg)("Does metformin help?")
    assert len(answer.contexts) <= cfg.retrieval["rerank"]["top_n"]
