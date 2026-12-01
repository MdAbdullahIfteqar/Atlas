"""Tests for atlas.retrieve.hybrid (Commit 28), on hand-made ranked lists."""

import pytest

from atlas.retrieve.hybrid import HybridRetriever, rrf_fuse
from atlas.stores.base import Hit


def _hits(*ids: str) -> list[Hit]:
    """Hits with the given chunk ids, in that rank order."""
    return [Hit(i, i, 0.0, i) for i in ids]


def test_rrf_order_and_score() -> None:
    """[a,b,c] + [b,c,d]: b and c are in both lists, so they lead; b = 1/62 + 1/61."""
    fused = rrf_fuse([_hits("a", "b", "c"), _hits("b", "c", "d")], k=60)
    assert [h.chunk_id for h in fused] == ["b", "c", "a", "d"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)


def test_weights_can_silence_a_list() -> None:
    """Weights (2, 0): the second list adds nothing, so the order is the first list's."""
    fused = rrf_fuse([_hits("a", "b", "c"), _hits("c", "b", "d")], k=60, weights=[2.0, 0.0])
    assert [h.chunk_id for h in fused][:3] == ["a", "b", "c"]


def test_union_without_duplicates() -> None:
    """A chunk in only one list still appears; no chunk appears twice."""
    ids = [h.chunk_id for h in rrf_fuse([_hits("a", "b"), _hits("b", "z")])]
    assert "z" in ids and len(ids) == len(set(ids))


def test_hybrid_retriever_returns_k() -> None:
    """HybridRetriever over two stubs returns exactly k fused hits."""

    class Stub:
        def __init__(self, *ids: str) -> None:
            self.ids = ids

        def retrieve(self, query: str, k: int = 5) -> list[Hit]:
            return _hits(*self.ids)[:k]

    hybrid = HybridRetriever(Stub("a", "b", "c"), Stub("c", "d", "e"), k_each=3)
    assert len(hybrid.retrieve("q", k=4)) == 4
