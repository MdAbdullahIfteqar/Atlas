"""Hybrid search: fuse BM25 (keywords) and dense (meaning) rankings with reciprocal rank fusion.

    score(chunk) = sum over lists i of  w_i / (rrf_k + rank_i(chunk))      (ranks start at 1)

RRF only uses ranks, not raw scores, so BM25 scores (0..30) and cosine similarities (0..1)
don't need to be put on the same scale. rrf_k (60 by default) damps the gap between ranks:
being 1st vs 2nd matters a little, not a lot. A chunk found by both retrievers adds up both
contributions, so agreement wins.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from atlas.stores.base import Hit


def rrf_fuse(
    ranked_lists: Sequence[Sequence[Hit]], k: int = 60, weights: Sequence[float] | None = None
) -> list[Hit]:
    """Fuse ranked hit lists into one, scored by weighted RRF; each chunk_id appears once."""
    weights = list(weights) if weights is not None else [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("need one weight per ranked list")
    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}  # tie-break: the best rank a chunk got in any list
    first_hit: dict[str, Hit] = {}  # the Hit object to return (first time we saw the chunk)
    for hits, weight in zip(ranked_lists, weights, strict=True):
        for rank, hit in enumerate(hits, start=1):
            cid = hit.chunk_id
            scores[cid] = scores.get(cid, 0.0) + weight / (k + rank)
            best_rank[cid] = min(best_rank.get(cid, rank), rank)
            first_hit.setdefault(cid, hit)
    # Highest fused score first; equal scores -> better individual rank first (deterministic).
    order = sorted(scores, key=lambda cid: (-scores[cid], best_rank[cid]))
    return [replace(first_hit[cid], score=scores[cid]) for cid in order]


class HybridRetriever:
    """Runs a dense and a sparse retriever, takes k_each from each, and fuses them with RRF."""

    def __init__(
        self,
        dense: Any,
        sparse: Any,
        k_each: int = 50,
        rrf_k: int = 60,
        weights: Sequence[float] = (1.0, 1.0),
    ) -> None:
        self.dense, self.sparse = dense, sparse  # anything with retrieve(query, k)
        self.k_each = k_each  # candidates taken from each retriever before fusing
        self.rrf_k, self.weights = rrf_k, tuple(weights)  # weights: (dense, sparse)

    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        """The top k fused hits."""
        lists = [self.dense.retrieve(query, self.k_each), self.sparse.retrieve(query, self.k_each)]
        return rrf_fuse(lists, k=self.rrf_k, weights=self.weights)[:k]
