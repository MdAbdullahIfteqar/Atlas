"""Tests for atlas.retrieve.rerank (Commit 29): ordering with a stubbed model, and a real one."""

import pytest

from atlas.retrieve.rerank import CrossEncoderReranker
from atlas.stores.base import Hit

HITS = [
    Hit("h1::0", "h1", 0.9, "The football match ended in a draw after extra time."),
    Hit("h2::0", "h2", 0.8, "Insulin resistance and obesity are major causes of type 2 diabetes."),
    Hit("h3::0", "h3", 0.7, "Tomorrow will be sunny with light winds in the afternoon."),
]


class StubModel:
    """Stands in for the CrossEncoder: fixed scores, one per (query, text) pair."""

    def predict(self, pairs: list, **kwargs: object) -> list[float]:
        return [0.1, 0.9, 0.5]


def test_rerank_orders_by_model_score() -> None:
    """Scores [0.1, 0.9, 0.5] -> order h2, h3, h1; top_n=2 keeps two; old score kept."""
    reranker = CrossEncoderReranker()
    reranker._model = StubModel()  # skip loading the real model
    ranked = reranker.rerank("q", HITS, top_n=3)
    assert [h.chunk_id for h in ranked] == ["h2::0", "h3::0", "h1::0"]
    assert len(reranker.rerank("q", HITS, top_n=2)) == 2
    assert ranked[0].metadata["first_stage_score"] == 0.8


@pytest.mark.slow
def test_real_cross_encoder_finds_relevant_text() -> None:
    """The real MS MARCO cross-encoder puts the insulin text first for a diabetes question."""
    ranked = CrossEncoderReranker().rerank("What causes type 2 diabetes?", HITS, top_n=3)
    assert ranked[0].chunk_id == "h2::0"
