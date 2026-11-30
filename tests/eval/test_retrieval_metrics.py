"""Tests for atlas.eval.retrieval metrics (Commit 21), on hand-made rankings."""

from types import SimpleNamespace

import pytest

from atlas.eval.retrieval import evaluate_retriever, mrr, recall_at_k


def test_recall_and_mrr() -> None:
    """The relevant doc at rank 3: missed at k=1, found at k=3, MRR 1/3."""
    ranked = ["d2", "d9", "d1"]
    assert recall_at_k(ranked, {"d1"}, 1) == 0
    assert recall_at_k(ranked, {"d1"}, 3) == 1
    assert mrr(ranked, {"d1"}) == pytest.approx(1 / 3)


def test_duplicate_chunks_count_once() -> None:
    """Two chunks of d1 at the top count as one document at rank 1."""
    assert mrr(["d1", "d1", "d3"], {"d1"}) == 1.0
    assert recall_at_k(["d1", "d1", "d3"], {"d3"}, 2) == 1  # d3 is the 2nd *document*


def test_nothing_relevant_retrieved() -> None:
    """No relevant doc -> recall 0 and MRR 0."""
    assert recall_at_k(["d4", "d5"], {"d1"}, 10) == 0
    assert mrr(["d4", "d5"], {"d1"}) == 0


def test_evaluate_retriever_averages() -> None:
    """Two questions: one hit at rank 1, one at rank 2 -> recall@1 0.5, MRR 0.75."""
    rankings = {"q1": ["a", "x"], "q2": ["y", "b"]}

    class StubRetriever:
        def retrieve(self, query: str, k: int) -> list:
            return [SimpleNamespace(doc_id=d) for d in rankings[query]]

    questions = [{"id": "1", "question": "q1"}, {"id": "2", "question": "q2"}]
    metrics = evaluate_retriever(StubRetriever(), questions, {"1": ["a"], "2": ["b"]}, ks=(1, 5))
    assert metrics["recall_at_1"] == pytest.approx(0.5)
    assert metrics["recall_at_5"] == pytest.approx(1.0)
    assert metrics["mrr"] == pytest.approx(0.75)
