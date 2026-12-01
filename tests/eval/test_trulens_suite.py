"""Tests for atlas.eval.suites.trulens_suite (Commit 39), with the judge provider stubbed."""

from pathlib import Path

import pytest

from atlas.eval.suites.base import EvalRow
from atlas.eval.suites.trulens_suite import TruLensSuite


class StubProvider:
    """Fixed feedback scores: context relevance 0.5 / 1.0, groundedness 0.9, answer 0.7."""

    def context_relevance(self, question: str, context: str) -> float:
        return {"c1": 0.5, "c2": 1.0}[context]

    def groundedness_measure_with_cot_reasons(self, source: str, statement: str) -> tuple:
        return 0.9, {"reasons": "stub"}

    def relevance(self, prompt: str, response: str) -> float:
        return 0.7


@pytest.fixture
def suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TruLensSuite:
    """A suite whose database lives in tmp_path and whose provider is the stub."""
    s = TruLensSuite({"model": "judge"}, db_url=f"sqlite:///{(tmp_path / 'tl.sqlite').as_posix()}")
    monkeypatch.setattr(s, "_provider", lambda: StubProvider())
    return s


def _row(contexts: list[str]) -> EvalRow:
    return EvalRow("q1", "Does X help?", "Yes.\nAnswer: yes", "yes", "yes", "gold", contexts)


def test_rag_triad_means(suite: TruLensSuite) -> None:
    """Context relevance is averaged per row: (0.5 + 1.0) / 2 = 0.75."""
    metrics = suite.evaluate([_row(["c1", "c2"])])
    assert metrics["trulens/context_relevance"] == pytest.approx(0.75)
    assert metrics["trulens/groundedness"] == pytest.approx(0.9)
    assert metrics["trulens/answer_relevance"] == pytest.approx(0.7)


def test_no_contexts_omits_context_metrics(suite: TruLensSuite) -> None:
    """Closed-book rows: context relevance and groundedness are left out, not 0."""
    metrics = suite.evaluate([_row([])])
    assert set(metrics) == {"trulens/answer_relevance"}


def test_sqlite_file_created(suite: TruLensSuite, tmp_path: Path) -> None:
    """Evaluating creates the TruLens sqlite database at db_url."""
    suite.evaluate([_row(["c1"])])
    assert (tmp_path / "tl.sqlite").exists()
