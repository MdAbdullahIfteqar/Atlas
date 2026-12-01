"""Tests for atlas.eval.suites.deepeval_suite (Commit 38), with metric.measure mocked."""

import pytest
from deepeval.metrics import AnswerRelevancyMetric, GEval, HallucinationMetric

from atlas.eval.suites.base import EvalRow
from atlas.eval.suites.deepeval_suite import DeepEvalSuite

JUDGE = {"backend": "fake", "model": "judge"}


def _row(contexts: list[str]) -> EvalRow:
    return EvalRow(
        "q1", "Does X help?", "Yes [d1::0].\nAnswer: yes", "yes", "yes", "gold", contexts
    )


@pytest.fixture(autouse=True)
def fixed_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every metric's measure() just sets score 0.8 (no judge LLM is called)."""

    def measure(self: object, test_case: object, *args: object, **kwargs: object) -> float:
        self.score, self.success = 0.8, True
        return 0.8

    for cls in (AnswerRelevancyMetric, GEval, HallucinationMetric):
        monkeypatch.setattr(cls, "measure", measure)


def test_scores_and_pass_rate() -> None:
    """Score 0.8 with the default 0.7 threshold -> mean 0.8, pass rate 1.0."""
    metrics = DeepEvalSuite(JUDGE).evaluate([_row(["ctx"])])
    assert metrics["deepeval/answer_relevancy"] == pytest.approx(0.8)
    assert metrics["deepeval/answer_relevancy_pass_rate"] == 1.0


def test_higher_threshold_fails() -> None:
    """Threshold 0.9 with score 0.8 -> pass rate 0.0."""
    suite = DeepEvalSuite(JUDGE, thresholds={"answer_relevancy": 0.9})
    assert suite.evaluate([_row(["ctx"])])["deepeval/answer_relevancy_pass_rate"] == 0.0


def test_no_contexts_skips_hallucination(monkeypatch: pytest.MonkeyPatch) -> None:
    """Closed-book rows never create a HallucinationMetric."""

    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("HallucinationMetric was instantiated")

    monkeypatch.setattr(HallucinationMetric, "__init__", boom)
    metrics = DeepEvalSuite(JUDGE).evaluate([_row([])])
    assert not any("hallucination" in k for k in metrics)
