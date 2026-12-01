"""Tests for the EvalSuite interface (Commit 37): AccuracySuite and RagasSuite (RAGAS mocked)."""

import pandas as pd
import pytest

from atlas.eval.suites.base import AccuracySuite, EvalRow
from atlas.eval.suites.ragas_suite import RagasSuite

JUDGE = {"backend": "fake", "model": "judge"}


def _rows(decisions: list, golds: list, contexts: list[str] | None = None) -> list[EvalRow]:
    """EvalRows with the given decisions/golds; every row gets `contexts`."""
    return [
        EvalRow(f"q{i}", f"question {i}", f"answer {i}", d, g, "gold", list(contexts or []))
        for i, (d, g) in enumerate(zip(decisions, golds, strict=True))
    ]


class FakeResult:
    """What ragas.evaluate returns: something with to_pandas()."""

    def __init__(self, names: list[str]) -> None:
        self.names = names

    def to_pandas(self) -> pd.DataFrame:
        return pd.DataFrame({n: [0.5, 0.7] for n in self.names})


@pytest.fixture
def fake_evaluate(monkeypatch: pytest.MonkeyPatch) -> list:
    """Replace ragas.evaluate; record the metric names each call asked for."""
    import ragas

    calls: list = []

    def evaluate(dataset: object, metrics: list, **kwargs: object) -> FakeResult:
        names = [m.name for m in metrics]
        calls.append(names)
        return FakeResult(names)

    monkeypatch.setattr(ragas, "evaluate", evaluate)
    return calls


def test_accuracy_suite() -> None:
    """[yes, no, None] vs [yes, yes, no]: accuracy 1/3, unparsed 1/3, names prefixed."""
    metrics = AccuracySuite().evaluate(_rows(["yes", "no", None], ["yes", "yes", "no"]))
    assert metrics["accuracy/accuracy"] == pytest.approx(1 / 3)
    assert metrics["accuracy/unparsed_rate"] == pytest.approx(1 / 3)
    assert "accuracy/macro_f1" in metrics


def test_ragas_keys_prefixed(fake_evaluate: list) -> None:
    """Every returned key starts with "ragas/"; the mean of [0.5, 0.7] is 0.6."""
    rows = _rows(["yes", "no"], ["yes", "no"], contexts=["some context"])
    metrics = RagasSuite(JUDGE).evaluate(rows)
    assert metrics and all(k.startswith("ragas/") for k in metrics)
    assert metrics["ragas/faithfulness"] == pytest.approx(0.6)


def test_closed_book_rows_only_answer_relevancy(fake_evaluate: list) -> None:
    """With no contexts anywhere, only answer_relevancy is requested from RAGAS."""
    RagasSuite(JUDGE).evaluate(_rows(["yes", "no"], ["yes", "no"]))
    assert fake_evaluate == [["answer_relevancy"]]
