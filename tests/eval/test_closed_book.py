"""Tests for atlas.eval.closed_book (Commit 14): answer parsing, scoring, and a FakeLLM V0 run."""

from pathlib import Path

import pytest

from atlas.config import AtlasConfig, LLMConfig
from atlas.data.pubmedqa import freeze_eval, read_jsonl
from atlas.eval.closed_book import extract_decision, run_closed_book, score

MINI = Path(__file__).resolve().parents[1] / "fixtures" / "pubmedqa_mini.jsonl"


# parametrize runs the test once per (text, expected) pair: 5 separate test results.
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Reasoning...\nAnswer: Yes.", "yes"),  # the normal case; case and "." don't matter
        ("answer: MAYBE", "maybe"),
        ("I think the answer is no.", "no"),  # no "Answer:" line: last standalone word
        ("Yes at first, but Answer: no", "no"),  # "Answer: X" beats an earlier bare word
        ("unclear", None),  # nothing to parse
    ],
)
def test_extract_decision(text: str, expected: str | None) -> None:
    """The decision is taken from the last "Answer: X", else the last yes/no/maybe word."""
    assert extract_decision(text) == expected


def test_score_counts_unparsed_as_wrong() -> None:
    """None is wrong for accuracy and shows up in unparsed_rate."""
    metrics = score(["yes", "no", None], ["yes", "yes", "no"])
    assert metrics["accuracy"] == pytest.approx(1 / 3)  # only the first is right
    assert metrics["unparsed_rate"] == pytest.approx(1 / 3)


def test_run_closed_book_on_fixture(tmp_path: Path, mlflow_store: str) -> None:
    """A FakeLLM that always says yes scores the fixture's share of "yes" golds."""
    # Freeze the 5-row fixture into tmp_path: a real manifest, so the hash check runs for real.
    eval_dir = tmp_path / "eval"
    raw = read_jsonl(MINI)
    freeze_eval(raw, eval_dir=eval_dir)
    cfg = AtlasConfig(
        experiment_name="v0-test",
        llm=LLMConfig(backend="fake", model="fake", extra={"responses": ["Answer: yes"]}),
        prompt_id="v002_closed_book",
    )
    reports = tmp_path / "reports"

    metrics = run_closed_book(cfg, eval_dir=eval_dir, report_dir=reports)

    share_yes = sum(r["final_decision"] == "yes" for r in raw) / len(raw)  # 3 of 5 here
    assert metrics["accuracy"] == pytest.approx(share_yes)
    assert (reports / "v0.md").exists()
    assert len(read_jsonl(reports / "v0_predictions.jsonl")) == 5


def test_failed_call_counts_as_wrong(
    tmp_path: Path, mlflow_store: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A question whose LLM call raises is recorded as unparsed (wrong), and the run finishes."""
    from atlas.llm.fake import FakeLLM

    eval_dir = tmp_path / "eval"
    freeze_eval(read_jsonl(MINI), eval_dir=eval_dir)
    calls = {"n": 0}
    real_generate = FakeLLM.generate

    def flaky(self: FakeLLM, messages: list, **params: object) -> object:
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError("simulated timeout")
        return real_generate(self, messages, **params)

    monkeypatch.setattr(FakeLLM, "generate", flaky)
    cfg = AtlasConfig(
        experiment_name="v0-test",
        llm=LLMConfig(backend="fake", model="fake", extra={"responses": ["Answer: yes"]}),
        prompt_id="v002_closed_book",
    )
    metrics = run_closed_book(cfg, eval_dir=eval_dir, report_dir=tmp_path / "reports")
    assert metrics["unparsed_rate"] == pytest.approx(1 / 5)
    preds = read_jsonl(tmp_path / "reports" / "v0_predictions.jsonl")
    assert preds[0]["answer"].startswith("ERROR:")
