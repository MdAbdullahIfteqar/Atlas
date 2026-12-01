"""Tests for the shared Verifier and the model fallback chain (Commit 89). Scripted models."""

import json
from typing import Any

from atlas.harness.fallback import FALLBACKS, FallbackLLM
from atlas.harness.verifier import Verifier
from atlas.llm.base import ChatMessage
from atlas.llm.fake import FakeLLM

DOCS = [{"chunk_id": "d1::0", "text": "Metformin lowered cancer risk."}]


def _answer(cited: str) -> dict[str, Any]:
    return {
        "answer": f"Lower risk [{cited}].",
        "decision": "yes",
        "confidence": 0.8,
        "cited_chunk_ids": [cited],
    }


def test_verifier_retry_then_pass_and_double_failure() -> None:
    """Bad citation then a good one: passed after 1 retry. Two bad ones: failed (citations)."""
    replies = iter([_answer("d9::0"), _answer("d1::0")])
    answer, result, retries = Verifier(max_retries=1).run(lambda fb: next(replies), DOCS)
    assert result.passed and retries == 1 and answer["cited_chunk_ids"] == ["d1::0"]

    bad = iter([_answer("d9::0"), _answer("d8::0")])
    answer, result, _ = Verifier(max_retries=1).run(lambda fb: next(bad), DOCS)
    assert not result.passed and "citations" in result.failed_checks
    assert answer["decision"] == "insufficient"


class Exploding:
    """A model that fails like a 5xx from the server."""

    model = "vllm-adapter"

    def generate(self, messages: Any, **params: Any) -> Any:
        raise RuntimeError("HTTP 500 from upstream")


def _msgs() -> list[ChatMessage]:
    return [ChatMessage("user", "hi")]


def test_timeout_falls_back() -> None:
    """The primary is slower than the budget -> the secondary answers; reason "timeout"."""
    llm = FallbackLLM(
        FakeLLM(["slow"], delay_s=1.0, model="primary"),
        [FakeLLM(["fast"], model="secondary")],
        latency_budget_s=0.2,
    )
    assert llm.generate(_msgs()).text == "fast"
    assert llm.last_model == "secondary" and llm.last_reason == "timeout"


def test_error_falls_back() -> None:
    """A 500 from the primary -> the secondary; reason "error"."""
    llm = FallbackLLM(Exploding(), [FakeLLM(["ok"], model="base-rag")])
    assert llm.generate(_msgs()).text == "ok" and llm.last_reason == "error"


def _build(llm: Any, feedback: str) -> dict[str, Any]:
    """An "answer" from a scripted model whose reply is JSON."""
    return json.loads(llm.generate(_msgs()).text)


def test_verification_failure_falls_back() -> None:
    """The primary's answer fails verification twice -> the secondary; reason "verification"."""
    primary = FakeLLM([json.dumps(_answer("d9::0"))], model="primary")
    secondary = FakeLLM([json.dumps(_answer("d1::0"))], model="secondary")
    out = FallbackLLM(primary, [secondary]).answer(_build, DOCS, Verifier(max_retries=1))
    assert out["model"] == "secondary" and out["fallback_reason"] == "verification"
    assert primary._next == 2  # the first answer and one retry


def test_all_models_fail_gives_a_refusal() -> None:
    """Every model fails -> a refusal answer (no exception), counted as "exhausted"."""
    before = FALLBACKS["exhausted"]
    llm = FallbackLLM(Exploding(), [Exploding()])
    out = llm.answer(_build, DOCS, Verifier())
    assert out["decision"] == "insufficient" and out["fallback_reason"] == "exhausted"
    assert FALLBACKS["exhausted"] == before + 1
