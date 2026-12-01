"""The one answer verifier, used by the agent's verify node and by the /v1/ask (RAG) path.

    verifier = Verifier(judge=groundedness_judge, max_retries=1)
    result = verifier.verify(answer, documents)            # VerifyResult
    answer, result, retries = verifier.run(generate, documents)

Checks (pick any subset): schema (the answer parsed), citations (only retrieved chunk ids, and
at least one unless "insufficient"), groundedness (a judge scores 0-1; below min_groundedness
fails; skipped without a judge), dosing (no medication doses). run() regenerates with the
failure reasons as feedback at most max_retries times; if it still fails, the answer becomes a
refusal (decision "insufficient").
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from atlas.guardrails.output import (
    Candidate,
    CitationCheck,
    DosingCheck,
    GroundednessCheck,
    OutputGuard,
    SchemaCheck,
    build_refusal,
)

ALL_CHECKS = ("schema", "citations", "groundedness", "dosing")
REASON_TO_CHECK = {
    "schema_invalid": "schema",
    "invalid_citation": "citations",
    "missing_citation": "citations",
    "ungrounded": "groundedness",
    "medical_dosing": "dosing",
}


@dataclass
class VerifyResult:
    """The verdict: passed, which checks failed, why, and feedback for a retry."""

    passed: bool
    failed_checks: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    feedback: str = ""


class Verifier:
    """Runs the selected checks; run() adds bounded retries and the refusal."""

    def __init__(
        self,
        checks: Sequence[str] = ALL_CHECKS,
        judge: Callable | None = None,
        max_retries: int = 1,
        min_groundedness: float = 0.5,
    ) -> None:
        unknown = set(checks) - set(ALL_CHECKS)
        if unknown:
            raise ValueError(f"unknown checks {sorted(unknown)}; choose from {ALL_CHECKS}")
        parts: list[Any] = []
        if "schema" in checks:
            parts.append(SchemaCheck())
        if "citations" in checks:
            parts.append(CitationCheck())
        if "dosing" in checks:
            parts.append(DosingCheck())
        if "groundedness" in checks and judge is not None:
            parts.append(GroundednessCheck(judge, min_groundedness))
        self.guard, self.max_retries = OutputGuard(parts), max_retries

    def verify(
        self,
        answer: dict[str, Any] | None,
        documents: Sequence[dict[str, Any]],
        parsed: bool | None = None,
    ) -> VerifyResult:
        """Check one answer against the documents it was given."""
        a = answer or {}
        candidate = Candidate(
            answer=a.get("answer", ""),
            decision=a.get("decision"),
            cited_ids=list(a.get("cited_chunk_ids", [])),
            parsed=(answer is not None) if parsed is None else parsed,
        )
        result = self.guard.check(
            candidate, [d["chunk_id"] for d in documents], [d["text"] for d in documents]
        )
        failed = list(dict.fromkeys(REASON_TO_CHECK.get(r, r) for r in result.reasons))
        feedback = ""
        if not result.allowed:
            feedback = (
                f"Your previous answer failed these checks: {', '.join(result.reasons)}. "
                "Answer again, citing only the chunk ids given."
            )
        return VerifyResult(result.allowed, failed, list(result.reasons), feedback)

    def run(
        self, generate: Callable[[str], dict[str, Any] | None], documents: Sequence[dict[str, Any]]
    ) -> tuple[dict[str, Any], VerifyResult, int]:
        """generate(feedback) until it passes (at most max_retries regenerations).

        Returns (answer, last result, retries used); a final failure gives a refusal answer.
        """
        feedback, result, answer = "", VerifyResult(False), None
        for attempt in range(self.max_retries + 1):
            answer = generate(feedback)
            result = self.verify(answer, documents)
            if result.passed:
                return answer, result, attempt  # type: ignore[return-value]
            feedback = result.feedback
        return build_refusal(result.reasons).model_dump(), result, self.max_retries
