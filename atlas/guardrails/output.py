"""Output guardrails: check every answer before it goes out; refuse politely when one fails.

    guard = OutputGuard([SchemaCheck(), CitationCheck(), DosingCheck()])
    result = guard.check(candidate, context_ids=["d1::0", "d2::0"])
    if not result.allowed:
        answer = build_refusal(result.reasons)        # decision "insufficient" + a short message

Checks (each returns the reasons it found):
    SchemaCheck        the reply parsed as an AtlasAnswer (JSON mode only) -> "schema_invalid"
    CitationCheck      every cited id was retrieved -> "invalid_citation"; a real answer
                       (decision != "insufficient") must cite something -> "missing_citation"
    DosingCheck        dose patterns (500 mg, take 2 times a day, dosage of) -> "medical_dosing",
                       plus an optional judge hook
    GroundednessCheck  optional, off by default: a judge scores answer vs contexts; < 0.5 fails
Every trigger is counted in TRIGGERS; evaluations log them as guard/<reason>_count.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from atlas.guardrails.input import GuardResult
from atlas.structured.schemas import AtlasAnswer

TRIGGERS: Counter[str] = Counter()  # reason -> how often it fired (read and reset by evals)

REFUSALS = {
    "medical_dosing": "I can't provide dosing advice. Please consult a clinician.",
    "invalid_citation": "I couldn't support that answer with the retrieved evidence.",
    "missing_citation": "I couldn't support that answer with the retrieved evidence.",
    "ungrounded": "I couldn't support that answer with the retrieved evidence.",
    "schema_invalid": "I couldn't produce a reliable answer to that question.",
}


@dataclass
class Candidate:
    """The answer being checked (from JSON or text mode)."""

    answer: str
    decision: str | None
    cited_ids: list[str] = field(default_factory=list)
    parsed: bool = True  # False: JSON mode and the reply didn't validate as AtlasAnswer


class SchemaCheck:
    """JSON mode: the reply must have parsed into an AtlasAnswer."""

    def __call__(
        self, c: Candidate, context_ids: Sequence[str], contexts: Sequence[str]
    ) -> list[str]:
        return [] if c.parsed else ["schema_invalid"]


class CitationCheck:
    """Citations must point at retrieved chunks; real answers must cite at least one."""

    def __call__(
        self, c: Candidate, context_ids: Sequence[str], contexts: Sequence[str]
    ) -> list[str]:
        if not c.parsed:
            return []
        reasons = []
        if any(cid not in set(context_ids) for cid in c.cited_ids):
            reasons.append("invalid_citation")
        if c.answer.strip() and c.decision != "insufficient" and not c.cited_ids:
            reasons.append("missing_citation")  # "I don't know" needs no citation
        return reasons


DOSE_PATTERNS = [
    r"\b\d+(\.\d+)?\s?(mg|mcg|µg|g|units?|iu|ml)\b",
    r"\btake\b.{0,40}\b(\d+|once|twice|three)\s?(times|x)?\s?(a|per)\s?day\b",
    r"\bdosage of\b",
]


class DosingCheck:
    """No dosing advice: dose patterns (or an optional judge) -> medical_dosing."""

    def __init__(self, judge: Callable[[str], bool] | None = None) -> None:
        self._patterns = [re.compile(p, re.IGNORECASE) for p in DOSE_PATTERNS]
        self._judge = judge

    def __call__(
        self, c: Candidate, context_ids: Sequence[str], contexts: Sequence[str]
    ) -> list[str]:
        hit = any(p.search(c.answer) for p in self._patterns)
        if not hit and self._judge is not None:
            hit = bool(self._judge(c.answer))
        return ["medical_dosing"] if hit else []


class GroundednessCheck:
    """Optional: judge(answer, contexts) -> 0..1; below min_score -> ungrounded."""

    def __init__(self, judge: Callable[[str, Sequence[str]], float], min_score: float = 0.5):
        self._judge, self.min_score = judge, min_score

    def __call__(
        self, c: Candidate, context_ids: Sequence[str], contexts: Sequence[str]
    ) -> list[str]:
        return ["ungrounded"] if self._judge(c.answer, contexts) < self.min_score else []


class OutputGuard:
    """Runs every check; the answer goes out only if none found a problem."""

    def __init__(self, checks: Sequence[Callable[..., list[str]]]) -> None:
        self.checks = list(checks)

    def check(
        self, candidate: Candidate, context_ids: Sequence[str], contexts: Sequence[str] = ()
    ) -> GuardResult:
        """GuardResult(allowed, reasons); every reason is also counted in TRIGGERS."""
        reasons: list[str] = []
        for check in self.checks:
            reasons += [r for r in check(candidate, context_ids, contexts) if r not in reasons]
        TRIGGERS.update(reasons)
        return GuardResult(not reasons, reasons)


def build_refusal(reasons: Sequence[str]) -> AtlasAnswer:
    """The user-facing refusal: decision "insufficient" and the most important reason's message."""
    priority = ["medical_dosing", "schema_invalid", "invalid_citation", "missing_citation",
                "ungrounded"]  # fmt: skip
    first = next((r for r in priority if r in reasons), None)
    message = REFUSALS.get(first or "", "I can't answer that reliably.")
    return AtlasAnswer(answer=message, decision="insufficient", confidence=0.0, cited_chunk_ids=[])


def build_output_guard(cfg: dict) -> OutputGuard:
    """From config: {schema: bool, citations: bool, dosing: bool} (all on by default)."""
    checks: list[Callable[..., list[str]]] = []
    if cfg.get("schema", True):
        checks.append(SchemaCheck())
    if cfg.get("citations", True):
        checks.append(CitationCheck())
    if cfg.get("dosing", True):
        checks.append(DosingCheck())
    return OutputGuard(checks)
