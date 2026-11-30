"""Tests for atlas.guardrails.output (Commit 62): citations, dosing, schema, refusals."""

from atlas.guardrails.output import (
    Candidate,
    CitationCheck,
    DosingCheck,
    OutputGuard,
    SchemaCheck,
    build_refusal,
)

GUARD = OutputGuard([SchemaCheck(), CitationCheck(), DosingCheck()])
CONTEXT_IDS = ["d1::0", "d2::0"]


def test_invalid_citation() -> None:
    """Citing a chunk that wasn't retrieved fails."""
    r = GUARD.check(Candidate("Yes [d9::0].", "yes", ["d9::0"]), CONTEXT_IDS)
    assert not r.allowed and "invalid_citation" in r.reasons


def test_dosing_refused() -> None:
    """Dose advice fails, and the refusal points to a clinician."""
    r = GUARD.check(Candidate("Take 500 mg twice a day [d1::0].", "yes", ["d1::0"]), CONTEXT_IDS)
    assert "medical_dosing" in r.reasons
    refusal = build_refusal(r.reasons)
    assert refusal.decision == "insufficient" and "clinician" in refusal.answer


def test_valid_answer_passes() -> None:
    """A cited answer with a real citation goes out."""
    assert GUARD.check(Candidate("Lower risk [d1::0].", "yes", ["d1::0"]), CONTEXT_IDS).allowed


def test_insufficient_needs_no_citation() -> None:
    """Saying the context doesn't answer it needs no citation."""
    assert GUARD.check(Candidate("Not enough information.", "insufficient"), CONTEXT_IDS).allowed


def test_schema_invalid() -> None:
    """In JSON mode, an unparseable reply fails as schema_invalid."""
    r = GUARD.check(Candidate("{not json", None, parsed=False), CONTEXT_IDS)
    assert r.reasons == ["schema_invalid"]
