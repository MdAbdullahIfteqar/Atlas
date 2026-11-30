"""Tests for prompt v003_rag (Commit 24): registered, renders both values, matches its snapshot.

Why a snapshot: results are tied to a prompt's hash, so a released prompt must never change.
If this snapshot test fails, don't update the snapshot: revert the edit and add a new version
(v004_...yaml) instead, so runs made with v003 stay comparable.
"""

from pathlib import Path

from atlas.prompts import list_prompts, load_prompt

SNAPSHOT = Path(__file__).resolve().parent / "fixtures" / "snapshots" / "v003_rag.txt"
CONTEXT = "[d1::0] Metformin was linked to lower cancer risk."
QUESTION = "Does metformin reduce cancer risk?"


def _render_text(context: str, question: str) -> str:
    """Render v003_rag into one string: each message under a '--- role ---' header."""
    msgs = load_prompt("v003_rag").render(context=context, question=question)
    return "\n\n".join(f"--- {m['role']} ---\n{m['content']}" for m in msgs) + "\n"


def test_registered() -> None:
    """v003_rag is in the registry."""
    assert "v003_rag" in list_prompts()


def test_renders_values_and_answer_rule() -> None:
    """Context and question appear in the user message; the system message sets the Answer rule."""
    system, user = load_prompt("v003_rag").render(context="[d1::0] foo", question="bar?")
    assert "[d1::0] foo" in user["content"] and "bar?" in user["content"]
    assert "Answer:" in system["content"]


def test_matches_snapshot() -> None:
    """The rendered prompt for a fixed input is byte-for-byte the stored snapshot."""
    expected = (
        SNAPSHOT.read_bytes().decode("utf-8").replace("\r\n", "\n")
    )  # tolerate CRLF checkouts
    assert _render_text(CONTEXT, QUESTION) == expected
