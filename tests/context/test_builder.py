"""Tests for the ContextBuilder (Commit 87). The default whitespace tokenizer: 1 word = 1 token."""

import pytest

from atlas.context.builder import BudgetError, ContextBuilder, ContextParts


def words(n: int, tag: str = "w") -> str:
    """A text of exactly n tokens."""
    return " ".join(f"{tag}{i}" for i in range(n))


def test_lowest_ranked_docs_are_dropped() -> None:
    """Budget 100: system 20 + instructions 10 + two 30-token docs = 90; 3 docs dropped."""
    docs = [{"id": f"c{i}", "text": words(30)} for i in range(5)]
    parts = ContextParts(system=words(20), instructions=words(10), documents=docs)
    messages, report = ContextBuilder(budgets={"generate": 100}).build("generate", parts)
    assert report["used"] == 90 and report["dropped_items"] == ["c2", "c3", "c4"]
    context = next(m for m in messages if m["layer"] == "documents")["content"]
    assert "[c0]" in context and "[c1]" in context and "[c2]" not in context


def test_long_doc_is_truncated_with_marker() -> None:
    """A 500-token doc with max_chunk_tokens 50 keeps 50 tokens plus a marker."""
    builder = ContextBuilder(budgets={"generate": 1000}, max_chunk_tokens=50)
    messages, report = builder.build(
        "generate", ContextParts(documents=[{"id": "c", "text": words(500)}])
    )
    assert report["tokens_per_layer"]["documents"] == 50
    assert "[truncated 450 tokens]" in messages[0]["content"] and "w49 " in messages[0]["content"]


def test_long_tool_result_is_truncated() -> None:
    """A tool result over the limit is cut, with "[truncated" in the text."""
    builder = ContextBuilder(budgets={"act": 1000}, max_tool_tokens=20)
    messages, _ = builder.build("act", ContextParts(tools=[("search_corpus", words(200))]))
    assert "[truncated 180 tokens]" in messages[-1]["content"]


def test_layer_order() -> None:
    """system -> instructions -> documents -> memory -> recent -> tools."""
    parts = ContextParts(
        system="s",
        instructions="i",
        documents=[{"id": "c", "text": "d"}],
        memory="m",
        recent=[("user", "u"), ("assistant", "a")],
        tools=[("calc", "42")],
    )
    messages, _ = ContextBuilder().build("generate", parts)
    assert [m["layer"] for m in messages] == [
        "system",
        "instructions",
        "documents",
        "memory",
        "recent",
        "recent",
        "tools",
    ]


def test_system_is_never_dropped() -> None:
    """When even the system layer doesn't fit: a clear BudgetError, not a silent drop."""
    with pytest.raises(BudgetError, match="system"):
        ContextBuilder(budgets={"router": 10}).build("router", ContextParts(system=words(20)))
