"""Tests for the tool registry and built-in tools (Commit 59)."""

import pytest

from atlas.tools.builtin import CorpusTools, builtin_registry, safe_eval
from atlas.tools.registry import ToolArgError

REG = builtin_registry(CorpusTools(retriever=object(), corpus={"d1": "abstract one"}))


def test_openai_schemas() -> None:
    """Four tools; search_corpus requires query and bounds k to 1..20."""
    tools = REG.openai_tools()
    assert len(tools) == 4
    search = next(t["function"] for t in tools if t["function"]["name"] == "search_corpus")
    params = search["parameters"]
    assert params["required"] == ["query"]
    assert (params["properties"]["k"]["minimum"], params["properties"]["k"]["maximum"]) == (1, 20)


def test_invalid_args_named() -> None:
    """k=50 is rejected with a message naming k."""
    with pytest.raises(ToolArgError, match="k"):
        REG.validate("search_corpus", '{"query": "x", "k": 50}')


@pytest.mark.parametrize(
    ("expr", "value"), [("2*(3+4)", 14.0), ("2**10", 1024.0), ("-3 + 10 % 4", -1.0)]
)
def test_calculator_math(expr: str, value: float) -> None:
    """Arithmetic is evaluated."""
    assert safe_eval(expr) == value


@pytest.mark.parametrize("expr", ["__import__('os')", "a+1", "open('x')", "(1).real"])
def test_calculator_rejects_code(expr: str) -> None:
    """Names, calls and attributes are refused, never executed."""
    with pytest.raises(ToolArgError):
        safe_eval(expr)


def test_side_effect_flags() -> None:
    """Only send_message has side effects."""
    flags = {name: REG.get(name).side_effect for name in REG.names()}
    expected = {"calculate": False, "get_document": False, "search_corpus": False}
    assert flags == {**expected, "send_message": True}


def test_unknown_document() -> None:
    """get_document on an unknown id raises ToolArgError saying "not found"."""
    tool = REG.get("get_document")
    with pytest.raises(ToolArgError, match="not found"):
        tool.func(REG.validate("get_document", {"doc_id": "nope"}))
    assert tool.func(REG.validate("get_document", {"doc_id": "d1"})) == "abstract one"
