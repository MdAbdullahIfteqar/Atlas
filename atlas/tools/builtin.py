"""Built-in tools: corpus search, document lookup, a safe calculator and (later) messaging.

    registry = builtin_registry()          # all four registered

search_corpus and get_document use the default retrieval pipeline (configs/default.yaml),
built lazily on first use; tests pass their own retriever and corpus.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from atlas.tools.registry import Tool, ToolArgError, ToolRegistry


class SearchArgs(BaseModel):
    """Arguments of search_corpus."""

    query: str = Field(min_length=1, description="What to search for.")
    k: int = Field(default=5, ge=1, le=20, description="How many chunks to return (1-20).")


class DocumentArgs(BaseModel):
    """Arguments of get_document."""

    doc_id: str = Field(min_length=1, description="A document id, e.g. pmid-21645374.")


class CalculateArgs(BaseModel):
    """Arguments of calculate."""

    expression: str = Field(min_length=1, max_length=200, description="Arithmetic, e.g. 2*(3+4).")


class MessageArgs(BaseModel):
    """Arguments of send_message."""

    channel: str = Field(min_length=1, description="Channel name, e.g. #research.")
    text: str = Field(min_length=1, max_length=3000)


# ------------------------------------------------------------------ safe calculator
_OPS: dict[type, Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval(expression: str) -> float:
    """Evaluate arithmetic only: numbers, + - * / ** %, parentheses, unary minus.

    The expression is parsed into a syntax tree and only those node types are evaluated, so
    names, calls, attributes and imports are rejected, never run.
    """
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolArgError(f"calculate: not an arithmetic expression ({exc.msg})") from exc

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:  # keep results reasonable
                raise ToolArgError("calculate: exponent too large")
            return float(_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return float(_OPS[type(node.op)](ev(node.operand)))
        kind = type(node).__name__
        raise ToolArgError(f"calculate: {kind} is not allowed (numbers and + - * / ** % only)")

    try:
        return ev(tree)
    except ZeroDivisionError as exc:
        raise ToolArgError("calculate: division by zero") from exc


# ------------------------------------------------------------------ the tools
class CorpusTools:
    """search_corpus / get_document over a retriever and the corpus (built lazily)."""

    def __init__(self, retriever: Any = None, corpus: dict[str, str] | None = None) -> None:
        self._retriever, self._corpus = retriever, corpus

    def retriever(self) -> Any:
        """The default retrieval pipeline (built on first use)."""
        if self._retriever is None:
            from atlas.config import load_config
            from atlas.retrieve.pipeline import build_retriever

            self._retriever = build_retriever(load_config("configs/default.yaml"))
        return self._retriever

    def corpus(self) -> dict[str, str]:
        """doc_id -> abstract text (loaded on first use)."""
        if self._corpus is None:
            from atlas.ingest.corpus import load_corpus

            self._corpus = {d["doc_id"]: d["text"] for d in load_corpus()}
        return self._corpus

    def search(self, args: SearchArgs) -> list[dict[str, Any]]:
        """Top-k chunks: id, text (first 500 chars) and score."""
        return [
            {"chunk_id": h.chunk_id, "text": h.text[:500], "score": round(h.score, 4)}
            for h in self.retriever().retrieve(args.query, args.k)
        ]

    def get_document(self, args: DocumentArgs) -> str:
        """The full abstract. An unknown id raises ToolArgError("... not found"), so the model
        is told (as a tool error) to use an id from the search results instead."""
        doc = self.corpus().get(args.doc_id)
        if doc is None:
            raise ToolArgError(f"get_document: document {args.doc_id!r} not found")
        return doc


def calculate_sandboxed(args: CalculateArgs) -> Any:
    """safe_eval in a separate, limited process with no secrets (atlas.safety.sandbox)."""
    from atlas.safety.sandbox import run_sandboxed

    return run_sandboxed(
        "atlas.tools.builtin:safe_eval", {"expression": args.expression}, timeout_s=5, mem_mb=200
    )


def send_message(args: MessageArgs) -> Any:
    """Post a message (wired to the Slack MCP server in Stage 10)."""
    raise NotImplementedError("wired to MCP in Stage 10")


def builtin_registry(corpus_tools: CorpusTools | None = None) -> ToolRegistry:
    """A registry with the four built-in tools."""
    ct = corpus_tools or CorpusTools()
    reg = ToolRegistry()
    reg.register(
        Tool(
            "search_corpus",
            "Search the PubMed corpus; returns the best chunks.",
            SearchArgs,
            ct.search,
        )
    )
    reg.register(
        Tool(
            "get_document",
            "Get the full abstract of a document by doc_id.",
            DocumentArgs,
            ct.get_document,
        )
    )
    reg.register(
        Tool(
            "calculate",
            "Evaluate an arithmetic expression (+ - * / ** %).",
            CalculateArgs,
            calculate_sandboxed,
        )
    )
    reg.register(
        Tool(
            "send_message",
            "Post a message to a team channel (needs approval).",
            MessageArgs,
            send_message,
            side_effect=True,
        )
    )
    return reg
