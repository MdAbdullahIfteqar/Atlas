"""ContextBuilder: assemble a model call's messages from layers, within a token budget per node.

    builder = ContextBuilder(budgets={"generate": 3000, "router": 800, "rewrite": 600})
    messages, report = builder.build("generate", ContextParts(
        system="...", instructions="...", documents=[{"id": "c1", "text": "..."}, ...],
        memory="...", recent=[("user", "..."), ...], tools=[("search_corpus", "...")]))

Layers, in priority order (and in this order in the output):
    system        fixed; never dropped (if it alone exceeds the budget: BudgetError)
    instructions  the task instructions; never dropped
    documents     retrieved chunks in rank order; each cut to max_chunk_tokens, then the
                  lowest-ranked are dropped until the rest fit
    memory        the conversation summary, if it fits
    recent        recent messages, newest kept first
    tools         tool results, each cut to max_tool_tokens with "[truncated N tokens]"
report = {tokens_per_layer, dropped_items, budget, used}. Token counts use the tokenizer given
(WhitespaceTokenizer by default: words, a close-enough proxy; pass HFTokenizer for exact counts).
Delimiters and labels added around layers are not counted.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

DEFAULT_BUDGETS = {"generate": 3000, "router": 800, "rewrite": 600, "act": 4000, "direct": 1000}
LAYERS = ("system", "instructions", "documents", "memory", "recent", "tools")


class BudgetError(ValueError):
    """The fixed layers (system + instructions) alone exceed the node's budget."""


class Tokenizer(Protocol):
    """Counts and truncates tokens."""

    def count(self, text: str) -> int: ...

    def truncate(self, text: str, n: int) -> str: ...


class WhitespaceTokenizer:
    """Words as tokens: fast, dependency-free, roughly 0.75 of a BPE token count."""

    def count(self, text: str) -> int:
        """Number of words."""
        return len(text.split())

    def truncate(self, text: str, n: int) -> str:
        """The first n words."""
        return " ".join(text.split()[:n])


class HFTokenizer:
    """Exact counts with a Hugging Face tokenizer (lazy import)."""

    def __init__(self, name: str) -> None:
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)

    def count(self, text: str) -> int:
        """Number of model tokens."""
        return len(self.tok.encode(text, add_special_tokens=False))

    def truncate(self, text: str, n: int) -> str:
        """The first n model tokens, decoded."""
        return self.tok.decode(self.tok.encode(text, add_special_tokens=False)[:n])


@dataclass
class ContextParts:
    """The candidate content for one call."""

    system: str = ""
    instructions: str = ""
    documents: list[dict[str, Any]] = field(default_factory=list)  # {"id", "text"}, ranked
    memory: str | None = None
    recent: list[tuple[str, str]] = field(default_factory=list)  # (role, content), oldest first
    tools: list[tuple[str, str]] = field(default_factory=list)  # (tool name, result text)


class ContextBuilder:
    """Fits ContextParts into a node's budget and returns chat messages plus a report."""

    def __init__(
        self,
        tokenizer: Tokenizer | None = None,
        budgets: dict[str, int] | None = None,
        max_chunk_tokens: int = 400,
        max_tool_tokens: int = 500,
    ) -> None:
        self.tok = tokenizer or WhitespaceTokenizer()
        self.budgets = {**DEFAULT_BUDGETS, **(budgets or {})}
        self.max_chunk_tokens, self.max_tool_tokens = max_chunk_tokens, max_tool_tokens

    def _cut(self, text: str, limit: int) -> tuple[str, int]:
        """(text cut to limit tokens + a marker, its token count before the marker)."""
        n = self.tok.count(text)
        if n <= limit:
            return text, n
        return f"{self.tok.truncate(text, limit)} [truncated {n - limit} tokens]", limit

    def fit_documents(
        self, node: str, documents: list[dict[str, Any]], reserved: int = 0
    ) -> tuple[list[dict[str, Any]], list[str], int]:
        """(kept docs with cut text, dropped ids, tokens used) within budget - reserved."""
        room = self.budgets[node] - reserved
        kept, dropped, used = [], [], 0
        for doc in documents:  # rank order: the best first
            text, n = self._cut(doc["text"], self.max_chunk_tokens)
            if used + n <= room:
                kept.append({**doc, "text": text})
                used += n
            else:
                dropped.append(str(doc.get("id", doc.get("chunk_id", "?"))))
        return kept, dropped, used

    def build(self, node: str, parts: ContextParts) -> tuple[list[dict[str, str]], dict[str, Any]]:
        """Messages in layer order, and the report."""
        budget = self.budgets[node]
        tokens = {layer: 0 for layer in LAYERS}
        tokens["system"] = self.tok.count(parts.system)
        tokens["instructions"] = self.tok.count(parts.instructions)
        fixed = tokens["system"] + tokens["instructions"]
        if fixed > budget:
            raise BudgetError(f"{node}: system + instructions need {fixed} tokens, budget {budget}")
        docs, dropped, tokens["documents"] = self.fit_documents(node, parts.documents, fixed)
        used = fixed + tokens["documents"]

        memory = None
        if parts.memory:
            n = self.tok.count(parts.memory)
            if used + n <= budget:
                memory, tokens["memory"], used = parts.memory, n, used + n
            else:
                dropped.append("memory")
        recent: list[tuple[str, str]] = []
        for role, content in reversed(parts.recent):  # newest first
            n = self.tok.count(content)
            if used + n > budget:
                dropped.append(f"recent:{role}")
                continue
            recent.insert(0, (role, content))
            tokens["recent"] += n
            used += n
        tools = []
        for name, result in parts.tools:
            text, n = self._cut(result, self.max_tool_tokens)
            if used + n > budget:
                dropped.append(f"tool:{name}")
                continue
            tools.append((name, text))
            tokens["tools"] += n
            used += n

        messages: list[dict[str, str]] = []
        if parts.system:
            messages.append({"role": "system", "content": parts.system, "layer": "system"})
        if parts.instructions:
            messages.append(
                {"role": "system", "content": parts.instructions, "layer": "instructions"}
            )
        if docs:
            body = "\n\n".join(f"[{d.get('id', d.get('chunk_id'))}] {d['text']}" for d in docs)
            messages.append({"role": "user", "content": f"Context:\n{body}", "layer": "documents"})
        if memory:
            messages.append({"role": "system", "content": f"Memory: {memory}", "layer": "memory"})
        messages += [{"role": r, "content": c, "layer": "recent"} for r, c in recent]
        messages += [
            {"role": "user", "content": f"Tool result ({n}): {t}", "layer": "tools"}
            for n, t in tools
        ]
        report = {
            "node": node,
            "budget": budget,
            "used": used,
            "tokens_per_layer": tokens,
            "dropped_items": dropped,
        }
        return messages, report
