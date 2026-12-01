"""The agent's state: what every node reads and the updates it returns.

LangGraph merges each node's returned dict into the state. Fields with a reducer (Annotated
with a function) are combined instead of replaced: messages use add_messages (append, or
replace by id); path and errors are appended, and reset to [] when a turn starts (the input
passes None), so a long thread doesn't accumulate them.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph.message import add_messages

Route = Literal["direct", "retrieve", "tool", "plan", "refuse"]


def append_or_reset(old: list[Any] | None, new: list[Any] | None) -> list[Any]:
    """Reducer: None resets the list, anything else is appended."""
    if new is None:
        return []
    return (old or []) + list(new)


class AgentState(TypedDict, total=False):
    """Everything the agent knows about one conversation turn (and, with a thread, earlier ones)."""

    messages: Annotated[list[Any], add_messages]  # the conversation (LangChain messages)
    question: str  # the current user message
    route: Route  # router decision
    queries: list[str]  # the question, then each rewrite
    documents: list[dict[str, Any]]  # retrieved chunks {chunk_id, doc_id, text, score}
    grades: list[bool]  # relevance of each retrieved document, before filtering
    rewrites: int  # how many query rewrites so far
    answer: dict[str, Any] | None  # AtlasAnswer as a dict (or {"answer": text} for actions)
    verdict: dict[str, Any] | None  # {"passed": bool, "reasons": [...]}
    tool_steps: list[dict[str, Any]]  # tool calls made by the act node
    plan: list[str] | None  # sub-questions from the planner (Commit 75)
    sub_question: str  # a worker's input (sent by the planner)
    sub_answers: Annotated[list[dict[str, Any]], append_or_reset]  # {question, answer} per worker
    errors: Annotated[list[str], append_or_reset]  # problems we recovered from
    path: Annotated[list[str], append_or_reset]  # node names visited, in order
    context_reports: Annotated[list[dict[str, Any]], append_or_reset]  # token use per call


@dataclass
class AgentDeps:
    """What the nodes need, built once per graph. Unused parts may be None."""

    llm: Any
    retriever: Any = None  # .retrieve(query, k) -> hits
    reranker: Any = None  # .score(query, texts) -> scores (cross-encoder)
    registry: Any = None  # ToolRegistry (built-in + MCP tools)
    gate: Any = None  # ApprovalGate for side-effect tools
    settings: dict[str, Any] = field(default_factory=dict)  # grade_threshold, k, ...
    judge: Any = None  # groundedness judge(answer, contexts) -> 0..1; None = check off
    input_guard: Any = None  # Stage 9 InputGuard; a blocked message is refused before routing

    def get(self, key: str, default: Any) -> Any:
        """A setting with a default."""
        return self.settings.get(key, default)
