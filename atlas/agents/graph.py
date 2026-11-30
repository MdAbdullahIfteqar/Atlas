"""Build the agent graph.

    graph = build_agent_graph(AgentDeps(llm=..., retriever=...))
    out = run_agent(graph, "Does metformin reduce cancer risk?")

Shape:
    START -> router -> direct_answer -> END
                    -> retrieve -> grade -> (rewrite -> retrieve)* -> generate -> END
                    -> act -> END
Later commits replace the placeholders (generate, direct_answer, act) with real nodes.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from functools import partial
from typing import Any

from langgraph.graph import END, START, StateGraph

from atlas.agents.nodes.retrieval import (
    decide_after_grading,
    grade_documents,
    retrieve,
    rewrite_query,
)
from atlas.agents.nodes.router import route_question
from atlas.agents.state import AgentDeps, AgentState

ROUTE_TO_NODE = {"direct": "direct_answer", "retrieve": "retrieve", "tool": "act"}
# Per-turn fields cleared at the start of every run (a thread keeps messages, not these).
TURN_RESET: dict[str, Any] = {
    "queries": [], "documents": [], "grades": [], "rewrites": 0, "answer": None,
    "verdict": None, "tool_steps": [], "plan": None, "errors": None, "path": None,
}  # fmt: skip


def _placeholder(name: str) -> Any:
    """A node that only records that it ran (replaced in later commits)."""

    def node(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
        return {"path": [name], "answer": {"answer": f"({name} not implemented yet)"}}

    return node


def build_agent_graph(deps: AgentDeps) -> Any:
    """The compiled agent graph."""
    g = StateGraph(AgentState)

    def add(name: str, fn: Any) -> None:
        g.add_node(name, partial(fn, deps=deps))

    add("router", route_question)
    add("direct_answer", _placeholder("direct_answer"))
    add("act", _placeholder("act"))
    add("retrieve", retrieve)
    add("grade", grade_documents)
    add("rewrite", rewrite_query)
    add("generate", _placeholder("generate"))

    g.add_edge(START, "router")
    g.add_conditional_edges(
        "router", lambda s: ROUTE_TO_NODE[s["route"]], list(ROUTE_TO_NODE.values())
    )
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges(
        "grade", partial(decide_after_grading, deps=deps), ["rewrite", "generate"]
    )
    g.add_edge("rewrite", "retrieve")
    for name in ("direct_answer", "act", "generate"):
        g.add_edge(name, END)
    return g.compile()


def run_agent(graph: Any, question: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Invoke the graph on one question; returns the final state."""
    state = {"question": question, "messages": [{"role": "user", "content": question}]}
    return graph.invoke({**state, **TURN_RESET}, config=config)
