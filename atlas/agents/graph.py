"""Build the agent graph.

    graph = build_agent_graph(AgentDeps(llm=..., retriever=...))
    out = graph.invoke({"question": "Does metformin reduce cancer risk?"})

Shape (Commit 71): START -> router -> direct_answer | retrieve | act -> END.
Later commits replace the placeholders with real nodes.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from functools import partial
from typing import Any

from langgraph.graph import END, START, StateGraph

from atlas.agents.nodes.router import route_question
from atlas.agents.state import AgentDeps, AgentState

ROUTE_TO_NODE = {"direct": "direct_answer", "retrieve": "retrieve", "tool": "act"}


def _placeholder(name: str) -> Any:
    """A node that only records that it ran (replaced in later commits)."""

    def node(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
        return {"path": [name], "answer": {"answer": f"({name} not implemented yet)"}}

    return node


def build_agent_graph(deps: AgentDeps) -> Any:
    """The compiled agent graph."""
    g = StateGraph(AgentState)
    g.add_node("router", partial(route_question, deps=deps))
    for name in ROUTE_TO_NODE.values():
        g.add_node(name, partial(_placeholder(name), deps=deps))
    g.add_edge(START, "router")
    g.add_conditional_edges(
        "router", lambda s: ROUTE_TO_NODE[s["route"]], list(ROUTE_TO_NODE.values())
    )
    for name in ROUTE_TO_NODE.values():
        g.add_edge(name, END)
    return g.compile()


def run_agent(graph: Any, question: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Invoke the graph on one question; returns the final state."""
    state = {"question": question, "messages": [{"role": "user", "content": question}]}
    return graph.invoke(state, config=config)
