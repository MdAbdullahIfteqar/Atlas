"""Build the agent graph.

    graph = build_agent_graph(AgentDeps(llm=..., retriever=...))
    out = run_agent(graph, "Does metformin reduce cancer risk?")

Shape:
    START -> router -> direct_answer -> END
                    -> retrieve -> grade -> (rewrite -> retrieve)* -> generate -> verify
                         -> (generate -> verify, at most once more) -> finalize -> END
                    -> act -> END
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from functools import partial
from typing import Any

from langgraph.graph import END, START, StateGraph

from atlas.agents.nodes.act import act
from atlas.agents.nodes.answer import decide_after_verify, direct_answer, finalize, generate, verify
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


def build_agent_graph(deps: AgentDeps, checkpointer: Any = None) -> Any:
    """The compiled agent graph; with a checkpointer, runs need {"configurable": {"thread_id"}}."""
    g = StateGraph(AgentState)

    def add(name: str, fn: Any) -> None:
        g.add_node(name, partial(fn, deps=deps))

    add("router", route_question)
    add("direct_answer", direct_answer)
    add("act", act)
    add("retrieve", retrieve)
    add("grade", grade_documents)
    add("rewrite", rewrite_query)
    add("generate", generate)
    add("verify", verify)
    add("finalize", finalize)

    g.add_edge(START, "router")
    g.add_conditional_edges(
        "router", lambda s: ROUTE_TO_NODE[s["route"]], list(ROUTE_TO_NODE.values())
    )
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges(
        "grade", partial(decide_after_grading, deps=deps), ["rewrite", "generate"]
    )
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", "verify")
    g.add_conditional_edges("verify", decide_after_verify, ["generate", "finalize"])
    for name in ("direct_answer", "act", "finalize"):
        g.add_edge(name, END)
    return g.compile(checkpointer=checkpointer)


def run_agent(graph: Any, question: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Invoke the graph on one question; returns the final state."""
    state = {"question": question, "messages": [{"role": "user", "content": question}]}
    return graph.invoke({**state, **TURN_RESET}, config=config)
