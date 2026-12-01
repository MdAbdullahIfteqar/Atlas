"""Tests for the agent state and router (Commit 71). FakeLLM is scripted with router JSON."""

from typing import Any

from atlas.agents.graph import build_agent_graph
from atlas.agents.state import AgentDeps
from atlas.llm.fake import FakeLLM
from atlas.safety.approval import AutoDeny
from atlas.tools.registry import ToolRegistry


class EmptyRetriever:
    def retrieve(self, query: str, k: int = 5) -> list:
        return []


def _deps(responses: list[Any]) -> AgentDeps:
    """Scripted router; retrieval finds nothing and never rewrites (tests stop at routing)."""
    return AgentDeps(FakeLLM(responses=responses), EmptyRetriever(), None, ToolRegistry(),
                     AutoDeny(), settings={"max_rewrites": 0})  # fmt: skip


def _path(responses: list[Any], question: str = "Does metformin reduce cancer risk?") -> list:
    """Stream the graph and return the nodes visited, in order (one update per node)."""
    graph = build_agent_graph(_deps(responses))
    visited: list[str] = []
    for update in graph.stream({"question": question}, stream_mode="updates"):
        visited += [k for k in update if not k.startswith("_")]  # skip task results
    return visited[:2]  # router and the node it chose


def test_retrieve_route() -> None:
    """A "retrieve" decision visits router then retrieve."""
    visited = _path(['{"route": "retrieve", "reason": "factual"}'])
    assert visited == ["router", "retrieve"]


def test_tool_and_direct_routes() -> None:
    """ "tool" goes to act, "direct" to direct_answer."""
    assert _path(['{"route": "tool", "reason": "share"}']) == ["router", "act"]
    assert _path(['{"route": "direct", "reason": "hi"}'], "hello") == ["router", "direct_answer"]


def test_invalid_router_output_falls_back() -> None:
    """Two invalid replies -> retrieve, with an error recorded."""
    graph = build_agent_graph(_deps(["not json", '{"route": "fly"}']))
    out = graph.invoke({"question": "q"})
    assert out["route"] == "retrieve" and out["path"][:2] == ["router", "retrieve"]
    assert out["errors"] and "router" in out["errors"][0]


def test_every_node_reachable() -> None:
    """The compiled graph has all nodes, and each has an incoming edge."""
    g = build_agent_graph(_deps(["{}"])).get_graph()
    nodes = set(g.nodes) - {"__start__", "__end__"}
    assert {"router", "direct_answer", "retrieve", "act", "grade", "rewrite", "generate"} <= nodes
    targets = {e.target for e in g.edges}
    assert nodes <= targets
