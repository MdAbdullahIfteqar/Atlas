"""Tests for the corrective RAG loop (Commit 72): stub retrieval keyed by the query string."""

from typing import Any

from atlas.agents.graph import build_agent_graph, run_agent
from atlas.agents.nodes.retrieval import grade_documents
from atlas.agents.state import AgentDeps
from atlas.llm.fake import FakeLLM
from atlas.stores.base import Hit

ROUTE = '{"route": "retrieve", "reason": "factual"}'


class KeyedRetriever:
    """Returns hits whose scores depend on the query: "good" in it -> relevant (score 1)."""

    def __init__(self, relevant_by_query: dict[str, int]) -> None:
        self.relevant, self.calls = relevant_by_query, []

    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        self.calls.append(query)
        n = self.relevant.get(query, 0)
        return [Hit(f"d{i}::0", f"d{i}", 1.0 if i < n else -1.0, f"text {i}") for i in range(k)]


def _run(retriever: KeyedRetriever, rewrites: list[str]) -> dict[str, Any]:
    """Run the graph; out["path"] is cut after the first generate (the RAG loop only)."""
    llm = FakeLLM(responses=[ROUTE, *rewrites, "{}"])  # "{}": generation (not tested here)
    deps = AgentDeps(llm=llm, retriever=retriever, settings={"grade_threshold": 0.0})
    out = run_agent(build_agent_graph(deps), "Does metformin reduce cancer risk?")
    out["path"] = out["path"][: out["path"].index("generate") + 1]
    return out


def test_enough_relevant_goes_straight_to_generate() -> None:
    """3 relevant on the first query: no rewrite."""
    out = _run(KeyedRetriever({"Does metformin reduce cancer risk?": 3}), [])
    assert out["path"] == ["router", "retrieve", "grade", "generate"]
    assert out["rewrites"] == 0 and len(out["documents"]) == 3


def test_one_rewrite_then_generate() -> None:
    """0 relevant, then the rewritten query finds 2."""
    r = KeyedRetriever({"metformin neoplasm incidence": 2})
    out = _run(r, ["metformin neoplasm incidence"])
    assert out["rewrites"] == 1 and len(out["queries"]) == 2
    assert out["path"][-4:] == ["rewrite", "retrieve", "grade", "generate"]
    assert r.calls == ["Does metformin reduce cancer risk?", "metformin neoplasm incidence"]


def test_rewrites_are_bounded() -> None:
    """Never relevant: exactly 2 rewrites, then generate anyway."""
    out = _run(KeyedRetriever({}), ["q2", "q3", "q4"])
    assert out["rewrites"] == 2 and out["path"].count("retrieve") == 3
    assert out["path"][-1] == "generate" and len(out["path"]) == 10


def test_grade_by_cross_encoder_scores() -> None:
    """Scores [0.9, 0.1, 0.6] with threshold 0.5 keep 2 chunks."""

    class Reranker:
        def score(self, query: str, texts: list[str]) -> list[float]:
            return [0.9, 0.1, 0.6]

    docs = [{"chunk_id": f"c{i}", "text": f"t{i}", "score": 0.0} for i in range(3)]
    deps = AgentDeps(llm=None, reranker=Reranker(), settings={"grade_threshold": 0.5})
    out = grade_documents({"question": "q", "documents": docs}, deps)
    assert out["grades"] == [True, False, True]
    assert [d["chunk_id"] for d in out["documents"]] == ["c0", "c2"]
