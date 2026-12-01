"""Tests for generate, verify, finalize and act (Commit 73). Scripted models, stub tools."""

import json
from typing import Any

from pydantic import BaseModel

from atlas.agents.graph import build_agent_graph, run_agent
from atlas.agents.nodes.act import act
from atlas.agents.nodes.answer import generate
from atlas.agents.state import AgentDeps
from atlas.llm.fake import FakeLLM
from atlas.safety.approval import AutoApprove, AutoDeny
from atlas.stores.base import Hit
from atlas.tools.registry import Tool, ToolRegistry

DOCS = [{"chunk_id": f"d{i}::0", "doc_id": f"d{i}", "text": f"Metformin study {i}.", "score": 1.0}
        for i in (1, 2, 3)]  # fmt: skip
ROUTE = '{"route": "retrieve", "reason": "factual"}'


def _answer(cited: list[str], decision: str = "yes") -> str:
    return json.dumps({"answer": f"Lower risk {cited}.", "decision": decision,
                       "confidence": 0.8, "cited_chunk_ids": cited})  # fmt: skip


class DocsRetriever:
    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        return [Hit(d["chunk_id"], d["doc_id"], d["score"], d["text"]) for d in DOCS]


def _graph_run(responses: list[str]) -> dict[str, Any]:
    deps = AgentDeps(FakeLLM(responses=[ROUTE, *responses]), DocsRetriever(),
                     judge=lambda answer, contexts: 1.0)  # fmt: skip
    return run_agent(build_agent_graph(deps), "Does metformin reduce cancer risk?")


def test_generate_structured_answer() -> None:
    """A valid JSON reply becomes state.answer; citations come from the documents."""
    deps = AgentDeps(FakeLLM(responses=[_answer(["d1::0", "d2::0"])]))
    out = generate({"question": "q", "documents": DOCS}, deps)
    assert out["answer"]["decision"] == "yes"
    assert set(out["answer"]["cited_chunk_ids"]) <= {d["chunk_id"] for d in DOCS}


def test_verify_fails_then_regenerates() -> None:
    """An invalid citation fails verify; the second generation passes."""
    out = _graph_run([_answer(["d9::0"]), _answer(["d1::0"])])
    assert out["path"].count("generate") == 2 and out["path"][-1] == "finalize"
    assert out["verdict"]["passed"] and out["answer"]["cited_chunk_ids"] == ["d1::0"]


def test_two_failures_give_a_refusal() -> None:
    """Failing twice -> a refusal with decision "insufficient", no third generation."""
    out = _graph_run([_answer(["d9::0"]), _answer(["d8::0"]), _answer(["d1::0"])])
    assert out["path"].count("generate") == 2
    assert out["answer"]["decision"] == "insufficient" and not out["verdict"]["passed"]


class NoteArgs(BaseModel):
    title: str


def _act(gate: Any) -> tuple[dict[str, Any], list[str]]:
    saved: list[str] = []
    reg = ToolRegistry()

    def save(args: NoteArgs) -> dict[str, str]:
        saved.append(args.title)
        return {"id": "n1"}

    reg.register(Tool("notes__save_note", "Save a note.", NoteArgs, save, side_effect=True))
    call = {"tool_calls": [{"name": "notes__save_note", "arguments": {"title": "t"}}]}
    deps = AgentDeps(FakeLLM(responses=[call, "Saved."]), registry=reg, gate=gate)
    return act({"question": "save a note", "messages": []}, deps), saved


def test_act_runs_tools_through_the_gate() -> None:
    """AutoApprove: one executed step. AutoDeny: the step is recorded but not executed."""
    out, saved = _act(AutoApprove())
    assert len(out["tool_steps"]) == 1 and saved == ["t"]
    out, saved = _act(AutoDeny())
    assert out["tool_steps"][0]["approved"] is False and saved == []
    assert "not approved" in out["answer"]["answer"]


def test_full_graph_factual_question() -> None:
    """router -> retrieve -> grade -> generate -> verify -> finalize with a cited answer."""
    out = _graph_run([_answer(["d1::0", "d3::0"])])
    assert out["path"] == ["router", "retrieve", "grade", "generate", "verify", "finalize"]
    assert out["answer"]["cited_chunk_ids"] == ["d1::0", "d3::0"]
    assert out["messages"][-1].content == out["answer"]["answer"]
