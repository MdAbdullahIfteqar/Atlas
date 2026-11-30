"""Tests for checkpointer memory and human-in-the-loop approval (Commit 74).

The model is rule-based (it answers by which prompt it gets), because replays after a resume
and summary calls would throw a fixed script out of order.
"""

import json
from pathlib import Path
from typing import Any

from langgraph.types import Command
from pydantic import BaseModel

from atlas.agents.graph import build_agent_graph, run_agent
from atlas.agents.memory import SUMMARY_ID, InterruptGate, build_checkpointer
from atlas.agents.state import AgentDeps
from atlas.llm.base import GenerationResult
from atlas.tools.registry import Tool, ToolRegistry

POST = "atlas-slack__post_message"


class RuleLLM:
    """Routes by keywords, calls post_message once in act, summarizes on request."""

    model = "rule"

    def __init__(self) -> None:
        self.summaries = 0

    def _result(self, text: str = "", tool_calls: list | None = None) -> GenerationResult:
        return GenerationResult(text, "fake", "rule", 0, 0, 0.0, None, tool_calls)

    def generate(self, messages: Any, **params: Any) -> GenerationResult:
        system = messages[0].content if messages[0].role == "system" else ""
        last = messages[-1].content
        if "You route messages" in system:
            question = next(m.content for m in messages if m.role == "user")
            route = "tool" if any(w in question for w in ("share", "post")) else "direct"
            return self._result(json.dumps({"route": route, "reason": "rule"}))
        if "Summarize the conversation" in system:
            self.summaries += 1
            return self._result(f"summary {self.summaries}")
        if "with tools" in system:  # act
            if not any(m.role == "tool" for m in messages):
                args = {"channel": "#research", "text": "Metformin: maybe [d1::0]"}
                call = {"id": "c1", "name": POST, "arguments_json": json.dumps(args)}
                return self._result(tool_calls=[call])
            return self._result("Not sent." if "denied" in last else "Posted.")
        return self._result(f"reply to: {last[:40]}")


class PostArgs(BaseModel):
    channel: str
    text: str


def _setup(db: Path) -> tuple[Any, list[dict[str, Any]]]:
    posted: list[dict[str, Any]] = []
    reg = ToolRegistry()

    def post(args: PostArgs) -> dict[str, str]:
        posted.append(args.model_dump())
        return {"ts": "1.0"}

    reg.register(Tool(POST, "Post to Slack.", PostArgs, post, side_effect=True))
    deps = AgentDeps(RuleLLM(), registry=reg, gate=InterruptGate())
    return build_agent_graph(deps, checkpointer=build_checkpointer(db)), posted


def _cfg(thread: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread}}


def test_threads_keep_their_own_memory(tmp_path: Path) -> None:
    """The second turn on t1 sees the first exchange; t2 starts empty."""
    graph, _ = _setup(tmp_path / "cp.db")
    run_agent(graph, "Does metformin reduce cancer risk?", _cfg("t1"))
    run_agent(graph, "and what about in women?", _cfg("t1"))
    run_agent(graph, "and what about in women?", _cfg("t2"))
    t1 = [m.content for m in graph.get_state(_cfg("t1")).values["messages"]]
    t2 = [m.content for m in graph.get_state(_cfg("t2")).values["messages"]]
    assert t1[0] == "Does metformin reduce cancer risk?" and len(t1) == 4
    assert "Does metformin reduce cancer risk?" not in t2 and len(t2) == 2


def test_side_effect_interrupts(tmp_path: Path) -> None:
    """A post request stops before the tool runs, with the pending action."""
    graph, posted = _setup(tmp_path / "cp.db")
    out = run_agent(graph, "share the evidence in #research", _cfg("t1"))
    (pending,) = out["__interrupt__"]
    assert pending.value["tool"] == POST and graph.get_state(_cfg("t1")).next
    assert posted == []


def test_resume_approved_and_denied(tmp_path: Path) -> None:
    """Approved: posted exactly once. Denied (fresh thread): not posted, and the reply says so."""
    graph, posted = _setup(tmp_path / "cp.db")
    run_agent(graph, "share the evidence in #research", _cfg("a"))
    out = graph.invoke(Command(resume={"approved": True}), _cfg("a"))
    assert len(posted) == 1 and out["answer"]["answer"].startswith("Posted.")

    run_agent(graph, "share the evidence in #research", _cfg("b"))
    out = graph.invoke(Command(resume={"approved": False}), _cfg("b"))
    assert len(posted) == 1 and "not approved" in out["answer"]["answer"]


def test_resume_after_restart(tmp_path: Path) -> None:
    """A new graph on the same database resumes an interrupted thread."""
    db = tmp_path / "cp.db"
    graph, _ = _setup(db)
    run_agent(graph, "share the evidence in #research", _cfg("t1"))
    graph2, posted2 = _setup(db)  # "restart": new objects, same checkpoint file
    out = graph2.invoke(Command(resume={"approved": True, "edited_args": None}), _cfg("t1"))
    assert len(posted2) == 1 and out["tool_steps"][0]["approved"] is True


def test_old_turns_are_compacted(tmp_path: Path) -> None:
    """After 8 turns: one summary message plus the last 6 turns (12 messages)."""
    graph, _ = _setup(tmp_path / "cp.db")
    for i in range(1, 9):
        run_agent(graph, f"question {i}", _cfg("t1"))
    messages = graph.get_state(_cfg("t1")).values["messages"]
    assert messages[0].id == SUMMARY_ID and len(messages) == 13
    assert messages[1].content == "question 3" and messages[-2].content == "question 8"
