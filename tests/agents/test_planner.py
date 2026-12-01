"""Tests for the planner and parallel workers (Commit 75).

Workers run in parallel, so the model answers by content (which prompt, which sub-question)
instead of from a fixed script.
"""

import json
import threading
from typing import Any

from atlas.agents.graph import build_agent_graph, run_agent
from atlas.agents.nodes.planner import MAX_STEPS, plan
from atlas.agents.state import AgentDeps
from atlas.llm.base import GenerationResult
from atlas.stores.base import Hit

QUESTION = "Does metformin reduce cancer risk, and does it affect B12 levels?"
DOCS = {"cancer": ["c1::0", "c2::0"], "B12": ["b1::0", "b2::0"]}


def _answer(cited: list[str], decision: str = "yes") -> str:
    return json.dumps({"answer": f"Supported {cited}.", "decision": decision,
                       "confidence": 0.8, "cited_chunk_ids": cited})  # fmt: skip


class PlanLLM:
    """Router -> plan; planner -> self.steps; generation cites the topic's chunks."""

    model = "rule"

    def __init__(self, steps: list[str], bad_topic: str | None = None) -> None:
        self.steps, self.bad_topic = steps, bad_topic
        self.lock, self.generations = threading.Lock(), 0

    def generate(self, messages: Any, **params: Any) -> GenerationResult:
        system = messages[0].content if messages[0].role == "system" else ""
        user = "\n".join(m.content for m in messages if m.role == "user")
        if "You route messages" in system:
            text = json.dumps({"route": "plan", "reason": "two parts"})
        elif "sub-questions" in system:
            text = json.dumps({"steps": self.steps})
        elif "You combine answers" in system:
            cites = [c for ids in DOCS.values() for c in ids if c in user] + ["zz::9"]
            text = _answer(cites, "maybe")  # zz::9 was in no sub-answer: must be dropped
        else:  # worker generation
            with self.lock:
                self.generations += 1
            topic = next((t for t in DOCS if t in user.split("Question:")[-1]), "cancer")
            cited = ["bad::0"] if topic == self.bad_topic else DOCS[topic][:1]
            text = _answer(cited)
        return GenerationResult(text, "fake", "rule", 0, 0, 0.0, None)


class TopicRetriever:
    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        topic = "B12" if "B12" in query else "cancer"
        return [Hit(c, c.split("::")[0], 1.0, f"{topic} text") for c in DOCS[topic]]


def _run(llm: PlanLLM, question: str = QUESTION, heuristic: bool = True) -> dict[str, Any]:
    settings = {"plan_heuristic": heuristic}
    deps = AgentDeps(llm, TopicRetriever(), settings=settings, judge=lambda a, c: 1.0)
    return run_agent(build_agent_graph(deps), question)


def test_two_part_question() -> None:
    """2 steps -> 2 workers -> synthesize; citations limited to the sub-answers'."""
    llm = PlanLLM(["Does metformin reduce cancer risk?", "Does metformin affect B12 levels?"])
    out = _run(llm)
    assert out["path"].count("worker") == 2 and out["path"][-1] == "synthesize"
    used = {c for s in out["sub_answers"] for c in s["answer"]["cited_chunk_ids"]}
    assert set(out["answer"]["cited_chunk_ids"]) <= used  # zz::9 (in no sub-answer) dropped
    assert used == {"c1::0", "b1::0"}


def test_single_step_plan() -> None:
    """A single-part question routed to plan still works with one worker."""
    llm = PlanLLM(["Does metformin reduce cancer risk?"])
    # Heuristic off: it would (rightly) send a single question to retrieve, not plan.
    out = _run(llm, "Does metformin reduce cancer risk?", heuristic=False)
    assert out["path"].count("worker") == 1 and out["answer"]["cited_chunk_ids"] == ["c1::0"]


def test_long_plan_is_truncated() -> None:
    """6 steps from the model are cut to MAX_STEPS (4), with a note in errors."""
    llm = PlanLLM([f"part {i} about cancer?" for i in range(6)])
    out = plan({"question": QUESTION}, AgentDeps(llm))
    assert len(out["plan"]) == MAX_STEPS == 4 and "truncated" in out["errors"][0]


def test_failed_worker_reports_the_gap() -> None:
    """The B12 worker fails verification twice -> "insufficient"; synthesis names the gap."""
    steps = ["Does metformin reduce cancer risk?", "Does metformin affect B12 levels?"]
    out = _run(PlanLLM(steps, bad_topic="B12"))
    by_q = {s["question"]: s["answer"] for s in out["sub_answers"]}
    assert by_q[steps[1]]["decision"] == "insufficient"
    assert "No evidence was found for: Does metformin affect B12 levels?" in out["answer"]["answer"]
