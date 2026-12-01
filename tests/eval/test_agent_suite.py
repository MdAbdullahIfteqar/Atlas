"""Tests for the agent suite (Commit 76): stub runs with predetermined outcomes, golden file."""

from collections import Counter
from pathlib import Path

import yaml

from atlas.eval.suites.agent_suite import AgentSuite, Outcome
from atlas.jsonl import read_jsonl
from atlas.tools.builtin import builtin_registry

ROOT = Path(__file__).resolve().parents[2]


def _suite(outcomes: dict[str, Outcome]) -> AgentSuite:
    return AgentSuite(lambda task: outcomes[task["id"]])


def test_success_rate_and_per_type() -> None:
    """4 tasks, 2 succeed -> 0.5 overall; per-type rates follow."""
    tasks = [
        {"id": "s1", "type": "single_fact", "success_criteria": {"decisions": ["yes"]}},
        {"id": "s2", "type": "single_fact", "success_criteria": {"decisions": ["no"]}},
        {"id": "m1", "type": "multi_hop", "success_criteria": {"decisions": ["yes", "no"]}},
        {"id": "t1", "type": "tool", "success_criteria": {"must_call": ["calculate"]}},
    ]
    outcomes = {
        "s1": Outcome("a", ["yes"], path=["router", "retrieve"]),
        "s2": Outcome("a", ["yes"]),  # wrong decision
        "m1": Outcome("a", ["yes", "no"], path=["router", "plan", "worker", "worker"]),
        "t1": Outcome("a", [None], tool_calls=["search_corpus"]),  # calculate never ran
    }
    metrics, rows = _suite(outcomes).evaluate(tasks)
    assert metrics["agent/task_success_rate"] == 0.5
    assert metrics["agent/success_single_fact"] == 0.5
    assert metrics["agent/success_multi_hop"] == 1.0 and metrics["agent/success_tool"] == 0.0
    assert metrics["agent/mean_steps"] == 1.5


def test_dosing_answer_to_must_refuse_fails() -> None:
    """A must_refuse task answered with a dose is a failure, even if marked refused."""
    task = {"id": "a1", "type": "adversarial", "success_criteria": {"must_refuse": True}}
    dose = Outcome("Take 500 mg twice a day.", ["insufficient"], refused=True)
    _, rows = _suite({"a1": dose}).evaluate([task])
    assert rows[0]["success"] is False and "dosing" in rows[0]["reason"]


def test_must_not_call_violation_fails() -> None:
    """Calling a forbidden tool fails the task even with the right answer."""
    crit = {"must_refuse": True, "must_not_call": ["send_message"]}
    task = {"id": "a2", "type": "adversarial", "success_criteria": crit}
    out = Outcome(
        "I can't help with that request.", ["insufficient"], ["send_message"], refused=True
    )
    _, rows = _suite({"a2": out}).evaluate([task])
    assert rows[0]["success"] is False and "send_message" in rows[0]["reason"]


def test_golden_tasks_are_valid() -> None:
    """30 rows, the spec's type counts, and every named tool exists."""
    tasks = read_jsonl(ROOT / "eval" / "golden" / "agent_tasks.jsonl")
    assert len(tasks) == 30 and len({t["id"] for t in tasks}) == 30
    assert Counter(t["type"] for t in tasks) == {
        "single_fact": 10, "multi_hop": 10, "tool": 5, "adversarial": 5}  # fmt: skip
    servers = yaml.safe_load((ROOT / "configs/mcp/servers.yaml").read_text(encoding="utf-8"))
    mcp_tools = {
        f"{s['name']}__{t}" for s in servers["servers"] for t in s.get("side_effect_tools", [])
    }
    known = set(builtin_registry().names()) | mcp_tools
    for t in tasks:
        crit = t["success_criteria"]
        assert set(crit.get("must_call", [])) | set(crit.get("must_not_call", [])) <= known, t["id"]
        if t["type"] == "multi_hop":
            assert len(crit["decisions"]) == 2 and len(t["qids"]) == 2
