"""Tests for atlas.tools.loop (Commit 60), with a scripted FakeLLM."""

import time

from pydantic import BaseModel

from atlas.llm.base import ChatMessage
from atlas.llm.fake import FakeLLM
from atlas.safety.approval import AutoApprove, AutoDeny
from atlas.tools.builtin import CorpusTools, MessageArgs, builtin_registry
from atlas.tools.loop import run_tool_loop
from atlas.tools.registry import Tool

Q = [ChatMessage("user", "What is 6 times 7?")]


def _call(name: str, arguments: object) -> dict:
    """A scripted model turn that requests one tool call."""
    return {"tool_calls": [{"name": name, "arguments": arguments}]}


def _registry():
    return builtin_registry(CorpusTools(retriever=object(), corpus={}))


def test_calculate_then_answer() -> None:
    """One tool call, then the answer."""
    llm = FakeLLM(responses=[_call("calculate", {"expression": "6*7"}), "42"])
    out = run_tool_loop(llm, Q, _registry(), AutoDeny())
    assert (out.final_text, out.stopped_reason) == ("42", "answer")
    assert len(out.steps) == 1 and out.steps[0].result == 42.0


def test_bad_args_reported_then_fixed() -> None:
    """Invalid args come back to the model as a tool error; the corrected call succeeds."""
    llm = FakeLLM(responses=[_call("calculate", {"expression": 5}),
                             _call("calculate", {"expression": "1+1"}), "2"])  # fmt: skip
    out = run_tool_loop(llm, Q, _registry(), AutoDeny())
    assert out.steps[0].error and "expression" in out.steps[0].error
    tool_msgs = [m for m in out.messages if m.role == "tool"]
    assert "invalid arguments" in tool_msgs[0].content
    assert out.steps[1].result == 2.0


def test_denied_side_effect_never_runs() -> None:
    """send_message with AutoDeny: not approved, the model is told, the function isn't called."""
    called = []
    reg = _registry()
    reg._tools.pop("send_message")
    reg.register(Tool("send_message", "post", MessageArgs, lambda a: called.append(a),
                      side_effect=True))  # fmt: skip
    llm = FakeLLM(responses=[_call("send_message", {"channel": "#r", "text": "hi"}), "ok"])
    # The user names the channel (#r): the provenance rule would block it otherwise.
    out = run_tool_loop(llm, [ChatMessage("user", "post hi in #r")], reg, AutoDeny())
    assert out.steps[0].approved is False and called == []
    assert any(m.role == "tool" and "denied by user" in m.content for m in out.messages)


class SleepArgs(BaseModel):
    seconds: float


def test_timeout_after_retry() -> None:
    """A tool slower than timeout_s fails with "timeout" after 2 attempts."""
    attempts = []

    def slow(args: SleepArgs) -> str:
        attempts.append(1)
        time.sleep(args.seconds)
        return "done"

    reg = _registry()
    reg.register(Tool("sleep", "sleep", SleepArgs, slow, timeout_s=0.05))
    llm = FakeLLM(responses=[_call("sleep", {"seconds": 0.3}), "gave up"])
    out = run_tool_loop(llm, Q, reg, AutoApprove())
    assert out.steps[0].error == "timeout" and len(attempts) == 2


def test_max_iterations() -> None:
    """A model that only ever calls tools stops after 6 turns."""
    llm = FakeLLM(responses=[_call("calculate", {"expression": "1+1"})])
    out = run_tool_loop(llm, Q, _registry(), AutoDeny())
    assert out.stopped_reason == "max_iterations" and len(out.steps) == 6
