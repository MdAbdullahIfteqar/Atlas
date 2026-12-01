"""Tests for tool permissions, rate limits, the sandbox and dry-run (Commit 88)."""

import json
import os
import sys
from pathlib import Path
from typing import Any

import fakeredis
import pytest
from pydantic import BaseModel

from atlas.llm.base import ChatMessage
from atlas.llm.fake import FakeLLM
from atlas.safety.approval import AutoApprove
from atlas.safety.permissions import Permissions, ToolPolicy
from atlas.safety.ratelimit import RateLimiter
from atlas.safety.sandbox import SandboxMemoryError, SandboxTimeout, run_sandboxed
from atlas.tools.loop import run_tool_loop
from atlas.tools.registry import Tool, ToolRegistry

POST = "atlas-slack__post_message"
PERMS = Permissions(
    {"reader": ["search_corpus"], "publisher": ["search_corpus", POST]}, {POST: "2/hour"}
)


class PostArgs(BaseModel):
    channel: str
    text: str


class SearchArgs(BaseModel):
    query: str


def _registry(posted: list[dict[str, Any]]) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(Tool("search_corpus", "Search.", SearchArgs, lambda a: []))
    reg.register(
        Tool(
            POST,
            "Post to Slack.",
            PostArgs,
            lambda a: posted.append(a.model_dump()) or {"ts": "1"},
            side_effect=True,
        )
    )
    return reg


def _post(reg: ToolRegistry, n: int = 1) -> Any:
    call = {"tool_calls": [{"name": POST, "arguments": {"channel": "#atlas-test", "text": "hi"}}]}
    llm = FakeLLM(responses=[call] * n + ["done"])
    return run_tool_loop(
        llm,
        [ChatMessage("user", "post it in #atlas-test")],
        reg,
        AutoApprove(),
        max_iterations=n + 1,
    )


def test_reader_cannot_post(tmp_path: Path) -> None:
    """reader: post_message isn't offered, and a forced call is rejected and audited."""
    posted: list[dict[str, Any]] = []
    reg = _registry(posted)
    reg.policy = ToolPolicy("reader", PERMS, audit_path=tmp_path / "a.jsonl")
    assert [t["function"]["name"] for t in reg.openai_tools()] == ["search_corpus"]
    out = _post(reg)
    assert "not permitted" in out.steps[0].error and posted == []
    line = json.loads((tmp_path / "a.jsonl").read_text().splitlines()[0])
    assert line["approver"] == "permissions" and line["approved"] is False


def test_rate_limit(tmp_path: Path) -> None:
    """2/hour on post_message: the third call in a row is rate limited."""
    posted: list[dict[str, Any]] = []
    reg = _registry(posted)
    reg.policy = ToolPolicy(
        "publisher", PERMS, RateLimiter(fakeredis.FakeRedis()), audit_path=tmp_path / "a.jsonl"
    )
    out = _post(reg, n=3)
    assert len(posted) == 2 and "rate limited" in out.steps[2].error


def test_sandbox_timeout_and_memory() -> None:
    """A 5 s sleep with a 1 s timeout is killed; a 1 GB allocation under 200 MB fails (Linux)."""
    with pytest.raises(SandboxTimeout):
        run_sandboxed("time:sleep", [5], timeout_s=1)
    if not sys.platform.startswith("linux"):
        pytest.skip("memory limits use resource.setrlimit (Linux only)")
    with pytest.raises(SandboxMemoryError):
        run_sandboxed("os:urandom", [1024**3], timeout_s=10, mem_mb=200)


def test_sandbox_sees_no_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    """The child's environment has no SLACK_BOT_TOKEN even when the parent does."""
    monkeypatch.setenv("SLACK_BOT_TOKEN", "test-not-a-real-token")
    assert os.environ["SLACK_BOT_TOKEN"]
    assert run_sandboxed("os:getenv", ["SLACK_BOT_TOKEN"]) is None


def test_dry_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """ATLAS_DRY_RUN=1: post_message returns dry_run true and Slack is never called."""
    monkeypatch.setenv("ATLAS_DRY_RUN", "1")
    posted: list[dict[str, Any]] = []
    out = _post(_registry(posted))
    assert posted == [] and out.steps[0].result["dry_run"] is True
    assert out.steps[0].result["would_call"] == POST
