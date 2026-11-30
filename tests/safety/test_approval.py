"""Tests for the approval gates and the audit log (Commit 69). Slack is a mock; no network."""

import json
from pathlib import Path
from typing import Any

from atlas.safety.approval import (
    AutoDeny,
    ChainedGate,
    CLIApprove,
    PolicyApprove,
    SlackApprove,
)
from atlas.safety.audit import args_hash

RULES = [
    {"tool": "save_note", "decision": "allow"},
    {"tool": "post_message", "when": {"channel": "#atlas-test"}, "decision": "allow"},
]


class FakeSlack:
    """Records posted messages; thread replies are scripted."""

    def __init__(self, replies: list[dict[str, Any]] | None = None) -> None:
        self.posted: list[dict[str, Any]] = []
        self.replies = replies or []

    def chat_postMessage(self, **kw: Any) -> dict[str, Any]:  # noqa: N802 (Slack's name)
        self.posted.append(kw)
        return {"channel": "C1", "ts": "1.0"}

    def conversations_replies(self, **kw: Any) -> dict[str, Any]:
        return {"messages": [{"text": "request"}, *self.replies]}


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def test_policy_allows_matching_call_and_audits(tmp_path: Path) -> None:
    """A policy rule approves without asking the fallback; the decision is logged."""
    audit = tmp_path / "a.jsonl"
    gate = ChainedGate(PolicyApprove(RULES), fallback=AutoDeny(), audit_path=audit)
    assert gate.request("atlas-notes__save_note", {"title": "t", "body": "b"})
    (line,) = _lines(audit)
    assert line["approved"] is True and line["approver"] == "policy"
    assert line["server"] == "atlas-notes"


def test_policy_miss_falls_back(tmp_path: Path) -> None:
    """Posting to a channel the policy doesn't cover goes to the fallback (here: deny)."""
    gate = ChainedGate(PolicyApprove(RULES), fallback=AutoDeny(), audit_path=tmp_path / "a.jsonl")
    assert gate.request("atlas-slack__post_message", {"channel": "#atlas-test", "text": "x"})
    assert not gate.request("atlas-slack__post_message", {"channel": "#general", "text": "x"})
    assert gate.last is not None and gate.last.approver == "auto-deny"


def test_slack_approve_and_timeout_denies() -> None:
    """A thread reply 'approve' approves; no reply before the timeout denies."""
    yes = SlackApprove(FakeSlack([{"text": "approve", "user": "U1"}]), timeout_s=1, poll_s=0.01)
    assert yes.request("atlas-slack__post_message", {"channel": "#r", "text": "x"})
    assert yes.last is not None and yes.last.approver == "slack:U1"
    blocks = yes.client.posted[0]["blocks"]
    assert [e["action_id"] for e in blocks[1]["elements"]] == ["approve", "deny"]

    no = SlackApprove(FakeSlack(), timeout_s=0.05, poll_s=0.01)
    assert not no.request("atlas-slack__post_message", {"channel": "#r", "text": "x"})
    assert no.last is not None and no.last.reason == "timeout"


def test_cli_truncates_long_args() -> None:
    """The prompt shows long values cut short; only 'y' approves."""
    seen: list[str] = []
    gate = CLIApprove(input_fn=lambda p: seen.append(p) or "n", max_chars=20)
    assert not gate.request("send_email", {"body": "x" * 1000})
    assert "x" * 21 not in seen[0] and "…" in seen[0]


def test_audit_hashes_args_never_raw(tmp_path: Path) -> None:
    """The audit line holds a SHA-256 of the args, not the message text."""
    audit = tmp_path / "a.jsonl"
    args = {"channel": "#atlas-test", "text": "secret finding"}
    ChainedGate(PolicyApprove(RULES), AutoDeny(), audit).request("post_message", args)
    raw = audit.read_text(encoding="utf-8")
    assert "secret finding" not in raw
    assert _lines(audit)[0]["args_hash"] == args_hash(args)
