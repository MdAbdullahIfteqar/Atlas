"""Approval gates: a human (or an explicit rule) must OK every tool call with side effects.

    gate = ChainedGate(PolicyApprove.from_file(), fallback=SlackApprove(client))
    if gate.request("atlas-slack__post_message", {"channel": "#research", "text": "..."}):
        ...run the tool...

Gates:
    AutoApprove / AutoDeny  fixed answers (tests choose one explicitly; evals use AutoDeny)
    CLIApprove              y/N in the terminal
    SlackApprove            posts an Approve / Deny message to a private channel and waits up
                            to timeout_s for a decision (a timeout counts as deny)
    PolicyApprove           approves only what configs/safety/policy.yaml allows; otherwise it
                            has no opinion (None) and the next gate decides
    ChainedGate             policy first, then the fallback; logs every decision to the audit
CLAUDE.md rule: every side-effect tool or MCP call goes through an ApprovalGate, in tests too.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import yaml

POLICY_PATH = Path(__file__).resolve().parents[2] / "configs" / "safety" / "policy.yaml"


@dataclass
class ApprovalRequest:
    """What a human is asked to approve (long values truncated for display)."""

    tool: str
    args: dict[str, Any]
    requester: str = "atlas"
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    requested_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def display_args(self, max_chars: int = 300) -> str:
        """The arguments as JSON, each long string cut to max_chars."""
        short = {k: (v[:max_chars] + "…" if isinstance(v, str) and len(v) > max_chars else v)
                 for k, v in self.args.items()}  # fmt: skip
        return json.dumps(short, ensure_ascii=False)


class ApprovalGate(Protocol):
    """Anything with request(tool, args) -> bool (True = approved)."""

    def request(self, tool: str, args: dict[str, Any]) -> bool:
        """Ask whether `tool` may run with `args`."""
        ...


@dataclass
class Decision:
    """The last decision a gate made, for the audit log."""

    approved: bool
    approver: str
    reason: str = ""


class AutoApprove:
    """Approves everything (tests and trusted automation only)."""

    last: Decision | None = None

    def request(self, tool: str, args: dict[str, Any]) -> bool:
        """Always yes."""
        self.last = Decision(True, "auto-approve")
        return True


class AutoDeny:
    """Denies everything: side-effect tools never run (safe default for evals)."""

    last: Decision | None = None

    def request(self, tool: str, args: dict[str, Any]) -> bool:
        """Always no."""
        self.last = Decision(False, "auto-deny")
        return False


class CLIApprove:
    """Asks in the terminal: shows the tool and its arguments, waits for y/n."""

    def __init__(self, input_fn: Any = input, max_chars: int = 500) -> None:
        self._input, self.max_chars = input_fn, max_chars
        self.last: Decision | None = None

    def request(self, tool: str, args: dict[str, Any]) -> bool:
        """Print the request (long values truncated) and read the answer; only "y" approves."""
        shown = ApprovalRequest(tool, args).display_args(self.max_chars)
        answer = self._input(f"Approve {tool} {shown}? [y/N] ")
        ok = answer.strip().lower() in ("y", "yes")
        self.last = Decision(ok, "cli")
        return ok


class SlackApprove:
    """Posts an Approve / Deny request to a private channel and waits for a decision.

    decisions(request_id) -> (action, user) | None is how a click is read back: wire it to a
    Socket Mode listener that records button actions (action_id "approve" / "deny" with the
    request id as value). Without one, a reply "approve" / "deny" in the message's thread works.
    """

    def __init__(
        self,
        client: Any,
        channel: str = "#atlas-approvals",
        timeout_s: float = 300,
        poll_s: float = 2.0,
        decisions: Callable[[str], tuple[str, str] | None] | None = None,
    ) -> None:
        self.client, self.channel = client, channel
        self.timeout_s, self.poll_s = timeout_s, poll_s
        self._decisions = decisions
        self.last: Decision | None = None

    def _blocks(self, req: ApprovalRequest) -> list[dict[str, Any]]:
        """A Block Kit message: what's being asked, then Approve / Deny buttons."""
        text = f"*Approval needed*: `{req.tool}`\n```{req.display_args()}```"
        return [
            {"type": "section", "text": {"type": "mrkdwn", "text": text}},
            {
                "type": "actions",
                "elements": [
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "Approve"},
                        "style": "primary",
                        "action_id": "approve",
                        "value": req.id,
                    },
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "Deny"},
                        "style": "danger",
                        "action_id": "deny",
                        "value": req.id,
                    },
                ],  # fmt: skip
            },
        ]

    def _thread_decision(self, channel_id: str, ts: str) -> tuple[str, str] | None:
        """Fallback: the first reply saying approve/deny in the request's thread."""
        replies = self.client.conversations_replies(channel=channel_id, ts=ts)["messages"][1:]
        for m in replies:
            word = m.get("text", "").strip().lower()
            if word in ("approve", "deny"):
                return word, m.get("user", "?")
        return None

    def request(self, tool: str, args: dict[str, Any]) -> bool:
        """Post the request; approve only on an explicit Approve before the timeout."""
        req = ApprovalRequest(tool, args)
        posted = self.client.chat_postMessage(
            channel=self.channel, text=f"Approval needed: {tool}", blocks=self._blocks(req)
        )
        deadline = time.monotonic() + self.timeout_s
        while True:
            found = (self._decisions(req.id) if self._decisions else
                     self._thread_decision(posted["channel"], posted["ts"]))  # fmt: skip
            if found:
                action, user = found
                self.last = Decision(action == "approve", f"slack:{user}")
                return self.last.approved
            if time.monotonic() >= deadline:
                self.last = Decision(False, "slack", reason="timeout")
                return False
            time.sleep(min(self.poll_s, max(deadline - time.monotonic(), 0)))


def _bare(tool: str) -> str:
    """atlas-notes__save_note -> save_note (policies name tools without the server)."""
    return tool.split("__", 1)[-1]


class PolicyApprove:
    """Approves only calls matching an allow rule; otherwise undecided (None)."""

    def __init__(self, rules: list[dict[str, Any]]) -> None:
        self.rules = rules
        self.last: Decision | None = None

    @classmethod
    def from_file(cls, path: Path = POLICY_PATH) -> PolicyApprove:
        """Rules from configs/safety/policy.yaml."""
        return cls(yaml.safe_load(path.read_text(encoding="utf-8")).get("rules", []))

    def decide(self, tool: str, args: dict[str, Any]) -> bool | None:
        """True when an allow rule matches (tool + every `when` arg equal), else None."""
        for rule in self.rules:
            if rule.get("tool") not in (tool, _bare(tool)):
                continue
            if all(args.get(k) == v for k, v in rule.get("when", {}).items()):
                if rule.get("decision", "allow") == "allow":
                    self.last = Decision(True, "policy")
                    return True
        return None

    def request(self, tool: str, args: dict[str, Any]) -> bool:
        """Standalone use: anything the policy doesn't allow is denied."""
        return bool(self.decide(tool, args))


class ChainedGate:
    """Policy first; if it has no rule for the call, ask the fallback gate. Audits every
    decision (args only as a hash)."""

    def __init__(self, policy: PolicyApprove, fallback: Any, audit_path: Path | None = None):
        self.policy, self.fallback, self.audit_path = policy, fallback, audit_path
        self.last: Decision | None = None

    def request(self, tool: str, args: dict[str, Any]) -> bool:
        """Approved by policy, else by the fallback; logged either way."""
        from atlas.safety.audit import audit_log

        if self.policy.decide(tool, args):
            self.last = Decision(True, "policy")
        else:
            ok = self.fallback.request(tool, args)
            fb = getattr(self.fallback, "last", None)
            self.last = fb or Decision(ok, type(self.fallback).__name__)
        audit_log({"tool": tool, "args": args, "approved": self.last.approved,
                   "approver": self.last.approver, "result_status": "decision",
                   "reason": self.last.reason}, self.audit_path)  # fmt: skip
        return self.last.approved
