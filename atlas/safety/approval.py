"""Approval gates: a human (or an explicit rule) must OK every tool call with side effects.

    gate = CLIApprove()                       # asks y/n in the terminal
    if gate.request("send_message", {"channel": "#research", "text": "..."}):
        ...run the tool...

CLAUDE.md rule: every side-effect tool or MCP call goes through an ApprovalGate, in tests too
(tests choose AutoApprove or AutoDeny explicitly, so the decision is always visible).
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
from typing import Any, Protocol


class ApprovalGate(Protocol):
    """Anything with request(tool, args) -> bool (True = approved)."""

    def request(self, tool: str, args: dict[str, Any]) -> bool:
        """Ask whether `tool` may run with `args`."""
        ...


class AutoApprove:
    """Approves everything (tests and trusted automation only)."""

    def request(self, tool: str, args: dict[str, Any]) -> bool:
        """Always yes."""
        return True


class AutoDeny:
    """Denies everything: side-effect tools never run (safe default for evals)."""

    def request(self, tool: str, args: dict[str, Any]) -> bool:
        """Always no."""
        return False


class CLIApprove:
    """Asks in the terminal: shows the tool and its arguments, waits for y/n."""

    def __init__(self, input_fn: Any = input, max_chars: int = 500) -> None:
        self._input, self.max_chars = input_fn, max_chars

    def request(self, tool: str, args: dict[str, Any]) -> bool:
        """Print the request (long values truncated) and read the answer; only "y" approves."""
        shown = json.dumps(args, ensure_ascii=False)
        if len(shown) > self.max_chars:
            shown = shown[: self.max_chars] + "…"
        answer = self._input(f"Approve {tool} {shown}? [y/N] ")
        return answer.strip().lower() in ("y", "yes")
