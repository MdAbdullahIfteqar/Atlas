"""Tool permissions per role, and the ToolPolicy the tool loop enforces.

    policy = ToolPolicy(role="reader", permissions=Permissions.from_file(), limiter=limiter)
    registry.policy = policy          # openai_tools() now shows only what "reader" may call

ToolPolicy bundles what is checked around every tool call (atlas.tools.loop):
    permitted     before anything else: a tool outside the role's patterns is rejected with
                  "not permitted", even when the model asks for it by name
    rate limit    side-effect tools only, after approval: a token bucket per (role, tool)
    dry-run       ATLAS_DRY_RUN=1: side-effect tools return a "would do" result, never run
Every decision goes to the audit log (approver: permissions / ratelimit / dry-run).
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import fnmatch
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PERMISSIONS_PATH = Path(__file__).resolve().parents[2] / "configs" / "safety" / "permissions.yaml"


class ToolNotPermitted(PermissionError):
    """The role may not call this tool."""


@dataclass
class Permissions:
    """role -> allowed tool patterns, plus the rate limits."""

    roles: dict[str, list[str]]
    rate_limits: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: Path = PERMISSIONS_PATH) -> Permissions:
        """From configs/safety/permissions.yaml."""
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(data["roles"], data.get("rate_limits", {}))

    def allowed(self, role: str, tool: str) -> bool:
        """Does any of the role's patterns match the tool name?"""
        return any(fnmatch.fnmatchcase(tool, p) for p in self.roles.get(role, []))


def dry_run_enabled() -> bool:
    """ATLAS_DRY_RUN=1 (or true/yes) turns every side effect into a description."""
    return os.environ.get("ATLAS_DRY_RUN", "").lower() in ("1", "true", "yes")


@dataclass
class ToolPolicy:
    """What the tool loop checks around each call."""

    role: str
    permissions: Permissions
    limiter: Any = None  # atlas.safety.ratelimit.RateLimiter, or None for no limits
    audit_path: Path | None = None

    def _audit(self, tool: str, args: Any, approved: bool, approver: str, status: str) -> None:
        from atlas.safety.audit import audit_log

        audit_log(
            {
                "tool": tool,
                "args": args if isinstance(args, dict) else {"raw": str(args)},
                "approved": approved,
                "approver": approver,
                "result_status": status,
                "role": self.role,
            },
            self.audit_path,
        )

    def visible(self, tool: str) -> bool:
        """Shown to the model?"""
        return self.permissions.allowed(self.role, tool)

    def check_permitted(self, tool: str, args: Any) -> None:
        """Raise ToolNotPermitted (and audit) for a tool outside the role."""
        if not self.permissions.allowed(self.role, tool):
            self._audit(tool, args, False, "permissions", "not_permitted")
            raise ToolNotPermitted(f"tool {tool!r} is not permitted for role {self.role!r}")

    def check_rate(self, tool: str, args: dict[str, Any]) -> None:
        """Raise PermissionError("rate limited") when the bucket is empty (audited)."""
        limit = self.permissions.rate_limits.get(tool)
        if self.limiter is None or not limit:
            return
        if not self.limiter.allow(self.role, tool, limit):
            self._audit(tool, args, False, "ratelimit", "rate_limited")
            raise PermissionError(f"rate limited: {tool} allows {limit} for role {self.role!r}")

    def dry_run(self, tool: str, args: dict[str, Any]) -> dict[str, Any] | None:
        """The "would do" result in dry-run mode (audited), else None."""
        if not dry_run_enabled():
            return None
        self._audit(tool, args, True, "dry-run", "dry_run")
        return {"dry_run": True, "would_call": tool, "args": args}
