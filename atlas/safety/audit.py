"""Audit log: one JSON line per approval decision and per MCP tool call.

    audit_log({"tool": "atlas-slack__post_message", "approved": True, ...})

File: data/audit/mcp.jsonl (gitignored), or $ATLAS_AUDIT_PATH (tests point it at a tmp dir).
Fields: time, tool, server, args_hash, approved, approver, result_status, duration_s.
Arguments are stored only as a SHA-256 hash, never raw: the log proves what happened
(and can match a known message) without copying its content.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

AUDIT_PATH = Path(__file__).resolve().parents[2] / "data" / "audit" / "mcp.jsonl"
_LOCK = threading.Lock()  # tool calls can come from several threads


def args_hash(args: dict[str, Any]) -> str:
    """SHA-256 of the arguments as canonical JSON (sorted keys)."""
    canonical = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def audit_log(event: dict[str, Any], path: Path | None = None) -> dict[str, Any]:
    """Append an audit line; `args` (if given) is replaced by its hash. Returns the line."""
    event = dict(event)
    if "args" in event:
        event["args_hash"] = args_hash(event.pop("args"))
    tool = event.get("tool", "")
    line = {
        "time": datetime.now(UTC).isoformat(),
        "tool": tool,
        "server": event.pop("server", tool.split("__")[0] if "__" in tool else "atlas"),
        "args_hash": event.pop("args_hash", None),
        "approved": event.pop("approved", None),
        "approver": event.pop("approver", None),
        "result_status": event.pop("result_status", None),
        "duration_s": event.pop("duration_s", None),
        **{k: v for k, v in event.items() if k != "tool"},
    }
    target = path or Path(os.environ.get("ATLAS_AUDIT_PATH", AUDIT_PATH))
    target.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
    return line
