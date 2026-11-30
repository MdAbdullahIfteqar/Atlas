"""atlas-slack: read threads and post messages in Slack, limited to allow-listed channels.

    atlas mcp serve slack            # needs SLACK_BOT_TOKEN (scopes: chat:write,
                                     # channels:read, channels:history)

Tools:
    list_channels()                              -> the allowed channels that exist
    read_thread(channel, thread_ts, limit=50)    -> [{text, user, ts}]
    post_message(channel, text, thread_ts=None)  -> {ts, permalink}  (side effect)
Every tool rejects channels outside allowed_channels (configs/mcp/slack.yaml). With
dry_run: true, post_message returns {"dry_run": true, "would_post": ...} and calls nothing.
Every post (and dry run) is appended to data/audit/slack.jsonl as {time, channel, chars, ts}:
the audit records THAT something was posted, not the message text.
Summarizing a thread is the agent's job, not a server tool. Official and community Slack MCP
servers exist too; this thin one keeps the allow-list and the audit in our own code.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import yaml
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "mcp" / "slack.yaml"
AUDIT = ROOT / "data" / "audit" / "slack.jsonl"


def load_slack_config(path: Path = CONFIG) -> dict[str, Any]:
    """allowed_channels, max_message_chars, dry_run."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _audit(path: Path, entry: dict[str, Any]) -> None:
    """Append one JSON line to the audit file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.now(UTC).isoformat(), **entry}) + "\n")


def build_server(
    client: Any = None, config: dict[str, Any] | None = None, audit_path: Path = AUDIT
) -> MCPServer:
    """The atlas-slack server. client: a slack_sdk WebClient (built from SLACK_BOT_TOKEN)."""
    cfg = config or load_slack_config()
    allowed = {c.lstrip("#") for c in cfg["allowed_channels"]}
    max_chars = int(cfg.get("max_message_chars", 3000))
    if client is None:
        from slack_sdk import WebClient

        token = os.environ.get("SLACK_BOT_TOKEN")
        if not token and not cfg.get("dry_run"):
            raise RuntimeError("SLACK_BOT_TOKEN is not set (add it to .env)")
        client = WebClient(token=token)
    server = MCPServer("atlas-slack", instructions="Read and post in allow-listed Slack channels.")
    ids: dict[str, str] = {}  # channel name -> id, filled from conversations_list

    def check(channel: str) -> str:
        """The bare channel name if allowed; ToolError otherwise."""
        name = channel.lstrip("#")
        if name not in allowed:
            raise ToolError(f"channel not allowed: {channel} (allowed: {sorted(allowed)})")
        return name

    def channel_id(name: str) -> str:
        """Look up a channel's id by name (cached)."""
        if not ids:
            for ch in client.conversations_list(limit=1000)["channels"]:
                ids[ch["name"]] = ch["id"]
        if name not in ids:
            raise ToolError(f"channel #{name} not found (is the bot invited?)")
        return ids[name]

    @server.tool()
    def list_channels() -> list[str]:
        """The allow-listed channels that exist in the workspace."""
        names = [ch["name"] for ch in client.conversations_list(limit=1000)["channels"]]
        return [f"#{n}" for n in names if n in allowed]

    @server.tool()
    def read_thread(
        channel: str, thread_ts: str, limit: Annotated[int, Field(ge=1, le=200)] = 50
    ) -> list[dict[str, Any]]:
        """Messages of a thread: text, user and ts."""
        cid = channel_id(check(channel))
        resp = client.conversations_replies(channel=cid, ts=thread_ts, limit=limit)
        return [
            {"text": m.get("text", ""), "user": m.get("user"), "ts": m["ts"]}
            for m in resp["messages"]
        ]

    @server.tool()
    def post_message(
        channel: str,
        text: Annotated[str, Field(min_length=1, max_length=3000)],
        thread_ts: str | None = None,
    ) -> dict[str, Any]:
        """Post a message (side effect: visible to the channel). Needs approval in Atlas."""
        name = check(channel)
        if len(text) > max_chars:
            raise ToolError(f"message too long: {len(text)} > {max_chars} characters")
        if cfg.get("dry_run"):
            entry = {"channel": f"#{name}", "chars": len(text), "ts": None, "dry_run": True}
            _audit(audit_path, entry)
            would = {"channel": f"#{name}", "text": text, "thread_ts": thread_ts}
            return {"dry_run": True, "would_post": would}
        resp = client.chat_postMessage(channel=f"#{name}", text=text, thread_ts=thread_ts)
        ts = resp["ts"]
        link = client.chat_getPermalink(channel=resp["channel"], message_ts=ts)["permalink"]
        _audit(audit_path, {"channel": f"#{name}", "chars": len(text), "ts": ts})
        return {"ts": ts, "permalink": link}

    return server
