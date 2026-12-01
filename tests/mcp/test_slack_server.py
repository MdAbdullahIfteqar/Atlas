"""Tests for the atlas-slack MCP server (Commit 66): mocked WebClient, in-memory session.

No real tokens here (CLAUDE.md): the network test reads SLACK_BOT_TOKEN from the environment.
"""

import json
import os
from pathlib import Path
from unittest.mock import MagicMock

import anyio
import pytest
from mcp.client.client import Client

from atlas.mcp_servers.slack_server import build_server

CONFIG = {"allowed_channels": ["#research", "#atlas-test"], "max_message_chars": 3000}


def _client() -> MagicMock:
    """A fake WebClient with canned responses."""
    client = MagicMock()
    client.chat_postMessage.return_value = {"ts": "1700000000.000100", "channel": "C1"}
    client.chat_getPermalink.return_value = {"permalink": "https://slack/p1"}
    client.conversations_list.return_value = {"channels": [{"name": "research", "id": "C1"}]}
    return client


def _call(server, tool: str, args: dict):  # noqa: ANN001, ANN202
    async def main():  # noqa: ANN202
        async with Client(server) as c:
            return await c.call_tool(tool, args)

    return anyio.run(main)


def test_post_and_audit(tmp_path: Path) -> None:
    """Posting to an allowed channel calls Slack and writes one audit line (no text)."""
    client, audit = _client(), tmp_path / "slack.jsonl"
    result = _call(build_server(client, CONFIG, audit), "post_message",
                   {"channel": "#research", "text": "hi"})  # fmt: skip
    client.chat_postMessage.assert_called_once_with(channel="#research", text="hi", thread_ts=None)
    assert result.structured_content["ts"] == "1700000000.000100"
    line = json.loads(audit.read_text(encoding="utf-8"))
    assert line["chars"] == 2 and "text" not in line


def test_channel_not_allowed(tmp_path: Path) -> None:
    """#general is refused and Slack is never called."""
    client = _client()
    result = _call(build_server(client, CONFIG, tmp_path / "a.jsonl"), "post_message",
                   {"channel": "#general", "text": "hi"})  # fmt: skip
    assert result.is_error and "channel not allowed" in result.content[0].text
    client.chat_postMessage.assert_not_called()


def test_text_too_long(tmp_path: Path) -> None:
    """More than 3,000 characters fails validation."""
    result = _call(build_server(_client(), CONFIG, tmp_path / "a.jsonl"), "post_message",
                   {"channel": "#research", "text": "x" * 3001})  # fmt: skip
    assert result.is_error


def test_dry_run(tmp_path: Path) -> None:
    """dry_run reports what it would post and calls nothing."""
    client = _client()
    server = build_server(client, {**CONFIG, "dry_run": True}, tmp_path / "a.jsonl")
    result = _call(server, "post_message", {"channel": "#research", "text": "hi"})
    assert result.structured_content["dry_run"] is True
    client.chat_postMessage.assert_not_called()


@pytest.mark.network
@pytest.mark.skipif(not os.environ.get("SLACK_BOT_TOKEN"), reason="no SLACK_BOT_TOKEN")
def test_real_post_and_read(tmp_path: Path) -> None:
    """With a real token: post to #atlas-test, then read the thread back."""
    server = build_server(None, CONFIG, tmp_path / "a.jsonl")
    posted = _call(server, "post_message", {"channel": "#atlas-test", "text": "atlas test"})
    ts = posted.structured_content["ts"]
    thread = _call(server, "read_thread", {"channel": "#atlas-test", "thread_ts": ts})
    assert any(m["text"] == "atlas test" for m in thread.structured_content["result"])
