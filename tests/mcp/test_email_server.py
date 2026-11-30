"""Tests for the atlas-email MCP server (Commit 67): IMAP/SMTP mocked, in-memory session."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import anyio
import pytest
from mcp.client.client import Client

from atlas.mcp_servers.email_server import build_server

CFG = {
    "imap_host": "imap.test",
    "smtp_host": "smtp.test",
    "allowed_recipient_domains": ["example.org"],
}
RAW = (
    b"From: Dr Smith <smith@example.org>\r\nSubject: Metformin trial\r\n"
    b"Date: Mon, 30 Nov 2026 10:00:00 +0000\r\nContent-Type: text/plain\r\n\r\n"
    b"Results attached: lower cancer incidence."
)


@pytest.fixture
def env(tmp_path: Path):
    """A server with mocked IMAP and SMTP; returns (call, smtp, tmp_path, make)."""
    imap, smtp = MagicMock(), MagicMock()
    imap.uid.side_effect = lambda cmd, *a: (
        ("OK", [b"7"]) if cmd == "SEARCH" else ("OK", [(b"7 (RFC822 {120}", RAW), b")"])
    )

    def make(cfg: dict) -> object:
        return build_server(cfg, lambda c: imap, lambda c: smtp, tmp_path / "drafts",
                            tmp_path / "audit.jsonl")  # fmt: skip

    def call(server, steps):  # noqa: ANN001, ANN202
        async def main():  # noqa: ANN202
            results = []
            async with Client(server) as c:
                for tool, args in steps:
                    if callable(args):
                        args = args(results)
                    results.append(await c.call_tool(tool, args))
            return results

        return anyio.run(main)

    return call, smtp, tmp_path, make


def _draft(to: list[str]) -> tuple:
    return ("draft_email", {"to": to, "subject": "Summary", "body": "Evidence summary."})


def _send() -> tuple:
    return ("send_draft", lambda r: {"draft_id": r[0].structured_content["draft_id"]})


def test_draft_then_send(env) -> None:
    """Sending a draft calls sendmail once with the recipients and writes an audit line."""
    call, smtp, tmp, make = env
    call(make(CFG), [_draft(["a@example.org"]), _send()])
    smtp.sendmail.assert_called_once()
    assert smtp.sendmail.call_args.args[1] == ["a@example.org"]
    assert json.loads((tmp / "audit.jsonl").read_text())["recipients"] == 1


def test_domain_not_allowed(env) -> None:
    """A recipient outside the allowed domains is refused; nothing is sent."""
    call, smtp, _, make = env
    results = call(make(CFG), [_draft(["x@evil.com"]), _send()])
    assert results[1].is_error and "not allowed" in results[1].content[0].text
    smtp.sendmail.assert_not_called()


def test_dry_run(env) -> None:
    """dry_run returns what would be sent and doesn't call SMTP."""
    call, smtp, _, make = env
    results = call(make({**CFG, "dry_run": True}), [_draft(["a@example.org"]), _send()])
    assert results[1].structured_content["dry_run"] is True
    smtp.sendmail.assert_not_called()


def test_search_inbox_parses_headers(env) -> None:
    """The IMAP FETCH response becomes from / subject / date / snippet."""
    call, _, _, make = env
    (result,) = call(make(CFG), [("search_inbox", {"query": "metformin"})])
    item = result.structured_content["result"][0]
    assert item["subject"] == "Metformin trial" and "smith@example.org" in item["from"]
    assert item["date"].startswith("Mon, 30 Nov") and "lower cancer" in item["snippet"]


def test_unknown_draft(env) -> None:
    """send_draft with an unknown id says not found."""
    call, _, _, make = env
    (result,) = call(make(CFG), [("send_draft", {"draft_id": "nope"})])
    assert result.is_error and "not found" in result.content[0].text
