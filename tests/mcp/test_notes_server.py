"""Tests for the atlas-notes MCP server (Commit 65): in-memory session, SQLite in tmp_path."""

import time
from pathlib import Path

import anyio
import pytest
from mcp.client.client import Client

from atlas.mcp_servers.notes_server import build_server


@pytest.fixture
def run(tmp_path: Path):
    """run(body) executes an async body against a fresh notes server."""
    server = build_server(f"sqlite:///{(tmp_path / 'notes.db').as_posix()}")

    def _run(body):  # noqa: ANN001, ANN202
        async def main():  # noqa: ANN202
            async with Client(server) as client:
                return await body(client)

        return anyio.run(main)

    return _run


async def _save(c, title: str, body: str, tags: list[str]) -> str:  # noqa: ANN001
    result = await c.call_tool("save_note", {"title": title, "body": body, "tags": tags})
    return result.structured_content["id"]


def test_save_then_get(run) -> None:
    """A saved note comes back with the same title, body and tags."""

    async def body(c):  # noqa: ANN001, ANN202
        note_id = await _save(c, "Metformin", "Lower risk.", ["research"])
        return (await c.call_tool("get_note", {"id": note_id})).structured_content

    note = run(body)
    assert (note["title"], note["body"], note["tags"]) == ("Metformin", "Lower risk.", ["research"])


def test_list_by_tag_newest_first(run) -> None:
    """Only notes with the tag, newest first."""

    async def body(c):  # noqa: ANN001, ANN202
        await _save(c, "old", "b", ["research"])
        time.sleep(0.01)
        await _save(c, "other", "b", ["misc"])
        time.sleep(0.01)
        await _save(c, "new", "b", ["research"])
        return (await c.call_tool("list_notes", {"tag": "research"})).structured_content["result"]

    assert [n["title"] for n in run(body)] == ["new", "old"]


def test_search(run) -> None:
    """search_notes finds a note by text in its body."""

    async def body(c):  # noqa: ANN001, ANN202
        await _save(c, "Summary", "Evidence on METFORMIN and cancer.", [])
        return (await c.call_tool("search_notes", {"query": "metformin"})).structured_content

    assert [n["title"] for n in run(body)["result"]] == ["Summary"]


def test_unknown_id(run) -> None:
    """An unknown id is an MCP error saying "not found"."""

    async def body(c):  # noqa: ANN001, ANN202
        return await c.call_tool("get_note", {"id": "nope"})

    result = run(body)
    assert result.is_error and "not found" in result.content[0].text


def test_body_too_long(run) -> None:
    """A body over 20,000 characters is rejected by validation."""

    async def body(c):  # noqa: ANN001, ANN202
        return await c.call_tool("save_note", {"title": "t", "body": "x" * 20_001})

    assert run(body).is_error
