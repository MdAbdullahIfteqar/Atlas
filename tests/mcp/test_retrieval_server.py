"""Tests for the atlas-retrieval MCP server (Commit 64), in memory with stubbed retrieval.

Uses the MCP SDK 2.x in-memory client: Client(server) runs the server in-process.
"""

import anyio
from mcp.client.client import Client

from atlas.mcp_servers.retrieval_server import Components, build_server
from atlas.rag.chain import RagAnswer
from atlas.stores.base import Hit


class StubRetriever:
    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        return [Hit(f"d{i}::0", f"d{i}", 1 - i / 10, f"chunk {i} about {query}") for i in range(k)]


def stub_rag(question: str) -> RagAnswer:
    return RagAnswer("Lower risk [d1::0].\nAnswer: yes", "yes", ["d1::0"], [])


SERVER = build_server(
    Components(
        StubRetriever(),
        stub_rag,
        {"d1::0": {"doc_id": "d1", "text": "chunk one"}},
        {"d1": "The full d1 abstract."},
    )  # fmt: skip
)


def _run(coro_fn):  # noqa: ANN001, ANN202
    """Run an async test body against an in-memory session."""

    async def main():  # noqa: ANN202
        async with Client(SERVER) as client:
            return await coro_fn(client)

    return anyio.run(main)


def test_list_tools() -> None:
    """Three tools with JSON input schemas; search requires query."""

    async def body(c):  # noqa: ANN001, ANN202
        return (await c.list_tools()).tools

    tools = {t.name: t for t in _run(body)}
    assert set(tools) == {"search", "get_chunk", "answer_with_citations"}
    assert tools["search"].input_schema["required"] == ["query"]


def test_search() -> None:
    """search returns k results with chunk ids."""

    async def body(c):  # noqa: ANN001, ANN202
        return await c.call_tool("search", {"query": "metformin", "k": 2})

    result = _run(body).structured_content["result"]
    assert len(result) == 2 and all("chunk_id" in r for r in result)


def test_doc_resource() -> None:
    """doc://d1 returns the abstract text."""

    async def body(c):  # noqa: ANN001, ANN202
        return await c.read_resource("doc://d1")

    assert _run(body).contents[0].text == "The full d1 abstract."


def test_answer_with_citations() -> None:
    """The answer tool returns decision and cited_chunk_ids."""

    async def body(c):  # noqa: ANN001, ANN202
        return await c.call_tool("answer_with_citations", {"question": "Does metformin help?"})

    answer = _run(body).structured_content
    assert answer["decision"] == "yes" and answer["cited_chunk_ids"] == ["d1::0"]


def test_missing_argument_is_an_error_result() -> None:
    """A call without the required query comes back as an MCP error, not a crash."""

    async def body(c):  # noqa: ANN001, ANN202
        return await c.call_tool("search", {"k": 2})

    result = _run(body)
    assert result.is_error and "query" in result.content[0].text
