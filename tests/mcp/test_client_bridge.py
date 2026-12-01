"""Tests for the MCP client manager and bridge (Commit 68), with in-process servers."""

from pathlib import Path

import pytest
from mcp.server.mcpserver import MCPServer

from atlas.llm.base import ChatMessage
from atlas.llm.fake import FakeLLM
from atlas.mcp_client.bridge import register_mcp_tools
from atlas.mcp_client.manager import MCPManager
from atlas.mcp_servers.notes_server import build_server as notes_server
from atlas.safety.approval import AutoDeny
from atlas.tools.loop import run_tool_loop
from atlas.tools.registry import ToolRegistry


def _echo() -> MCPServer:
    server = MCPServer("echo")

    @server.tool()
    def echo(text: str) -> str:
        """Return the text."""
        return text

    return server


@pytest.fixture
def manager(tmp_path: Path):
    """notes + echo in memory, a disabled server, and an unreachable stdio one."""
    specs = [
        {"name": "atlas-notes", "transport": "memory", "side_effect_tools": ["save_note"]},
        {"name": "echo", "transport": "memory"},
        {"name": "off", "transport": "memory", "enabled": False},
        {"name": "broken", "transport": "stdio", "command": "definitely-not-a-command-xyz"},
    ]
    servers = {"atlas-notes": notes_server(f"sqlite:///{(tmp_path / 'n.db').as_posix()}"),
               "echo": _echo()}  # fmt: skip
    m = MCPManager(specs, in_memory=servers).connect_all()
    yield m
    m.close_all()


def test_discovers_prefixed_tools(manager: MCPManager) -> None:
    """Tools are named server__tool."""
    names = {t["name"] for t in manager.list_tools()}
    assert {"atlas-notes__save_note", "echo__echo"} <= names


def test_registry_gets_schemas(manager: MCPManager) -> None:
    """Bridged tools appear in openai_tools() with their input schemas."""
    reg = ToolRegistry()
    register_mcp_tools(reg, manager)
    tools = {t["function"]["name"]: t["function"] for t in reg.openai_tools()}
    assert "text" in tools["echo__echo"]["parameters"]["properties"]


def test_tool_loop_calls_mcp(manager: MCPManager) -> None:
    """A scripted model calls echo__echo through the normal tool loop."""
    reg = ToolRegistry()
    register_mcp_tools(reg, manager)
    llm = FakeLLM(responses=[{"tool_calls": [{"name": "echo__echo", "arguments": {"text": "hi"}}]},
                             "done"])  # fmt: skip
    out = run_tool_loop(llm, [ChatMessage("user", "echo hi")], reg, AutoDeny())
    assert out.steps[0].result == "hi"


def test_side_effect_tool_needs_approval(manager: MCPManager) -> None:
    """save_note is listed as a side effect: AutoDeny means it never runs."""
    reg = ToolRegistry()
    register_mcp_tools(reg, manager)
    call = {"name": "atlas-notes__save_note", "arguments": {"title": "t", "body": "b"}}
    llm = FakeLLM(responses=[{"tool_calls": [call]}, "ok"])
    out = run_tool_loop(llm, [ChatMessage("user", "save")], reg, AutoDeny())
    assert out.steps[0].approved is False
    assert manager.call("atlas-notes__list_notes", {}) == []  # nothing was written


def test_disabled_and_unreachable_skipped(manager: MCPManager) -> None:
    """The disabled server isn't connected; the broken one is logged; the rest work."""
    assert "off" not in manager.clients and "broken" in manager.errors
    assert {"atlas-notes", "echo"} <= set(manager.clients)
