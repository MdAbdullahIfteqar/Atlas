"""MCPManager: connect to the configured MCP servers and route tool calls to them.

    with MCPManager.from_config("configs/mcp/servers.yaml") as mcp:
        mcp.list_tools()                         # [{name: "atlas-notes__save_note", ...}]
        mcp.call("atlas-notes__save_note", {"title": "t", "body": "b"})

The MCP client is async (one session per server, kept open). The manager runs its own event
loop in a background thread, so the rest of Atlas (tool loop, CLI) can call it synchronously.
Disabled servers are skipped; a server that can't be reached is logged and skipped while the
others still connect. Each stdio server process gets ONLY the environment variables listed in
its env_from (plus PATH and the like), so one server never sees another's credentials.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger(__name__)
SEP = "__"  # tool names are "<server>__<tool>"
BASE_ENV = ("PATH", "SYSTEMROOT", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP")


def _server_env(spec: dict[str, Any]) -> dict[str, str]:
    """The environment for a stdio server: basics + only its own listed variables."""
    names = list(BASE_ENV) + list(spec.get("env_from", []))
    env = {n: os.environ[n] for n in names if n in os.environ}
    return {**env, **spec.get("env", {})}


def _audit_call(name: str, args: dict[str, Any], status: str, duration_s: float) -> None:
    """Log one MCP tool call (arguments only as a hash) to data/audit/mcp.jsonl."""
    from atlas.safety.audit import audit_log

    audit_log({"tool": name, "args": args, "result_status": status, "duration_s": duration_s})


class MCPManager:
    """Sessions to several MCP servers behind one synchronous facade."""

    def __init__(self, servers: list[dict[str, Any]], in_memory: dict[str, Any] | None = None):
        self.specs = [s for s in servers if s.get("enabled", True)]
        self._in_memory = in_memory or {}  # name -> MCPServer object (tests)
        self.clients: dict[str, Any] = {}
        self.tools: dict[str, dict[str, Any]] = {}  # "server__tool" -> {server, tool, schema...}
        self.errors: dict[str, str] = {}
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._stack: AsyncExitStack | None = None
        # Called after every tool call (default: the MCP audit log; tests may replace it).
        self.audit_hook: Any = _audit_call

    @classmethod
    def from_config(cls, path: str | Path, in_memory: dict[str, Any] | None = None) -> MCPManager:
        """Build from servers.yaml."""
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(data.get("servers", []), in_memory)

    def side_effect_tools(self) -> set[str]:
        """Full names ("server__tool") of the tools that need approval."""
        return {f"{s['name']}{SEP}{t}" for s in self.specs for t in s.get("side_effect_tools", [])}

    # ----------------------------------------------------------- async internals
    def _run(self, coro: Any, timeout: float | None = 120) -> Any:
        """Run a coroutine on the manager's loop and wait for its result."""
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    def _target(self, spec: dict[str, Any]) -> Any:
        """What mcp.client.Client connects to for this spec."""
        from mcp.client.stdio import StdioServerParameters

        name, transport = spec["name"], spec.get("transport", "stdio")
        if transport == "memory" or name in self._in_memory:
            return self._in_memory[name]
        if transport == "http":
            return spec["url"]
        return StdioServerParameters(
            command=spec["command"], args=spec.get("args", []), env=_server_env(spec)
        )

    async def _connect_all(self) -> None:
        from mcp.client.client import Client

        self._stack = AsyncExitStack()
        for spec in self.specs:
            name = spec["name"]
            try:
                client = await self._stack.enter_async_context(Client(self._target(spec)))
                listed = await client.list_tools()
            except Exception as exc:  # unreachable / crashed server: log it, keep the others
                log.error("MCP server %s unavailable: %s", name, exc)
                self.errors[name] = str(exc)
                continue
            self.clients[name] = client
            for tool in listed.tools:
                self.tools[f"{name}{SEP}{tool.name}"] = {
                    "server": name,
                    "tool": tool.name,
                    "description": tool.description or "",
                    "input_schema": tool.input_schema,
                }

    async def _call(self, name: str, args: dict[str, Any]) -> Any:
        info = self.tools[name]
        result = await self.clients[info["server"]].call_tool(info["tool"], args)
        if result.is_error:
            raise RuntimeError(" ".join(getattr(c, "text", "") for c in result.content))
        if result.structured_content is not None:
            sc = result.structured_content
            return sc["result"] if set(sc) == {"result"} else sc  # unwrap list/str results
        return " ".join(getattr(c, "text", "") for c in result.content)

    # ----------------------------------------------------------- sync facade
    def connect_all(self) -> MCPManager:
        """Start the loop thread and open a session to every enabled server."""
        self._thread.start()
        self._run(self._connect_all())
        return self

    def list_tools(self) -> list[dict[str, Any]]:
        """Every discovered tool, named "<server>__<tool>"."""
        return [{"name": n, **info} for n, info in sorted(self.tools.items())]

    def call(self, name: str, args: dict[str, Any]) -> Any:
        """Call a tool by its full name; raises RuntimeError with the server's error message."""
        if name not in self.tools:
            raise KeyError(f"unknown MCP tool {name!r}")
        start, status = time.perf_counter(), "ok"
        try:
            return self._run(self._call(name, args))
        except Exception:
            status = "error"
            raise
        finally:
            if self.audit_hook is not None:
                self.audit_hook(name, args, status, time.perf_counter() - start)

    def close_all(self) -> None:
        """Close every session and stop the loop."""
        if self._stack is not None and self._thread.is_alive():
            try:
                self._run(self._stack.aclose(), timeout=30)
            except Exception as exc:  # closing is best effort
                log.warning("closing MCP sessions: %s", exc)
        if self._thread.is_alive():
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5)

    def __enter__(self) -> MCPManager:
        return self.connect_all()

    def __exit__(self, *exc: object) -> None:
        self.close_all()
