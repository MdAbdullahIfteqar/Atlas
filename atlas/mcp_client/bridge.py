"""Bridge MCP tools into Atlas's ToolRegistry, so the tool loop can call them like built-ins.

    register_mcp_tools(registry, manager)

Each discovered tool becomes a Tool named "<server>__<tool>" whose Pydantic args model is
built from the server's JSON input schema (so arguments are validated before the call, as for
built-in tools), whose side_effect comes from servers.yaml, and whose func calls the manager.
If atlas-slack is connected, the built-in send_message is rewired to its post_message.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, create_model

from atlas.tools.registry import Tool, ToolRegistry

_TYPES = {"string": str, "integer": int, "number": float, "boolean": bool, "array": list,
          "object": dict}  # fmt: skip


def schema_to_model(name: str, schema: dict[str, Any]) -> type[BaseModel]:
    """A Pydantic model for a JSON object schema (types, required fields, defaults)."""
    required = set(schema.get("required", []))
    fields: dict[str, Any] = {}
    for prop, spec in schema.get("properties", {}).items():
        kind = spec.get("type")
        if isinstance(kind, list):  # e.g. ["string", "null"]
            kind = next((k for k in kind if k != "null"), "string")
        if kind is None and "anyOf" in spec:  # Optional[...] from pydantic schemas
            kind = next((o.get("type") for o in spec["anyOf"] if o.get("type") != "null"), None)
        py = _TYPES.get(kind, Any)
        constraints = {k: spec[k] for k in ("minimum", "maximum", "minLength", "maxLength")
                       if k in spec}  # fmt: skip
        field = Field(
            ... if prop in required else spec.get("default"),
            ge=constraints.get("minimum"),
            le=constraints.get("maximum"),
            min_length=constraints.get("minLength"),
            max_length=constraints.get("maxLength"),
            description=spec.get("description"),
        )
        fields[prop] = (py if prop in required else py | None, field)
    model = create_model(name, __config__=ConfigDict(extra="forbid"), **fields)
    return model


def register_mcp_tools(registry: ToolRegistry, manager: Any) -> list[str]:
    """Add every MCP tool to the registry; returns the names added."""
    side_effects = manager.side_effect_tools()
    added = []
    for info in manager.list_tools():
        name = info["name"]
        model = schema_to_model(f"{name}_args", info.get("input_schema") or {})

        def call(args: BaseModel, _name: str = name) -> Any:
            return manager.call(_name, args.model_dump(exclude_none=True))

        registry.register(Tool(name, info.get("description", ""), model, call,
                               side_effect=name in side_effects, timeout_s=60))  # fmt: skip
        added.append(name)
    if "atlas-slack__post_message" in registry.names() and "send_message" in registry.names():
        old = registry.get("send_message")
        old.func = lambda a: manager.call(
            "atlas-slack__post_message", {"channel": a.channel, "text": a.text}
        )
    return added
