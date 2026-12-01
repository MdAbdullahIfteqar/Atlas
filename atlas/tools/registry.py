"""Tool registry: the functions the model may call, each with a typed argument model.

    registry = ToolRegistry()
    registry.register(Tool("calculate", "Evaluate arithmetic.", CalculateArgs, calculate))
    registry.openai_tools()                     # JSON schemas for OpenAI-style function calling
    args = registry.validate("calculate", '{"expression": "6*7"}')   # -> CalculateArgs

Arguments from the model are always validated against the tool's Pydantic model before the
function runs (CLAUDE.md rule). side_effect=True marks tools that change the outside world
(posting, emailing); the tool loop sends those through an approval gate first.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError


class ToolArgError(ValueError):
    """The model's arguments don't fit the tool (unknown tool, bad JSON, failed validation)."""


@dataclass
class Tool:
    """One callable tool."""

    name: str
    description: str  # shown to the model: say what it does and when to use it
    args_model: type[BaseModel]
    func: Callable[[Any], Any]  # called with the validated args_model instance
    side_effect: bool = False  # True: needs approval before it runs
    timeout_s: float = 10.0


class ToolRegistry:
    """Name -> Tool, plus schema export and argument validation."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        # Stage 13: an atlas.safety.permissions.ToolPolicy (role, rate limits). None = no limits.
        self.policy: Any = None

    def register(self, tool: Tool) -> Tool:
        """Add a tool (a name can only be registered once)."""
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool:
        """The tool called `name` (ToolArgError if there is none)."""
        if name not in self._tools:
            known = ", ".join(sorted(self._tools))
            raise ToolArgError(f"unknown tool {name!r}; available: {known}")
        return self._tools[name]

    def names(self) -> list[str]:
        """All registered tool names."""
        return sorted(self._tools)

    def openai_tools(self) -> list[dict[str, Any]]:
        """The tools in OpenAI function-calling format (what goes in the request's `tools`)."""
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.args_model.model_json_schema(),
                },
            }
            for t in self._tools.values()
            if self.policy is None or self.policy.visible(t.name)  # only what the role may use
        ]

    def validate(self, name: str, raw_args: dict[str, Any] | str) -> BaseModel:
        """Parse and validate the model's arguments; ToolArgError with a readable message."""
        tool = self.get(name)
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args or "{}")
            except json.JSONDecodeError as exc:
                raise ToolArgError(f"{name}: arguments are not valid JSON ({exc.msg})") from exc
        try:
            return tool.args_model.model_validate(raw_args)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(map(str, e['loc'])) or 'args'}: {e['msg']}" for e in exc.errors()
            )
            raise ToolArgError(f"{name}: invalid arguments: {problems}") from exc
