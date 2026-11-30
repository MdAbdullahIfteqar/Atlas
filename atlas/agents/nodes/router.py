"""Router node: decide whether to answer directly, retrieve evidence, or use a tool."""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from atlas.agents.state import AgentDeps, AgentState
from atlas.llm.base import ChatMessage
from atlas.prompts import load_prompt
from atlas.structured.generate import generate_structured

ROUTER_PROMPT = "v010_router"  # v006 plus the "plan" route
FALLBACK_ROUTE = "retrieve"  # safest default: answer from evidence


class RouteDecision(BaseModel):
    """The router's reply."""

    route: Literal["direct", "retrieve", "tool", "plan"]
    reason: str = Field(default="", max_length=300)


def prompt_messages(prompt_id: str, **values: Any) -> list[ChatMessage]:
    """Render a prompt file into ChatMessages."""
    return [ChatMessage(m["role"], m["content"]) for m in load_prompt(prompt_id).render(**values)]


def route_question(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Ask the model for a route; invalid output (after retries) falls back to retrieve."""
    prompt_id = deps.get("router_prompt", ROUTER_PROMPT)
    messages = prompt_messages(prompt_id, question=state["question"])
    schema = deps.get("route_schema", RouteDecision)
    decision, raw, _ = generate_structured(deps.llm, messages, schema)
    update: dict[str, Any] = {"path": ["router"]}
    if deps.get("compact_memory", True):  # fold turns older than the last 6 into a summary
        from atlas.agents.memory import compact_messages

        compacted = compact_messages(state, deps.llm, int(deps.get("keep_turns", 6)))
        if compacted:
            update["messages"] = compacted
    if decision is None:
        update["route"] = FALLBACK_ROUTE
        update["errors"] = [f"router: invalid output, fell back to {FALLBACK_ROUTE}: {raw[:200]}"]
    else:
        update["route"] = decision.route  # type: ignore[attr-defined]
    return update
