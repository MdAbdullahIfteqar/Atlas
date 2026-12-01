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


def refuse(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """The reply to a message the input guard blocked (injection, off-topic, ...)."""
    from atlas.rag.pipeline import INPUT_REFUSAL

    answer = {"answer": INPUT_REFUSAL, "decision": "insufficient", "confidence": 0.0,
              "cited_chunk_ids": []}  # fmt: skip
    return {"answer": answer, "path": ["refuse"],
            "messages": [{"role": "assistant", "content": INPUT_REFUSAL}]}  # fmt: skip


def route_question(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Ask the model for a route; invalid output (after retries) falls back to retrieve.

    With deps.input_guard, a blocked message goes to "refuse" without calling the model, and
    redacted text (e.g. PII removed) replaces the question.
    """
    if deps.input_guard is not None:
        checked = deps.input_guard.check(state["question"])
        if not checked.allowed:
            return {"route": "refuse", "path": ["router"],
                    "errors": [f"input guard: {', '.join(checked.reasons)}"]}  # fmt: skip
        if checked.redacted_text:
            state = {**state, "question": checked.redacted_text}
    prompt_id = deps.get("router_prompt", ROUTER_PROMPT)
    messages = prompt_messages(prompt_id, question=state["question"])
    schema = deps.get("route_schema", RouteDecision)
    decision, raw, _ = generate_structured(deps.llm, messages, schema)
    update: dict[str, Any] = {"path": ["router"], "question": state["question"]}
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
    if deps.get("plan_heuristic", True) and update["route"] in ("plan", "retrieve"):
        # Small models over-plan single questions: plan only on a visible multi-part sign,
        # and always plan numbered or multi-question messages.
        from atlas.agents.nodes.planner import looks_multi_part, numbered_parts

        q = state["question"]
        if update["route"] == "plan" and not looks_multi_part(q):
            update["route"] = "retrieve"
        elif update["route"] == "retrieve" and (numbered_parts(q) or q.count("?") >= 2):
            update["route"] = "plan"
    return update
