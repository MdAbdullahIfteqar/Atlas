"""Act node: carry out a request with tools, through the Stage 9 tool loop and approval gate.

The registry holds the built-in tools plus the MCP tools (Stage 10); side-effect tools go
through deps.gate before running, exactly as in run_tool_loop.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from typing import Any

from atlas.agents.nodes.answer import history, text_reply
from atlas.agents.state import AgentDeps, AgentState
from atlas.llm.base import ChatMessage
from atlas.safety.provenance import DATA_RULE
from atlas.tools.loop import run_tool_loop

ACT_SYSTEM = (
    "You are Atlas, a biomedical research assistant with tools. Use the tools to do what the "
    "user asks. Search before you summarize, cite chunk ids, never give dosing advice, and "
    "only post or send to the channel or address the user named. When done, reply with one "
    "short line saying what you did. " + DATA_RULE
)


def step_dict(step: Any) -> dict[str, Any]:
    """A ToolStep as a plain dict (checkpointer-friendly)."""
    return {"name": step.name, "args": step.args, "result": step.result, "error": step.error,
            "approved": step.approved, "duration_s": round(step.duration_s, 4)}  # fmt: skip


def act(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Run the tool loop on the conversation; record the steps and the final text."""
    messages = [ChatMessage("system", ACT_SYSTEM), *history(state)]
    if not messages[-1:] or messages[-1].content != state["question"]:
        messages.append(ChatMessage("user", state["question"]))
    from atlas.agents.memory import CheckpointedLLM

    llm = CheckpointedLLM(deps.llm)  # model calls are replayed, not repeated, after a resume
    out = run_tool_loop(llm, messages, deps.registry, deps.gate,
                        max_iterations=int(deps.get("max_tool_iterations", 6)))  # fmt: skip
    steps = [step_dict(s) for s in out.steps]
    text = out.final_text or "(no reply)"
    if any(s["approved"] is False for s in steps):
        text += "\n(An action was not approved, so it was not carried out.)"
    return {"tool_steps": steps, "path": ["act"], **text_reply(text)}
