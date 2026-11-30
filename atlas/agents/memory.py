"""Agent memory: checkpointers, human-in-the-loop approval and conversation compaction.

    graph = build_agent_graph(deps, checkpointer=build_checkpointer())
    cfg = {"configurable": {"thread_id": "t1"}}
    out = run_agent(graph, "Share the metformin evidence in #research", cfg)
    if "__interrupt__" in out:                       # paused before a side effect
        out = graph.invoke(Command(resume={"approved": True}), cfg)

Checkpoints: SQLite at data/agent_checkpoints.db by default; Postgres when
AGENT_CHECKPOINT_DB_URL is set (needs the langgraph-checkpoint-postgres package).

Human-in-the-loop: InterruptGate is an ApprovalGate whose request() calls LangGraph's
interrupt(). The graph stops, the caller shows the pending action, and resumes with
Command(resume={"approved": bool, "edited_args": {...} | None}). LangGraph re-runs the paused
node on resume, so the act node sends model calls through a @task (checkpointed_llm): their
results are saved in the checkpoint and replayed, not regenerated.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import os
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Any

from langgraph.func import task
from langgraph.types import interrupt

from atlas.safety.approval import ApprovalRequest, Decision

CHECKPOINT_DB = Path(__file__).resolve().parents[2] / "data" / "agent_checkpoints.db"
KEEP_TURNS = 6  # turns kept verbatim; older ones are summarized
SUMMARY_ID = "conversation-summary"


def build_checkpointer(path: Path | str | None = None) -> Any:
    """Postgres saver if AGENT_CHECKPOINT_DB_URL is set, else SQLite at `path`."""
    url = os.environ.get("AGENT_CHECKPOINT_DB_URL")
    if url and path is None:
        try:
            from langgraph.checkpoint.postgres import PostgresSaver
        except ImportError as exc:
            raise RuntimeError("uv add langgraph-checkpoint-postgres to use Postgres") from exc
        import psycopg

        conn = psycopg.connect(url, autocommit=True, prepare_threshold=0)
        saver = PostgresSaver(conn)
        saver.setup()  # creates the checkpoint tables once
        return saver
    from langgraph.checkpoint.sqlite import SqliteSaver

    db = Path(path or CHECKPOINT_DB)
    db.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(db), check_same_thread=False))


class InterruptGate:
    """ApprovalGate that pauses the graph and waits for a human decision."""

    def __init__(self) -> None:
        self.last: Decision | None = None
        self.edited_args: dict[str, Any] | None = None  # read (and cleared) by run_tool_loop

    def request(self, tool: str, args: dict[str, Any]) -> bool:
        """interrupt() with the pending action; the resume value decides."""
        preview = ApprovalRequest(tool, args).display_args()
        decision = interrupt({"tool": tool, "args": args, "args_preview": preview})
        if not isinstance(decision, dict):
            decision = {"approved": bool(decision)}
        approved = bool(decision.get("approved"))
        self.edited_args = decision.get("edited_args") if approved else None
        self.last = Decision(approved, "human")
        return approved


def _in_graph() -> bool:
    """True when running inside a LangGraph node (tasks need that context)."""
    from langgraph.config import get_config

    try:
        get_config()
    except RuntimeError:
        return False
    return True


@task
def _generate(llm: Any, messages: list[Any], params: dict[str, Any]) -> dict[str, Any]:
    """One model call whose result is saved in the checkpoint."""
    return asdict(llm.generate(messages, **params))


class CheckpointedLLM:
    """Wraps an LLM so each generate() inside a node is a checkpointed task (replayed on resume)."""

    def __init__(self, llm: Any) -> None:
        self.llm = llm

    def __getattr__(self, name: str) -> Any:
        return getattr(self.llm, name)

    def generate(self, messages: Any, **params: Any) -> Any:
        """Run (or replay) the call."""
        from atlas.llm.base import GenerationResult

        if not _in_graph():
            return self.llm.generate(messages, **params)
        return GenerationResult(**_generate(self.llm, list(messages), params).result())


def compact_messages(state: dict[str, Any], llm: Any, keep_turns: int = KEEP_TURNS) -> list[Any]:
    """Message updates that fold turns older than the last `keep_turns` into one summary.

    Returns [] when there's nothing to compact. Otherwise: remove everything, then re-add the
    summary (a SystemMessage, so it comes first) followed by the kept turns. add_messages
    appends new messages at the end, so clearing first is what puts the summary in front.
    """
    from langchain_core.messages import RemoveMessage, SystemMessage
    from langgraph.graph.message import REMOVE_ALL_MESSAGES

    from atlas.agents.nodes.router import prompt_messages

    messages = list(state.get("messages") or [])
    human_idx = [i for i, m in enumerate(messages) if getattr(m, "type", "") == "human"]
    if len(human_idx) <= keep_turns:
        return []
    cut = human_idx[-keep_turns]  # the first message we keep
    old = [m for m in messages[:cut] if m.id != SUMMARY_ID]
    earlier = next((m.content for m in messages if m.id == SUMMARY_ID), "")
    convo = "\n".join(f"{m.type}: {m.content}" for m in old)
    msgs = prompt_messages("v009_summarize", summary=earlier, conversation=convo)
    summary = llm.generate(msgs).text.strip()
    summary_msg = SystemMessage(content=f"Conversation summary: {summary}", id=SUMMARY_ID)
    return [RemoveMessage(id=REMOVE_ALL_MESSAGES), summary_msg, *messages[cut:]]
