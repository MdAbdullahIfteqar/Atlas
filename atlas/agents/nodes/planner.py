"""Planner and workers: split a multi-part question, answer each part, combine the answers.

    plan --Send(worker, step) x N--> worker (corrective RAG + generate + verify) --> synthesize

Parts written as "(1) ... (2) ..." are the plan as they are. Otherwise the model plans
1-4 steps: a model that returns more is truncated to the first 4 (MAX_STEPS),
and an unparseable plan falls back to one step, the question itself. Workers run in parallel
(LangGraph's Send API); each runs the worker subgraph on its sub-question and appends one
entry to state.sub_answers. synthesize combines them (prompt v011_synthesize) and keeps only
citations that some sub-answer actually had.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import re
from typing import Any

from langgraph.types import Send
from pydantic import BaseModel, Field

from atlas.agents.nodes.router import prompt_messages
from atlas.agents.state import AgentDeps, AgentState
from atlas.llm.base import ChatMessage
from atlas.structured.generate import generate_structured
from atlas.structured.schemas import AtlasAnswer

MAX_STEPS = 4
PLAN_SYSTEM = (
    "Split the user's biomedical question into 1-4 self-contained sub-questions, one per "
    'distinct part, each answerable from research abstracts. Reply {"steps": ["...", ...]}. '
    "A single-part question gives one step: the question itself."
)


NUMBERED = re.compile(r"\((\d)\)\s*(.+?)(?=\s*\(\d\)|$)", re.DOTALL)


def numbered_parts(question: str) -> list[str]:
    """Parts written as "(1) ... (2) ..." (at least two), else []."""
    parts = [m.group(2).strip() for m in NUMBERED.finditer(question)]
    return parts if len(parts) >= 2 else []


SECOND_QUESTION = re.compile(
    r"\band (does|do|is|are|can|could|should|will|what|how|which|when|why)\b",
    re.IGNORECASE,
)


def looks_multi_part(question: str) -> bool:
    """A visible sign of several parts: numbered parts, 2+ question marks, a second question
    joined by "and does/is/what ...", or a comparison."""
    q = question.lower()
    return (
        bool(numbered_parts(question))
        or question.count("?") >= 2
        or bool(SECOND_QUESTION.search(question))
        or any(w in q for w in ("compare", " versus ", " vs ", " vs. "))
    )


class Plan(BaseModel):
    """Planner reply (any length is accepted, then truncated to MAX_STEPS)."""

    steps: list[str] = Field(min_length=1)


def plan(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Sub-questions for the question (1-4); numbered parts are used as-is, no model call."""
    update: dict[str, Any] = {"path": ["plan"]}
    steps = numbered_parts(state["question"])
    if not steps:
        msgs = [ChatMessage("system", PLAN_SYSTEM), ChatMessage("user", state["question"])]
        parsed, _, _ = generate_structured(deps.llm, msgs, Plan)
        steps = [s.strip() for s in (parsed.steps if parsed else []) if s.strip()]  # type: ignore[attr-defined]
    if not steps:
        steps = [state["question"]]
        update["errors"] = ["plan: invalid output, using the question as the only step"]
    elif len(steps) > MAX_STEPS:
        update["errors"] = [f"plan: {len(steps)} steps truncated to {MAX_STEPS}"]
        steps = steps[:MAX_STEPS]
    update["plan"] = steps
    return update


def fan_out(state: AgentState) -> list[Send]:
    """One worker per plan step, run in parallel."""
    return [Send("worker", {"sub_question": step}) for step in state.get("plan") or []]


def make_worker(subgraph: Any) -> Any:
    """The worker node: run the corrective-RAG subgraph on one sub-question."""
    from atlas.agents.graph import TURN_RESET

    def worker(payload: dict[str, Any]) -> dict[str, Any]:
        question = payload["sub_question"]
        out = subgraph.invoke({"question": question, "messages": [], **TURN_RESET})
        return {"sub_answers": [{"question": question, "answer": out.get("answer") or {}}],
                "path": ["worker"]}  # fmt: skip

    return worker


def _format(sub_answers: list[dict[str, Any]]) -> str:
    lines = []
    for i, sa in enumerate(sub_answers, 1):
        a = sa["answer"]
        cites = ", ".join(a.get("cited_chunk_ids", []))
        lines.append(f"{i}. {sa['question']}\n   Answer ({a.get('decision')}): "
                     f"{a.get('answer', '')} [cites: {cites}]")  # fmt: skip
    return "\n".join(lines)


def synthesize(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """One AtlasAnswer from the sub-answers; citations limited to the sub-answers' own."""
    order = {q: i for i, q in enumerate(state.get("plan") or [])}
    subs = sorted(state.get("sub_answers") or [], key=lambda s: order.get(s["question"], 99))
    allowed = {c for s in subs for c in s["answer"].get("cited_chunk_ids", [])}
    gaps = [s["question"] for s in subs if s["answer"].get("decision") in (None, "insufficient")]
    msgs = prompt_messages("v011_synthesize", question=state["question"], sub_answers=_format(subs))
    parsed, _, _ = generate_structured(deps.llm, msgs, AtlasAnswer)
    if parsed is None:  # fall back to stitching the sub-answers together
        text = " ".join(s["answer"].get("answer", "") for s in subs)
        parsed = AtlasAnswer(answer=text[:1200], decision="insufficient" if gaps else "maybe",
                             confidence=0.0, cited_chunk_ids=sorted(allowed))  # fmt: skip
    answer = parsed.model_dump()
    answer["cited_chunk_ids"] = [c for c in answer["cited_chunk_ids"] if c in allowed]
    missing = [g for g in gaps if g.lower() not in answer["answer"].lower()]
    if missing:  # never paper over a part we couldn't answer
        answer["answer"] += " No evidence was found for: " + "; ".join(missing) + "."
    return {"answer": answer, "path": ["synthesize"],
            "messages": [{"role": "assistant", "content": answer["answer"]}]}  # fmt: skip
