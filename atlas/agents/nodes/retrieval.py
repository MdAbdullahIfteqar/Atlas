"""Corrective RAG nodes: retrieve, grade each chunk, rewrite the query when too few are relevant.

    retrieve -> grade -> (rewrite -> retrieve)* -> generate        (at most max_rewrites loops)

Settings (the config's `agent:` section; defaults below):
    k               chunks per retrieval (5)
    grade_mode      "score" (cross-encoder score >= grade_threshold) or "llm" (a Grade judge)
    grade_threshold 0.0: ms-marco cross-encoder scores are logits, > 0 leans relevant
    min_relevant    2: fewer relevant chunks than this triggers a rewrite
    max_rewrites    2
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from atlas.agents.nodes.router import prompt_messages
from atlas.agents.state import AgentDeps, AgentState
from atlas.llm.base import ChatMessage
from atlas.structured.generate import generate_structured

REWRITE_PROMPT = "v007_rewrite"
GRADER_SYSTEM = 'Is this passage relevant to the question? Reply {"relevant": true|false}.'


class Grade(BaseModel):
    """LLM grader reply."""

    relevant: bool


def _hit_dict(hit: Any) -> dict[str, Any]:
    """A store Hit (or a dict) as a plain dict the checkpointer can save."""
    if isinstance(hit, dict):
        return hit
    return {"chunk_id": hit.chunk_id, "doc_id": hit.doc_id, "text": hit.text,
            "score": float(hit.score)}  # fmt: skip


def current_query(state: AgentState) -> str:
    """The latest rewrite, or the question."""
    return (state.get("queries") or [state["question"]])[-1]


def retrieve(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Retrieve chunks for the current query (the default pipeline: hybrid + rerank)."""
    query = current_query(state)
    hits = deps.retriever.retrieve(query, deps.get("k", 5))
    update: dict[str, Any] = {"documents": [_hit_dict(h) for h in hits], "path": ["retrieve"]}
    if not state.get("queries"):
        update["queries"] = [query]
    return update


def _scores(query: str, docs: list[dict[str, Any]], deps: AgentDeps) -> list[float]:
    """Cross-encoder scores: from deps.reranker.score if set, else the chunks' own scores."""
    if deps.reranker is not None and hasattr(deps.reranker, "score"):
        return [float(s) for s in deps.reranker.score(query, [d["text"] for d in docs])]
    return [float(d.get("score", 0.0)) for d in docs]


def grade_documents(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Grade each chunk relevant/irrelevant and keep only the relevant ones."""
    docs, question = state.get("documents") or [], state["question"]
    if deps.get("grade_mode", "score") == "llm":
        grades = []
        system = ChatMessage("system", GRADER_SYSTEM)
        for d in docs:
            user = ChatMessage("user", f"Question: {question}\nPassage: {d['text'][:1500]}")
            grade, _, _ = generate_structured(deps.llm, [system, user], Grade)
            grades.append(bool(grade and grade.relevant))  # type: ignore[attr-defined]
    else:
        threshold = float(deps.get("grade_threshold", 0.0))
        grades = [s >= threshold for s in _scores(question, docs, deps)]
    kept = [d for d, ok in zip(docs, grades, strict=True) if ok]
    return {"grades": grades, "documents": kept, "path": ["grade"]}


def rewrite_query(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Ask the model for a more specific query; append it and count the rewrite."""
    msgs = prompt_messages(REWRITE_PROMPT, question=state["question"], query=current_query(state))
    text = deps.llm.generate(msgs).text.strip().splitlines()
    new = (text[0] if text else "").strip().strip('"') or state["question"]
    queries = list(state.get("queries") or [state["question"]])
    return {"queries": [*queries, new], "rewrites": state.get("rewrites", 0) + 1,
            "path": ["rewrite"]}  # fmt: skip


def decide_after_grading(state: AgentState, deps: AgentDeps) -> str:
    """'generate' with enough relevant chunks or no rewrites left; otherwise 'rewrite'."""
    if len(state.get("documents") or []) >= int(deps.get("min_relevant", 2)):
        return "generate"
    if state.get("rewrites", 0) < int(deps.get("max_rewrites", 2)):
        return "rewrite"
    return "generate"  # with what we have; generation will likely say "insufficient"
