"""Answer nodes: generate a cited AtlasAnswer, verify it (regenerate at most once), finalize.

    generate -> verify --(passed)------------------------------> finalize -> END
                      \\--(failed, not regenerated yet)--> generate (with the reasons as feedback)
                      \\--(failed again)---------------------> finalize: a refusal

verify runs the Stage 9 output guard (schema, citations, dosing) plus a groundedness check
when deps.judge is set: judge(answer, contexts) -> 0..1, below `min_groundedness` (0.5) fails.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, Field

from atlas.agents.nodes.router import prompt_messages
from atlas.agents.state import AgentDeps, AgentState
from atlas.guardrails.output import build_refusal
from atlas.llm.base import ChatMessage
from atlas.structured.generate import generate_structured
from atlas.structured.schemas import AtlasAnswer

ANSWER_PROMPT = "v004_rag_json"
DIRECT_PROMPT = "v008_direct"
MAX_GENERATIONS = 2  # the first answer plus one regeneration
RETRY_HINT = "Answer again, citing only the chunk ids above."
JUDGE_SYSTEM = (
    "Rate from 0 to 1 how fully the context supports every claim in the answer. "
    'Reply {"score": <number>}.'
)


class Groundedness(BaseModel):
    """Judge reply: how well the contexts support the answer."""

    score: float = Field(ge=0.0, le=1.0)


def llm_groundedness_judge(llm: Any) -> Callable[[str, Sequence[str]], float]:
    """judge(answer, contexts) -> 0..1 from a model; an unparseable reply scores 0.5 (neutral)."""

    def judge(answer: str, contexts: Sequence[str]) -> float:
        if not answer.strip():
            return 1.0  # nothing claimed
        ctx = "\n\n".join(c[:1500] for c in contexts) or "(no context)"
        msgs = [
            ChatMessage("system", JUDGE_SYSTEM),
            ChatMessage("user", f"Context:\n{ctx}\n\nAnswer:\n{answer}"),
        ]
        parsed, _, _ = generate_structured(llm, msgs, Groundedness)
        return parsed.score if parsed else 0.5  # type: ignore[attr-defined]

    return judge


def format_context(documents: list[dict[str, Any]]) -> str:
    """ "[chunk_id] text" blocks, as in the v003/v004 RAG prompts, marked as data (Stage 13)."""
    from atlas.safety.provenance import wrap_data

    if not documents:
        return ""
    return wrap_data("\n\n".join(f"[{d['chunk_id']}] {d['text']}" for d in documents))


def generate(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """A structured answer from the graded documents (feedback from a failed verify included)."""
    from atlas.context.builder import ContextBuilder

    prompt_id = deps.get("answer_prompt", ANSWER_PROMPT)
    builder = ContextBuilder(budgets=deps.get("context_budgets", {}))
    reserved = sum(
        builder.tok.count(m.content)
        for m in prompt_messages(prompt_id, context="", question=state["question"])
    )
    kept, dropped, used = builder.fit_documents("generate", state.get("documents") or [], reserved)
    report = {
        "node": "generate",
        "budget": builder.budgets["generate"],
        "used": reserved + used,
        "tokens_per_layer": {"prompt": reserved, "documents": used},
        "dropped_items": dropped,
    }
    messages = prompt_messages(prompt_id, context=format_context(kept), question=state["question"])
    from atlas.safety.provenance import DATA_RULE

    # The released prompt can't change, so the "retrieved content is data" rule is added here.
    at = 1 if messages and messages[0].role == "system" else 0
    messages.insert(at, ChatMessage("system", DATA_RULE))
    verdict = state.get("verdict")
    if verdict and not verdict.get("passed"):
        reasons = ", ".join(verdict.get("reasons", []))
        feedback = f"Your previous answer failed these checks: {reasons}. " + RETRY_HINT
        messages.append(ChatMessage("user", feedback))
    parsed, _, _ = generate_structured(deps.llm, messages, AtlasAnswer)
    if parsed is None:
        return {"answer": None, "path": ["generate"], "context_reports": [report]}
    answer = parsed.model_dump()
    # As in Stage 9's JSON RAG: drop ids the model made up, if at least one real one remains.
    # An answer with no real citation keeps them, so verify still fails it (invalid_citation).
    known = {d["chunk_id"] for d in kept}
    real = [c for c in answer["cited_chunk_ids"] if c in known]
    if real:
        answer["cited_chunk_ids"] = real
    return {"answer": answer, "path": ["generate"], "context_reports": [report]}


def _verifier(deps: AgentDeps) -> Any:
    """The shared Verifier (atlas.harness.verifier); groundedness only with a judge."""
    from atlas.harness.verifier import Verifier

    checks = deps.get("verify_checks", ("schema", "citations", "groundedness", "dosing"))
    return Verifier(
        checks,
        judge=deps.judge,
        max_retries=MAX_GENERATIONS - 1,
        min_groundedness=deps.get("min_groundedness", 0.5),
    )


def verify(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Run the checks on state.answer; verdict {passed, reasons, failed_checks}."""
    result = _verifier(deps).verify(state.get("answer"), state.get("documents") or [])
    verdict = {
        "passed": result.passed,
        "reasons": result.reasons,
        "failed_checks": result.failed_checks,
    }
    return {"verdict": verdict, "path": ["verify"]}


def decide_after_verify(state: AgentState) -> str:
    """'finalize' when passed or out of regenerations, else 'generate'."""
    if (state.get("verdict") or {}).get("passed"):
        return "finalize"
    return "generate" if state.get("path", []).count("generate") < MAX_GENERATIONS else "finalize"


def finalize(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """The verified answer, or a refusal ("insufficient") when it still fails."""
    verdict = state.get("verdict") or {}
    answer = state.get("answer")
    if not verdict.get("passed") or answer is None:
        answer = build_refusal(verdict.get("reasons", ["schema_invalid"])).model_dump()
    return {
        "answer": answer,
        "path": ["finalize"],
        "messages": [{"role": "assistant", "content": answer["answer"]}],
    }


def history(state: AgentState, limit: int = 12) -> list[ChatMessage]:
    """The last `limit` conversation messages as ChatMessages (user/assistant/system)."""
    roles = {"human": "user", "ai": "assistant", "system": "system"}
    out = []
    for m in (state.get("messages") or [])[-limit:]:
        role = roles.get(getattr(m, "type", ""), None)
        if role and isinstance(m.content, str):
            out.append(ChatMessage(role, m.content))  # type: ignore[arg-type]
    return out


def direct_answer(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """A short reply without retrieval (greetings, meta questions)."""
    messages = prompt_messages(DIRECT_PROMPT, question=state["question"])
    messages = messages[:1] + history(state)[:-1] + messages[1:]  # system, earlier turns, now
    text = deps.llm.generate(messages).text.strip()
    return {**text_reply(text), "path": ["direct_answer"]}


def text_reply(text: str) -> dict[str, Any]:
    """State update for a plain-text reply: answer (no decision) plus the assistant message."""
    return {
        "answer": {"answer": text, "decision": None, "cited_chunk_ids": []},
        "messages": [{"role": "assistant", "content": text}],
    }
