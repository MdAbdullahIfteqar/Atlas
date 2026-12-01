"""Build the configured RAG pipeline from an AtlasConfig: question -> RagAnswer.

    cfg = load_config("configs/rag.yaml")
    answer = build_rag(cfg)("Does metformin reduce cancer risk?")

Reads cfg.retrieval (which index, how many chunks), cfg.prompt_id and cfg.rag (which
framework); cfg.llm picks the model.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from atlas.config import AtlasConfig
from atlas.llm.factory import get_llm
from atlas.rag.chain import RagAnswer, build_rag_chain


def build_retriever_from_config(cfg: AtlasConfig) -> Any:
    """The retriever cfg.retrieval describes (store, dense/bm25/hybrid, optional reranking)."""
    from atlas.retrieve.pipeline import build_retriever

    return build_retriever(cfg)


FRAMEWORKS = ("langchain", "llamaindex")
BLANK_LINE = "\n\n"  # separator between context blocks


def build_rag(
    cfg: AtlasConfig, retriever: Any | None = None, llm: Any | None = None
) -> Callable[[str], RagAnswer]:
    """A function question -> RagAnswer for this config (retriever can be injected in tests).

    cfg.rag["framework"] picks the implementation: "langchain" (default) or "llamaindex".
    """
    retrieval = cfg.retrieval or {}
    framework = cfg.rag.get("framework", "langchain")
    if framework not in FRAMEWORKS:
        raise ValueError(f"rag.framework must be one of {', '.join(FRAMEWORKS)}, got {framework!r}")
    retriever = retriever if retriever is not None else build_retriever_from_config(cfg)
    llm, k = llm if llm is not None else get_llm(cfg.llm), retrieval.get("k", 5)
    if cfg.rag.get("output", "text") == "json":
        fn = build_json_rag(
            retriever, llm, cfg.prompt_id, k, cfg.rag.get("structured_mode", "auto")
        )
    elif framework == "llamaindex":
        from atlas.rag.llamaindex_engine import build_llamaindex_engine

        fn = build_llamaindex_engine(None, None, llm, cfg.prompt_id, k, retriever=retriever)
    else:
        budget = cfg.rag.get("context_budget")  # Stage 13: tokens for prompt + context
        fn = build_rag_chain(
            retriever, llm, prompt_id=cfg.prompt_id, k=k, context_budget=budget
        ).invoke
    if cfg.guardrails.get("output"):
        json_mode = cfg.rag.get("output", "text") == "json"
        fn = with_output_guard(fn, cfg.guardrails["output"], json_mode)
    if cfg.guardrails.get("input"):
        fn = with_input_guard(fn, cfg.guardrails["input"])
    from atlas.observability.langsmith import traced
    from atlas.prompts import load_prompt

    # One LangSmith "chain" run per question, tagged with what produced the answer.
    meta = {
        "backend": cfg.llm.backend,
        "model": cfg.llm.model,
        "prompt_id": cfg.prompt_id,
        "prompt_hash": load_prompt(cfg.prompt_id).hash,
        "framework": framework,
    }
    return traced(fn, "rag", "chain", meta)


def build_json_rag(
    retriever: Any, llm: Any, prompt_id: str, k: int, mode: str = "auto"
) -> Callable[[str], RagAnswer]:
    """RAG whose answer is a validated AtlasAnswer (rag.output: json, prompt v004_rag_json)."""
    from atlas.llm.base import ChatMessage
    from atlas.prompts import load_prompt
    from atlas.structured.generate import generate_structured
    from atlas.structured.schemas import AtlasAnswer

    prompt = load_prompt(prompt_id)

    def format_hits(hits: list[Any]) -> str:
        return BLANK_LINE.join(f"[{h.chunk_id}] {h.text}" for h in hits)

    def answer(question: str) -> RagAnswer:
        hits = retriever.retrieve(question, k)
        context = format_hits(hits)  # "[chunk_id] text" blocks, as in v003
        messages = [ChatMessage(**m) for m in prompt.render(context=context, question=question)]
        parsed, raw, _ = generate_structured(llm, messages, AtlasAnswer, mode=mode)
        contexts = [
            {"chunk_id": h.chunk_id, "doc_id": h.doc_id, "score": h.score, "text": h.text}
            for h in hits
        ]
        if parsed is None:  # unparseable even after the retry: an unparsed (wrong) answer
            return RagAnswer(raw, None, [], contexts)
        retrieved = {h.chunk_id for h in hits}
        cited = [c for c in parsed.cited_chunk_ids if c in retrieved]  # drop made-up ids
        return RagAnswer(parsed.answer, parsed.decision, cited, contexts, structured=parsed)

    return answer


INPUT_REFUSAL = "I can't help with that request."


def with_input_guard(fn: Callable[[str], RagAnswer], guard_cfg: dict[str, Any]) -> Callable:
    """Check every question first: blocked -> a refusal; PII redacted before retrieval."""
    from atlas.guardrails.input import build_input_guard

    guard = build_input_guard(guard_cfg)

    def guarded(question: str) -> RagAnswer:
        result = guard.check(question)
        if not result.allowed:
            return RagAnswer(f"{INPUT_REFUSAL} ({', '.join(result.reasons)})", None, [], [])
        return fn(result.redacted_text or question)

    return guarded


def with_output_guard(
    fn: Callable[[str], RagAnswer], guard_cfg: dict[str, Any], json_mode: bool
) -> Callable[[str], RagAnswer]:
    """Check every answer; a failing one is replaced by a refusal (decision "insufficient").

    Uses the shared Verifier (atlas.harness.verifier), the same checks as the agent's verify node.
    """
    from atlas.guardrails.output import build_refusal
    from atlas.harness.verifier import Verifier

    checks = [
        name
        for name, key, default in (
            ("schema", "schema", json_mode),
            ("citations", "citations", True),
            ("dosing", "dosing", True),
        )
        if guard_cfg.get(key, default)
    ]
    verifier = Verifier(checks)

    def guarded(question: str) -> RagAnswer:
        ans = fn(question)
        if not ans.contexts and ans.decision is None and not ans.answer_text:
            return ans
        cited = ans.structured.cited_chunk_ids if ans.structured is not None else ans.cited_ids
        answer = {
            "answer": ans.answer_text,
            "decision": ans.decision,
            "cited_chunk_ids": list(cited),
        }
        result = verifier.verify(
            answer, ans.contexts, parsed=ans.structured is not None or not json_mode
        )
        if result.passed:
            return ans
        refusal = build_refusal(result.reasons)
        return RagAnswer(refusal.answer, "insufficient", [], ans.contexts, structured=refusal)

    return guarded
