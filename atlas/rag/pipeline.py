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
    if framework == "llamaindex":
        from atlas.rag.llamaindex_engine import build_llamaindex_engine

        fn = build_llamaindex_engine(None, None, llm, cfg.prompt_id, k, retriever=retriever)
    else:
        fn = build_rag_chain(retriever, llm, prompt_id=cfg.prompt_id, k=k).invoke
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
