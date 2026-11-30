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
    """The retriever cfg.retrieval describes (Stage 3: a saved FAISS index per chunker)."""
    from atlas.retrieve.indexes import load_semantic_retriever

    retrieval = cfg.retrieval or {}
    return load_semantic_retriever(retrieval.get("chunker", "fixed"))


FRAMEWORKS = ("langchain", "llamaindex")


def build_rag(cfg: AtlasConfig, retriever: Any | None = None) -> Callable[[str], RagAnswer]:
    """A function question -> RagAnswer for this config (retriever can be injected in tests).

    cfg.rag["framework"] picks the implementation: "langchain" (default) or "llamaindex".
    """
    retrieval = cfg.retrieval or {}
    framework = cfg.rag.get("framework", "langchain")
    if framework not in FRAMEWORKS:
        raise ValueError(f"rag.framework must be one of {', '.join(FRAMEWORKS)}, got {framework!r}")
    retriever = retriever if retriever is not None else build_retriever_from_config(cfg)
    llm, k = get_llm(cfg.llm), retrieval.get("k", 5)
    if framework == "llamaindex":
        from atlas.rag.llamaindex_engine import build_llamaindex_engine

        return build_llamaindex_engine(None, None, llm, cfg.prompt_id, k, retriever=retriever)
    return build_rag_chain(retriever, llm, prompt_id=cfg.prompt_id, k=k).invoke
