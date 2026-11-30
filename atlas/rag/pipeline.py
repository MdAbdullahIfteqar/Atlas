"""Build the configured RAG pipeline from an AtlasConfig: question -> RagAnswer.

    cfg = load_config("configs/rag.yaml")
    answer = build_rag(cfg)("Does metformin reduce cancer risk?")

Reads cfg.retrieval (which index, how many chunks) and cfg.prompt_id; cfg.llm picks the model.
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


def build_rag(cfg: AtlasConfig, retriever: Any | None = None) -> Callable[[str], RagAnswer]:
    """A function question -> RagAnswer for this config (retriever can be injected in tests)."""
    retrieval = cfg.retrieval or {}
    chain = build_rag_chain(
        retriever if retriever is not None else build_retriever_from_config(cfg),
        get_llm(cfg.llm),
        prompt_id=cfg.prompt_id,
        k=retrieval.get("k", 5),
    )
    return chain.invoke
