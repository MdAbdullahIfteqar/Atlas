"""Shared types for vector stores: the Hit every search returns and the VectorStore interface.

Every store (FAISS, Chroma, pgvector, Weaviate, Milvus, Pinecone) implements the same four
methods, so retrieval code never depends on which database holds the vectors. The contract tests
in tests/stores/test_contract.py check each store against this interface.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Hit:
    """One search result: which chunk, how well it matched, and its text."""

    chunk_id: str
    doc_id: str
    score: float  # higher = more similar (cosine similarity for dense stores)
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def as_chunk_dict(chunk: Any) -> dict[str, Any]:
    """Accept Chunk objects or plain dicts with chunk_id, doc_id, text and metadata."""
    row = chunk if isinstance(chunk, dict) else chunk.to_dict()
    return {**row, "metadata": dict(row.get("metadata") or {})}


def matches(metadata: dict[str, Any], where: dict[str, Any] | None) -> bool:
    """True when every key in `where` equals the chunk's metadata value (None = no filter)."""
    return not where or all(metadata.get(k) == v for k, v in where.items())


class VectorStore(ABC):
    """What every vector store offers: add, search (with optional metadata filter), count, reset."""

    @abstractmethod
    def add(self, chunks: Sequence[Any], embeddings: np.ndarray) -> None:
        """Store chunks with their vectors (row i of embeddings belongs to chunks[i])."""

    @abstractmethod
    def search(
        self, query_vec: np.ndarray, k: int = 5, where: dict[str, Any] | None = None
    ) -> list[Hit]:
        """The k most similar chunks, best first; `where` keeps only metadata-equal chunks."""

    @abstractmethod
    def count(self) -> int:
        """Number of stored chunks."""

    @abstractmethod
    def reset(self) -> None:
        """Delete everything in the store."""
