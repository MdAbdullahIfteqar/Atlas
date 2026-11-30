"""Chroma vector store: a persistent (on-disk) or in-memory collection.

    store = ChromaStore(collection="atlas", persist_dir="data/chroma")   # or in_memory=True

We pass our own embeddings (embedding_function=None), so Chroma never downloads its default
model. The collection uses cosine distance; scores are converted to similarity = 1 - distance,
the same scale as the other stores.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from atlas.stores.base import Hit, VectorStore, as_chunk_dict

DEFAULT_PERSIST_DIR = Path(__file__).resolve().parents[2] / "data" / "chroma"


def _scalar_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Chroma metadata values must be str, int, float or bool: drop None, JSON-encode the rest."""
    out = {}
    for key, value in metadata.items():
        if value is None:
            continue
        out[key] = value if isinstance(value, str | int | float | bool) else json.dumps(value)
    return out


def _chroma_where(where: dict[str, Any] | None) -> dict[str, Any] | None:
    """{"a": 1, "b": 2} -> Chroma's filter syntax: one key as is, several combined with $and."""
    if not where:
        return None
    if len(where) == 1:
        return dict(where)
    return {"$and": [{k: v} for k, v in where.items()]}


class ChromaStore(VectorStore):
    """VectorStore backed by a Chroma collection."""

    def __init__(
        self,
        collection: str = "atlas",
        persist_dir: str | Path = DEFAULT_PERSIST_DIR,
        in_memory: bool = False,
    ) -> None:
        import chromadb  # lazy: CLAUDE.md rule for heavy libraries
        from chromadb.config import Settings

        settings = Settings(anonymized_telemetry=False)  # no usage pings to Chroma's servers
        if in_memory:
            self._client = chromadb.EphemeralClient(settings=settings)
        else:
            self._client = chromadb.PersistentClient(path=str(persist_dir), settings=settings)
        self.name = collection
        self._collection = self._open()

    def _open(self) -> Any:
        """Get or create the collection with cosine distance and no built-in embedder."""
        return self._client.get_or_create_collection(
            name=self.name, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    def add(self, chunks: Sequence[Any], embeddings: np.ndarray) -> None:
        """Insert chunks (batched: Chroma caps how many rows one call may add)."""
        rows = [as_chunk_dict(c) for c in chunks]
        vecs = np.asarray(embeddings, dtype=np.float32)
        step = 5000
        for i in range(0, len(rows), step):
            batch = rows[i : i + step]
            self._collection.add(
                ids=[r["chunk_id"] for r in batch],
                embeddings=vecs[i : i + step].tolist(),
                documents=[r["text"] for r in batch],
                # doc_id travels in the metadata so a hit can report it.
                metadatas=[
                    _scalar_metadata({**r["metadata"], "doc_id": r["doc_id"]}) for r in batch
                ],
            )

    def search(
        self, query_vec: np.ndarray, k: int = 5, where: dict[str, Any] | None = None
    ) -> list[Hit]:
        """Nearest chunks by cosine similarity, filtered inside Chroma when `where` is given."""
        if self.count() == 0:
            return []
        res = self._collection.query(
            query_embeddings=[np.asarray(query_vec, dtype=np.float32).tolist()],
            n_results=min(k, self.count()),
            where=_chroma_where(where),
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        # Chroma returns one list per query; we sent one query, so take element [0].
        for cid, text, meta, dist in zip(
            res["ids"][0],
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
            strict=True,
        ):
            meta = dict(meta or {})
            doc_id = meta.pop("doc_id", "")
            hits.append(Hit(cid, doc_id, 1.0 - float(dist), text or "", meta))  # distance -> score
        return hits

    def count(self) -> int:
        """Number of stored chunks."""
        return self._collection.count()

    def reset(self) -> None:
        """Delete the collection and start an empty one with the same name."""
        self._client.delete_collection(self.name)
        self._collection = self._open()
