"""Pinecone store: a fully managed (serverless) vector database, to compare with self-hosted ones.

    store = PineconeStore(index_name="atlas", namespace="pubmed", dim=384)

Needs PINECONE_API_KEY in the environment (.env). The index is created on first use as a
serverless index with cosine similarity (score = similarity, higher = closer). Chunks go into a
namespace, a partition inside the index, so test runs can use their own and delete it after.
Pinecone is eventually consistent: freshly upserted vectors may take a few seconds to count.
Metadata limit: 40 KB per vector, so the stored text is truncated.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import os
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from atlas.stores.base import Hit, VectorStore, as_chunk_dict

MAX_TEXT_BYTES = 30_000  # leave room under Pinecone's 40 KB metadata limit for the other keys


def _truncate(text: str) -> str:
    """Cut text to MAX_TEXT_BYTES of UTF-8 without splitting a character."""
    return text.encode("utf-8")[:MAX_TEXT_BYTES].decode("utf-8", errors="ignore")


def _clean(metadata: dict[str, Any]) -> dict[str, Any]:
    """Pinecone metadata: str, number, bool or list of str; nulls are not allowed."""
    return {k: v for k, v in metadata.items() if v is not None}


class PineconeStore(VectorStore):
    """VectorStore backed by one namespace of a Pinecone serverless index."""

    def __init__(
        self,
        index_name: str = "atlas",
        namespace: str = "default",
        dim: int = 384,
        cloud: str = "aws",
        region: str = "us-east-1",
        api_key: str | None = None,
    ) -> None:
        from pinecone import Pinecone, ServerlessSpec  # lazy: CLAUDE.md rule

        key = api_key or os.environ.get("PINECONE_API_KEY")
        if not key:
            raise RuntimeError("PINECONE_API_KEY is not set (add it to .env)")
        self._pc = Pinecone(api_key=key)
        self.index_name, self.namespace, self.dim = index_name, namespace, dim
        if not self._pc.has_index(index_name):
            # Serverless: pay per use, no pods to size. create_index waits until it's ready.
            self._pc.create_index(
                name=index_name,
                dimension=dim,
                metric="cosine",
                spec=ServerlessSpec(cloud=cloud, region=region),
            )
        self._index = self._pc.Index(index_name)

    def add(self, chunks: Sequence[Any], embeddings: np.ndarray) -> None:
        """Upsert in batches of 100 vectors, with doc_id, text and the metadata keys."""
        vecs = np.asarray(embeddings, dtype=np.float32)
        records = [
            {
                "id": c["chunk_id"],
                "values": vec.tolist(),
                "metadata": {
                    **_clean(c["metadata"]),
                    "doc_id": c["doc_id"],
                    "text": _truncate(c["text"]),
                },
            }
            for c, vec in zip((as_chunk_dict(x) for x in chunks), vecs, strict=True)
        ]
        for i in range(0, len(records), 100):
            self._index.upsert(
                vectors=records[i : i + 100], namespace=self.namespace, show_progress=False
            )

    def search(
        self, query_vec: np.ndarray, k: int = 5, where: dict[str, Any] | None = None
    ) -> list[Hit]:
        """Nearest chunks; `where` becomes a Pinecone filter {"key": {"$eq": value}}."""
        flt = {key: {"$eq": value} for key, value in where.items()} if where else None
        res = self._index.query(
            vector=np.asarray(query_vec, dtype=np.float32).tolist(),
            top_k=k,
            namespace=self.namespace,
            filter=flt,
            include_metadata=True,
        )
        hits = []
        for m in res.matches:
            meta = dict(m.metadata or {})
            doc_id, text = meta.pop("doc_id", ""), meta.pop("text", "")
            hits.append(Hit(m.id, doc_id, float(m.score), text, meta))
        return hits

    def count(self) -> int:
        """Vectors in this namespace (eventually consistent)."""
        namespaces = self._index.describe_index_stats().namespaces or {}
        summary = namespaces.get(self.namespace)
        return int(summary.vector_count) if summary else 0

    def wait_for_count(self, n: int, timeout_s: float = 30.0) -> None:
        """Poll count() until it equals n (writes take a moment to show up)."""
        deadline = time.monotonic() + timeout_s
        while self.count() != n:
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"pinecone namespace {self.namespace!r} never reached {n} vectors"
                )
            time.sleep(1)

    def reset(self) -> None:
        """Delete everything in the namespace and wait until it reads as empty."""
        if self.count() == 0:
            return  # deleting a namespace that doesn't exist yet is an error
        self._index.delete(delete_all=True, namespace=self.namespace)
        self.wait_for_count(0)

    def drop(self) -> None:
        """Same as reset: the namespace disappears once empty (the index itself is kept)."""
        self.reset()
