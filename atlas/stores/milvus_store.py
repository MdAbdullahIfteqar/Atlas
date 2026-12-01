"""Milvus store: a scalable vector database (standalone here, a cluster in Stage 12).

    store = MilvusStore(uri="http://localhost:19530", dim=384)      # standalone server
    store = MilvusStore(uri="./data/milvus_lite.db", dim=384)       # Milvus Lite: a local file

Schema: chunk_id (varchar primary key), doc_id, text, metadata (JSON), embedding (float vector),
with an HNSW index on COSINE similarity. With COSINE, Milvus returns the similarity itself as
"distance" (higher = closer), which is our score. `where` becomes a filter expression on the JSON
field, e.g. metadata["year"] == 2014, evaluated inside Milvus.
Server: `docker compose -f deploy/docker-compose.yml --profile milvus up -d`.
Stage 12: `read_uri` sends searches and counts to a separate endpoint (e.g. a read-only proxy),
writes go to `uri`; every call retries transient errors 3 times (atlas.stores.retry).
Milvus Lite has no Windows build; on Windows use the server.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from atlas.stores.base import Hit, VectorStore, as_chunk_dict
from atlas.stores.retry import call_with_retry

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")  # valid Milvus collection names and JSON keys


def _check(name: str) -> str:
    """Refuse names that aren't plain identifiers (they're put into filter expressions)."""
    if not _NAME.fullmatch(name):
        raise ValueError(f"invalid Milvus name or key {name!r}")
    return name


class MilvusStore(VectorStore):
    """VectorStore backed by a Milvus collection (pymilvus MilvusClient)."""

    def __init__(
        self,
        uri: str = "http://localhost:19530",
        collection: str = "atlas_chunks",
        dim: int = 384,
        index: str = "HNSW",
        read_uri: str | None = None,
        client: Any = None,
        read_client: Any = None,
    ) -> None:
        self.uri, self.name, self.dim, self.index = uri, _check(collection), dim, index
        if client is None:
            from pymilvus import MilvusClient  # lazy: CLAUDE.md rule for heavy libraries

            client = MilvusClient(uri=uri)  # a URL -> server; a file path -> Milvus Lite
        self._client = client  # writes (and schema)
        if read_client is None and read_uri and read_uri != uri:
            from pymilvus import MilvusClient

            read_client = MilvusClient(uri=read_uri)
        self._read = read_client or client  # searches and counts
        self._create()

    def _w(self, method: str, *args: Any, **kwargs: Any) -> Any:
        """A write-client call with retries."""
        return call_with_retry(getattr(self._client, method), *args, **kwargs)

    def _r(self, method: str, *args: Any, **kwargs: Any) -> Any:
        """A read-client call with retries."""
        return call_with_retry(getattr(self._read, method), *args, **kwargs)

    def _create(self) -> None:
        """Create the collection with its schema and vector index, unless it exists."""
        from pymilvus import DataType, MilvusClient

        if self._w("has_collection", self.name):
            return
        schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=512)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=512)
        schema.add_field("text", DataType.VARCHAR, max_length=65535)
        schema.add_field("metadata", DataType.JSON)
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self.dim)
        index_params = self._client.prepare_index_params()
        index_params.add_index(field_name="embedding", index_type=self.index, metric_type="COSINE")
        # Strong consistency: a search right after an insert sees that insert (tests need it).
        self._client.create_collection(
            self.name, schema=schema, index_params=index_params, consistency_level="Strong"
        )

    def add(self, chunks: Sequence[Any], embeddings: np.ndarray) -> None:
        """Upsert chunks (same chunk_id -> replaced)."""
        vecs = np.asarray(embeddings, dtype=np.float32)
        rows = [
            {
                "chunk_id": c["chunk_id"],
                "doc_id": c["doc_id"],
                "text": c["text"],
                "metadata": c["metadata"],
                "embedding": vec.tolist(),
            }
            for c, vec in zip((as_chunk_dict(x) for x in chunks), vecs, strict=True)
        ]
        for i in range(0, len(rows), 1000):  # keep each request a reasonable size
            self._w("upsert", self.name, data=rows[i : i + 1000])

    @staticmethod
    def _expr(where: dict[str, Any] | None) -> str:
        """{"year": 2014, "src": "pubmed"} -> 'metadata["year"] == 2014 and ...'."""
        parts = [f'metadata["{_check(k)}"] == {json.dumps(v)}' for k, v in (where or {}).items()]
        return " and ".join(parts)

    def search(
        self, query_vec: np.ndarray, k: int = 5, where: dict[str, Any] | None = None
    ) -> list[Hit]:
        """Nearest chunks by cosine similarity, filtered inside Milvus when `where` is given."""
        res = self._r(
            "search",
            self.name,
            data=[np.asarray(query_vec, dtype=np.float32).tolist()],
            limit=k,
            filter=self._expr(where),
            output_fields=["chunk_id", "doc_id", "text", "metadata"],
            search_params={"metric_type": "COSINE"},
        )
        hits = []
        for r in res[0]:  # one result list per query vector
            e = r["entity"]
            hits.append(
                Hit(
                    e["chunk_id"], e["doc_id"], float(r["distance"]), e["text"], e["metadata"] or {}
                )
            )
        return hits

    def count(self) -> int:
        """Number of stored chunks."""
        rows = self._r("query", self.name, filter="", output_fields=["count(*)"])
        return int(rows[0]["count(*)"])

    def reset(self) -> None:
        """Drop the collection and create it again, empty."""
        self._client.drop_collection(self.name)
        self._create()

    def drop(self) -> None:
        """Remove the collection and close the client (used by tests to clean up)."""
        self._client.drop_collection(self.name)
        self._client.close()
