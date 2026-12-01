"""Weaviate store: a dedicated vector database with native hybrid (keyword + vector) search.

    store = WeaviateStore(collection="AtlasChunk")          # localhost:8081 (REST), 50051 (gRPC)
    hits = store.search(query_vec, k=5, where={"year": 2014})
    hits = store.hybrid_search("IL-6 sepsis", query_vec, alpha=0.5, k=5)

The collection has no vectorizer (we send our own vectors) and uses cosine distance.
Properties: chunk_id, doc_id, text, metadata_json (the whole metadata, for an exact round trip),
plus one "m_<key>" property per metadata key so `where` can filter inside Weaviate.
Start the database with `make up` (service "weaviate").
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from atlas.stores.base import Hit, VectorStore, as_chunk_dict

_PROP = re.compile(r"[_A-Za-z][_0-9A-Za-z]*")  # Weaviate property names follow GraphQL rules


def _meta_prop(key: str) -> str:
    """Metadata key -> filterable property name ("year" -> "m_year")."""
    name = f"m_{key}"
    if not _PROP.fullmatch(name):
        raise ValueError(f"metadata key {key!r} can't be a Weaviate property name")
    return name


class WeaviateStore(VectorStore):
    """VectorStore backed by a Weaviate collection (weaviate-client v4)."""

    def __init__(
        self,
        collection: str = "AtlasChunk",
        host: str = "localhost",
        http_port: int = 8081,
        grpc_port: int = 50051,
    ) -> None:
        import weaviate  # lazy: CLAUDE.md rule for heavy libraries

        # Collection names must start with an upper-case letter in Weaviate.
        self.name = collection[0].upper() + collection[1:]
        self._client = weaviate.connect_to_local(host=host, port=http_port, grpc_port=grpc_port)
        self._collection = self._open()

    def _open(self) -> Any:
        """Get the collection, creating it (self-provided vectors, cosine HNSW) if needed."""
        from weaviate.classes.config import Configure, DataType, Property, VectorDistances

        if not self._client.collections.exists(self.name):
            self._client.collections.create(
                self.name,
                vector_config=Configure.Vectors.self_provided(
                    vector_index_config=Configure.VectorIndex.hnsw(
                        distance_metric=VectorDistances.COSINE
                    )
                ),
                properties=[
                    Property(name="chunk_id", data_type=DataType.TEXT),
                    Property(name="doc_id", data_type=DataType.TEXT),
                    Property(name="text", data_type=DataType.TEXT),  # used by keyword search
                    Property(name="metadata_json", data_type=DataType.TEXT),
                ],
            )
        return self._client.collections.get(self.name)

    def add(self, chunks: Sequence[Any], embeddings: np.ndarray) -> None:
        """Batch-insert chunks with their vectors (re-adding a chunk_id overwrites it)."""
        from weaviate.util import generate_uuid5

        vecs = np.asarray(embeddings, dtype=np.float32)
        with self._collection.batch.fixed_size(batch_size=200) as batch:
            for c, vec in zip((as_chunk_dict(x) for x in chunks), vecs, strict=True):
                props = {
                    "chunk_id": c["chunk_id"],
                    "doc_id": c["doc_id"],
                    "text": c["text"],
                    "metadata_json": json.dumps(c["metadata"]),
                    # Scalar metadata also as its own property, so filters run in Weaviate.
                    **{
                        _meta_prop(k): v
                        for k, v in c["metadata"].items()
                        if isinstance(v, str | int | float | bool)
                    },
                }
                # uuid5 from the chunk id: the same chunk always gets the same object id.
                batch.add_object(props, vector=vec.tolist(), uuid=generate_uuid5(c["chunk_id"]))
        failed = self._collection.batch.failed_objects
        if failed:
            raise RuntimeError(f"weaviate rejected {len(failed)} objects: {failed[0].message}")

    def _filters(self, where: dict[str, Any] | None) -> Any:
        """{"year": 2014} -> Filter.by_property("m_year").equal(2014) (all_of for several)."""
        if not where:
            return None
        from weaviate.classes.query import Filter

        parts = [Filter.by_property(_meta_prop(k)).equal(v) for k, v in where.items()]
        return parts[0] if len(parts) == 1 else Filter.all_of(parts)

    @staticmethod
    def _hit(obj: Any, score: float) -> Hit:
        """A Weaviate object -> Hit."""
        p = obj.properties
        meta = json.loads(p.get("metadata_json") or "{}")
        return Hit(p["chunk_id"], p["doc_id"], score, p.get("text") or "", meta)

    def search(
        self, query_vec: np.ndarray, k: int = 5, where: dict[str, Any] | None = None
    ) -> list[Hit]:
        """Nearest chunks by cosine distance (score = 1 - distance)."""
        from weaviate.classes.query import MetadataQuery

        res = self._collection.query.near_vector(
            near_vector=np.asarray(query_vec, dtype=np.float32).tolist(),
            limit=k,
            filters=self._filters(where),
            return_metadata=MetadataQuery(distance=True),
        )
        return [self._hit(o, 1.0 - float(o.metadata.distance)) for o in res.objects]

    def hybrid_search(
        self,
        query_text: str,
        query_vec: np.ndarray,
        alpha: float = 0.5,
        k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[Hit]:
        """Weaviate's native hybrid: alpha=0 is pure keyword (BM25), alpha=1 pure vector."""
        from weaviate.classes.query import MetadataQuery

        res = self._collection.query.hybrid(
            query=query_text,
            vector=np.asarray(query_vec, dtype=np.float32).tolist(),
            alpha=alpha,
            limit=k,
            filters=self._filters(where),
            return_metadata=MetadataQuery(score=True),
        )
        return [self._hit(o, float(o.metadata.score or 0.0)) for o in res.objects]

    def count(self) -> int:
        """Number of stored chunks."""
        return int(self._collection.aggregate.over_all(total_count=True).total_count)

    def reset(self) -> None:
        """Delete the collection and recreate it empty."""
        self._client.collections.delete(self.name)
        self._collection = self._open()

    def drop(self) -> None:
        """Delete the collection and close the connection (used by tests to clean up)."""
        self._client.collections.delete(self.name)
        self._client.close()
