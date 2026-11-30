"""Pick a vector store from config: store.type plus that store's own settings.

    retrieval:
      store: {type: chroma, collection: atlas, persist_dir: data/chroma}

Registered: faiss, chroma, pgvector, weaviate, milvus, pinecone.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from atlas.stores.base import VectorStore


def _faiss(**kwargs: Any) -> VectorStore:
    from atlas.stores.faiss_store import FaissStore

    return FaissStore(**kwargs)


def _chroma(**kwargs: Any) -> VectorStore:
    from atlas.stores.chroma_store import ChromaStore

    return ChromaStore(**kwargs)


def _pgvector(**kwargs: Any) -> VectorStore:
    from atlas.stores.pgvector_store import PgVectorStore

    return PgVectorStore(**kwargs)


def _weaviate(**kwargs: Any) -> VectorStore:
    from atlas.stores.weaviate_store import WeaviateStore

    return WeaviateStore(**kwargs)


def _milvus(**kwargs: Any) -> VectorStore:
    from atlas.stores.milvus_store import MilvusStore

    return MilvusStore(**kwargs)


def _pinecone(**kwargs: Any) -> VectorStore:
    from atlas.stores.pinecone_store import PineconeStore

    return PineconeStore(**kwargs)


# Store type -> builder. Builders import their module lazily (each pulls in a database client).
STORES: dict[str, Callable[..., VectorStore]] = {
    "faiss": _faiss,
    "chroma": _chroma,
    "pgvector": _pgvector,
    "weaviate": _weaviate,
    "milvus": _milvus,
    "pinecone": _pinecone,
}


def get_store(cfg: Mapping[str, Any]) -> VectorStore:
    """Build a store from {"type": name, **settings}; ValueError lists the known types."""
    settings = dict(cfg)
    kind = settings.pop("type", None)
    if kind not in STORES:
        raise ValueError(f"unknown store type {kind!r}; registered: {', '.join(sorted(STORES))}")
    return STORES[kind](**settings)
