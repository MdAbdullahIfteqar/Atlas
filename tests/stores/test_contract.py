"""Contract tests (Commit 22): every vector store must behave the same way.

Each entry in STORES is a pytest.param holding a factory (called with a unique name per test,
so runs never collide). Stores that need a service or a key carry a marker (integration,
network, slow) so they're skipped by default. To add a store: implement VectorStore, then add
one pytest.param here.
"""

import os
import sys
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

from atlas.stores.base import VectorStore
from atlas.stores.chroma_store import ChromaStore
from atlas.stores.faiss_store import FaissStore


def _pgvector(name: str) -> VectorStore:
    """pgvector on the compose service (PGVECTOR_DSN overrides); a unique table per test."""
    from atlas.stores.pgvector_store import PgVectorStore

    return PgVectorStore(table=name.replace("-", "_"), dim=DIM)


def _weaviate(name: str) -> VectorStore:
    """Weaviate on the compose service; a unique collection per test (deleted afterwards)."""
    from atlas.stores.weaviate_store import WeaviateStore

    return WeaviateStore(collection=name.replace("-", "_"))


def _milvus_server(name: str) -> VectorStore:
    """Milvus standalone (compose profile "milvus"); a unique collection per test."""
    from atlas.stores.milvus_store import MilvusStore

    return MilvusStore(collection=name.replace("-", "_"), dim=DIM)


def _milvus_lite(name: str) -> VectorStore:
    """Milvus Lite in a temp file: no Docker needed (no Windows build, so skipped there)."""
    import tempfile

    from atlas.stores.milvus_store import MilvusStore

    path = Path(tempfile.mkdtemp()) / "milvus_lite.db"
    return MilvusStore(uri=str(path), collection=name.replace("-", "_"), dim=DIM)


def _pinecone(name: str) -> VectorStore:
    """Pinecone (needs PINECONE_API_KEY): index "atlas-test", a namespace per test."""
    from atlas.stores.pinecone_store import PineconeStore

    return PineconeStore(index_name="atlas-test", namespace=f"test-{name}", dim=DIM)


DIM = 5
VECS = np.eye(DIM, dtype=np.float32)  # doc i's vector is the i-th unit vector
CHUNKS = [
    {
        "chunk_id": f"doc{i}::0",
        "doc_id": f"doc{i}",
        "text": f"text {i}",
        "metadata": {"year": 2010 + i},
    }
    for i in range(DIM)
]

# (factory(unique_name) -> store) per store type.
STORES = [
    pytest.param(lambda name: FaissStore(dim=DIM), id="faiss"),
    pytest.param(lambda name: ChromaStore(collection=name, in_memory=True), id="chroma"),
    pytest.param(_pgvector, id="pgvector", marks=pytest.mark.integration),
    pytest.param(_weaviate, id="weaviate", marks=pytest.mark.integration),
    pytest.param(_milvus_server, id="milvus-server", marks=pytest.mark.integration),
    pytest.param(
        _milvus_lite,
        id="milvus-lite",
        marks=[
            pytest.mark.slow,
            pytest.mark.skipif(sys.platform == "win32", reason="Milvus Lite has no Windows build"),
        ],
    ),
    pytest.param(
        _pinecone,
        id="pinecone",
        marks=[
            pytest.mark.network,
            pytest.mark.skipif(
                not os.environ.get("PINECONE_API_KEY"), reason="no PINECONE_API_KEY"
            ),
        ],
    ),
]


@pytest.fixture(params=STORES)
def store(request: pytest.FixtureRequest) -> Iterator[VectorStore]:
    """A fresh store loaded with the 5 test chunks; emptied again afterwards."""
    factory: Callable[[str], VectorStore] = request.param
    s = factory(f"atlas-test-{uuid.uuid4().hex[:8]}")
    s.add(CHUNKS, VECS)
    if hasattr(s, "wait_for_count"):  # eventually consistent stores (Pinecone): wait for writes
        s.wait_for_count(len(CHUNKS))
    yield s
    s.reset()  # teardown: leave nothing behind (matters for real databases)
    if hasattr(s, "drop"):  # database stores also remove their per-test table/collection
        s.drop()


def test_count(store: VectorStore) -> None:
    """All five chunks are stored."""
    assert store.count() == 5


def test_nearest_is_itself(store: VectorStore) -> None:
    """Searching with doc 2's vector returns doc 2 first."""
    assert store.search(VECS[2], k=3)[0].chunk_id == "doc2::0"


def test_metadata_filter(store: VectorStore) -> None:
    """where={"year": 2014} keeps only doc 4, even when the query points at doc 0."""
    hits = store.search(VECS[0], k=3, where={"year": 2014})
    assert [h.chunk_id for h in hits] == ["doc4::0"]


def test_reset_empties(store: VectorStore) -> None:
    """reset() deletes everything."""
    store.reset()
    assert store.count() == 0


@pytest.mark.integration
def test_weaviate_native_hybrid_finds_rare_word() -> None:
    """alpha=0 (pure keyword search) finds the one chunk containing a rare word."""
    store = _weaviate(f"atlas_test_{uuid.uuid4().hex[:8]}")
    try:
        chunks = [*CHUNKS, {**CHUNKS[0], "chunk_id": "rare::0", "text": "zymoglobulin assay"}]
        vecs = np.vstack([VECS, VECS[0]])  # the rare chunk's vector says nothing special
        store.add(chunks, vecs)
        hits = store.hybrid_search("zymoglobulin", VECS[1], alpha=0.0, k=3)
        assert hits[0].chunk_id == "rare::0"
    finally:
        store.drop()
