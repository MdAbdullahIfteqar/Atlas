"""Tests for the Redis-stream ingestion queue (Commit 82): fakeredis and stub components."""

from typing import Any

import fakeredis
import numpy as np
import pytest

from atlas.ingest.queue import DEAD, GROUP, STREAM, IngestWorker, enqueue_documents


class OneChunk:
    """Each document becomes one chunk <doc_id>::0."""

    def split(self, doc: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"chunk_id": f"{doc['doc_id']}::0", "doc_id": doc["doc_id"], "text": doc["text"],
                 "metadata": {}}]  # fmt: skip


class StubEmbedder:
    """Fails on texts containing POISON."""

    def encode(self, texts: list[str]) -> np.ndarray:
        if any("POISON" in t for t in texts):
            raise RuntimeError("embedding failed")
        return np.zeros((len(texts), 4), dtype=np.float32)


class DictStore:
    """Upserts by chunk_id and counts every write."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.writes = 0

    def add(self, chunks: list[dict[str, Any]], vectors: np.ndarray) -> None:
        for c in chunks:
            self.rows[c["chunk_id"]] = c
            self.writes += 1


@pytest.fixture
def r() -> Any:
    return fakeredis.FakeRedis()


def _docs(n: int, start: int = 0) -> list[dict[str, Any]]:
    return [{"doc_id": f"d{i}", "text": f"abstract {i}"} for i in range(start, start + n)]


def _worker(r: Any, store: DictStore, name: str = "w1") -> IngestWorker:
    return IngestWorker(r, OneChunk(), StubEmbedder(), store, consumer=name)


def test_batches_and_acks(r: Any) -> None:
    """130 docs -> batches of 64, 64, 2; every chunk stored once; nothing left pending."""
    enqueue_documents(r, _docs(130))
    store = DictStore()
    worker = _worker(r, store)
    sizes = []
    while n := worker.run_once():
        sizes.append(n)
    assert sizes == [64, 64, 2] and len(store.rows) == 130 and store.writes == 130
    assert r.xpending(STREAM, GROUP)["pending"] == 0


def test_redelivery_is_idempotent(r: Any) -> None:
    """The same document twice -> still one chunk."""
    store = DictStore()
    enqueue_documents(r, _docs(1))
    enqueue_documents(r, _docs(1))
    _worker(r, store).drain()
    assert list(store.rows) == ["d0::0"]


def test_poison_doc_goes_to_dead_letters(r: Any) -> None:
    """A doc that always fails is tried 3 times then dead-lettered; the others succeed."""
    docs = _docs(5)
    docs[2]["text"] = "POISON"
    enqueue_documents(r, docs)
    store = DictStore()
    _worker(r, store).drain()
    assert set(store.rows) == {"d0::0", "d1::0", "d3::0", "d4::0"}
    dead = r.xrange(DEAD)
    assert len(dead) == 1 and b"d2" in dead[0][1][b"doc"] and dead[0][1][b"attempts"] == b"3"
    assert r.xpending(STREAM, GROUP)["pending"] == 0


def test_two_workers_share_the_stream(r: Any) -> None:
    """Two consumers in one group: every doc processed exactly once overall."""
    enqueue_documents(r, _docs(200))
    store_a, store_b = DictStore(), DictStore()
    a, b = _worker(r, store_a, "a"), _worker(r, store_b, "b")
    a.batch_size = b.batch_size = 32
    while a.run_once() + b.run_once():
        pass
    assert store_a.rows and store_b.rows
    assert not set(store_a.rows) & set(store_b.rows)
    assert len(store_a.rows) + len(store_b.rows) == 200
