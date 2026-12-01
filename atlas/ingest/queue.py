"""Queue-based ingestion: new documents go through a Redis stream to a pool of workers.

    enqueue_documents(redis, [{"doc_id": "123", "text": "...", "metadata": {...}}])
    IngestWorker(redis, chunker, embedder, store, consumer="w1").run_forever()

Flow: POST /v1/ingest (or enqueue_documents) -> stream "ingest:docs" -> consumer group
"workers" -> XREADGROUP up to 64 docs -> chunk -> embed in batches -> upsert into the store
(idempotent by chunk_id) -> append to the BM25 shard -> XACK.

Failures: when a batch fails, its documents are retried one by one so one bad document can't
sink the others. A failing document is re-queued (attempts counted in the hash
"ingest:attempts") and after MAX_ATTEMPTS (3) goes to the dead-letter stream "ingest:dead".
Replay dead letters with `replay_dead(redis)` once the cause is fixed.

BM25 trade-off: rank_bm25 can't add documents to a built index, so workers append new chunks to
a per-worker shard file (data/processed/bm25_shards/<consumer>.jsonl) and a periodic rebuild
merges the shards. New documents are searchable by dense retrieval at once and by BM25 after
the next rebuild.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)
STREAM, GROUP, DEAD, ATTEMPTS = "ingest:docs", "workers", "ingest:dead", "ingest:attempts"
MAX_ATTEMPTS = 3
SHARD_DIR = Path(__file__).resolve().parents[2] / "data" / "processed" / "bm25_shards"


def ensure_group(r: Any) -> None:
    """Create the stream and consumer group once (BUSYGROUP means it exists already)."""
    try:
        r.xgroup_create(STREAM, GROUP, id="0", mkstream=True)
    except Exception as exc:
        if "BUSYGROUP" not in str(exc):
            raise


def enqueue_documents(r: Any, docs: Sequence[dict[str, Any]]) -> int:
    """Add documents to the stream; returns how many."""
    ensure_group(r)
    pipe = r.pipeline()
    for doc in docs:
        pipe.xadd(STREAM, {"doc": json.dumps(doc, ensure_ascii=False)})
    pipe.execute()
    return len(docs)


def replay_dead(r: Any, limit: int = 1000) -> int:
    """Move dead letters back onto the main stream (attempt counts reset)."""
    entries = r.xrange(DEAD, count=limit)
    for msg_id, fields in entries:
        doc = json.loads(fields[b"doc"] if b"doc" in fields else fields["doc"])
        r.hdel(ATTEMPTS, doc["doc_id"])
        r.xadd(STREAM, {"doc": json.dumps(doc, ensure_ascii=False)})
        r.xdel(DEAD, msg_id)
    return len(entries)


class ShardAppender:
    """Appends ingested chunks to this worker's BM25 shard (merged by the periodic rebuild)."""

    def __init__(self, consumer: str, directory: Path = SHARD_DIR) -> None:
        self.path = directory / f"{consumer}.jsonl"

    def add(self, chunks: Sequence[dict[str, Any]]) -> None:
        """Append chunk records."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")


class IngestMetrics:
    """Prometheus metrics for a worker process (served by start_http_server)."""

    def __init__(self) -> None:
        from prometheus_client import CollectorRegistry, Counter, Histogram

        self.registry = CollectorRegistry()
        self.docs = Counter(
            "atlas_ingest_docs_total", "Documents ingested.", registry=self.registry
        )
        self.dead = Counter(
            "atlas_ingest_dead_letters_total", "Documents sent to the DLQ.", registry=self.registry
        )
        self.batch_latency = Histogram(
            "atlas_ingest_batch_seconds", "Batch latency.", registry=self.registry
        )


def _field(fields: dict[Any, Any], name: str) -> str:
    """A stream field as text (redis-py returns bytes unless decode_responses is on)."""
    value = fields.get(name.encode(), fields.get(name))
    return value.decode() if isinstance(value, bytes) else value


class IngestWorker:
    """One consumer in the "workers" group."""

    def __init__(
        self,
        r: Any,
        chunker: Any,
        embedder: Any,
        store: Any,
        consumer: str = "w1",
        bm25: Any = None,
        batch_size: int = 64,
        embed_batch: int = 256,
        metrics: IngestMetrics | None = None,
    ) -> None:
        self.r, self.chunker, self.embedder, self.store = r, chunker, embedder, store
        self.consumer, self.bm25 = consumer, bm25
        self.batch_size, self.embed_batch = batch_size, embed_batch
        self.metrics = metrics or IngestMetrics()
        self.batches = 0
        ensure_group(r)

    def _index(self, docs: list[dict[str, Any]]) -> int:
        """Chunk, embed (in batches) and upsert; returns the number of chunks."""
        chunks = [
            c.to_dict() if hasattr(c, "to_dict") else c for d in docs for c in self.chunker.split(d)
        ]
        for i in range(0, len(chunks), self.embed_batch):
            part = chunks[i : i + self.embed_batch]
            vecs = self.embedder.encode([c["text"] for c in part])
            self.store.add(part, vecs)  # upsert by chunk_id: re-delivery makes no duplicates
        if self.bm25 is not None:
            self.bm25.add(chunks)
        return len(chunks)

    def _fail(self, msg_id: Any, doc: dict[str, Any], exc: Exception) -> None:
        """Count the attempt; re-queue the document, or dead-letter it after MAX_ATTEMPTS."""
        attempts = int(self.r.hincrby(ATTEMPTS, doc["doc_id"], 1))
        payload = {"doc": json.dumps(doc, ensure_ascii=False)}
        if attempts >= MAX_ATTEMPTS:
            self.r.xadd(DEAD, {**payload, "error": repr(exc)[:500], "attempts": attempts})
            self.metrics.dead.inc()
            log.error("dead-lettered %s after %d attempts: %r", doc["doc_id"], attempts, exc)
        else:
            self.r.xadd(STREAM, payload)  # back of the queue: another try later
        self.r.xack(STREAM, GROUP, msg_id)

    def run_once(self, block_ms: int | None = None) -> int:
        """Process one batch; returns how many messages it read (0 = nothing waiting)."""
        resp = self.r.xreadgroup(
            GROUP, self.consumer, {STREAM: ">"}, count=self.batch_size, block=block_ms
        )
        if not resp:
            return 0
        messages = resp[0][1]
        start = time.perf_counter()
        items = [(msg_id, json.loads(_field(fields, "doc"))) for msg_id, fields in messages]
        try:
            self._index([doc for _, doc in items])
            self.r.xack(STREAM, GROUP, *[msg_id for msg_id, _ in items])
            self.metrics.docs.inc(len(items))
        except Exception:  # isolate the bad document(s): retry one by one
            for msg_id, doc in items:
                try:
                    self._index([doc])
                    self.r.xack(STREAM, GROUP, msg_id)
                    self.metrics.docs.inc()
                except Exception as exc:
                    self._fail(msg_id, doc, exc)
        self.batches += 1
        self.metrics.batch_latency.observe(time.perf_counter() - start)
        return len(messages)

    def drain(self) -> int:
        """Run until the stream has nothing new (tests and one-off backfills)."""
        total = 0
        while n := self.run_once():
            total += n
        return total

    def run_forever(self, block_ms: int = 5000) -> None:
        """The worker loop: block up to block_ms waiting for messages."""
        while True:
            self.run_once(block_ms)
