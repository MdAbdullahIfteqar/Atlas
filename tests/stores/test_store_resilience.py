"""Tests for store retries, read/write endpoints and the resumable migration (Commit 81)."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from atlas.stores import retry
from atlas.stores.migrate import migrate
from atlas.stores.milvus_store import MilvusStore

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Backoff delays would only slow the tests down."""
    monkeypatch.setattr(retry.time, "sleep", lambda s: None)


class FlakyMilvus:
    """A MilvusClient stand-in whose search fails `failures` times before answering."""

    def __init__(self, failures: int) -> None:
        self.failures, self.calls = failures, 0

    def has_collection(self, name: str) -> bool:
        return True

    def search(self, *args: Any, **kwargs: Any) -> list:
        self.calls += 1
        if self.calls <= self.failures:
            raise ConnectionError("node restarting")
        entity = {"chunk_id": "c1", "doc_id": "d1", "text": "t", "metadata": {}}
        return [[{"entity": entity, "distance": 0.9}]]


def test_transient_errors_are_retried() -> None:
    """Two connection errors then success; three in a row raise."""
    ok = FlakyMilvus(failures=2)
    hits = MilvusStore(client=ok).search(np.zeros(384), k=1)
    assert hits[0].chunk_id == "c1" and ok.calls == 3
    with pytest.raises(ConnectionError):
        MilvusStore(client=FlakyMilvus(failures=3)).search(np.zeros(384), k=1)
    assert not retry.is_transient(ValueError("bad filter"))  # programming errors: no retry


class FakeConn:
    """Records statements per connection."""

    def __init__(self, dsn: str, log: list[tuple[str, str]]) -> None:
        self.dsn, self.log = dsn, log

    def execute(self, sql: str, params: Any = None) -> Any:
        self.log.append((self.dsn, sql.split()[0]))
        return self

    def fetchall(self) -> list:
        return []

    def fetchone(self) -> tuple:
        return (0,)

    def cursor(self) -> Any:
        conn = self

        class Cursor:
            def __enter__(self) -> Any:
                return self

            def __exit__(self, *a: object) -> None:
                return None

            def executemany(self, sql: str, rows: Any) -> None:
                conn.log.append((conn.dsn, "INSERT"))

        return Cursor()


def test_pgvector_reads_go_to_the_replica(monkeypatch: pytest.MonkeyPatch) -> None:
    """add() uses the primary DSN, search()/count() the read DSN."""
    import pgvector.psycopg
    import psycopg

    from atlas.stores.pgvector_store import PgVectorStore

    log: list[tuple[str, str]] = []
    monkeypatch.setattr(psycopg, "connect", lambda dsn, **kw: FakeConn(dsn, log))
    monkeypatch.setattr(pgvector.psycopg, "register_vector", lambda conn: None)
    store = PgVectorStore(dsn="postgresql://primary", read_dsn="postgresql://replica", dim=4)
    log.clear()
    chunk = {"chunk_id": "c", "doc_id": "d", "text": "t", "metadata": {}}
    store.add([chunk], np.zeros((1, 4)))
    store.search(np.zeros(4), k=1)
    store.count()
    assert log == [("postgresql://primary", "INSERT"), ("postgresql://replica", "SELECT"),
                   ("postgresql://replica", "SELECT")]  # fmt: skip


class RecordingStore:
    """Counts add() calls; can crash on a given call number (once)."""

    def __init__(self, crash_on: int | None = None) -> None:
        self.batches: list[int] = []
        self.crash_on = crash_on

    def add(self, chunks: Any, vectors: np.ndarray) -> None:
        if self.crash_on is not None and len(self.batches) + 1 == self.crash_on:
            raise RuntimeError("simulated crash")
        self.batches.append(len(chunks))


def test_migration_batches_and_resumes(tmp_path: Path) -> None:
    """1,000 vectors in batches of 128 -> 8 batches; a crash at batch 6 resumes at 6."""
    chunks = [
        {"chunk_id": f"c{i}", "doc_id": "d", "text": "t", "metadata": {}} for i in range(1000)
    ]
    vectors = np.zeros((1000, 4), dtype=np.float32)
    full = RecordingStore()
    assert migrate(chunks, vectors, full, tmp_path / "a.json", 128, lambda m: None) == 8
    assert full.batches == [128] * 7 + [104]

    state = tmp_path / "b.json"
    crashing = RecordingStore(crash_on=6)
    with pytest.raises(RuntimeError):
        migrate(chunks, vectors, crashing, state, 128, lambda m: None)
    assert json.loads(state.read_text())["done_batches"] == 5
    resumed = RecordingStore()
    assert migrate(chunks, vectors, resumed, state, 128, lambda m: None) == 3  # 6, 7, 8 only
    assert resumed.batches == [128, 128, 104]


@pytest.mark.integration
@pytest.mark.slow
def test_spot_check_after_migration() -> None:
    """Against a running Milvus: migrate, then recall@5 >= 0.95 (the script exits 0)."""
    result = subprocess.run([sys.executable, "scripts/migrate_index.py", "--restart"], cwd=ROOT)
    assert result.returncode == 0
