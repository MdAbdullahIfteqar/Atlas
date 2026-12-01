"""pgvector store: vector search inside PostgreSQL (one of the production candidates).

    store = PgVectorStore(dsn="postgresql://atlas:atlas@localhost:5433/atlas", dim=384)

One table: (chunk_id text primary key, doc_id, text, metadata jsonb, embedding vector(dim)),
with an HNSW index using cosine distance. Search orders by `embedding <=> query` (cosine
distance); score = 1 - distance, the same scale as the other stores. `where` becomes
`metadata->>'key' = value` conditions, so filtering happens inside the database.
Start the database with `make up` (service "pgvector" on port 5433).
Stage 12: `read_dsn` (or PGVECTOR_READ_DSN) sends searches and counts to a read replica; writes
go to `dsn`, the primary. Queries retry transient errors 3 times (atlas.stores.retry).
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from atlas.stores.base import Hit, VectorStore, as_chunk_dict
from atlas.stores.retry import call_with_retry

DEFAULT_DSN = "postgresql://atlas:atlas@localhost:5433/atlas"
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")  # safe SQL identifier (table / metadata key)


def _ident(name: str) -> str:
    """Refuse anything that isn't a plain identifier: table and key names are put into SQL."""
    if not _IDENT.fullmatch(name):
        raise ValueError(f"invalid identifier {name!r}")
    return name


class PgVectorStore(VectorStore):
    """VectorStore backed by a PostgreSQL table with a pgvector column."""

    def __init__(
        self,
        dsn: str | None = None,
        table: str = "chunks",
        dim: int = 384,
        read_dsn: str | None = None,
    ) -> None:
        import psycopg  # lazy import
        from pgvector.psycopg import register_vector

        self.dsn = dsn or os.environ.get("PGVECTOR_DSN", DEFAULT_DSN)
        self.read_dsn = read_dsn or os.environ.get("PGVECTOR_READ_DSN") or self.dsn
        self.table, self.dim = _ident(table), dim
        # autocommit: every statement is committed at once (no transactions to manage).
        self._conn = call_with_retry(psycopg.connect, self.dsn, autocommit=True)  # primary
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self._conn)  # lets psycopg send/receive numpy arrays as `vector`
        if self.read_dsn == self.dsn:
            self._read = self._conn
        else:  # the replica: the extension exists there already (replicated from the primary)
            self._read = call_with_retry(psycopg.connect, self.read_dsn, autocommit=True)
            register_vector(self._read)
        self._create()

    def _create(self) -> None:
        """Create the table and its HNSW cosine index if they don't exist."""
        t = self.table
        self._conn.execute(
            f"CREATE TABLE IF NOT EXISTS {t} (chunk_id text PRIMARY KEY, doc_id text, "
            f"text text, metadata jsonb, embedding vector({self.dim}))"
        )
        # vector_cosine_ops: the index serves `<=>` (cosine distance) queries.
        self._conn.execute(
            f"CREATE INDEX IF NOT EXISTS {t}_embedding_hnsw ON {t} "
            "USING hnsw (embedding vector_cosine_ops)"
        )

    def add(self, chunks: Sequence[Any], embeddings: np.ndarray) -> None:
        """Insert (or overwrite) chunks in one batched statement."""
        vecs = np.asarray(embeddings, dtype=np.float32)
        rows = [
            (c["chunk_id"], c["doc_id"], c["text"], json.dumps(c["metadata"]), vec)
            for c, vec in zip((as_chunk_dict(x) for x in chunks), vecs, strict=True)
        ]
        with self._conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {self.table} VALUES (%s, %s, %s, %s, %s) "
                "ON CONFLICT (chunk_id) DO UPDATE SET doc_id = EXCLUDED.doc_id, "
                "text = EXCLUDED.text, metadata = EXCLUDED.metadata, "
                "embedding = EXCLUDED.embedding",
                rows,
            )

    def search(
        self, query_vec: np.ndarray, k: int = 5, where: dict[str, Any] | None = None
    ) -> list[Hit]:
        """Nearest chunks by cosine distance, filtered in SQL when `where` is given."""
        conditions, params = [], []
        for key, value in (where or {}).items():
            # ->> returns the JSON value as text, so compare with the value as text.
            conditions.append(f"metadata->>'{_ident(key)}' = %s")
            params.append(str(value).lower() if isinstance(value, bool) else str(value))
        clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        query = np.asarray(query_vec, dtype=np.float32)
        rows = call_with_retry(
            self._read.execute,
            f"SELECT chunk_id, doc_id, text, metadata, 1 - (embedding <=> %s) AS score "
            f"FROM {self.table} {clause} ORDER BY embedding <=> %s LIMIT %s",
            [query, *params, query, k],
        ).fetchall()
        return [
            Hit(cid, did, float(score), text, meta or {}) for cid, did, text, meta, score in rows
        ]

    def count(self) -> int:
        """Number of stored chunks."""
        return call_with_retry(self._read.execute, f"SELECT count(*) FROM {self.table}").fetchone()[
            0
        ]

    def reset(self) -> None:
        """Delete every row (the table and index stay)."""
        self._conn.execute(f"TRUNCATE {self.table}")

    def drop(self) -> None:
        """Remove the table entirely (used by tests to clean up)."""
        self._conn.execute(f"DROP TABLE IF EXISTS {self.table}")
