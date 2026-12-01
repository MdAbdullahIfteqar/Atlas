"""Re-index the corpus into a cluster store from the saved FAISS vectors, resumably.

    uv run python scripts/migrate_index.py --chunker fixed --uri http://atlas-milvus:19530

migrate(): upserts (chunks, vectors) into the target in batches, writing the number of finished
batches to a state file after each one; a rerun after a crash starts at the next batch.
Upserts are idempotent by chunk_id, so a batch interrupted half-way is simply sent again.
spot_check(): for N queries, compares the target's top-k with the exact FAISS flat index;
recall@k must be >= 0.95 (HNSW is approximate, so a few differences are normal).
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np


def load_saved(index_dir: Path) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Chunks and vectors from a saved FAISS flat index (read back, not re-embedded)."""
    from atlas.stores.faiss_store import FaissStore

    store = FaissStore.load(index_dir)
    vectors = store.index.reconstruct_n(0, store.index.ntotal)  # exact for flat indexes
    return store.chunks, np.asarray(vectors, dtype=np.float32)


def migrate(
    chunks: Sequence[dict[str, Any]],
    vectors: np.ndarray,
    target: Any,
    state_path: Path,
    batch_size: int = 128,
    progress: Callable[[str], None] = print,
) -> int:
    """Upsert every batch not yet done; returns how many batches this run sent."""
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    done = int(state.get("done_batches", 0))
    total = (len(chunks) + batch_size - 1) // batch_size
    sent = 0
    for b in range(done, total):
        lo, hi = b * batch_size, min((b + 1) * batch_size, len(chunks))
        target.add(chunks[lo:hi], vectors[lo:hi])
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps({"done_batches": b + 1, "total": total}), encoding="utf-8")
        sent += 1
        progress(f"batch {b + 1}/{total} ({hi} chunks)")
    return sent


def spot_check(reference: Any, target: Any, query_vecs: np.ndarray, k: int = 5) -> float:
    """Mean recall@k of the target's results against the reference (exact) store."""
    recalls = []
    for q in query_vecs:
        ref = {h.chunk_id for h in reference.search(q, k)}
        got = {h.chunk_id for h in target.search(q, k)}
        recalls.append(len(ref & got) / max(len(ref), 1))
    return float(np.mean(recalls)) if recalls else 0.0
