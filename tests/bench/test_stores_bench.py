"""Tests for atlas.bench.stores (Commit 34): the bake-off on random vectors (faiss + chroma)."""

import csv
from pathlib import Path

import numpy as np
import pytest

from atlas.bench.stores import COLUMNS, run_store_bench


@pytest.fixture(scope="module")
def rows(tmp_path_factory: pytest.TempPathFactory) -> tuple[list[dict], Path]:
    """Run the bake-off once: 500 random unit vectors (dim 32), 20 queries, 3 stores."""
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(500, 32)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    queries = vecs[:20] + 0.05 * rng.normal(size=(20, 32)).astype(np.float32)
    chunks = [{"chunk_id": f"c{i}::0", "doc_id": f"c{i}", "text": f"t{i}"} for i in range(500)]
    out = tmp_path_factory.mktemp("bench") / "bench_stores.csv"
    return run_store_bench(["faiss", "chroma", "pinecone"], chunks, vecs, queries, out), out


def test_csv_columns(rows: tuple[list[dict], Path]) -> None:
    """The CSV header is exactly the documented columns."""
    with rows[1].open(encoding="utf-8") as f:
        assert csv.DictReader(f).fieldnames == COLUMNS


def test_faiss_recall_is_perfect(rows: tuple[list[dict], Path]) -> None:
    """FAISS flat is exact, so it matches the ground truth perfectly; its filter works."""
    faiss_row = next(r for r in rows[0] if r["store"] == "faiss")
    assert faiss_row["recall_at_10"] == 1.0
    assert faiss_row["filter_ok"] is True


def test_pinecone_without_key_is_skipped(rows: tuple[list[dict], Path]) -> None:
    """Without PINECONE_API_KEY the pinecone row says "skipped: ..." instead of failing."""
    pinecone_row = next(r for r in rows[0] if r["store"] == "pinecone")
    assert pinecone_row["status"].startswith("skipped")
