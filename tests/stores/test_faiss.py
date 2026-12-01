"""Tests for atlas.stores.faiss_store (Commit 20), with synthetic vectors (no model)."""

from pathlib import Path

import numpy as np
import pytest

from atlas.stores.faiss_store import FaissStore


def _chunks(n: int) -> list[dict]:
    """n chunk records: doc{i}::0."""
    return [
        {"chunk_id": f"doc{i}::0", "doc_id": f"doc{i}", "text": f"text {i}", "metadata": {}}
        for i in range(n)
    ]


EYE = np.eye(5, dtype=np.float32)  # five orthogonal unit vectors, one per doc


@pytest.mark.parametrize("index_type", ["flat", "hnsw"])
def test_exact_match_ranks_first(index_type: str) -> None:
    """Querying with doc 3's own vector returns doc 3 with similarity ~1 (flat and hnsw)."""
    store = FaissStore(dim=5, index_type=index_type)
    store.build(_chunks(5), EYE)
    top = store.search(EYE[3], k=3)[0]
    assert top.chunk_id == "doc3::0"
    assert top.score == pytest.approx(1.0, abs=1e-5)


def test_save_load_round_trip(tmp_path: Path) -> None:
    """A saved and reloaded store gives the same results."""
    store = FaissStore(dim=5)
    store.build(_chunks(5), EYE)
    store.save(tmp_path / "idx")
    loaded = FaissStore.load(tmp_path / "idx")
    for q in EYE:
        assert [h.chunk_id for h in loaded.search(q, 3)] == [h.chunk_id for h in store.search(q, 3)]


def test_ivf_trains_and_returns_k() -> None:
    """IVF with 2,000 random vectors and 16 clusters trains and returns k hits."""
    rng = np.random.default_rng(0)  # fixed seed: the same "random" vectors every run
    vecs = rng.normal(size=(2000, 32)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)  # normalize to length 1
    store = FaissStore(dim=32, index_type="ivf", nlist=16)
    store.build(_chunks(2000), vecs)
    assert store.index.is_trained
    assert len(store.search(vecs[0], k=10)) == 10
