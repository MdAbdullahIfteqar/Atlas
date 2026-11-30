"""Tests for atlas.embed.st (Commit 19). Marked slow: downloads all-MiniLM-L6-v2 (~90 MB)."""

from pathlib import Path

import numpy as np
import pytest

from atlas.embed.st import Embedder

pytestmark = pytest.mark.slow


@pytest.fixture
def embedder(tmp_path: Path) -> Embedder:
    """An embedder with its cache in tmp_path, so every test starts with an empty cache."""
    return Embedder(cache_dir=tmp_path / "cache")


def test_shape_dtype_and_norm(embedder: Embedder) -> None:
    """Three texts -> (3, dim) float32 vectors of length 1."""
    vecs = embedder.encode(["a", "b", "c"])
    assert vecs.shape == (3, embedder.dim)
    assert vecs.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-3)


def test_similar_sentences_are_closer(embedder: Embedder) -> None:
    """A cat/kitten paraphrase scores higher than an unrelated sentence."""
    cat, kitten, stocks = embedder.encode(
        ["A cat sits on the mat", "A kitten is lying on a rug", "The stock market crashed today"]
    )
    # Normalized vectors: the dot product is the cosine similarity.
    assert float(cat @ kitten) > float(cat @ stocks)


def test_second_call_uses_cache(embedder: Embedder, monkeypatch: pytest.MonkeyPatch) -> None:
    """Once cached, encoding the same texts never calls the model."""
    first = embedder.encode(["cached one", "cached two"])

    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("model.encode was called; the cache was not used")

    monkeypatch.setattr(embedder.model, "encode", boom)
    np.testing.assert_array_equal(embedder.encode(["cached one", "cached two"]), first)
