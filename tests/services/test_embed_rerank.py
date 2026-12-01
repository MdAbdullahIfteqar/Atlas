"""Tests for the embed and rerank services and their remote clients (Commit 77). Stub models."""

import numpy as np
from fastapi.testclient import TestClient

from atlas.services.embed.app import RemoteEmbedder
from atlas.services.embed.app import create_app as embed_app
from atlas.services.rerank.app import RemoteReranker
from atlas.services.rerank.app import create_app as rerank_app
from atlas.stores.base import Hit


class StubEmbedder:
    """Deterministic 8-dim vectors from the text length."""

    model_name, dim = "stub", 8

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([[len(t) + i for i in range(8)] for t in texts], dtype=np.float32)


def test_embed_endpoint_and_remote_client() -> None:
    """/embed returns n vectors of the right dim; RemoteEmbedder gives the local output."""
    local = StubEmbedder()
    client = TestClient(embed_app(local))
    texts = [f"text {i}" * (i + 1) for i in range(70)]  # more than one batch of 64
    body = client.post("/embed", json={"texts": texts}).json()
    assert len(body["vectors"]) == 70 and body["dim"] == 8
    remote = RemoteEmbedder("http://testserver", client=client)
    assert np.array_equal(remote.encode(texts[:3]), local.encode(texts[:3]))
    assert remote.dim == 8 and remote.encode_query("q").shape == (8,)


def test_rerank_endpoint_and_remote_client() -> None:
    """/rerank sorts by score; RemoteReranker reorders hits and keeps the old score."""
    client = TestClient(rerank_app(lambda q, ps: [len(p) for p in ps]))
    hits = [Hit(f"c{i}", f"d{i}", 0.1, "x" * n) for i, n in enumerate([3, 9, 5])]
    out = RemoteReranker("http://testserver", client=client).rerank("q", hits, top_n=2)
    assert [h.chunk_id for h in out] == ["c1", "c2"] and out[0].metadata["first_stage_score"] == 0.1
    assert RemoteReranker("http://testserver", client=client).score("q", ["ab", "a"]) == [2.0, 1.0]
