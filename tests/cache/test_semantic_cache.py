"""Tests for the semantic cache (Commit 83): fakeredis and fixed embeddings."""

import time
from typing import Any

import fakeredis
import numpy as np
from fastapi.testclient import TestClient

from atlas.cache.semantic import SemanticCache
from atlas.services.api.app import ApiDeps, create_app

Q = "Does metformin lower cancer risk?"
ANSWER = {"answer": "Lower risk [d1::0].", "decision": "yes", "confidence": 0.8,
          "cited_chunk_ids": ["d1::0"]}  # fmt: skip


def _unit_at(cos: float) -> np.ndarray:
    """A unit vector whose cosine with e1 is `cos`."""
    return np.array([cos, np.sqrt(1 - cos**2), 0, 0], dtype=np.float32)


class FixedEmbedder:
    """Known vectors for known texts (e1 for the stored question)."""

    VECS = {Q: _unit_at(1.0), "Is cancer risk lower with metformin?": _unit_at(0.97),
            "Does metformin cause weight loss?": _unit_at(0.90)}  # fmt: skip

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.VECS.get(t, _unit_at(0.0)) for t in texts])


def _cache(r: Any, **kw: Any) -> SemanticCache:
    return SemanticCache(r, FixedEmbedder(), variant="V2", prompt_hash="p1",
                         retrieval_cfg={"k": 5}, **kw)  # fmt: skip


def test_paraphrase_hits_unrelated_misses() -> None:
    """Cosine 0.97 hits; 0.90 misses (threshold 0.95)."""
    cache = _cache(fakeredis.FakeRedis())
    assert cache.store(Q, ANSWER)
    hit = cache.lookup("Is cancer risk lower with metformin?")
    assert hit is not None and hit["decision"] == "yes" and hit["cache_similarity"] >= 0.95
    assert cache.lookup("Does metformin cause weight loss?") is None


def test_other_prompt_hash_misses() -> None:
    """A different prompt version never sees the entry, even for the same question."""
    r = fakeredis.FakeRedis()
    _cache(r).store(Q, ANSWER)
    other = SemanticCache(
        r, FixedEmbedder(), variant="V2", prompt_hash="p2", retrieval_cfg={"k": 5}
    )
    assert other.lookup(Q) is None


def test_insufficient_answers_not_stored() -> None:
    """ "insufficient" (and unverified) answers are not cached."""
    cache = _cache(fakeredis.FakeRedis())
    assert not cache.store(Q, {**ANSWER, "decision": "insufficient"})
    assert not cache.store(Q, ANSWER, verified=False)
    assert cache.lookup(Q) is None


def test_ttl_expiry() -> None:
    """After the TTL the entry is gone."""
    cache = _cache(fakeredis.FakeRedis(), ttl_s=1)
    cache.store(Q, ANSWER)
    assert cache.lookup(Q) is not None
    time.sleep(1.2)
    assert cache.lookup(Q) is None


def test_api_second_ask_is_a_cache_hit() -> None:
    """/v1/ask twice: the second answer carries x-atlas-cache: hit; the model ran once."""
    calls = []

    def ask(question: str) -> dict[str, Any]:
        calls.append(question)
        return dict(ANSWER)

    client = TestClient(create_app(ApiDeps(ask=ask, cache=_cache(fakeredis.FakeRedis()))))
    first = client.post("/v1/ask", json={"question": Q})
    second = client.post("/v1/ask", json={"question": Q})
    assert first.headers["x-atlas-cache"] == "miss" and second.headers["x-atlas-cache"] == "hit"
    assert len(calls) == 1 and second.json()["decision"] == "yes"
    assert 'atlas_cache_lookups_total{result="hit"} 1.0' in client.get("/metrics").text
