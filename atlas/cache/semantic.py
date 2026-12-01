"""Semantic cache: reuse a recent answer when a new question means the same thing.

    cache = SemanticCache(redis, embedder, variant="V2", prompt_hash=p.hash, retrieval_cfg=r)
    hit = cache.lookup("Does metformin lower cancer risk?")      # AtlasAnswer dict or None
    cache.store(question, answer, verified=True)

Key space: cache:{variant}:{prompt_hash}:{retrieval_config_hash}, so an answer is never
reused across a different model, prompt or retrieval config.
Similarity: cosine between question embeddings >= threshold (0.95). The vectors live in
Redis (one hash per entry, with a TTL); each process keeps an in-memory matrix of them and
rebuilds it when the namespace's version counter changes. That is an exact search (same as a
FAISS flat index), fine up to max_entries (50,000). Redis Stack's vector search would avoid the
copy, but the stack's plain Redis 7 image doesn't have it.
Never cached: answers that failed verification, "insufficient" answers, agent tool actions
and anything with side effects (only /v1/ask uses the cache).
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Any

import numpy as np


def config_hash(value: Any) -> str:
    """A short, stable hash of any JSON-able config."""
    text = json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


class SemanticCache:
    """Question -> answer cache by embedding similarity, stored in Redis."""

    def __init__(
        self,
        redis: Any,
        embedder: Any,
        variant: str = "default",
        prompt_hash: str = "",
        retrieval_cfg: Any = None,
        threshold: float = 0.95,
        ttl_s: int = 86_400,
        max_entries: int = 50_000,
    ) -> None:
        self.r, self.embedder = redis, embedder
        self.prefix = f"cache:{variant}:{prompt_hash or 'none'}:{config_hash(retrieval_cfg)}"
        self.threshold, self.ttl_s, self.max_entries = threshold, ttl_s, max_entries
        self._lock = threading.Lock()
        self._version: int | None = None  # the namespace version our matrix was built at
        self._keys: list[str] = []
        self._matrix = np.zeros((0, 0), dtype=np.float32)

    def _vec(self, text: str) -> np.ndarray:
        vec = np.asarray(self.embedder.encode([text])[0], dtype=np.float32)
        return vec / (np.linalg.norm(vec) or 1.0)

    def _refresh(self) -> None:
        """Rebuild the in-memory matrix when another process (or we) stored something."""
        version = int(self.r.get(f"{self.prefix}:version") or 0)
        if version == self._version:
            return
        keys, vecs = [], []
        for key in self.r.zrange(f"{self.prefix}:index", 0, -1):
            raw = self.r.hget(key, "vec")
            if raw is None:  # expired: drop it from the index too
                self.r.zrem(f"{self.prefix}:index", key)
                continue
            keys.append(key.decode() if isinstance(key, bytes) else key)
            vecs.append(np.frombuffer(raw, dtype=np.float32))
        self._keys = keys
        self._matrix = np.stack(vecs) if vecs else np.zeros((0, 0), dtype=np.float32)
        self._version = version

    def lookup(self, question: str) -> dict[str, Any] | None:
        """The cached answer for the most similar stored question, if similar enough."""
        with self._lock:
            self._refresh()
            if not self._keys:
                return None
            sims = self._matrix @ self._vec(question)
            best = int(np.argmax(sims))
            if float(sims[best]) < self.threshold:
                return None
            raw = self.r.hget(self._keys[best], "answer")
            if raw is None:  # expired since the last refresh
                self._version = None
                return None
            return {**json.loads(raw), "cache_similarity": round(float(sims[best]), 4)}

    def store(self, question: str, answer: dict[str, Any], verified: bool = True) -> bool:
        """Cache a verified, informative answer; returns whether it was stored."""
        if (
            not verified
            or answer.get("decision") in (None, "insufficient")
            or answer.get("refused")
        ):
            return False
        key = f"{self.prefix}:q:{hashlib.sha256(question.encode('utf-8')).hexdigest()[:16]}"
        clean = {k: v for k, v in answer.items() if k not in ("request_id", "cache_similarity")}
        pipe = self.r.pipeline()
        pipe.hset(
            key,
            mapping={
                "q": question,
                "vec": self._vec(question).tobytes(),
                "answer": json.dumps(clean, ensure_ascii=False),
            },
        )
        pipe.expire(key, self.ttl_s)
        pipe.zadd(f"{self.prefix}:index", {key: time.time()})
        pipe.incr(f"{self.prefix}:version")
        pipe.execute()
        overflow = int(self.r.zcard(f"{self.prefix}:index")) - self.max_entries
        if overflow > 0:  # evict the oldest entries
            for old, _ in self.r.zpopmin(f"{self.prefix}:index", overflow):
                self.r.delete(old)
        return True
