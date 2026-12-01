"""Sentence Transformers embedder: text -> normalized float32 vectors, cached on disk.

    emb = Embedder()                       # sentence-transformers/all-MiniLM-L6-v2, 384 dims
    vecs = emb.encode(["chunk one", "chunk two"])   # shape (2, 384)
    q = emb.encode_query("Does metformin reduce cancer risk?")

Normalized vectors (length 1) mean the dot product equals cosine similarity, which is what the
vector stores search on. Every vector is cached in a small SQLite file keyed by
sha1(model_name + text), so embedding the same corpus again costs nothing.
Needs the optional extra: `uv sync --extra hf`.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import hashlib
import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # small (90 MB), fast, 384 dims
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "processed" / "emb_cache"


class Embedder:
    """Wraps a sentence-transformers model with batching, normalization and a disk cache."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        batch_size: int = 64,
        normalize: bool = True,
        device: str | None = None,
        cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size  # texts per forward pass
        self.normalize = normalize
        self.device = device  # None: sentence-transformers picks GPU if available, else CPU
        self._model: Any = None  # loaded on first use (see model)
        # Guards the lazy load: concurrent first requests (API thread pool) must not each
        # load their own copy (that ran a server out of memory in the Stage 12 load test).
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()  # see encode()
        self._db: sqlite3.Connection | None = None
        if cache_dir is not None:  # None turns the cache off
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            # One table: key (sha1 hex) -> vector bytes. check_same_thread=False lets thread
            # pools share the embedder.
            self._db = sqlite3.connect(Path(cache_dir) / "cache.sqlite", check_same_thread=False)
            self._db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB)")

    @property
    def model(self) -> Any:
        """The SentenceTransformer, loaded once on first access."""
        if self._model is None:
            with self._load_lock:
                if self._model is None:  # another thread may have loaded it meanwhile
                    from sentence_transformers import SentenceTransformer  # lazy: imports torch

                    self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @property
    def dim(self) -> int:
        """Vector length the model produces (384 for all-MiniLM-L6-v2)."""
        return int(self.model.get_sentence_embedding_dimension())

    def _key(self, text: str) -> str:
        """Cache key: the model name is part of it, so switching models never mixes vectors."""
        return hashlib.sha1(f"{self.model_name}\x00{text}".encode()).hexdigest()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Embed texts -> float32 array of shape (len(texts), dim); cached texts aren't re-run.

        One call at a time per embedder: the tokenizer and the SQLite cache connection aren't
        safe for concurrent use (concurrent API requests crashed the server without this).
        """
        with self._infer_lock:
            return self._encode(texts)

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        keys = [self._key(t) for t in texts]
        found: dict[str, np.ndarray] = {}
        if self._db is not None and keys:
            # Look up all keys at once (in groups: SQLite limits the number of ? placeholders).
            for i in range(0, len(keys), 500):
                group = keys[i : i + 500]
                marks = ",".join("?" * len(group))
                rows = self._db.execute(f"SELECT key, vec FROM emb WHERE key IN ({marks})", group)
                found.update({k: np.frombuffer(v, dtype=np.float32) for k, v in rows})

        missing = [i for i, k in enumerate(keys) if k not in found]
        if missing:
            vecs = self.model.encode(
                [texts[i] for i in missing],
                batch_size=self.batch_size,
                normalize_embeddings=self.normalize,  # scale each vector to length 1
                convert_to_numpy=True,
                show_progress_bar=len(missing) > 1000,  # only worth it for big batches
            ).astype(np.float32)
            for i, vec in zip(missing, vecs, strict=True):
                found[keys[i]] = vec
            if self._db is not None:
                self._db.executemany(
                    "INSERT OR REPLACE INTO emb VALUES (?, ?)",
                    [(keys[i], vec.tobytes()) for i, vec in zip(missing, vecs, strict=True)],
                )
                self._db.commit()

        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([found[k] for k in keys])  # back in the caller's order

    def encode_query(self, text: str) -> np.ndarray:
        """Embed one query -> 1-D float32 vector."""
        return self.encode([text])[0]
