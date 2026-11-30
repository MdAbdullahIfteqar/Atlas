"""FAISS vector index: exact (flat), graph (HNSW) or clustered (IVF) search, in memory.

    store = FaissStore(dim=384, index_type="hnsw")
    store.build(chunks, embeddings)          # chunks: dicts with chunk_id, doc_id, text, metadata
    hits = store.search(query_vec, k=5)
    store.save("data/processed/index_faiss_fixed"); FaissStore.load(...)

All index types use inner product on normalized vectors, which equals cosine similarity.
    flat  exact: compares the query with every vector. Best up to ~1M vectors.
    hnsw  approximate graph search: very fast queries, more memory, no training.
    ivf   approximate: clusters vectors into nlist cells (needs training), searches nprobe cells.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from atlas.jsonl import read_jsonl, write_jsonl
from atlas.stores.base import Hit

INDEX_TYPES = ("flat", "hnsw", "ivf")


def _as_dict(chunk: Any) -> dict[str, Any]:
    """Accept Chunk objects or plain dicts."""
    return chunk if isinstance(chunk, dict) else chunk.to_dict()


class FaissStore:
    """A FAISS index plus the chunk records, aligned by position."""

    def __init__(
        self,
        dim: int,
        index_type: str = "flat",
        nlist: int = 100,
        hnsw_m: int = 32,
        nprobe: int = 8,
    ) -> None:
        if index_type not in INDEX_TYPES:
            raise ValueError(f"index_type must be one of {', '.join(INDEX_TYPES)}")
        self.dim, self.index_type = dim, index_type
        self.nlist = nlist  # IVF: number of clusters
        self.hnsw_m = hnsw_m  # HNSW: links per node (more = better recall, more memory)
        self.nprobe = nprobe  # IVF: clusters searched per query (more = better recall, slower)
        self.index: Any = None
        self.chunks: list[dict[str, Any]] = []  # row i of the index is chunks[i]

    def _new_index(self) -> Any:
        """Create an empty index of the configured type."""
        import faiss  # lazy: CLAUDE.md rule for heavy libraries

        if self.index_type == "flat":
            return faiss.IndexFlatIP(self.dim)
        if self.index_type == "hnsw":
            return faiss.IndexHNSWFlat(self.dim, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
        # IVF: a flat "quantizer" finds the nearest cluster centres; vectors are stored per cell.
        quantizer = faiss.IndexFlatIP(self.dim)
        index = faiss.IndexIVFFlat(quantizer, self.dim, self.nlist, faiss.METRIC_INNER_PRODUCT)
        index.nprobe = self.nprobe
        self._quantizer = quantizer  # keep a Python reference so FAISS can use it safely
        return index

    def build(self, chunks: Sequence[Any], embeddings: np.ndarray) -> None:
        """Index `embeddings` (row i = chunks[i]), replacing any previous contents."""
        vecs = np.ascontiguousarray(embeddings, dtype=np.float32)  # FAISS needs C-order float32
        if vecs.shape != (len(chunks), self.dim):
            raise ValueError(f"embeddings shape {vecs.shape} != ({len(chunks)}, {self.dim})")
        self.index = self._new_index()
        if self.index_type == "ivf":
            self.index.train(vecs)  # k-means on the vectors to place the nlist cluster centres
        self.index.add(vecs)
        self.chunks = [_as_dict(c) for c in chunks]

    def search(self, query_vec: np.ndarray, k: int = 5) -> list[Hit]:
        """The k most similar chunks, best first."""
        if self.index is None or not self.chunks:
            return []
        query = np.ascontiguousarray(query_vec, dtype=np.float32).reshape(1, -1)
        scores, ids = self.index.search(query, min(k, len(self.chunks)))
        hits = []
        for score, i in zip(scores[0], ids[0], strict=True):
            if i < 0:  # FAISS pads with -1 when it finds fewer than k
                continue
            c = self.chunks[i]
            hits.append(Hit(c["chunk_id"], c["doc_id"], float(score), c["text"], c["metadata"]))
        return hits

    def save(self, directory: str | Path) -> None:
        """Write index.faiss, chunks.jsonl and meta.json into `directory`."""
        import faiss

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        write_jsonl(self.chunks, directory / "chunks.jsonl")
        # The constructor arguments, so load() can rebuild an identical store.
        meta = {
            "dim": self.dim,
            "index_type": self.index_type,
            "nlist": self.nlist,
            "hnsw_m": self.hnsw_m,
            "nprobe": self.nprobe,
        }
        (directory / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> FaissStore:
        """Read a store written by save()."""
        import faiss

        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        store = cls(**meta)
        store.index = faiss.read_index(str(directory / "index.faiss"))
        if store.index_type == "ivf":
            store.index.nprobe = store.nprobe
        store.chunks = read_jsonl(directory / "chunks.jsonl")
        return store
