"""Build and load the on-disk FAISS index for a chunking strategy (shared by CLI and evals)."""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from pathlib import Path
from typing import Any

from atlas.ingest.corpus import PROCESSED_DIR, load_corpus
from atlas.jsonl import read_jsonl, write_jsonl
from atlas.retrieve.semantic import SemanticRetriever

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def index_dir(strategy: str, store: str = "faiss") -> Path:
    """Where an index is saved, e.g. data/processed/index_faiss_fixed."""
    return PROCESSED_DIR / f"index_{store}_{strategy}"


def chunks_path(strategy: str) -> Path:
    """data/processed/chunks_<strategy>.jsonl"""
    return PROCESSED_DIR / f"chunks_{strategy}.jsonl"


def ensure_chunks(strategy: str) -> Path:
    """Chunk the corpus with `strategy` unless chunks_<strategy>.jsonl already exists."""
    path = chunks_path(strategy)
    if not path.exists():
        from atlas.ingest.chunking import chunk_corpus, get_chunker

        write_jsonl((c.to_dict() for c in chunk_corpus(load_corpus(), get_chunker(strategy))), path)
    return path


def build_faiss_index(
    strategy: str, model: str = DEFAULT_EMBED_MODEL, index_type: str = "flat"
) -> Path:
    """Embed chunks_<strategy>.jsonl and save the FAISS index; returns its folder."""
    from atlas.embed.st import Embedder
    from atlas.stores.faiss_store import FaissStore

    chunks = read_jsonl(ensure_chunks(strategy))
    vecs = Embedder(model_name=model).encode([c["text"] for c in chunks])
    store = FaissStore(dim=vecs.shape[1], index_type=index_type)
    store.build(chunks, vecs)
    out = index_dir(strategy)
    store.save(out)
    (out / "embed_model.txt").write_text(model, encoding="utf-8")  # queries must use the same
    return out


def load_semantic_retriever(strategy: str, build_if_missing: bool = True) -> SemanticRetriever:
    """A SemanticRetriever over the saved index (built first if it doesn't exist yet)."""
    from atlas.embed.st import Embedder
    from atlas.stores.faiss_store import FaissStore

    directory = index_dir(strategy)
    if not (directory / "index.faiss").exists():
        if not build_if_missing:
            raise FileNotFoundError(f"{directory} has no index; run `atlas index build` first")
        build_faiss_index(strategy)
    model = (directory / "embed_model.txt").read_text(encoding="utf-8").strip()
    return SemanticRetriever(Embedder(model_name=model), FaissStore.load(directory))


def load_bm25_retriever(strategy: str) -> Any:
    """A BM25Retriever over chunks_<strategy>.jsonl, cached as data/processed/bm25_<s>.pkl."""
    from atlas.retrieve.bm25 import BM25Retriever

    path = PROCESSED_DIR / f"bm25_{strategy}.pkl"
    if path.exists():
        return BM25Retriever.load(path)
    bm25 = BM25Retriever(read_jsonl(ensure_chunks(strategy)))
    bm25.save(path)
    return bm25
