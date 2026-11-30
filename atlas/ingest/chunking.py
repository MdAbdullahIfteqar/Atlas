"""Chunking: split corpus documents into the pieces that get embedded and retrieved.

    atlas ingest chunk --strategy fixed        -> data/processed/chunks_fixed.jsonl

Strategies (all registered in CHUNKERS, picked by name with get_chunker):
    fixed  - fixed-size token windows with overlap (the baseline)
Sizes are in tokens, counted with llama_index's default tokenizer (tiktoken cl100k_base).
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol


@dataclass
class Chunk:
    """One piece of a document, with where it came from."""

    chunk_id: str  # "{doc_id}::{n}", n = position of the chunk in its document
    doc_id: str
    text: str
    start_char: int  # offsets into the document text; -1 when the text couldn't be located
    end_char: int
    metadata: dict[str, Any] = field(default_factory=dict)  # copied from the document

    def to_dict(self) -> dict[str, Any]:
        """Plain dict, for writing to JSONL."""
        return asdict(self)


class Chunker(Protocol):
    """Anything with split(doc) -> list[Chunk]. Protocol: no base class needed, just the method."""

    def split(self, doc: dict[str, Any]) -> list[Chunk]:
        """Split one corpus document ({doc_id, text, ...}) into chunks."""
        ...


def count_tokens(text: str) -> int:
    """Number of tokens with the same tokenizer the splitters use."""
    from llama_index.core.utils import get_tokenizer  # lazy import

    return len(get_tokenizer()(text))


def _make_chunks(doc: dict[str, Any], pieces: list[str]) -> list[Chunk]:
    """Wrap text pieces as Chunks, finding each piece's character offsets in the document."""
    text = doc["text"]
    metadata = {k: v for k, v in doc.items() if k not in ("text", "doc_id")}
    chunks, cursor = [], 0
    for n, piece in enumerate(pieces):
        # Search from the previous chunk's start: overlapping chunks begin before the last end.
        start = text.find(piece, cursor)
        end = start + len(piece) if start >= 0 else -1
        if start >= 0:
            cursor = start + 1
        chunks.append(Chunk(f"{doc['doc_id']}::{n}", doc["doc_id"], piece, start, end, metadata))
    return chunks


class FixedSizeChunker:
    """Token windows of chunk_size with `overlap` tokens shared between neighbours."""

    def __init__(self, chunk_size: int = 256, overlap: int = 32) -> None:
        from llama_index.core.node_parser import SentenceSplitter  # lazy import

        self.chunk_size, self.overlap = chunk_size, overlap
        # SentenceSplitter fills each window with whole sentences where it can, and only cuts
        # inside a sentence when one sentence alone is longer than chunk_size.
        self._splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=overlap)

    def split(self, doc: dict[str, Any]) -> list[Chunk]:
        """Split one document into overlapping token windows."""
        return _make_chunks(doc, self._splitter.split_text(doc["text"]))


# Strategy name -> class. Later commits add "recursive" and "semantic".
CHUNKERS: dict[str, Callable[..., Chunker]] = {"fixed": FixedSizeChunker}


def get_chunker(name: str, **kwargs: Any) -> Chunker:
    """Build a chunker by strategy name; kwargs go to its constructor."""
    if name not in CHUNKERS:
        raise ValueError(f"unknown chunker {name!r}; registered: {', '.join(sorted(CHUNKERS))}")
    return CHUNKERS[name](**kwargs)


def chunk_corpus(docs: list[dict[str, Any]], chunker: Chunker) -> list[Chunk]:
    """Split every document; chunks keep document order."""
    return [chunk for doc in docs for chunk in chunker.split(doc)]
