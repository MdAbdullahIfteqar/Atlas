"""Chunking: split corpus documents into the pieces that get embedded and retrieved.

    atlas ingest chunk --strategy fixed        -> data/processed/chunks_fixed.jsonl

Strategies (all registered in CHUNKERS, picked by name with get_chunker):
    fixed      - fixed-size token windows with overlap (the baseline)
    recursive  - split by paragraph, then line, then sentence, then word, following structure
    semantic   - split where the meaning changes (embedding similarity between sentences drops)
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


class RecursiveChunker:
    """Structure-aware: tries paragraph breaks first, then lines, sentences, words."""

    # Tried in order: a piece that's still too big is split again with the next separator.
    SEPARATORS = ["\n\n", "\n", ". ", " "]

    def __init__(self, chunk_size: int = 256, overlap: int = 32) -> None:
        from langchain_text_splitters import RecursiveCharacterTextSplitter  # lazy import

        self.chunk_size, self.overlap = chunk_size, overlap
        # from_tiktoken_encoder: measure length in cl100k_base tokens (same as the fixed
        # chunker), not characters. keep_separator="end": ". " stays at the end of the sentence
        # it closes, so chunks end with "." instead of the next chunk starting with ". ".
        self._splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base",
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=self.SEPARATORS,
            keep_separator="end",
        )

    def split(self, doc: dict[str, Any]) -> list[Chunk]:
        """Split one document along its paragraph and sentence structure."""
        pieces = [p.strip() for p in self._splitter.split_text(doc["text"]) if p.strip()]
        return _make_chunks(doc, pieces)


class SemanticChunker:
    """Splits where neighbouring sentences stop being similar (needs `uv sync --extra hf`)."""

    def __init__(
        self,
        embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        breakpoint_percentile: int = 95,
        max_chunk_size: int = 512,
    ) -> None:
        # Lazy imports: these load torch and a sentence-transformers model.
        from llama_index.core.node_parser import SemanticSplitterNodeParser
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding

        self.max_chunk_size = max_chunk_size
        # The parser embeds every sentence (buffer_size=1: each with its neighbours), measures
        # the distance between consecutive sentences, and cuts wherever the distance is in the
        # top (100 - breakpoint_percentile)% of all distances in the document.
        self._parser = SemanticSplitterNodeParser(
            buffer_size=1,
            breakpoint_percentile_threshold=breakpoint_percentile,
            embed_model=HuggingFaceEmbedding(model_name=embed_model_name),
        )
        # Safety net: a semantic chunk can be long (one topic for pages); cut it to size.
        self._fallback = FixedSizeChunker(chunk_size=max_chunk_size, overlap=0)

    def split(self, doc: dict[str, Any]) -> list[Chunk]:
        """Split one document at topic changes, then cap each piece at max_chunk_size tokens."""
        from llama_index.core import Document

        nodes = self._parser.get_nodes_from_documents([Document(text=doc["text"])])
        pieces: list[str] = []
        for node in nodes:
            text = node.get_content().strip()
            if not text:
                continue
            if count_tokens(text) <= self.max_chunk_size:
                pieces.append(text)
            else:  # too long: fixed-size windows inside this one topic
                pieces.extend(c.text for c in self._fallback.split({"doc_id": "_", "text": text}))
        return _make_chunks(doc, pieces)


# Strategy name -> class.
CHUNKERS: dict[str, Callable[..., Chunker]] = {
    "fixed": FixedSizeChunker,
    "recursive": RecursiveChunker,
    "semantic": SemanticChunker,
}


def get_chunker(name: str, **kwargs: Any) -> Chunker:
    """Build a chunker by strategy name; kwargs go to its constructor."""
    if name not in CHUNKERS:
        raise ValueError(f"unknown chunker {name!r}; registered: {', '.join(sorted(CHUNKERS))}")
    return CHUNKERS[name](**kwargs)


def chunk_corpus(docs: list[dict[str, Any]], chunker: Chunker) -> list[Chunk]:
    """Split every document; chunks keep document order."""
    return [chunk for doc in docs for chunk in chunker.split(doc)]
