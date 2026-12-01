"""Tests for the recursive structure-aware chunker (Commit 17), on synthetic paragraphs."""

from atlas.ingest.chunking import RecursiveChunker, count_tokens, get_chunker


def _paragraph(topic: str) -> str:
    """About 45 tokens of sentences about one topic."""
    return " ".join(f"The {topic} sample number {i} was measured twice." for i in range(4))


PARAS = [_paragraph(t) for t in ("blood", "liver", "kidney")]


def test_paragraphs_become_chunks() -> None:
    """chunk_size fits one paragraph but not two -> one chunk per paragraph."""
    size = max(count_tokens(p) for p in PARAS) + 10  # room for one, not two
    doc = {"doc_id": "d", "text": "\n\n".join(PARAS)}
    chunks = RecursiveChunker(chunk_size=size, overlap=10).split(doc)
    assert [c.text for c in chunks] == [p.strip() for p in PARAS]


def test_long_paragraph_splits_at_sentences() -> None:
    """A paragraph over chunk_size is cut at sentence ends: chunks end with "."."""
    long = " ".join(
        f"Sentence {i} reports that the marker rose after treatment." for i in range(30)
    )
    chunks = RecursiveChunker(chunk_size=60, overlap=0).split({"doc_id": "d", "text": long})
    assert len(chunks) > 1
    assert all(c.text.endswith(".") for c in chunks[:-1])


def test_registered() -> None:
    """get_chunker("recursive") builds a RecursiveChunker."""
    assert isinstance(get_chunker("recursive"), RecursiveChunker)
