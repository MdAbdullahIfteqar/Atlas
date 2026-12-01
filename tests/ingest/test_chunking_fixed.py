"""Tests for the fixed-size chunker (Commit 16), on synthetic text."""

from atlas.ingest.chunking import FixedSizeChunker, count_tokens, get_chunker

# 1,200 words in 3-word sentences ("w0 w1 w2. w3 ..."). SentenceSplitter overlaps whole
# sentences, so sentences must be shorter than the 20-token overlap to be shared.
WORDS = [f"w{i}" for i in range(1200)]
LONG = " ".join(w + ("." if i % 3 == 2 else "") for i, w in enumerate(WORDS))
DOC = {"doc_id": "pmid-1", "text": LONG, "source_qid": "1"}


def test_long_doc_gives_bounded_chunks() -> None:
    """At least 6 chunks, none longer than chunk_size tokens."""
    chunks = FixedSizeChunker(chunk_size=200, overlap=20).split(DOC)
    assert len(chunks) >= 6
    assert all(count_tokens(c.text) <= 200 for c in chunks)


def test_neighbours_overlap() -> None:
    """Each chunk starts before the previous one ends (they share text)."""
    chunks = FixedSizeChunker(chunk_size=200, overlap=20).split(DOC)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.start_char < prev.end_char
        # The shared span: the end of prev appears at the start of next.
        assert LONG[nxt.start_char : prev.end_char] in prev.text


def test_ids_prefixed_and_doc_kept() -> None:
    """chunk_ids are unique, start with the doc_id, and every chunk keeps doc_id."""
    chunks = get_chunker("fixed", chunk_size=200, overlap=20).split(DOC)
    ids = [c.chunk_id for c in chunks]
    assert len(set(ids)) == len(ids)
    assert all(i.startswith("pmid-1::") for i in ids)
    assert {c.doc_id for c in chunks} == {"pmid-1"}


def test_short_doc_is_one_chunk() -> None:
    """A document shorter than chunk_size stays whole."""
    chunks = FixedSizeChunker(chunk_size=200, overlap=20).split({"doc_id": "d", "text": "Short."})
    assert [c.text for c in chunks] == ["Short."]
