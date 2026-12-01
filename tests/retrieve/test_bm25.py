"""Tests for atlas.retrieve.bm25 (Commit 27), on 4 tiny chunks."""

from pathlib import Path

from atlas.retrieve.bm25 import BM25Retriever

TEXTS = [
    "Metformin is the first-line drug for type 2 diabetes.",
    "Serum IL-6 levels rise sharply in patients with sepsis.",
    "Regular exercise improves insulin sensitivity in adults.",
    "Blood pressure was measured twice in each clinic visit.",
]
CHUNKS = [
    {"chunk_id": f"c{i}::0", "doc_id": f"c{i}", "text": t, "metadata": {}}
    for i, t in enumerate(TEXTS)
]


def test_exact_term_ranks_first() -> None:
    """The only chunk mentioning metformin is the top hit."""
    assert BM25Retriever(CHUNKS).retrieve("metformin", k=4)[0].chunk_id == "c0::0"


def test_hyphenated_term_kept() -> None:
    """ "IL-6" stays one token, so the IL-6 chunk is found."""
    assert BM25Retriever(CHUNKS).retrieve("IL-6 levels", k=4)[0].chunk_id == "c1::0"


def test_stopword_query_returns_nothing() -> None:
    """A query of only stopwords has no tokens left: the result is an empty list."""
    assert BM25Retriever(CHUNKS).retrieve("the of and", k=4) == []


def test_save_load_round_trip(tmp_path: Path) -> None:
    """A pickled and reloaded retriever ranks identically."""
    bm25 = BM25Retriever(CHUNKS)
    bm25.save(tmp_path / "bm25.pkl")
    loaded = BM25Retriever.load(tmp_path / "bm25.pkl")
    for q in ("insulin exercise", "sepsis", "blood pressure"):
        assert [h.chunk_id for h in loaded.retrieve(q)] == [h.chunk_id for h in bm25.retrieve(q)]
