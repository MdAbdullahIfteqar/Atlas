"""Tests for the semantic chunker (Commit 18). Marked slow: downloads a small embedding model.

Run: `uv sync --extra hf`, then `uv run pytest tests/ingest/test_chunking_semantic.py -m slow`.
"""

import pytest

from atlas.ingest.chunking import SemanticChunker, count_tokens

pytestmark = pytest.mark.slow

BREAD = [
    "Bread dough is made from flour, water, salt and yeast.",
    "Kneading the dough develops gluten, which gives bread its chewy texture.",
    "The yeast ferments sugars and releases gas that makes the dough rise.",
    "Most loaves bake in a hot oven for thirty to forty minutes.",
    "A crisp crust forms when the oven is steamy during the first minutes of baking.",
]
SPACE = [
    "A black hole is a region of space where gravity is so strong that light cannot escape.",
    "The boundary of a black hole is called the event horizon.",
    "Stellar black holes form when very massive stars collapse at the end of their lives.",
    "Supermassive black holes sit at the centres of most large galaxies.",
    "Astronomers imaged the shadow of a black hole with the Event Horizon Telescope.",
]
DOC = {"doc_id": "d", "text": " ".join(BREAD + SPACE)}


@pytest.fixture(scope="module")
def chunks() -> list:
    """Chunk the two-topic text once for both tests (module scope: the model loads once)."""
    return SemanticChunker(max_chunk_size=512).split(DOC)


def test_splits_between_topics(chunks: list) -> None:
    """At least 2 chunks, and no chunk talks about both bread and black holes."""
    assert len(chunks) >= 2
    assert not any("bread" in c.text.lower() and "black hole" in c.text.lower() for c in chunks)


def test_chunks_capped(chunks: list) -> None:
    """No chunk is longer than max_chunk_size tokens."""
    assert all(count_tokens(c.text) <= 512 for c in chunks)
