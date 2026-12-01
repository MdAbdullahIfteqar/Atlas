"""Shared stubs for the RAG tests: a fixed retriever, a test prompt and a canned model answer."""

import pytest

from atlas.prompts import Prompt
from atlas.stores.base import Hit

# The canned answer FakeLLM gives: cites d2::0 and decides "yes".
ANSWER = "Metformin lowers risk [d2::0].\nAnswer: yes"


class HitRetriever:
    """An Atlas-style retriever: retrieve(query, k) -> the same three Hits, d1 first."""

    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        return [Hit(f"d{i}::0", f"d{i}", 1.0 - i / 10, f"text {i}") for i in (1, 2, 3)][:k]


@pytest.fixture
def answer() -> str:
    """The canned model answer: cites d2::0 and decides "yes"."""
    return ANSWER


@pytest.fixture
def stub_retriever() -> HitRetriever:
    """Three fixed hits, works with both frameworks (each wraps it in its own adapter)."""
    return HitRetriever()


@pytest.fixture
def rag_prompt() -> Prompt:
    """A minimal prompt with {context} and {question}, independent of released prompts."""
    return Prompt(
        id="test_rag",
        version="1.0.0",
        description="",
        system="Answer from the context.",
        template="Context:\n{context}\n\nQuestion: {question}",
    )
