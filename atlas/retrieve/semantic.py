"""Dense (semantic) retrieval: embed the query, then search a vector store."""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from typing import Any

from atlas.stores.base import Hit


class SemanticRetriever:
    """Query text -> query vector (same embedder as the chunks) -> nearest chunks."""

    def __init__(self, embedder: Any, store: Any) -> None:
        self.embedder = embedder  # anything with encode_query(text) -> vector
        self.store = store  # anything with search(vector, k) -> list[Hit]

    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        """The k chunks most similar to `query`."""
        return self.store.search(self.embedder.encode_query(query), k)
