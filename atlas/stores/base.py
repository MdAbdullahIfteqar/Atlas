"""Shared types for vector stores: the Hit every search returns."""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Hit:
    """One search result: which chunk, how well it matched, and its text."""

    chunk_id: str
    doc_id: str
    score: float  # higher = more similar (cosine similarity for dense stores)
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
