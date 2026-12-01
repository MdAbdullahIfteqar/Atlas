"""The structured answer every JSON-mode pipeline returns."""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AtlasAnswer(BaseModel):
    """A validated answer: text, decision, confidence and the chunks it relies on."""

    answer: str = Field(max_length=1200, description="Short cited answer, 2-4 sentences.")
    # "insufficient": the context doesn't answer the question (the honest "I don't know").
    decision: Literal["yes", "no", "maybe", "insufficient"]
    confidence: float = Field(ge=0.0, le=1.0, description="Self-reported confidence, 0 to 1.")
    cited_chunk_ids: list[str] = Field(default_factory=list, description="Chunk ids cited.")
