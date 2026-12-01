"""BM25 keyword retrieval: finds exact terms (drug names, gene ids) that embeddings can miss.

    bm25 = BM25Retriever(chunks)           # chunks: dicts with chunk_id, doc_id, text, metadata
    hits = bm25.retrieve("IL-6 levels in sepsis", k=10)

BM25 scores a chunk higher the more often it contains the query's words (with diminishing
returns, k1) and the rarer those words are across all chunks (IDF), normalized for chunk length
(b). Tokenizer: lowercase, words made of letters/digits joined by hyphens ("il-6", "covid-19"
stay one token), English stopwords removed.
A query made only of stopwords has no tokens left, so retrieve() returns an empty list.
Chunks with score 0 (no query word at all) are never returned.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import pickle
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from atlas.stores.base import Hit, as_chunk_dict

# A word: letters/digits, optionally joined by hyphens: "metformin", "il-6", "covid-19".
_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

# Common English words that carry no meaning for search (a short, standard list).
STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for from
    further had has have having he her here hers herself him himself his how i if in into is it
    its itself just me more most my myself no nor not now of off on once only or other our ours
    ourselves out over own same she should so some such than that the their theirs them
    themselves then there these they this those through to too under until up very was we were
    what when where which while who whom why will with you your yours yourself yourselves""".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens with stopwords removed; hyphenated terms stay whole."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Retriever:
    """BM25 (Okapi) over a fixed list of chunks."""

    def __init__(self, chunks: Sequence[Any], k1: float = 1.5, b: float = 0.75) -> None:
        from rank_bm25 import BM25Okapi  # lazy import

        self.chunks = [as_chunk_dict(c) for c in chunks]
        self.k1, self.b = k1, b  # k1: term-frequency saturation; b: length normalization
        self._bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks], k1=k1, b=b)

    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        """The k chunks with the highest BM25 score (only chunks scoring above 0)."""
        tokens = tokenize(query)
        if not tokens:  # stopword-only query: nothing to match
            return []
        scores = self._bm25.get_scores(tokens)
        # Indices sorted by score, best first; ties keep corpus order (sorted is stable).
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        hits = []
        for i in order[:k]:
            if scores[i] <= 0:
                break
            c = self.chunks[i]
            hits.append(Hit(c["chunk_id"], c["doc_id"], float(scores[i]), c["text"], c["metadata"]))
        return hits

    def save(self, path: str | Path) -> None:
        """Pickle the whole retriever (chunks + BM25 statistics) to one file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path: str | Path) -> BM25Retriever:
        """Read a retriever written by save(). Only load files you created: pickle runs code."""
        return pickle.loads(Path(path).read_bytes())
