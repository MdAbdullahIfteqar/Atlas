"""Corpus builder: turns PubMedQA abstracts into the documents that retrieval indexes.

    atlas ingest build-corpus --max-artificial 20000

Writes data/processed/corpus.jsonl, one document per line:
    {doc_id, text, source_qid, split}
- every pqa_labeled row becomes one document (its abstract paragraphs joined by blank lines),
  so each test question's own abstract is in the corpus: retrieval is scored on finding it;
- up to max_artificial pqa_artificial rows are added as distractors, so retrieval has to work
  in a realistic haystack;
- documents with identical text are written once (deduplicated by sha1 of the text).

It also writes data/processed/qid_to_doc.json: test question id -> the doc_id(s) holding its
abstract. Retrieval evaluation (Stage 2) uses it as the answer key.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from itertools import islice
from pathlib import Path
from typing import Any

from atlas.data.pubmedqa import load_split, normalize
from atlas.jsonl import read_jsonl, write_jsonl

# Module attribute (read at call time), so tests can point it at tmp_path.
PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
CORPUS_FILE = "corpus.jsonl"
QID_MAP_FILE = "qid_to_doc.json"


def _doc_id(pubid: str) -> str:
    """Document id from a PubMed id. No "::" inside: chunk ids are "{doc_id}::{n}"."""
    return f"pmid-{pubid}"


def build_corpus(
    max_artificial: int = 20000,
    labeled_rows: Iterable[dict[str, Any]] | None = None,
    artificial_rows: Iterable[dict[str, Any]] | None = None,
    out_dir: Path | None = None,
) -> Path:
    """Build corpus.jsonl + qid_to_doc.json and return the corpus path.

    Rows default to the PubMedQA subsets from Hugging Face; tests pass small fixtures instead.
    """
    out_dir = out_dir or PROCESSED_DIR
    if labeled_rows is None:
        labeled_rows = load_split("pqa_labeled")
    if artificial_rows is None:
        artificial_rows = load_split("pqa_artificial") if max_artificial > 0 else []

    docs: list[dict[str, Any]] = []
    seen: dict[str, str] = {}  # sha1(text) -> doc_id of the first doc with that text
    qid_to_doc: dict[str, list[str]] = {}

    def add(raw: dict[str, Any], split: str) -> str:
        """Add one raw record as a doc (unless its text is already in); return its doc_id."""
        row = normalize(raw)
        text = "\n\n".join(row["contexts"])  # blank line between abstract paragraphs
        key = hashlib.sha1(text.encode("utf-8")).hexdigest()
        if key in seen:  # duplicate abstract: reuse the doc already written
            return seen[key]
        doc_id = _doc_id(row["id"])
        seen[key] = doc_id
        docs.append({"doc_id": doc_id, "text": text, "source_qid": row["id"], "split": split})
        return doc_id

    for raw in labeled_rows:
        qid = str(raw["pubid"])
        qid_to_doc[qid] = [add(raw, "labeled")]
    # islice: stop after max_artificial rows without reading the whole 211k-row subset.
    for raw in islice(artificial_rows, max_artificial):
        add(raw, "artificial")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / CORPUS_FILE
    write_jsonl(docs, path)
    (out_dir / QID_MAP_FILE).write_text(json.dumps(qid_to_doc), encoding="utf-8")
    return path


def load_corpus(out_dir: Path | None = None) -> list[dict[str, Any]]:
    """Read corpus.jsonl."""
    return read_jsonl((out_dir or PROCESSED_DIR) / CORPUS_FILE)


def qid_to_doc_ids(out_dir: Path | None = None) -> dict[str, list[str]]:
    """Test question id -> doc ids that contain its abstract (the relevance labels)."""
    path = (out_dir or PROCESSED_DIR) / QID_MAP_FILE
    return json.loads(path.read_text(encoding="utf-8"))


def to_llamaindex_documents(rows: Iterable[dict[str, Any]]) -> list[Any]:
    """Convert corpus rows to llama_index Documents, keeping doc_id, source_qid and split."""
    from llama_index.core import Document  # lazy: llama_index takes a while to import

    return [
        Document(
            text=row["text"],
            id_=row["doc_id"],  # the Document's own id (also readable as .doc_id)
            metadata={k: row[k] for k in ("doc_id", "source_qid", "split")},
        )
        for row in rows
    ]
