"""Tests for atlas.ingest.corpus (Commit 15), on the 5-row PubMedQA fixture."""

import copy
from pathlib import Path

from atlas.ingest.corpus import (
    build_corpus,
    load_corpus,
    qid_to_doc_ids,
    to_llamaindex_documents,
)
from atlas.jsonl import read_jsonl

MINI = Path(__file__).resolve().parents[1] / "fixtures" / "pubmedqa_mini.jsonl"


def test_one_doc_per_abstract(tmp_path: Path) -> None:
    """Five fixture rows give five documents with unique ids."""
    build_corpus(labeled_rows=read_jsonl(MINI), artificial_rows=[], out_dir=tmp_path)
    docs = load_corpus(tmp_path)
    assert len(docs) == 5
    assert len({d["doc_id"] for d in docs}) == 5


def test_duplicate_abstract_written_once(tmp_path: Path) -> None:
    """An artificial row with the same abstract text as a labeled one is skipped."""
    rows = read_jsonl(MINI)
    dup = copy.deepcopy(rows[0])
    dup["pubid"] = 9999  # different id, identical text
    build_corpus(labeled_rows=rows, artificial_rows=[dup], out_dir=tmp_path)
    assert len(load_corpus(tmp_path)) == 5


def test_llamaindex_documents_keep_ids(tmp_path: Path) -> None:
    """LlamaIndex Documents carry doc_id and source_qid in their metadata."""
    build_corpus(labeled_rows=read_jsonl(MINI), artificial_rows=[], out_dir=tmp_path)
    docs = to_llamaindex_documents(load_corpus(tmp_path))
    assert docs[0].doc_id == docs[0].metadata["doc_id"]
    assert docs[0].metadata["source_qid"] == "1001"


def test_every_question_maps_to_one_doc(tmp_path: Path) -> None:
    """Each fixture question id maps to exactly one doc id."""
    build_corpus(labeled_rows=read_jsonl(MINI), artificial_rows=[], out_dir=tmp_path)
    mapping = qid_to_doc_ids(tmp_path)
    assert set(mapping) == {str(r["pubid"]) for r in read_jsonl(MINI)}
    assert all(len(ids) == 1 for ids in mapping.values())
