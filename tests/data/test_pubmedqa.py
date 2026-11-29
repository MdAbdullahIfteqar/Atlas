"""Tests for atlas.data.pubmedqa (Commit 13), on a 5-row made-up fixture in raw PubMedQA format."""

from pathlib import Path

import pytest

from atlas.data.pubmedqa import (
    DECISIONS,
    assert_frozen,
    check_no_overlap,
    freeze_eval,
    normalize,
    read_jsonl,
)

MINI = Path(__file__).resolve().parents[1] / "fixtures" / "pubmedqa_mini.jsonl"


def test_normalize_maps_schema() -> None:
    """A raw row becomes {id, question, contexts, long_answer, final_decision}."""
    row = normalize(read_jsonl(MINI)[0])
    assert set(row) == {"id", "question", "contexts", "long_answer", "final_decision"}
    assert row["id"] == "1001"  # pubid as text
    assert isinstance(row["contexts"], list) and row["contexts"]
    assert row["final_decision"] in DECISIONS


def test_freeze_writes_manifest_and_detects_edits(tmp_path: Path) -> None:
    """The manifest records 5 rows; the hash check passes, then fails after a 1-byte edit."""
    path = freeze_eval(read_jsonl(MINI), eval_dir=tmp_path)
    manifest = assert_frozen(tmp_path)  # passes: file unchanged
    assert manifest["rows"] == 5

    data = bytearray(path.read_bytes())
    data[10] ^= 1  # flip one bit of one byte
    path.write_bytes(bytes(data))
    with pytest.raises(RuntimeError, match="changed"):
        assert_frozen(tmp_path)


def test_freeze_never_overwrites(tmp_path: Path) -> None:
    """Freezing a second time is an error, not an update."""
    freeze_eval(read_jsonl(MINI), eval_dir=tmp_path)
    with pytest.raises(FileExistsError):
        freeze_eval(read_jsonl(MINI), eval_dir=tmp_path)


def test_overlap_ignores_case_punctuation_and_spaces() -> None:
    """ "What is X?" and " what is x " count as the same question; different ones don't."""
    test = [{"id": "t1", "question": "What is X?"}]
    assert check_no_overlap([{"id": "a", "question": " what is x "}], test) == ["a"]
    assert check_no_overlap([{"id": "b", "question": "What is Y?"}], test) == []
