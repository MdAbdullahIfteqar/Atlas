"""Tests for atlas.finetune.data (Commit 43): chat format and the leakage guard.

tests/fixtures/sft_train_mini.jsonl has 20 raw rows; the last 2 are questions from the test
fixture (pubmedqa_mini.jsonl) in UPPER CASE: planted leaks the guard must drop.
"""

from pathlib import Path

from atlas.data.pubmedqa import normalize
from atlas.finetune.data import build_sft_dataset, to_sft_example
from atlas.jsonl import read_jsonl

FIX = Path(__file__).resolve().parents[1] / "fixtures"
TRAIN = read_jsonl(FIX / "sft_train_mini.jsonl")
TEST = [normalize(r) for r in read_jsonl(FIX / "pubmedqa_mini.jsonl")]


def test_example_format() -> None:
    """Roles are system, user, assistant; a "yes" row ends with "Answer: yes"."""
    ex = to_sft_example(normalize(TRAIN[0]), include_context=False)
    assert [m["role"] for m in ex["messages"]] == ["system", "user", "assistant"]
    assert ex["messages"][-1]["content"].endswith("Answer: yes")


def test_context_switch() -> None:
    """include_context=True puts the abstract into the user turn; False leaves it out."""
    row = normalize(TRAIN[0])
    with_ctx = to_sft_example(row, include_context=True)["messages"][1]["content"]
    without = to_sft_example(row, include_context=False)["messages"][1]["content"]
    assert row["contexts"][0] in with_ctx and row["contexts"][0] not in without


def test_planted_leaks_dropped(tmp_path: Path) -> None:
    """Exactly the 2 planted rows are dropped; nothing written overlaps the test fixture."""
    manifest = build_sft_dataset(rows=TRAIN, test_rows=TEST, out_dir=tmp_path, max_overlap_frac=0.2)
    assert manifest["dropped_overlap"] == 2
    written = read_jsonl(tmp_path / "sft_train.jsonl") + read_jsonl(tmp_path / "sft_val.jsonl")
    assert len(written) == 18
    # No test question (in any casing) appears in any written user turn.
    user_turns = [ex["messages"][1]["content"].lower() for ex in written]
    assert not any(t["question"].lower() in u for t in TEST for u in user_turns)


def test_val_split_and_determinism(tmp_path: Path) -> None:
    """val_frac 0.25 of 18 rows -> 4 or 5 val rows; the same seed gives byte-identical files."""
    kwargs = {"rows": TRAIN, "test_rows": TEST, "val_frac": 0.25, "max_overlap_frac": 0.2}
    m1 = build_sft_dataset(out_dir=tmp_path / "a", **kwargs)
    build_sft_dataset(out_dir=tmp_path / "b", **kwargs)
    assert m1["n_val"] in (4, 5)
    for name in ("sft_train.jsonl", "sft_val.jsonl"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
