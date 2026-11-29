"""PubMedQA: loading, a normalized record schema, the frozen test split, and a leakage check.

PubMedQA (https://huggingface.co/datasets/qiaojin/PubMedQA) asks yes/no/maybe questions about
PubMed abstracts. Two subsets matter here:
    pqa_labeled     1,000 questions labelled by experts      -> our frozen TEST set
    pqa_artificial  ~211k automatically labelled questions   -> training data (Stage 6)

The test set is written once to data/eval/pubmedqa_test.jsonl together with MANIFEST.json
(file name, row count, sha256). assert_frozen() re-checks the hash before every evaluation, so
an edited or swapped test file can't slip through. Rule: never edit it, never train on it.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

DATASET_ID = "qiaojin/PubMedQA"  # checked against datasets 5.2: subsets + fields below exist
SPLITS = ("pqa_labeled", "pqa_artificial")
DECISIONS = ("yes", "no", "maybe")

# Module attributes (read at call time), so tests can point them at tmp_path.
EVAL_DIR = Path(__file__).resolve().parents[2] / "data" / "eval"
EVAL_FILE = "pubmedqa_test.jsonl"
MANIFEST_FILE = "MANIFEST.json"


def load_split(name: str) -> Iterable[dict[str, Any]]:
    """Download (or read from the HF cache) one PubMedQA subset; yields raw records."""
    if name not in SPLITS:
        raise ValueError(f"unknown PubMedQA split {name!r}; choose one of {', '.join(SPLITS)}")
    from datasets import load_dataset  # lazy: datasets pulls in pyarrow and pandas

    # Each subset has a single split called "train" on the Hub, whatever we use it for.
    return load_dataset(DATASET_ID, name, split="train")


def normalize(record: dict[str, Any]) -> dict[str, Any]:
    """Map a raw PubMedQA record to {id, question, contexts, long_answer, final_decision}."""
    decision = str(record["final_decision"]).strip().lower()
    if decision not in DECISIONS:
        raise ValueError(f"record {record.get('pubid')}: unexpected final_decision {decision!r}")
    return {
        "id": str(record["pubid"]),  # PubMed id, as text (ids are labels, not numbers)
        "question": record["question"],
        # Raw records nest the abstract's paragraphs as context.contexts.
        "contexts": list(record["context"]["contexts"]),
        "long_answer": record["long_answer"],  # the abstract's conclusion
        "final_decision": decision,
    }


def _sha256(path: Path) -> str:
    """SHA-256 of a file's exact bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_eval(rows: Iterable[dict[str, Any]] | None = None, eval_dir: Path | None = None) -> Path:
    """Write the test split and its manifest once; refuse to overwrite. Returns the file path."""
    eval_dir = eval_dir or EVAL_DIR
    path, manifest_path = eval_dir / EVAL_FILE, eval_dir / MANIFEST_FILE
    # Freezing twice could silently change the test set, so it's an error, never an update.
    for existing in (path, manifest_path):
        if existing.exists():
            raise FileExistsError(f"{existing} already exists; the eval split is frozen")

    if rows is None:
        rows = load_split("pqa_labeled")
    normalized = [normalize(r) for r in rows]

    # One JSON object per line. Write bytes with "\n" endings ourselves, so the hash is the same
    # on Windows and Linux (text mode on Windows would write "\r\n").
    lines = [json.dumps(row, ensure_ascii=False) + "\n" for row in normalized]
    eval_dir.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(lines).encode("utf-8"))

    manifest = {"file": EVAL_FILE, "rows": len(normalized), "sha256": _sha256(path)}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def assert_frozen(eval_dir: Path | None = None) -> dict[str, Any]:
    """Check the test file still matches MANIFEST.json; raise RuntimeError if not."""
    eval_dir = eval_dir or EVAL_DIR
    manifest = json.loads((eval_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    path = eval_dir / manifest["file"]
    if not path.exists():
        raise RuntimeError(f"{path} is missing; run `atlas data freeze-eval` to recreate it")
    actual = _sha256(path)
    if actual != manifest["sha256"]:
        raise RuntimeError(
            f"{path} changed: sha256 {actual} != manifest {manifest['sha256']}. "
            "The test split is frozen: restore it, never edit it."
        )
    return manifest


def load_eval(eval_dir: Path | None = None) -> list[dict[str, Any]]:
    """Check the hash, then return the frozen test rows."""
    eval_dir = eval_dir or EVAL_DIR
    manifest = assert_frozen(eval_dir)
    return read_jsonl(eval_dir / manifest["file"])


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read any JSONL file (one JSON object per line)."""
    # Split on "\n" only. str.splitlines() also splits on Unicode separators such as U+2028,
    # which appear inside some abstracts (kept as-is because we write ensure_ascii=False).
    # strip() also removes the "\r" of files saved with Windows line endings.
    lines = path.read_text(encoding="utf-8").split("\n")
    return [json.loads(line) for line in lines if line.strip()]


def question_key(question: str) -> str:
    """A fingerprint that ignores case, punctuation and spacing: sha1 of the cleaned question."""
    text = question.lower()
    text = re.sub(r"[^\w\s]", "", text)  # drop punctuation (anything not a letter/digit/space)
    text = " ".join(text.split())  # collapse runs of whitespace, strip both ends
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def check_no_overlap(
    train_rows: Iterable[dict[str, Any]], test_rows: Iterable[dict[str, Any]]
) -> list[str]:
    """Return the ids of training rows whose question also appears in the test set."""
    test_keys = {question_key(r["question"]) for r in test_rows}  # set: fast membership checks
    # Rows may be normalized ("id") or raw PubMedQA records ("pubid").
    return [
        str(r.get("id", r.get("pubid")))
        for r in train_rows
        if question_key(r["question"]) in test_keys
    ]
