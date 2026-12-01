"""SFT data: PubMedQA training questions in chat format, with a guard against test leakage.

    atlas finetune build-data  # -> data/processed/sft_{train,val}.jsonl + sft_manifest.json

Each example is {"messages": [system, user, assistant]} rendered with the SAME prompts used at
inference, so the model is trained on exactly the format it will see:
    without context -> prompt v002_closed_book (question only)
    with context    -> prompt v003_rag ("[chunk_id] text" context blocks + question)
The assistant turn is the long answer as reasoning, then "Answer: <decision>".

Leakage guard: every training question is compared with the frozen test split (case,
punctuation and spacing ignored); overlaps are DROPPED and counted. More overlap than
max_overlap_frac means something is wrong (e.g. the test split got mixed in), so it raises.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from atlas.data.pubmedqa import check_no_overlap, load_eval, load_split, normalize
from atlas.jsonl import write_jsonl
from atlas.prompts import load_prompt

PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
CLOSED_BOOK_PROMPT, RAG_PROMPT = "v002_closed_book", "v003_rag"


def to_sft_example(row: dict[str, Any], include_context: bool) -> dict[str, Any]:
    """One normalized PubMedQA row -> {"messages": [system, user, assistant]}."""
    if include_context:
        # Same "[chunk_id] text" blocks the RAG chain builds, one per abstract paragraph.
        context = "\n\n".join(
            f"[pmid-{row['id']}::{i}] {text}" for i, text in enumerate(row["contexts"])
        )
        messages = load_prompt(RAG_PROMPT).render(context=context, question=row["question"])
    else:
        messages = load_prompt(CLOSED_BOOK_PROMPT).render(question=row["question"])
    answer = f"{row['long_answer'].strip()}\nAnswer: {row['final_decision']}"
    return {"messages": [*messages, {"role": "assistant", "content": answer}]}


def _balanced_sample(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Up to n rows with the decisions as even as the data allows (rarer classes kept whole)."""
    by_decision: dict[str, list[dict]] = {}
    for r in rows:
        by_decision.setdefault(r["final_decision"], []).append(r)
    for group in by_decision.values():
        rng.shuffle(group)
    picked: list[dict] = []
    # Round-robin over the decisions until n rows are picked or every group is used up.
    groups = [by_decision[d] for d in sorted(by_decision)]
    while len(picked) < n and any(groups):
        for group in groups:
            if group and len(picked) < n:
                picked.append(group.pop())
    rng.shuffle(picked)
    return picked


def build_sft_dataset(
    n_train: int = 20000,
    val_frac: float = 0.05,
    include_context_frac: float = 0.5,
    seed: int = 42,
    rows: Iterable[dict[str, Any]] | None = None,
    test_rows: list[dict[str, Any]] | None = None,
    out_dir: Path | None = None,
    max_overlap_frac: float = 0.01,
) -> dict[str, Any]:
    """Write sft_train.jsonl / sft_val.jsonl / sft_manifest.json; returns the manifest.

    rows: raw PubMedQA records (default: pqa_artificial). test_rows: normalized frozen split
    (default: load_eval(), which checks its hash).
    """
    out_dir = out_dir or PROCESSED_DIR
    rng = random.Random(seed)  # one seeded generator: same seed -> byte-identical files
    raw = rows if rows is not None else load_split("pqa_artificial")
    pool = [normalize(r) for r in raw]
    test_rows = test_rows if test_rows is not None else load_eval()

    # Leakage guard: drop every training question that also appears in the test split.
    leaked = set(check_no_overlap(pool, test_rows))
    if pool and len(leaked) / len(pool) > max_overlap_frac:
        raise RuntimeError(
            f"{len(leaked)} of {len(pool)} training questions are in the test split "
            f"(> {max_overlap_frac:.0%}): the training source looks contaminated"
        )
    clean = [r for r in pool if str(r["id"]) not in leaked]

    picked = _balanced_sample(clean, n_train, rng)
    examples = [to_sft_example(r, rng.random() < include_context_frac) for r in picked]
    n_val = int(round(len(examples) * val_frac))
    val, train = examples[:n_val], examples[n_val:]

    write_jsonl(train, out_dir / "sft_train.jsonl")
    write_jsonl(val, out_dir / "sft_val.jsonl")
    digest = hashlib.sha256()
    for name in ("sft_train.jsonl", "sft_val.jsonl"):
        digest.update((out_dir / name).read_bytes())
    manifest = {
        "n_train": len(train),
        "n_val": len(val),
        "dropped_overlap": len(leaked),
        "decision_counts": dict(sorted(Counter(r["final_decision"] for r in picked).items())),
        "seed": seed,
        "leakage_checked": True,  # Commit 47's eval guard only accepts checked datasets
        "sha256": digest.hexdigest(),  # of train + val bytes: identifies this exact dataset
    }
    (out_dir / "sft_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
