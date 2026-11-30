"""Retrieval metrics (recall@k, MRR) and the Stage 2 chunking comparison.

    atlas eval retrieval --strategies fixed,recursive,semantic --n 100

Each test question's relevant document is its own abstract (data/processed/qid_to_doc.json).
Hits are chunks, so the ranked chunk list is turned into a ranked *document* list first:
several chunks of one document count once, at the rank of its best chunk.
    recall@k  share of the relevant documents found in the top k documents
    MRR       mean of 1 / rank of the first relevant document (0 when it isn't retrieved)
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

REPORT_DIR = Path(__file__).resolve().parents[2] / "eval" / "reports"


def dedupe(ranked_doc_ids: Iterable[str]) -> list[str]:
    """Keep each doc id once, at its first (best) rank."""
    return list(dict.fromkeys(ranked_doc_ids))  # dicts keep insertion order


def recall_at_k(ranked_doc_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Fraction of relevant docs that appear in the top k (after deduplication)."""
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    return len(set(dedupe(ranked_doc_ids)[:k]) & relevant) / len(relevant)


def mrr(ranked_doc_ids: Sequence[str], relevant_ids: Iterable[str]) -> float:
    """1 / rank of the first relevant doc (ranks start at 1), or 0 if none was retrieved."""
    relevant = set(relevant_ids)
    for rank, doc_id in enumerate(dedupe(ranked_doc_ids), start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def evaluate_retriever(
    retriever: Any,
    questions: Sequence[dict[str, Any]],
    qid_to_docs: dict[str, list[str]],
    ks: Sequence[int] = (1, 5, 10),
) -> dict[str, float]:
    """Average recall@k for each k and MRR over `questions` ({id, question} dicts)."""
    # Ask for extra chunks: several can come from the same document and collapse into one.
    depth = max(ks) * 3
    totals = {f"recall_at_{k}": 0.0 for k in ks} | {"mrr": 0.0}
    for q in questions:
        ranked = [hit.doc_id for hit in retriever.retrieve(q["question"], depth)]
        relevant = qid_to_docs.get(str(q["id"]), [])
        for k in ks:
            totals[f"recall_at_{k}"] += recall_at_k(ranked, relevant, k)
        totals["mrr"] += mrr(ranked, relevant)
    n = max(len(questions), 1)
    return {name: value / n for name, value in totals.items()}


def compare_chunkers(
    strategies: Sequence[str], n: int = 100, report_dir: Path | None = None
) -> dict[str, dict[str, float]]:
    """Evaluate a FAISS index per chunking strategy on the first n test questions."""
    from atlas.config import AtlasConfig, LLMConfig
    from atlas.data.pubmedqa import load_eval
    from atlas.ingest.corpus import qid_to_doc_ids
    from atlas.retrieve.indexes import load_semantic_retriever
    from atlas.tracking import log_metrics, start_run

    questions = load_eval()[:n]  # checks the frozen split's hash; questions are only queried
    labels = qid_to_doc_ids()
    results: dict[str, dict[str, float]] = {}
    for strategy in strategies:
        retriever = load_semantic_retriever(strategy)  # chunks + builds the index if needed
        metrics = evaluate_retriever(retriever, questions, labels)
        results[strategy] = metrics
        # Retrieval-only runs: no LLM is called, so the config's llm section is a placeholder.
        cfg = AtlasConfig(
            experiment_name="stage2-retrieval",
            llm=LLMConfig(backend="none", model="none"),
            prompt_id="v001_baseline",
            retrieval={"store": "faiss", "chunker": strategy, "n_questions": len(questions)},
        )
        import mlflow

        with start_run(cfg, run_name=f"chunker-{strategy}"):
            mlflow.set_tags({"stage": "2", "chunker": strategy})
            log_metrics(metrics)
    write_report(results, (report_dir or REPORT_DIR) / "stage2_chunking.md", len(questions))
    return results


def write_report(results: dict[str, dict[str, float]], path: Path, n: int) -> None:
    """Markdown table: one row per chunker."""
    lines = [
        "# Stage 2: chunking comparison",
        "",
        f"FAISS flat index, all-MiniLM-L6-v2, first {n} frozen test questions.",
        "",
        "| chunker | recall@1 | recall@5 | recall@10 | MRR |",
        "|---|---|---|---|---|",
    ]
    for name, m in results.items():
        lines.append(
            f"| {name} | {m['recall_at_1']:.3f} | {m['recall_at_5']:.3f} | "
            f"{m['recall_at_10']:.3f} | {m['mrr']:.3f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
