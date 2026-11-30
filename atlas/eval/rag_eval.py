"""RAG evaluation (V1 = base model + RAG): accuracy and the four RAGAS metrics.

    atlas eval rag --config configs/rag.yaml --limit 200

For every frozen test question: run the configured RAG pipeline, keep the answer, the parsed
decision and the retrieved contexts. Then score:
    accuracy, macro_f1, unparsed_rate   from the yes/no/maybe decisions (same as V0)
    faithfulness        are the answer's claims supported by the retrieved contexts?
    answer_relevancy    does the answer address the question?
    context_precision   are the relevant contexts ranked near the top?
    context_recall      do the contexts cover the gold long answer?
The RAGAS metrics need a judge LLM (config eval.judge) and an embedding model (eval.embed_model).
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import mlflow
from langchain_core.embeddings import Embeddings

from atlas.config import AtlasConfig, LLMConfig
from atlas.data.pubmedqa import load_eval
from atlas.eval.closed_book import score
from atlas.jsonl import write_jsonl
from atlas.tracking import log_artifact, log_metrics, start_run

REPORT_DIR = Path(__file__).resolve().parents[2] / "eval" / "reports"
RAGAS_METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def ragas_records(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Our prediction rows -> RAGAS single-turn records (field names of ragas 0.4)."""
    return [
        {
            "user_input": r["question"],
            "response": r["text"],
            "retrieved_contexts": [c["text"] for c in r["contexts"]],  # must be a list of str
            "reference": r["reference"],  # the gold long answer
        }
        for r in rows
    ]


def build_ragas_dataset(rows: Sequence[dict[str, Any]]) -> Any:
    """A ragas EvaluationDataset built from prediction rows."""
    from ragas import EvaluationDataset  # lazy: CLAUDE.md rule for heavy libraries

    return EvaluationDataset.from_list(ragas_records(rows))


class AtlasLCEmbeddings(Embeddings):
    """LangChain embeddings (embed_documents / embed_query) over our cached Embedder."""

    def __init__(self, model_name: str) -> None:
        from atlas.embed.st import Embedder

        self._embedder = Embedder(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed many texts."""
        return self._embedder.encode(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        """Embed one text."""
        return self._embedder.encode_query(text).tolist()


def compute_ragas(dataset: Any, eval_cfg: dict[str, Any]) -> dict[str, float]:
    """Run the four RAGAS metrics with the judge from eval_cfg; returns their means."""
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    from atlas.llm.factory import get_llm
    from atlas.rag.adapters import AtlasChatModel

    judge = get_llm(LLMConfig(**eval_cfg["judge"]))  # any backend: ollama, vllm, ...
    embeddings = AtlasLCEmbeddings(
        eval_cfg.get("embed_model", "sentence-transformers/all-MiniLM-L6-v2")
    )
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=LangchainLLMWrapper(AtlasChatModel(llm=judge)),
        embeddings=LangchainEmbeddingsWrapper(embeddings),
        show_progress=True,
    )
    frame = result.to_pandas()
    # A metric can be NaN for a sample the judge couldn't score; average the rest.
    return {m: float(frame[m].mean(skipna=True)) for m in RAGAS_METRICS if m in frame}


def _fmt(value: float | None) -> str:
    """4 decimals, or "-" when a metric wasn't computed."""
    return (
        "-" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.4f}"
    )


def write_report(path: Path, variant: str, cfg: AtlasConfig, metrics: dict[str, float]) -> None:
    """One-row results table for this variant, plus the settings that produced it."""
    cols = ["accuracy", "macro_f1", *RAGAS_METRICS]
    lines = [
        f"# {variant}: RAG evaluation",
        "",
        f"- backend / model: `{cfg.llm.backend}` / `{cfg.llm.model}`",
        f"- prompt: `{cfg.prompt_id}`, retrieval: `{cfg.retrieval}`",
        f"- questions: {int(metrics.get('n_questions', 0))}, "
        f"unparsed rate: {_fmt(metrics.get('unparsed_rate'))}",
        "",
        "| variant | " + " | ".join(cols) + " |",
        "|---" * (len(cols) + 1) + "|",
        f"| {variant} | " + " | ".join(_fmt(metrics.get(c)) for c in cols) + " |",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_rag_eval(
    cfg: AtlasConfig,
    limit: int | None = None,
    variant: str = "V1",
    workers: int = 1,
    eval_dir: Path | None = None,
    report_dir: Path | None = None,
    rag_fn: Callable[[str], Any] | None = None,
) -> dict[str, float]:
    """Evaluate the configured RAG pipeline on the frozen test split; returns all metrics."""
    rows = load_eval(eval_dir)  # checks the frozen file's hash first
    rows = rows[:limit] if limit is not None else rows
    if rag_fn is None:
        from atlas.rag.pipeline import build_rag

        rag_fn = build_rag(cfg)

    def ask(row: dict[str, Any]) -> dict[str, Any]:
        """One question -> one prediction row (a failed call counts as unparsed, not skipped)."""
        base = {
            "id": row["id"],
            "question": row["question"],
            "gold": row["final_decision"],
            "reference": row["long_answer"],
        }
        try:
            ans = rag_fn(row["question"])
        except Exception as exc:
            return {
                **base,
                "pred": None,
                "text": f"ERROR: {exc!r}",
                "contexts": [],
                "cited_ids": [],
            }
        return {
            **base,
            "pred": ans.decision,  # None when unparseable -> counted as wrong by score()
            "text": ans.answer_text,
            "contexts": ans.contexts,
            "cited_ids": ans.cited_ids,
        }

    with start_run(cfg, run_name=f"{variant}-rag"):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            preds = list(pool.map(ask, rows))
        metrics = score([p["pred"] for p in preds], [p["gold"] for p in preds])
        metrics["n_questions"] = float(len(preds))
        if cfg.eval.get("judge"):
            metrics.update(compute_ragas(build_ragas_dataset(preds), cfg.eval))
        mlflow.set_tag("variant", variant)
        log_metrics(metrics)

        report_dir = report_dir or REPORT_DIR
        name = variant.lower()
        write_jsonl(preds, report_dir / f"{name}_predictions.jsonl")
        write_report(report_dir / f"{name}.md", variant, cfg, metrics)
        log_artifact(report_dir / f"{name}.md")
        log_artifact(report_dir / f"{name}_predictions.jsonl")
    return metrics
