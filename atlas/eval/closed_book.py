"""V0 closed-book baseline: answer each frozen PubMedQA test question with no retrieval.

Every later variant (RAG, LoRA, ...) is compared against this number.

    atlas eval closed-book --config configs/vllm.yaml [--limit 50] [--workers 8]

Steps: check the test split's hash -> ask the model each question with prompt
v002_closed_book -> parse yes/no/maybe from the reply -> score -> log to MLflow (tag variant=V0)
-> write eval/reports/v0.md and eval/reports/v0_predictions.jsonl.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import mlflow  # already loaded by atlas.tracking, so no extra import cost

from atlas.config import AtlasConfig
from atlas.data.pubmedqa import DECISIONS, load_eval
from atlas.eval.suites.base import AccuracySuite, EvalRow, strip_prefixes
from atlas.jsonl import write_jsonl
from atlas.llm.base import ChatMessage
from atlas.llm.factory import get_llm
from atlas.prompts import load_prompt
from atlas.tracking import log_artifact, log_metrics, start_run

REPORT_DIR = Path(__file__).resolve().parents[2] / "eval" / "reports"

# "Answer: yes" anywhere, any case, optional spaces around ":"; \b stops "Answer: nope".
_ANSWER = re.compile(r"answer\s*:\s*(yes|no|maybe)\b", re.IGNORECASE)
# A standalone yes/no/maybe word (the fallback when there's no "Answer:" line).
_WORD = re.compile(r"\b(yes|no|maybe)\b", re.IGNORECASE)


def extract_decision(text: str) -> str | None:
    """The model's yes/no/maybe: the last "Answer: X", else the last standalone word, else None."""
    # The last match wins: models sometimes think out loud ("Yes at first, but Answer: no").
    answers = _ANSWER.findall(text)
    if answers:
        return answers[-1].lower()
    words = _WORD.findall(text)
    return words[-1].lower() if words else None


def score(preds: list[str | None], golds: list[str]) -> dict[str, float]:
    """Accuracy, macro-F1 over yes/no/maybe, and the share of replies we couldn't parse."""
    from sklearn.metrics import accuracy_score, f1_score  # lazy: sklearn imports slowly

    # An unparsed reply (None) becomes "unparsed", a label no gold has, so it counts as wrong.
    filled = [p if p is not None else "unparsed" for p in preds]
    return {
        "accuracy": float(accuracy_score(golds, filled)),
        # Macro-F1 averages the F1 of each class equally, so the rare "maybe" class counts as
        # much as "yes". labels= fixes the three classes; zero_division=0 for empty classes.
        "macro_f1": float(
            f1_score(golds, filled, labels=list(DECISIONS), average="macro", zero_division=0)
        ),
        "unparsed_rate": sum(p is None for p in preds) / len(preds),
    }


def _write_report(
    path: Path, cfg: AtlasConfig, prompt_hash: str, metrics: dict[str, float], rows: list[EvalRow]
) -> None:
    """Write a short Markdown report: settings, metrics and the prediction counts."""
    gold_counts = Counter(r.gold_decision for r in rows)
    pred_counts = Counter(r.decision or "unparsed" for r in rows)
    lines = [
        "# V0 closed-book baseline",
        "",
        f"- backend / model: `{cfg.llm.backend}` / `{cfg.llm.model}`",
        f"- prompt: `{cfg.prompt_id}` (hash `{prompt_hash}`)",
        f"- questions: {len(rows)}",
        "",
        "| metric | value |",
        "|---|---|",
        *(f"| {k} | {v:.4f} |" for k, v in metrics.items()),
        "",
        "| label | gold | predicted |",
        "|---|---|---|",
        *(
            f"| {label} | {gold_counts.get(label, 0)} | {pred_counts.get(label, 0)} |"
            for label in (*DECISIONS, "unparsed")
        ),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_closed_book(
    cfg: AtlasConfig,
    limit: int | None = None,
    workers: int = 1,
    eval_dir: Path | None = None,
    report_dir: Path | None = None,
) -> dict[str, float]:
    """Run V0 on the frozen test split (first `limit` rows if given) and return the metrics."""
    rows = load_eval(eval_dir)  # raises RuntimeError if the test file doesn't match its hash
    if limit is not None:
        rows = rows[:limit]  # a quick smoke run on the first N questions
    if not rows:
        raise ValueError("no questions to evaluate (empty split or --limit 0)")
    report_dir = report_dir or REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)

    llm = get_llm(cfg.llm)
    prompt = load_prompt(cfg.prompt_id)

    def ask(row: dict[str, Any]) -> EvalRow:
        """Ask one question and keep everything needed for the predictions file."""
        messages = [ChatMessage(**m) for m in prompt.render(question=row["question"])]
        base = {
            "qid": str(row["id"]),
            "question": row["question"],
            "gold_decision": row["final_decision"],
            "gold_answer": row.get("long_answer", ""),
        }
        try:
            result = llm.generate(messages)
        except Exception as exc:  # e.g. a timeout: one failed call mustn't sink a 3-hour run
            # Recorded as unparsed (so it counts as wrong, never skipped) with the error text.
            return EvalRow(**base, answer=f"ERROR: {exc!r}", decision=None)
        return EvalRow(
            **base,
            answer=result.text,  # the full reply, to inspect parsing failures
            decision=extract_decision(result.text),
            latency_s=result.latency_s,
        )

    with start_run(cfg, run_name="V0-closed-book"):
        # workers > 1 sends questions in parallel (useful with vLLM); map keeps the order.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            predictions = list(pool.map(ask, rows))

        metrics = strip_prefixes(AccuracySuite().evaluate(predictions))
        mlflow.set_tag("variant", "V0")  # filter runs by variant in the MLflow UI
        n_errors = sum(p.answer.startswith("ERROR:") for p in predictions)
        log_metrics(
            {**metrics, "n_questions": float(len(predictions)), "n_errors": float(n_errors)}
        )

        # Predictions: one JSON line per question (an EvalRow each).
        preds_path = report_dir / "v0_predictions.jsonl"
        write_jsonl((p.to_dict() for p in predictions), preds_path)
        report_path = report_dir / "v0.md"
        _write_report(report_path, cfg, prompt.hash, metrics, predictions)
        # Copies of both files are stored with the MLflow run.
        log_artifact(preds_path)
        log_artifact(report_path)
    return metrics
