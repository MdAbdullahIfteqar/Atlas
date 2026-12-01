"""Unified evaluation reports: every suite's metrics for a variant in one MLflow run and one
Markdown file, plus a comparison table across variants.

    metrics = run_variant(cfg, [AccuracySuite(), RagasSuite(judge)], seeds=(0, 1, 2))
    compare_variants(["V0", "V1"])          # -> eval/reports/comparison.md

run_variant answers the frozen test questions once per seed (the seed is passed to generation,
so sampling backends vary), runs every suite on each seed's rows, and logs the mean and std of
each metric as "<suite>/<metric>_mean" / "_std". The std is the SAMPLE standard deviation
(ddof=1: the spread of a few seeds estimates the spread of all possible seeds); with one seed it
is 0.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import mlflow

from atlas.config import AtlasConfig
from atlas.data.pubmedqa import load_eval
from atlas.eval.suites.base import EvalRow, EvalSuite
from atlas.jsonl import write_jsonl
from atlas.tracking import log_artifact, log_metrics, start_run

REPORT_DIR = Path(__file__).resolve().parents[2] / "eval" / "reports"
MISSING = "—"

# question -> (answer_text, decision, contexts, cited_ids)
AnswerFn = Callable[[str], tuple[str, str | None, list[str], list[str]]]


def is_rag(cfg: AtlasConfig) -> bool:
    """RAG unless the config says rag.enabled: false (or has no retrieval block)."""
    return bool(cfg.rag.get("enabled", bool(cfg.retrieval)))


def make_answer_fn(cfg: AtlasConfig, seed: int) -> AnswerFn:
    """The variant's pipeline as one function; every generate() call gets `seed`."""
    from atlas.eval.closed_book import extract_decision
    from atlas.llm.base import ChatMessage
    from atlas.llm.factory import get_llm

    llm = get_llm(cfg.llm)
    generate = llm.generate
    llm.generate = lambda messages, **params: generate(messages, **{"seed": seed, **params})

    if is_rag(cfg):
        from atlas.rag.pipeline import build_rag

        rag = build_rag(cfg, llm=llm)

        def answer(question: str) -> tuple[str, str | None, list[str], list[str]]:
            a = rag(question)
            return a.answer_text, a.decision, [c["text"] for c in a.contexts], list(a.cited_ids)

        return answer

    from atlas.prompts import load_prompt

    prompt = load_prompt(cfg.prompt_id)

    def closed_book(question: str) -> tuple[str, str | None, list[str], list[str]]:
        text = llm.generate([ChatMessage(**m) for m in prompt.render(question=question)]).text
        return text, extract_decision(text), [], []

    return closed_book


def answer_rows(
    rows: Sequence[dict[str, Any]], answer: AnswerFn, workers: int = 1
) -> list[EvalRow]:
    """Answer every frozen row -> EvalRows (a failed call is an unparsed answer, not a skip)."""

    def one(row: dict[str, Any]) -> EvalRow:
        base = {
            "qid": str(row["id"]),
            "question": row["question"],
            "gold_decision": row["final_decision"],
            "gold_answer": row.get("long_answer", ""),
        }
        start = time.perf_counter()
        try:
            text, decision, contexts, cited = answer(row["question"])
        except Exception as exc:
            return EvalRow(**base, answer=f"ERROR: {exc!r}", decision=None)
        latency = time.perf_counter() - start
        return EvalRow(**base, answer=text, decision=decision, contexts=contexts,
                       cited_ids=cited, latency_s=latency)  # fmt: skip

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, rows))


def latency_metrics(rows: Sequence[EvalRow]) -> dict[str, float]:
    """End-to-end latency per question: latency/p50_s and latency/p95_s (failed calls skipped)."""
    from atlas.bench.throughput import percentile

    values = [r.latency_s for r in rows if r.latency_s is not None]
    if not values:
        return {}
    return {"latency/p50_s": percentile(values, 50), "latency/p95_s": percentile(values, 95)}


def aggregate(per_seed: Sequence[dict[str, float]]) -> dict[str, tuple[float, float]]:
    """metric -> (mean, sample std) across seeds; std is 0 with a single seed."""
    names = sorted({k for m in per_seed for k in m})
    out = {}
    for name in names:
        values = [m[name] for m in per_seed if name in m]
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        out[name] = (statistics.fmean(values), std)
    return out


def write_variant_report(
    variant: str, metrics: dict[str, tuple[float, float]], path: Path, n_seeds: int = 1
) -> None:
    """eval/reports/<variant>.md: one table, metric | mean | std."""
    lines = [
        f"# {variant}",
        "",
        f"Seeds: {n_seeds}. std is the sample standard deviation across seeds.",
        "",
        "| metric | mean | std |",
        "|---|---|---|",
        *(f"| {m} | {mean:.4f} | {std:.4f} |" for m, (mean, std) in metrics.items()),
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_variant(
    cfg: AtlasConfig,
    suites: Sequence[EvalSuite],
    limit: int | None = None,
    seeds: Sequence[int] = (0,),
    variant: str | None = None,
    stage: str = "5",
    workers: int = 1,
    eval_dir: Path | None = None,
    report_dir: Path | None = None,
    answer_fn_factory: Callable[[AtlasConfig, int], AnswerFn] = make_answer_fn,
    extra_params: dict[str, Any] | None = None,
    tags: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Evaluate one variant over seeds with every suite; returns {metric: (mean, std), ...}."""
    variant = variant or cfg.experiment_name
    rows = load_eval(eval_dir)  # checks the frozen split's hash
    rows = rows[:limit] if limit is not None else rows
    report_dir = report_dir or REPORT_DIR
    name = variant.lower()

    with start_run(cfg, run_name=f"{variant}-eval") as run:
        mlflow.set_tags({"variant": variant, "stage": stage, **(tags or {})})
        if extra_params:
            mlflow.log_params(extra_params)
        from atlas.guardrails.output import TRIGGERS

        TRIGGERS.clear()  # count output-guard triggers for this variant only
        per_seed = []
        for seed in seeds:
            eval_rows = answer_rows(rows, answer_fn_factory(cfg, seed), workers)
            metrics: dict[str, float] = {}
            for suite in suites:
                metrics.update(suite.evaluate(eval_rows))
            metrics.update(latency_metrics(eval_rows))
            per_seed.append(metrics)
            preds = report_dir / f"{name}_seed{seed}_predictions.jsonl"
            write_jsonl((r.to_dict() for r in eval_rows), preds)
            log_artifact(preds)
        agg = aggregate(per_seed)
        flat = {f"{m}_mean": mean for m, (mean, _) in agg.items()}
        flat |= {f"{m}_std": std for m, (_, std) in agg.items()}
        guard_counts = {f"guard/{reason}_count": float(n) for reason, n in TRIGGERS.items()}
        log_metrics(
            {**flat, **guard_counts, "n_questions": float(len(rows)), "n_seeds": float(len(seeds))}
        )
        report = report_dir / f"{name}.md"
        write_variant_report(variant, agg, report, len(seeds))
        log_artifact(report)
    return {"run_id": run.info.run_id, "metrics": agg}


def latest_run_metrics(variant: str) -> dict[str, float] | None:
    """Mean metrics of the newest MLflow run tagged variant=<variant> (None if there is none)."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    exp_ids = [e.experiment_id for e in client.search_experiments()]
    runs = client.search_runs(
        exp_ids,
        filter_string=f"tags.variant = '{variant}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        return None
    return {
        k.removesuffix("_mean"): v for k, v in runs[0].data.metrics.items() if k.endswith("_mean")
    }


def compare_variants(variants: Sequence[str], path: Path | None = None) -> Path:
    """comparison.md: one row per variant, one column per metric seen in any of them."""
    found = {v: latest_run_metrics(v) or {} for v in variants}
    columns = sorted({m for metrics in found.values() for m in metrics})
    lines = [
        "# Variant comparison",
        "",
        "Latest MLflow run per variant (means across seeds). — = not measured.",
        "",
        "| variant | " + " | ".join(columns) + " |",
        "|---" * (len(columns) + 1) + "|",
    ]
    for v, metrics in found.items():
        cells = [f"{metrics[c]:.4f}" if c in metrics else MISSING for c in columns]
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    path = path or REPORT_DIR / "comparison.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
