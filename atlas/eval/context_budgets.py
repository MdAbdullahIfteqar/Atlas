"""Context-budget experiment: the same questions at several generate budgets.

    uv run atlas eval context-budgets --budgets 1500,3000,6000 --subset ci

For each budget, the RAG pipeline runs with rag.context_budget = budget (chunks cut and the
lowest-ranked dropped to fit) on the CI subset's 100 questions. Reports accuracy, RAGAS
faithfulness (when a judge is configured), mean prompt tokens (whitespace tokens of the
rendered prompt: system + context + question) and an estimated cost
(tokens / 1000 x eval.cost_per_1k_tokens, 0 for local models). Writes
eval/reports/stage13_context.md and one MLflow run per budget.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from pathlib import Path
from typing import Any

from atlas.eval.gate import ROOT, SUBSET, subset_ids


def run_context_budgets(
    cfg: Any,
    budgets: list[int],
    subset: Path = SUBSET,
    limit: int | None = None,
    report: Path | None = None,
) -> list[dict]:
    """One result row per budget."""
    import mlflow

    from atlas.context.builder import WhitespaceTokenizer
    from atlas.data.pubmedqa import load_eval
    from atlas.eval.report import answer_rows, make_answer_fn
    from atlas.eval.suites.base import AccuracySuite
    from atlas.prompts import load_prompt
    from atlas.tracking import log_metrics, start_run

    wanted = {r["id"] for r in subset_ids(subset).get("qid", [])}
    rows = [r for r in load_eval() if r["id"] in wanted][:limit]
    tok, prompt = WhitespaceTokenizer(), load_prompt(cfg.prompt_id)
    price = float(cfg.eval.get("cost_per_1k_tokens", 0.0))
    results = []
    for budget in budgets:
        b_cfg = cfg.model_copy(update={"rag": {**cfg.rag, "context_budget": budget}})
        eval_rows = answer_rows(rows, make_answer_fn(b_cfg, 0))
        metrics = AccuracySuite().evaluate(eval_rows)
        if cfg.eval.get("judge"):
            from atlas.eval.suites.ragas_suite import RagasSuite

            metrics |= RagasSuite(cfg.eval["judge"], metrics=("faithfulness",)).evaluate(eval_rows)
        tokens = [
            sum(
                tok.count(m["content"])
                for m in prompt.render(context="\n\n".join(r.contexts), question=r.question)
            )
            for r in eval_rows
        ]
        mean_tokens = sum(tokens) / max(len(tokens), 1)
        row = {
            "budget": budget,
            "accuracy": metrics.get("accuracy/accuracy"),
            "faithfulness": metrics.get("ragas/faithfulness"),
            "mean_prompt_tokens": mean_tokens,
            "cost_per_1k_questions": mean_tokens * price,
        }
        with start_run(b_cfg, run_name=f"context-{budget}"):
            mlflow.set_tags({"stage": "13", "experiment": "context-budgets"})
            log_metrics(
                {
                    **metrics,
                    "context/budget": float(budget),
                    "context/mean_prompt_tokens": mean_tokens,
                }
            )
        results.append(row)

    def fmt(v: Any) -> str:
        return "–" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))

    lines = [
        "# Stage 13: context budgets",
        "",
        f"{len(rows)} CI-subset questions, seed 0.",
        "",
        "| budget | accuracy | faithfulness | mean prompt tokens | $ per 1k questions |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {r['budget']} | {fmt(r['accuracy'])} | {fmt(r['faithfulness'])} | "
        f"{r['mean_prompt_tokens']:.0f} | {r['cost_per_1k_questions']:.3f} |"
        for r in results
    ]
    out = report or ROOT / "eval" / "reports" / "stage13_context.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return results
