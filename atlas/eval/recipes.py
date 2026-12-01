"""Stage 4: compare retrieval recipes (dense, hybrid, hybrid + rerank) and pick the default.

    atlas eval retrieval-recipes --limit 300     # defaults: the three configs/retrieval/*.yaml

For each recipe config: retrieval metrics (recall@5, MRR) on the first `limit` frozen test
questions, then the V1 RAG evaluation (accuracy, macro-F1, RAGAS) with that retrieval. Every
run is tagged recipe=<name>. Writes eval/reports/stage4.md (the recipe table plus the store
bake-off CSV, if present) and eval/reports/stage4_summary.json with the best recipe by recall@5.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import csv
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from atlas.config import AtlasConfig, load_config

REPORT_DIR = Path(__file__).resolve().parents[2] / "eval" / "reports"
BAKEOFF_CSV = Path(__file__).resolve().parents[2] / "results" / "bench_stores.csv"


def default_retrieval_eval(cfg: AtlasConfig, limit: int) -> dict[str, float]:
    """recall@1/5/10 and MRR of the recipe's retriever on the first `limit` test questions."""
    import mlflow

    from atlas.data.pubmedqa import load_eval
    from atlas.eval.retrieval import evaluate_retriever
    from atlas.ingest.corpus import qid_to_doc_ids
    from atlas.retrieve.pipeline import build_retriever
    from atlas.tracking import log_metrics, start_run

    metrics = evaluate_retriever(build_retriever(cfg), load_eval()[:limit], qid_to_doc_ids())
    with start_run(cfg, run_name=f"retrieval-{cfg.experiment_name}"):
        mlflow.set_tags({"stage": "4", "recipe": cfg.experiment_name})
        log_metrics(metrics)
    return metrics


def default_rag_eval(cfg: AtlasConfig, limit: int) -> dict[str, float]:
    """The V1 RAG evaluation with this recipe (variant name V1-<recipe>)."""
    from atlas.eval.rag_eval import run_rag_eval

    return run_rag_eval(cfg, limit=limit, variant=f"V1-{cfg.experiment_name}")


def compare_recipes(
    config_paths: Sequence[str | Path],
    limit: int = 300,
    retrieval_eval: Callable[[AtlasConfig, int], dict[str, float]] = default_retrieval_eval,
    rag_eval: Callable[[AtlasConfig, int], dict[str, float]] | None = default_rag_eval,
    report_dir: Path | None = None,
    bakeoff_csv: Path = BAKEOFF_CSV,
) -> dict[str, Any]:
    """Evaluate each recipe; write stage4.md + stage4_summary.json; return the summary."""
    recipes: dict[str, dict[str, float]] = {}
    for path in config_paths:
        name = Path(path).stem  # configs/retrieval/hybrid.yaml -> "hybrid"
        # The recipe name doubles as experiment name, so MLflow groups runs per recipe.
        cfg = load_config(path, [f"experiment_name=recipe-{name}"])
        metrics = dict(retrieval_eval(cfg, limit))
        if rag_eval is not None:
            metrics.update({f"rag_{k}": v for k, v in rag_eval(cfg, limit).items()})
        recipes[name] = metrics

    best = max(recipes, key=lambda n: recipes[n].get("recall_at_5", 0.0))
    summary = {"limit": limit, "recipes": recipes, "best": best}
    report_dir = report_dir or REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "stage4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_report(report_dir / "stage4.md", summary, bakeoff_csv)
    return summary


def _write_report(path: Path, summary: dict[str, Any], bakeoff_csv: Path) -> None:
    """Markdown: recipe table (best marked), then the store bake-off CSV as a table."""
    cols = ["recall_at_5", "mrr", "rag_accuracy", "rag_macro_f1", "rag_faithfulness"]
    lines = [
        "# Stage 4: retrieval recipes",
        "",
        f"First {summary['limit']} frozen test questions. Best by recall@5: **{summary['best']}**.",
        "",
        "| recipe | " + " | ".join(cols) + " |",
        "|---" * (len(cols) + 1) + "|",
    ]
    for name, m in summary["recipes"].items():
        cells = [f"{m[c]:.3f}" if c in m else "-" for c in cols]
        lines.append(
            f"| {name}{' (best)' if name == summary['best'] else ''} | " + " | ".join(cells) + " |"
        )
    if bakeoff_csv.exists():
        with bakeoff_csv.open(encoding="utf-8") as f:
            rows = list(csv.reader(f))
        lines += ["", "## Vector store bake-off", "", "| " + " | ".join(rows[0]) + " |"]
        lines += ["|---" * len(rows[0]) + "|"] + ["| " + " | ".join(r) + " |" for r in rows[1:]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
