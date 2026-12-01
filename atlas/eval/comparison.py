"""Stage 8 comparison report: every variant head to head, and the default variant for Stage 9+.

    atlas report comparison --variants V0,V1,V2,V3,V4,V5 [--latency-budget 3.0]

Writes eval/reports/stage8_comparison.md (+ .html and a PNG chart) with:
    1. quality   accuracy, macro-F1, DeepEval reasoning, unparsed rate (mean ± std over seeds)
    2. grounding faithfulness, context precision/recall, TruLens groundedness (RAG variants)
    3. cost      p50/p95 latency (from the eval runs), training hours and peak VRAM (Stage 7)
plus paired bootstraps (every variant vs V0, V4 vs V1, V5 vs V4) and a Decision: the most
accurate variant whose p95 latency fits the budget, and the runner-up. The decision is written
to configs/default_variant.yaml, which the agent uses from Stage 9 on.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import csv
import html
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "eval" / "reports"
DEFAULT_VARIANT_FILE = ROOT / "configs" / "default_variant.yaml"
RAG_VARIANTS = {"V1", "V4", "V5", "V4-vllm", "V5-vllm"}
QUALITY = ["accuracy/accuracy", "accuracy/macro_f1", "deepeval/reasoning_rubric",
           "accuracy/unparsed_rate"]  # fmt: skip
GROUNDING = ["ragas/faithfulness", "ragas/context_precision", "ragas/context_recall",
             "trulens/groundedness"]  # fmt: skip
ACC, P95, P50 = "accuracy/accuracy", "latency/p95_s", "latency/p50_s"
TRAINING_METHOD = {"V2": "lora", "V4": "lora", "V3": "qlora", "V5": "qlora"}


def fetch_metrics(variant: str) -> dict[str, float]:
    """All metrics (with _mean/_std suffixes) of the newest MLflow run tagged with `variant`."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    exp_ids = [e.experiment_id for e in client.search_experiments()]
    runs = client.search_runs(exp_ids, filter_string=f"tags.variant = '{variant}'",
                              order_by=["attributes.start_time DESC"], max_results=1)  # fmt: skip
    return dict(runs[0].data.metrics) if runs else {}


def fetch_bootstrap(a: str, b: str) -> dict[str, float] | None:
    """Paired bootstrap of variant a vs b on their seed-0 predictions (None if missing)."""
    from atlas.eval.qlora_report import _bootstrap

    return _bootstrap(a.lower(), b.lower(), REPORT_DIR)


def _cell(m: dict[str, float], name: str) -> str:
    """ "mean ± std", or "—" when the variant didn't measure it."""
    if f"{name}_mean" not in m:
        return "—"
    return f"{m[f'{name}_mean']:.3f} ± {m.get(f'{name}_std', 0.0):.3f}"


def decide(metrics: dict[str, dict[str, float]], budget_s: float) -> tuple[str | None, str | None]:
    """(best, runner-up) by accuracy among variants whose p95 latency is within budget_s."""
    ok = [v for v, m in metrics.items()
          if f"{ACC}_mean" in m and m.get(f"{P95}_mean", float("inf")) <= budget_s]  # fmt: skip
    ranked = sorted(ok, key=lambda v: -metrics[v][f"{ACC}_mean"])
    return (ranked[0] if ranked else None, ranked[1] if len(ranked) > 1 else None)


def _training_rows(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return {r["method"]: r for r in csv.DictReader(f)}


def _chart(metrics: dict[str, dict[str, float]], path: Path) -> None:
    """Left: accuracy with 95% CI (1.96 x std across seeds). Right: accuracy vs p95 latency."""
    import matplotlib

    matplotlib.use("Agg")  # no display needed
    import matplotlib.pyplot as plt

    names = [v for v in metrics if f"{ACC}_mean" in metrics[v]]
    acc = [metrics[v][f"{ACC}_mean"] for v in names]
    err = [1.96 * metrics[v].get(f"{ACC}_std", 0.0) for v in names]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.bar(names, acc, yerr=err, capsize=4, color="#4C72B0")
    left.set_ylabel("accuracy")
    left.set_title("Accuracy (95% CI over seeds)")
    lat = [(v, metrics[v][f"{P95}_mean"], metrics[v][f"{ACC}_mean"]) for v in names
           if f"{P95}_mean" in metrics[v]]  # fmt: skip
    right.scatter([x for _, x, _ in lat], [y for _, _, y in lat], color="#DD8452")
    for v, x, y in lat:
        right.annotate(v, (x, y), textcoords="offset points", xytext=(4, 4))
    right.set_xlabel("p95 latency (s)")
    right.set_ylabel("accuracy")
    right.set_title("Accuracy vs p95 latency")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def build_comparison(
    variants: Sequence[str],
    budget_s: float = 3.0,
    report_dir: Path | None = None,
    default_variant_file: Path | None = None,
    training_csv: Path = ROOT / "results" / "bench_training.csv",
) -> dict[str, Any]:
    """Write the Markdown/HTML report, the chart and default_variant.yaml; returns a summary."""
    report_dir = report_dir or REPORT_DIR
    metrics = {v: fetch_metrics(v) for v in variants}
    lines = ["# Stage 8: variant comparison", "", "## Quality", ""]
    lines += ["| variant | " + " | ".join(QUALITY) + " |", "|---" * (len(QUALITY) + 1) + "|"]
    lines += [
        f"| {v} | " + " | ".join(_cell(m, q) for q in QUALITY) + " |" for v, m in metrics.items()
    ]

    lines += ["", "## Grounding (RAG variants)", ""]
    lines += ["| variant | " + " | ".join(GROUNDING) + " |", "|---" * (len(GROUNDING) + 1) + "|"]
    lines += [f"| {v} | " + " | ".join(_cell(m, g) for g in GROUNDING) + " |"
              for v, m in metrics.items() if v in RAG_VARIANTS]  # fmt: skip

    training = _training_rows(training_csv)
    lines += ["", "## Cost", "", "| variant | p50 latency (s) | p95 latency (s) | training hours "
              "| peak VRAM (GB) |", "|---|---|---|---|---|"]  # fmt: skip
    for v, m in metrics.items():
        t = training.get(TRAINING_METHOD.get(v, ""), {})
        lines.append(f"| {v} | {_cell(m, 'latency/p50_s')} | {_cell(m, P95)} | "
                     f"{t.get('train_hours', '—')} | {t.get('peak_vram_gb', '—')} |")  # fmt: skip

    pairs = [(v, "V0") for v in variants if v != "V0"] + [("V4", "V1"), ("V5", "V4")]
    lines += ["", "## Paired bootstrap (accuracy)", ""]
    for a, b in pairs:
        if a in metrics and b in metrics:
            boot = fetch_bootstrap(a, b)
            lines.append(
                f"- {a} vs {b}: {boot['delta_mean']:+.3f} (95% CI {boot['ci_low']:+.3f} to "
                f"{boot['ci_high']:+.3f})"
                if boot
                else f"- {a} vs {b}: predictions not available"
            )

    best, runner_up = decide(metrics, budget_s)
    lines += ["", "## Decision", ""]
    if best:
        lines.append(
            f"**{best}** is the most accurate variant with p95 latency ≤ {budget_s:g} s "
            f"(accuracy {metrics[best][f'{ACC}_mean']:.3f}). Runner-up: {runner_up or '—'}."
        )
        variant_file = f"configs/variants/{best.lower().replace('-', '_')}.yaml"
        target = default_variant_file or DEFAULT_VARIANT_FILE
        target.write_text(
            "# The variant the agent uses from Stage 9 on; written by `atlas report comparison`.\n"
            + yaml.safe_dump(
                {
                    "variant": best,
                    "file": variant_file,
                    "runner_up": runner_up,
                    "latency_budget_s": budget_s,
                },
                sort_keys=False,
            ),  # fmt: skip
            encoding="utf-8",
        )
    else:
        lines.append(f"No variant has both accuracy and p95 latency ≤ {budget_s:g} s yet.")
    lines += ["", "![accuracy and latency](stage8_comparison.png)", ""]

    md = "\n".join(lines)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "stage8_comparison.md").write_text(md, encoding="utf-8")
    _chart(metrics, report_dir / "stage8_comparison.png")
    (report_dir / "stage8_comparison.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Atlas comparison</title>"
        f"<pre>{html.escape(md)}</pre><img src='stage8_comparison.png' alt='chart'>",
        encoding="utf-8",
    )
    return {"best": best, "runner_up": runner_up, "markdown": md}
