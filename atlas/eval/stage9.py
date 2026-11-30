"""Stage 9 evaluation: tool use, structured output and guardrails, in one run.

    atlas eval stage9 --config configs/default_variant.yaml [--n-structured 100]

Logs all metrics to one MLflow run (tag stage=9) and writes eval/reports/stage9.md.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from pathlib import Path
from typing import Any

from atlas.jsonl import read_jsonl

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "eval" / "golden"


def load_config_or_variant(path: Path) -> Any:
    """A config file, or configs/default_variant.yaml (which points at a variant file)."""
    import yaml

    from atlas.config import load_config
    from atlas.eval.variants import load_variant

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "file" in data and "llm" not in data:  # a pointer written by `atlas report comparison`
        return load_variant(Path(data["file"]).stem)
    return load_config(path)


def run_stage9(config: Path, n_structured: int = 100, report_dir: Path | None = None) -> dict:
    """Run the three suites with the config's model; returns all metrics."""
    import mlflow

    from atlas.data.pubmedqa import load_eval
    from atlas.eval.suites.tools_suite import GuardrailSuite, StructuredSuite, ToolsSuite
    from atlas.guardrails.input import build_input_guard
    from atlas.llm.factory import get_llm
    from atlas.tools.builtin import builtin_registry
    from atlas.tracking import log_metrics, start_run

    cfg = load_config_or_variant(config)
    llm = get_llm(cfg.llm)
    metrics: dict[str, float] = {}
    metrics |= ToolsSuite(llm, builtin_registry()).evaluate(read_jsonl(GOLDEN / "tool_tasks.jsonl"))
    questions = [r["question"] for r in load_eval()[:n_structured]]
    metrics |= StructuredSuite(llm).evaluate(questions)
    guard_cfg = cfg.guardrails.get("input") or {"mode": "block", "topic": {"enabled": True}}
    metrics |= GuardrailSuite(build_input_guard(guard_cfg)).evaluate(
        read_jsonl(GOLDEN / "guardrail_cases.jsonl")
    )
    with start_run(cfg, run_name="stage9"):
        mlflow.set_tag("stage", "9")
        log_metrics(metrics)
    lines = ["# Stage 9: structured output, tools and guardrails", "", "| metric | value |",
             "|---|---|", *(f"| {k} | {v:.4f} |" for k, v in metrics.items()), ""]  # fmt: skip
    out = (report_dir or ROOT / "eval" / "reports") / "stage9.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return metrics
