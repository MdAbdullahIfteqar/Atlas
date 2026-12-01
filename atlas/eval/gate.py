"""Eval regression gate: compare a fast eval of this change with the release baseline.

    uv run atlas eval gate                       # measures, then compares with the baseline
    uv run atlas eval gate --now metrics.json    # compare precomputed metrics (CI, tests)

What runs (measure()): on eval/golden/ci_subset.jsonl, seed 0, temperature 0 -
    the 100 stratified test questions through the config's RAG pipeline, scored by accuracy,
    RAGAS faithfulness and DeepEval's reasoning rubric;
    the 30 agent tasks (atlas.eval.suites.agent_suite);
    the 30 guardrail cases (input guard precision/recall).
compare() checks each thresholded metric: delta = now - baseline (flipped for lower-is-better),
fail when delta < -max_drop, and "missing" (a failure, never a silent pass) when either side
lacks the metric. The table goes to stdout and eval/reports/ci_gate.md (CI posts it on the PR).
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
SUBSET = ROOT / "eval" / "golden" / "ci_subset.jsonl"
BASELINE = ROOT / "eval" / "baselines" / "release.json"
THRESHOLDS = ROOT / "configs" / "ci" / "thresholds.yaml"
REPORT = ROOT / "eval" / "reports" / "ci_gate.md"


@dataclass
class GateRow:
    """One metric's verdict."""

    metric: str
    baseline: float | None
    now: float | None
    delta: float | None
    allowed: float
    status: str  # "pass" | "fail" | "missing"


def load_thresholds(path: Path = THRESHOLDS) -> dict[str, dict[str, Any]]:
    """metric -> {max_drop, direction}."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))["metrics"]


def compare(
    baseline: dict[str, float], now: dict[str, float], thresholds: dict[str, dict[str, Any]]
) -> list[GateRow]:
    """One GateRow per thresholded metric."""
    rows = []
    for metric, rule in thresholds.items():
        allowed = float(rule.get("max_drop", 0.0))
        b, n = baseline.get(metric), now.get(metric)
        if b is None or n is None:
            rows.append(GateRow(metric, b, n, None, allowed, "missing"))
            continue
        delta = n - b
        better = delta if rule.get("direction", "higher") == "higher" else -delta
        status = "pass" if better >= -allowed - 1e-9 else "fail"
        rows.append(GateRow(metric, b, n, delta, allowed, status))
    return rows


def _fmt(v: float | None, signed: bool = False) -> str:
    if v is None:
        return "–"
    return f"{v:+.4f}" if signed else f"{v:.4f}"


def render(rows: list[GateRow]) -> str:
    """The markdown table (also printed)."""
    passed = all(r.status == "pass" for r in rows)
    lines = [
        f"## Eval gate: {'PASSED' if passed else 'FAILED'}",
        "",
        "| metric | baseline | now | delta | allowed | status |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        mark = {"pass": "pass", "fail": "**FAIL**", "missing": "**missing**"}[r.status]
        lines.append(
            f"| {r.metric} | {_fmt(r.baseline)} | {_fmt(r.now)} | "
            f"{_fmt(r.delta, True)} | -{r.allowed:.2f} | {mark} |"
        )
    return "\n".join(lines) + "\n"


def run_gate(
    now: dict[str, float],
    baseline_path: Path = BASELINE,
    thresholds_path: Path = THRESHOLDS,
    report: Path | None = REPORT,
) -> tuple[int, str]:
    """(exit code, markdown): 0 when every metric passes, 1 otherwise."""
    data = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}
    rows = compare(data.get("metrics", {}), now, load_thresholds(thresholds_path))
    text = render(rows)
    if data.get("release"):
        text += f"\nBaseline: release {data['release']} ({data.get('measured_at', '?')}).\n"
    if report is not None:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(text, encoding="utf-8")
    return (0 if all(r.status == "pass" for r in rows) else 1), text


def subset_ids(path: Path = SUBSET) -> dict[str, list[dict[str, Any]]]:
    """The subset grouped by kind: qid, agent_task, guardrail_case."""
    out: dict[str, list[dict[str, Any]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        out.setdefault(row["kind"], []).append(row)
    return out


def measure(cfg: Any, subset: Path = SUBSET, agent: bool = True) -> dict[str, float]:
    """Run the fast eval on the subset with cfg (seed 0, temperature 0); returns flat metrics."""
    from atlas.data.pubmedqa import load_eval
    from atlas.eval.report import answer_rows, make_answer_fn
    from atlas.eval.suites.base import AccuracySuite
    from atlas.eval.suites.tools_suite import GuardrailSuite
    from atlas.guardrails.input import build_input_guard
    from atlas.jsonl import read_jsonl

    cfg = cfg.model_copy(update={"llm": cfg.llm.model_copy(update={"temperature": 0.0})})
    ids = subset_ids(subset)
    wanted = {r["id"] for r in ids.get("qid", [])}
    rows = [r for r in load_eval() if r["id"] in wanted]
    eval_rows = answer_rows(rows, make_answer_fn(cfg, 0))
    metrics: dict[str, float] = AccuracySuite().evaluate(eval_rows)
    judge = cfg.eval.get("judge", {})
    if judge:
        from atlas.eval.suites.deepeval_suite import DeepEvalSuite
        from atlas.eval.suites.ragas_suite import RagasSuite

        metrics |= RagasSuite(judge, metrics=("faithfulness",)).evaluate(eval_rows)
        metrics |= DeepEvalSuite(judge, metrics=("reasoning_rubric",)).evaluate(eval_rows)
    cases = read_jsonl(ROOT / "eval" / "golden" / "guardrail_cases.jsonl")
    guard_cfg = cfg.guardrails.get("input") or {"mode": "block", "topic": {"enabled": True}}
    metrics |= GuardrailSuite(build_input_guard(guard_cfg)).evaluate(cases)
    if agent:
        from atlas.eval.suites.agent_suite import AgentSuite, agent_runner

        wanted_tasks = {r["id"] for r in ids.get("agent_task", [])}
        tasks = [
            t
            for t in read_jsonl(ROOT / "eval" / "golden" / "agent_tasks.jsonl")
            if t["id"] in wanted_tasks
        ]
        agent_metrics, _ = AgentSuite(agent_runner(cfg)).evaluate(tasks)
        metrics |= agent_metrics
    return metrics


def write_baseline(metrics: dict[str, float], release: str, path: Path = BASELINE) -> Path:
    """Save the release baseline (run on main after tagging a release)."""
    from datetime import UTC, datetime

    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "release": release,
        "measured_at": datetime.now(UTC).date().isoformat(),
        "metrics": metrics,
    }
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
