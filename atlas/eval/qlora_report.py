"""Stage 7 report: what 4-bit training costs in quality and saves in memory.

    atlas report qlora      -> eval/reports/stage7_qlora.md

Sections: the training cost table (results/bench_training.csv), V0/V2/V3 metrics from the
latest MLflow run of each, paired bootstraps V3 vs V2 and V3 vs V0 on the seed-0 predictions,
and a conclusion sentence with the numbers filled in.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import csv
from pathlib import Path

from atlas.eval import report as eval_report
from atlas.eval import stats
from atlas.jsonl import read_jsonl

ROOT = Path(__file__).resolve().parents[2]
ACC = "accuracy/accuracy"


def _cost_rows(path: Path) -> list[dict[str, str]]:
    """Rows of results/bench_training.csv ([] when it doesn't exist yet)."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _bootstrap(a: str, b: str, report_dir: Path) -> dict[str, float] | None:
    """Paired bootstrap of variant a vs b on their seed-0 predictions (None if missing)."""
    pa = report_dir / f"{a}_seed0_predictions.jsonl"
    pb = report_dir / f"{b}_seed0_predictions.jsonl"
    if not (pa.exists() and pb.exists()):
        return None
    rows_b = {r["qid"]: r for r in read_jsonl(pb)}
    pairs = [(r, rows_b[r["qid"]]) for r in read_jsonl(pa) if r["qid"] in rows_b]
    if not pairs:
        return None
    return stats.paired_bootstrap(
        [x["decision"] for x, _ in pairs],
        [y["decision"] for _, y in pairs],
        [x["gold_decision"] for x, _ in pairs],
    )


def conclusion(metrics: dict[str, dict | None], cost: list[dict], boot: dict | None) -> str:
    """One sentence: memory share, V3 accuracy vs V2, and the CI of the difference."""
    v2, v3 = metrics.get("V2"), metrics.get("V3")
    if not v2 or not v3 or ACC not in v2 or ACC not in v3:
        return "Conclusion pending: V2 and V3 both need to be evaluated."
    peaks = {r["method"]: float(r["peak_vram_gb"]) for r in cost if r.get("peak_vram_gb")}
    if peaks.get("lora") and "qlora" in peaks:
        memory = f"QLoRA used {100 * peaks['qlora'] / peaks['lora']:.0f}% of LoRA's peak memory"
    else:
        memory = "QLoRA's memory saving is not measured yet"
    diff = v3[ACC] - v2[ACC]
    direction = "lower" if diff < 0 else "higher"
    ci = f" (95% CI {boot['ci_low']:+.3f} to {boot['ci_high']:+.3f})" if boot else ""
    return (
        f"{memory} and scored {v3[ACC]:.2f} vs {v2[ACC]:.2f} accuracy, "
        f"{abs(diff) * 100:.1f} points {direction} than LoRA{ci}."
    )


def write_qlora_report(
    report_dir: Path = ROOT / "eval" / "reports",
    cost_csv: Path = ROOT / "results" / "bench_training.csv",
) -> str:
    """Build stage7_qlora.md; returns its text."""
    metrics = {v: eval_report.latest_run_metrics(v) for v in ("V0", "V2", "V3")}
    cost = _cost_rows(cost_csv)
    boot_v2 = _bootstrap("v3", "v2", report_dir)
    boot_v0 = _bootstrap("v3", "v0", report_dir)

    lines = ["# Stage 7: LoRA vs QLoRA", "", "## Training cost", ""]
    if cost:
        cols = list(cost[0])
        lines += ["| " + " | ".join(cols) + " |", "|---" * len(cols) + "|"]
        lines += ["| " + " | ".join(r[c] for c in cols) + " |" for r in cost]
    else:
        lines.append("Not measured yet: run `atlas bench training`.")
    lines += ["", "## Variants", ""]
    for v, m in metrics.items():
        if not m:
            lines.append(f"- {v}: not run yet")
        else:
            lines.append(f"- {v}: " + ", ".join(f"{k} {x:.4f}" for k, x in sorted(m.items())))
    lines += ["", "## Paired bootstrap (accuracy)", ""]
    for name, b in (("V3 vs V2", boot_v2), ("V3 vs V0", boot_v0)):
        if b:
            lines.append(
                f"- {name}: {b['delta_mean']:+.4f} "
                f"(95% CI {b['ci_low']:+.4f} to {b['ci_high']:+.4f})"
            )
        else:
            lines.append(f"- {name}: predictions not available yet")
    lines += ["", "## Conclusion", "", conclusion(metrics, cost, boot_v2), ""]
    text = "\n".join(lines)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "stage7_qlora.md").write_text(text, encoding="utf-8")
    return text
