"""Stage 6 analysis report: which LoRA settings won, and is V2 really better than V0?

    atlas report lora     -> eval/reports/stage6_lora.md

Sections: the sweep table (r, modules, lr, eval_loss, trainable %), the chosen configuration,
V2 vs V0 accuracy with a paired-bootstrap 95% CI, and up to 5 questions V2 fixed (V0 wrong,
V2 right) plus up to 5 it broke (V0 right, V2 wrong).
Sweep rows come from the local run folders (outputs/sweeps/*/atlas_meta.json, which every
trial writes); predictions from eval/reports/<variant>_seed0_predictions.jsonl.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from atlas.eval.stats import paired_bootstrap
from atlas.jsonl import read_jsonl

ROOT = Path(__file__).resolve().parents[2]


def sweep_rows(sweep_dir: Path = ROOT / "outputs" / "sweeps") -> list[dict[str, Any]]:
    """One row per sweep run folder, from its atlas_meta.json."""
    rows = []
    for meta_path in sorted(sweep_dir.glob("*/atlas_meta.json")):
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "run": meta_path.parent.name,
                "r": m["lora"]["r"],
                "modules": "+".join(m["lora"]["target_modules"]),
                "lr": m["train"]["lr"],
                "eval_loss": m.get("eval_loss"),
                "trainable_pct": m.get("trainable_pct"),
            }
        )
    return rows


def _examples(pairs: list[tuple[dict, dict]], limit: int = 5) -> list[str]:
    """Markdown bullets for up to `limit` (V0 row, V2 row) pairs."""
    return [
        f"- **{v0['question']}** gold `{v0['gold_decision']}`: V0 `{v0['decision']}`, "
        f"V2 `{v2['decision']}`"
        for v0, v2 in pairs[:limit]
    ]


def build_lora_report(
    sweep: Sequence[dict[str, Any]],
    v0_preds: Sequence[dict[str, Any]],
    v2_preds: Sequence[dict[str, Any]],
    out_path: Path,
    chosen: dict[str, Any] | None = None,
) -> str:
    """Write the Markdown report and return its text."""
    lines = ["# Stage 6: LoRA analysis", "", "## Sweep", ""]
    lines += ["| run | r | modules | lr | eval_loss | trainable % |", "|---|---|---|---|---|---|"]
    for s in sorted(sweep, key=lambda s: (s["eval_loss"] is None, s["eval_loss"])):
        loss = "—" if s["eval_loss"] is None else f"{s['eval_loss']:.4f}"
        pct = "—" if s["trainable_pct"] is None else f"{s['trainable_pct']:.3f}"
        lines.append(f"| {s['run']} | {s['r']} | {s['modules']} | {s['lr']} | {loss} | {pct} |")

    best = chosen or next((s for s in sorted(sweep, key=lambda s: s["eval_loss"] or 1e9)), None)
    lines += ["", "## Chosen configuration", ""]
    lines.append(
        f"r={best['r']}, modules={best['modules']}, lr={best['lr']} (lowest eval_loss)"
        if best
        else "No sweep runs found."
    )

    # Align the two prediction files by question id.
    by_qid = {r["qid"]: r for r in v2_preds}
    pairs = [(r, by_qid[r["qid"]]) for r in v0_preds if r["qid"] in by_qid]
    lines += ["", "## V2 vs V0", ""]
    if pairs:
        golds = [v0["gold_decision"] for v0, _ in pairs]
        stats = paired_bootstrap(
            [v2["decision"] for _, v2 in pairs], [v0["decision"] for v0, _ in pairs], golds
        )
        lines.append(
            f"Accuracy delta (V2 − V0) over {len(pairs)} questions: {stats['delta_mean']:+.4f} "
            f"(95% CI {stats['ci_low']:+.4f} to {stats['ci_high']:+.4f}, "
            f"p ≈ {stats['p_value_approx']:.3f}). If the interval excludes 0, the gain is real."
        )
    else:
        lines.append("No matching V0/V2 predictions yet.")

    fixed = [(a, b) for a, b in pairs if a["decision"] != a["gold_decision"]
             and b["decision"] == b["gold_decision"]]  # fmt: skip
    broke = [(a, b) for a, b in pairs if a["decision"] == a["gold_decision"]
             and b["decision"] != b["gold_decision"]]  # fmt: skip
    lines += ["", "## Examples V2 fixed", "", *(_examples(fixed) or ["(none)"])]
    lines += ["", "## Examples V2 broke", "", *(_examples(broke) or ["(none)"]), ""]
    text = "\n".join(lines)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return text


def write_lora_report(report_dir: Path = ROOT / "eval" / "reports") -> Path:
    """The CLI's entry point: read sweep folders and seed-0 predictions, write the report."""
    v0 = report_dir / "v0_seed0_predictions.jsonl"
    v2 = report_dir / "v2_seed0_predictions.jsonl"
    out = report_dir / "stage6_lora.md"
    build_lora_report(
        sweep_rows(),
        read_jsonl(v0) if v0.exists() else [],
        read_jsonl(v2) if v2.exists() else [],
        out,
    )
    return out
