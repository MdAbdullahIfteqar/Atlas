"""Training cost profiler: LoRA vs QLoRA runs side by side.

    atlas bench training --runs outputs/lora/base,outputs/qlora/base --gpu-hourly-usd 2.0

For each run folder it reads atlas_meta.json (written by train_lora / train_qlora) and measures
the adapter files on disk. cost_usd = train_hours x gpu_hourly_usd.
Output: results/bench_training.csv, a Markdown table, and an MLflow run (tag stage=7).
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

COLUMNS = [
    "method",
    "base_model",
    "peak_vram_gb",
    "train_hours",
    "cost_usd",
    "trainable_pct",
    "adapter_size_mb",
    "eval_loss",
]
MB = 1024 * 1024  # adapter sizes in MiB (what file managers call MB)


def adapter_size_mb(run_dir: Path) -> float:
    """Size of the adapter weight files (adapter_model.*) in MB."""
    return sum(p.stat().st_size for p in run_dir.glob("adapter_model*")) / MB


def profile_run(run_dir: str | Path, gpu_hourly_usd: float) -> dict[str, Any]:
    """One CSV row for a training output folder."""
    run_dir = Path(run_dir)
    meta_path = run_dir / "atlas_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"{run_dir} has no atlas_meta.json: is it a training output folder?"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    hours = float(meta.get("train_hours") or 0.0)
    return {
        "method": meta.get("method", "?"),
        "base_model": meta.get("base_model", "?"),
        "peak_vram_gb": meta.get("peak_vram_gb"),
        "train_hours": hours,
        "cost_usd": round(hours * gpu_hourly_usd, 4),
        "trainable_pct": meta.get("trainable_pct"),
        "adapter_size_mb": round(adapter_size_mb(run_dir), 3),
        "eval_loss": meta.get("eval_loss"),
    }


def markdown_table(rows: Sequence[dict[str, Any]]) -> str:
    """The rows as a Markdown table (empty cells for missing values)."""
    lines = ["| " + " | ".join(COLUMNS) + " |", "|---" * len(COLUMNS) + "|"]
    lines += [
        "| " + " | ".join("" if r[c] is None else str(r[c]) for c in COLUMNS) + " |" for r in rows
    ]
    return "\n".join(lines)


def bench_training(
    run_dirs: Sequence[str | Path],
    gpu_hourly_usd: float = 2.0,
    out_csv: Path = Path("results/bench_training.csv"),
    log_mlflow: bool = True,
) -> list[dict[str, Any]]:
    """Profile every run; write the CSV (and log to MLflow); return the rows."""
    rows = [profile_run(d, gpu_hourly_usd) for d in run_dirs]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    if log_mlflow:
        _log(rows, out_csv, gpu_hourly_usd)
    return rows


def _log(rows: list[dict[str, Any]], csv_path: Path, gpu_hourly_usd: float) -> None:
    """One MLflow run with every method's numbers (tag stage=7)."""
    import mlflow

    from atlas.config import AtlasConfig, LLMConfig
    from atlas.tracking import log_artifact, log_metrics, start_run

    cfg = AtlasConfig(
        experiment_name="stage7-training-cost",
        llm=LLMConfig(backend="none", model="none"),
        prompt_id="v001_baseline",
        extra={"gpu_hourly_usd": gpu_hourly_usd},
    )
    with start_run(cfg, run_name="training-cost"):
        mlflow.set_tag("stage", "7")
        for r in rows:
            numbers = {k: r[k] for k in COLUMNS[2:] if isinstance(r[k], int | float)}
            log_metrics({f"{r['method']}.{k}": float(v) for k, v in numbers.items()})
        log_artifact(csv_path)
