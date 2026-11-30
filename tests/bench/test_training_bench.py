"""Tests for atlas.bench.training (Commit 51), with two fake training output folders."""

import csv
import json
from pathlib import Path

import pytest

from atlas.bench.training import COLUMNS, bench_training


def _run_dir(path: Path, method: str, hours: float) -> Path:
    """A fake run: atlas_meta.json plus a 10 MB dummy adapter file."""
    path.mkdir(parents=True)
    meta = {"method": method, "base_model": "m", "peak_vram_gb": 14.2, "train_hours": hours,
            "trainable_pct": 0.5, "eval_loss": 0.8}  # fmt: skip
    (path / "atlas_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (path / "adapter_model.safetensors").write_bytes(b"\0" * (10 * 1024 * 1024))
    return path


@pytest.fixture
def rows(tmp_path: Path) -> tuple[list[dict], Path]:
    """Profile a LoRA run (1.5 h) and a QLoRA run (2 h) at $2/h."""
    dirs = [_run_dir(tmp_path / "lora", "lora", 1.5), _run_dir(tmp_path / "qlora", "qlora", 2.0)]
    out = tmp_path / "bench_training.csv"
    return bench_training(dirs, 2.0, out, log_mlflow=False), out


def test_csv_columns_and_rows(rows: tuple[list[dict], Path]) -> None:
    """The CSV has the documented columns and one row per run."""
    with rows[1].open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == COLUMNS
        assert len(list(reader)) == 2


def test_cost(rows: tuple[list[dict], Path]) -> None:
    """1.5 hours at $2/hour costs $3.00."""
    assert rows[0][0]["cost_usd"] == pytest.approx(3.0)


def test_adapter_size(rows: tuple[list[dict], Path]) -> None:
    """The 10 MB dummy adapter measures 10.0 MB."""
    assert rows[0][0]["adapter_size_mb"] == pytest.approx(10.0, abs=0.1)


def test_missing_meta_names_dir(tmp_path: Path) -> None:
    """A folder without atlas_meta.json gives an error naming that folder."""
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="empty"):
        bench_training([tmp_path / "empty"], 2.0, tmp_path / "x.csv", log_mlflow=False)
