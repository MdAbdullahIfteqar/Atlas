"""Tests for V3 and the Stage 7 report (Commit 52), with MLflow lookups and bootstrap stubbed."""

from pathlib import Path

import pytest

from atlas.eval import qlora_report
from atlas.eval.qlora_report import write_qlora_report
from atlas.eval.variants import load_variant
from atlas.tracking import flatten


def test_v3_differs_from_v2_only_by_adapter_and_quant() -> None:
    """Only llm.adapter, the llm.quant block and variant change between V2 and V3."""
    v2, v3 = (flatten(load_variant(v).model_dump()) for v in ("v2", "v3"))
    diff = {k for k in v2.keys() | v3.keys() if v2.get(k) != v3.get(k)}
    grouped = {"llm.quant" if k.startswith("llm.quant") else k for k in diff}
    assert grouped == {"llm.adapter", "llm.quant", "variant"}


def _build(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, metrics: dict) -> str:
    """Stub the MLflow lookup and the bootstrap, provide a cost CSV, build the report."""
    monkeypatch.setattr(qlora_report.eval_report, "latest_run_metrics", lambda v: metrics.get(v))
    boot = {"delta_mean": -0.02, "ci_low": -0.05, "ci_high": 0.01}
    monkeypatch.setattr(qlora_report, "_bootstrap", lambda a, b, d: boot)
    cost = tmp_path / "bench_training.csv"
    cost.write_text("method,peak_vram_gb\nlora,40\nqlora,16\n", encoding="utf-8")
    return write_qlora_report(report_dir=tmp_path, cost_csv=cost)


def test_conclusion_numbers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """V0 0.55, V2 0.70, V3 0.68 -> the conclusion mentions 0.68, "lower" and 40% memory."""
    metrics = {v: {"accuracy/accuracy": a} for v, a in (("V0", 0.55), ("V2", 0.70), ("V3", 0.68))}
    sentence = _build(monkeypatch, tmp_path, metrics).split("## Conclusion")[1]
    assert "0.68" in sentence and "lower" in sentence and "40%" in sentence


def test_missing_v2_still_renders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a V2 run the report still renders and says so."""
    metrics = {"V0": {"accuracy/accuracy": 0.55}, "V3": {"accuracy/accuracy": 0.68}}
    assert "V2: not run yet" in _build(monkeypatch, tmp_path, metrics)
