"""Tests for the Stage 8 comparison report (Commit 57), with MLflow metrics stubbed."""

from pathlib import Path

import pytest
import yaml

from atlas.eval import comparison

ACCURACY = {"V0": 0.55, "V1": 0.68, "V2": 0.70, "V3": 0.69, "V4": 0.76, "V5": 0.75}
P95 = {"V0": 1.0, "V1": 2.2, "V2": 1.2, "V3": 1.5, "V4": 2.4, "V5": 1.9}


@pytest.fixture
def build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A function that builds the report with stubbed metrics into tmp_path."""
    monkeypatch.setattr(
        comparison,
        "fetch_metrics",
        lambda v: {
            "accuracy/accuracy_mean": ACCURACY[v],
            "accuracy/accuracy_std": 0.01,
            "latency/p95_s_mean": P95[v],
        },  # fmt: skip
    )
    boot = {"delta_mean": 0.1, "ci_low": 0.05, "ci_high": 0.15}
    monkeypatch.setattr(comparison, "fetch_bootstrap", lambda a, b: boot)

    def run(budget: float) -> dict:
        return comparison.build_comparison(
            list(ACCURACY), budget, report_dir=tmp_path, default_variant_file=tmp_path / "dv.yaml",
            training_csv=tmp_path / "missing.csv",
        )  # fmt: skip

    return run


def test_tables_and_bootstrap(build, tmp_path: Path) -> None:
    """The three tables exist and V4 shows up in the bootstrap section."""
    md = build(3.0)["markdown"]
    for header in ("## Quality", "## Grounding", "## Cost"):
        assert header in md
    assert "V4 vs V1" in md.split("## Paired bootstrap")[1]


def test_decision_respects_budget(build) -> None:
    """3 s budget: V4 (runner-up V5); 2 s budget: V4 is too slow, so V5."""
    assert (build(3.0)["best"], build(3.0)["runner_up"]) == ("V4", "V5")
    assert build(2.0)["best"] == "V5"


def test_chart_written(build, tmp_path: Path) -> None:
    """The PNG chart exists and isn't empty."""
    build(3.0)
    png = tmp_path / "stage8_comparison.png"
    assert png.exists() and png.stat().st_size > 0


def test_default_variant_file(build, tmp_path: Path) -> None:
    """default_variant.yaml points at the chosen variant's file."""
    build(3.0)
    data = yaml.safe_load((tmp_path / "dv.yaml").read_text(encoding="utf-8"))
    assert data["variant"] == "V4" and data["file"] == "configs/variants/v4.yaml"
