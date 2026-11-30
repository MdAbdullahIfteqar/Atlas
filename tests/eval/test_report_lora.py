"""Tests for atlas.eval.lora_report (Commit 48), with fake sweep rows and predictions."""

from pathlib import Path

import pytest

from atlas.eval.lora_report import build_lora_report

SWEEP = [
    {
        "run": "a",
        "r": 8,
        "modules": "q_proj+v_proj",
        "lr": 1e-4,
        "eval_loss": 0.9,
        "trainable_pct": 0.1,
    },
    {
        "run": "b",
        "r": 16,
        "modules": "q_proj+v_proj",
        "lr": 2e-4,
        "eval_loss": 0.7,
        "trainable_pct": 0.2,
    },
]


def _preds(decisions: list[str]) -> list[dict]:
    """Rows whose gold is always "yes" (so "yes" = right, "no" = wrong)."""
    return [
        {"qid": str(i), "question": f"q{i}?", "gold_decision": "yes", "decision": d}
        for i, d in enumerate(decisions)
    ]


def _count(text: str, header: str) -> int:
    """Example bullets under a section header."""
    section = text.split(f"## {header}")[1].split("## ")[0]
    return sum(line.startswith("- **") for line in section.splitlines())


@pytest.mark.parametrize(("n_fixed", "n_broke"), [(7, 6), (2, 1)])
def test_sections_and_example_counts(tmp_path: Path, n_fixed: int, n_broke: int) -> None:
    """All sections are there; at most 5 fixed / 5 broken examples (fewer when fewer exist)."""
    v0 = _preds(["no"] * n_fixed + ["yes"] * n_broke + ["yes"] * 3)
    v2 = _preds(["yes"] * n_fixed + ["no"] * n_broke + ["yes"] * 3)
    text = build_lora_report(SWEEP, v0, v2, tmp_path / "stage6_lora.md")
    for header in ("Sweep", "Chosen configuration", "V2 vs V0", "Examples V2 fixed"):
        assert f"## {header}" in text
    assert _count(text, "Examples V2 fixed") == min(n_fixed, 5)
    assert _count(text, "Examples V2 broke") == min(n_broke, 5)
    assert "r=16" in text  # the lower eval_loss run is chosen
