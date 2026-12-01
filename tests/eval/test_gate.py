"""Tests for the eval regression gate (Commit 85): metric dicts and the CI subset file."""

import json
from collections import Counter
from pathlib import Path

from atlas.eval.gate import compare, render, run_gate, subset_ids

ROOT = Path(__file__).resolve().parents[2]
RULES = {"accuracy/accuracy": {"max_drop": 0.02}, "ragas/faithfulness": {"max_drop": 0.03}}


def _gate(tmp_path: Path, baseline: dict, now: dict) -> tuple[int, str]:
    base = tmp_path / "release.json"
    base.write_text(json.dumps({"release": "v1.2", "metrics": baseline}))
    rules = tmp_path / "thresholds.yaml"
    rules.write_text("metrics:\n  accuracy/accuracy: {max_drop: 0.02}\n")
    return run_gate(now, base, rules, report=tmp_path / "gate.md")


def test_small_drop_passes_big_drop_fails(tmp_path: Path) -> None:
    """0.76 -> 0.75 with -0.02 allowed passes; 0.76 -> 0.73 fails with exit code 1."""
    assert _gate(tmp_path, {"accuracy/accuracy": 0.76}, {"accuracy/accuracy": 0.75})[0] == 0
    code, text = _gate(tmp_path, {"accuracy/accuracy": 0.76}, {"accuracy/accuracy": 0.73})
    assert code == 1 and "FAIL" in text


def test_missing_metric_fails() -> None:
    """A metric absent from the current run is "missing", never a silent pass."""
    rows = compare(
        {"accuracy/accuracy": 0.7, "ragas/faithfulness": 0.8}, {"accuracy/accuracy": 0.7}, RULES
    )
    assert {r.metric: r.status for r in rows} == {
        "accuracy/accuracy": "pass",
        "ragas/faithfulness": "missing",
    }


def test_report_lists_every_metric() -> None:
    """The table has one row per thresholded metric, with its status."""
    rows = compare(
        {"accuracy/accuracy": 0.7, "ragas/faithfulness": 0.8},
        {"accuracy/accuracy": 0.6, "ragas/faithfulness": 0.81},
        RULES,
    )
    text = render(rows)
    assert "| accuracy/accuracy | 0.7000 | 0.6000 | -0.1000 | -0.02 | **FAIL** |" in text
    assert "| ragas/faithfulness | 0.8000 | 0.8100 | +0.0100 | -0.03 | pass |" in text


def test_ci_subset_is_stratified() -> None:
    """100 unique qids from the frozen split, decision mix within 5 points of the full split."""
    ids = subset_ids()
    qids = [r["id"] for r in ids["qid"]]
    assert len(qids) == 100 == len(set(qids))
    manifest = json.loads((ROOT / "data/eval/MANIFEST.json").read_text(encoding="utf-8"))
    split = [
        json.loads(line) for line in (ROOT / "data/eval" / manifest["file"]).open(encoding="utf-8")
    ]
    gold = {r["id"]: r["final_decision"] for r in split}
    assert set(qids) <= set(gold)
    full = Counter(gold.values())
    sub = Counter(gold[q] for q in qids)
    for decision, n in full.items():
        assert abs(sub[decision] / 100 - n / len(split)) <= 0.05
    assert len(ids["agent_task"]) == 30 and len(ids["guardrail_case"]) == 30
