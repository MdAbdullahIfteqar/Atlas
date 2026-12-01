"""Tests for drift, production sampling and the dashboard (Commit 90). Synthetic data."""

import json
from pathlib import Path

import numpy as np
import pytest

from atlas.observability.drift import decision_l1, embedding_drift
from atlas.observability.feedback import ProductionSampler, sampled

ROOT = Path(__file__).resolve().parents[2]


def test_embedding_drift() -> None:
    """Same questions -> ~0; a shifted cluster -> clearly larger."""
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(200, 16)) + np.eye(16)[0] * 3
    assert embedding_drift(ref, ref) == pytest.approx(0.0, abs=1e-9)
    shifted = rng.normal(size=(200, 16)) + np.eye(16)[5] * 3
    assert embedding_drift(shifted, ref) > 0.5


def test_decision_l1() -> None:
    """50/30/20 vs 50/30/20 -> 0; 20/30/50 -> 0.6."""
    base = {"yes": 0.5, "no": 0.3, "maybe": 0.2}
    assert decision_l1(base, base) == 0.0
    assert decision_l1({"yes": 0.2, "no": 0.3, "maybe": 0.5}, base) == pytest.approx(0.6)


def test_sampling_rate_is_deterministic() -> None:
    """2% of 10,000 request ids: 150-250 picked, the same ones every time."""
    picked = [i for i in range(10_000) if sampled(f"req-{i}", 0.02)]
    assert 150 <= len(picked) <= 250
    assert picked == [i for i in range(10_000) if sampled(f"req-{i}", 0.02)]


def test_sample_is_redacted(tmp_path: Path) -> None:
    """A sampled record never contains the email address from the question."""
    sampler = ProductionSampler(rate=1.0, path=tmp_path / "sample.jsonl")
    rec = sampler.maybe_record(
        "r1",
        "Email me at jane.doe@example.com about metformin",
        {"answer": "See jane.doe@example.com", "decision": "yes"},
    )
    stored = (tmp_path / "sample.jsonl").read_text(encoding="utf-8")
    assert rec is not None and "jane.doe@example.com" not in stored
    assert "metformin" in json.loads(stored)["question"]


def test_dashboard_panels() -> None:
    """Valid JSON, at least 10 panels, each titled and querying an atlas_ metric."""
    dash = json.loads((ROOT / "deploy/grafana/atlas-dashboard.json").read_text(encoding="utf-8"))
    panels = dash["panels"]
    assert len(panels) >= 10
    for p in panels:
        assert p["title"].strip()
        assert any("atlas_" in t["expr"] for t in p["targets"]), p["title"]
    chart_copy = ROOT / "deploy/helm/atlas/dashboards/atlas-dashboard.json"
    assert json.loads(chart_copy.read_text(encoding="utf-8")) == dash  # the chart ships the same
