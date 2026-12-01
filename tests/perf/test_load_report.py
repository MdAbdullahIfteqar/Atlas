"""Tests for the load report and the autoscaling chart (Commit 84). Fixture CSVs, no cluster."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from atlas.perf.load_report import build_report, cost_per_1k, drain_verdict

ROOT = Path(__file__).resolve().parents[2]
CHART = ROOT / "deploy" / "helm" / "atlas"
HEADER = (
    "Type,Name,Request Count,Failure Count,Median Response Time,Average Response Time,"
    "Min Response Time,Max Response Time,Average Content Size,Requests/s,Failures/s,"
    "50%,66%,75%,80%,90%,95%,98%,99%,99.9%,99.99%,100%"
)


def _stats(path: Path, requests: int, failures: int, p50: int, p95: int, rps: float) -> None:
    """A minimal Locust *_stats.csv with one endpoint row and the Aggregated row."""
    row = (
        f"{requests},{failures},{p50},{p50},10,{p95 * 2},500,{rps},0,{p50},0,0,0,0,{p95},0,0,0,0,0"
    )
    path.write_text(f"{HEADER}\nPOST,/v1/ask,{row}\n,Aggregated,{row}\n", encoding="utf-8")


def test_three_levels(tmp_path: Path) -> None:
    """Three fixture levels -> three rows, p50 <= p95, the right req/s."""
    for users, (p50, p95, rps) in {
        10: (400, 900, 4.5),
        50: (800, 2100, 18.2),
        100: (1500, 4800, 25.0),
    }.items():
        _stats(tmp_path / f"u{users}_stats.csv", 1000, 5, p50, p95, rps)
    (tmp_path / "cache_u50.json").write_text(json.dumps({"hit": 150, "miss": 850}))
    out = tmp_path / "report.md"
    levels = build_report(tmp_path, {"gpu_nodes": 1, "gpu_hourly_usd": 2.0}, out)
    assert [lv.users for lv in levels] == [10, 50, 100]
    assert all(lv.p50_ms <= lv.p95_ms for lv in levels)
    assert [lv.rps for lv in levels] == [4.5, 18.2, 25.0]
    assert levels[1].cache_hit_rate == 0.15 and "| 50 | 800 | 2100 | 18.20 |" in out.read_text()


def test_cost_per_1k() -> None:
    """2 GPU x $2 + 3 CPU x $0.2 = $4.6/h; 18,000 requests/h -> $0.256 per 1k."""
    cost = {"gpu_nodes": 2, "gpu_hourly_usd": 2.0, "cpu_nodes": 3, "node_hourly_usd": 0.2}
    assert cost_per_1k(cost, 18_000) == pytest.approx(4.6 / 18, abs=1e-6)


def test_drain_verdict() -> None:
    """1.2% errors with a 2% threshold passes; 5% fails."""
    assert drain_verdict({"error_rate": 0.012, "threshold": 0.02}) == "passed"
    assert drain_verdict({"error_rate": 0.05, "threshold": 0.02}) == "failed"


def test_autoscaling_renders_three_hpas() -> None:
    """With autoscaling on: HPAs for api, embed, rerank at 70% CPU (helm if installed;
    otherwise the values that drive the template)."""
    values = yaml.safe_load((CHART / "values.yaml").read_text(encoding="utf-8"))["autoscaling"]
    assert values["targets"] == ["api", "embed", "rerank"] and values["cpuTargetPercent"] == 70
    helm = shutil.which("helm")
    if helm is None:
        pytest.skip("helm not installed: values checked, template not rendered")
    out = subprocess.run(
        [helm, "template", "atlas", str(CHART), "--set", "autoscaling.enabled=true"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    hpas = [d for d in yaml.safe_load_all(out) if d and d["kind"] == "HorizontalPodAutoscaler"]
    assert len(hpas) == 3
    for h in hpas:
        assert h["spec"]["metrics"][0]["resource"]["target"]["averageUtilization"] == 70
