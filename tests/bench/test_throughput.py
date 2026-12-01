"""Tests for atlas.bench.throughput (Commit 12), with FakeLLM sleeping 50 ms per request."""

import csv
from pathlib import Path

from atlas.bench.throughput import load_prompts, run_benchmark, run_level
from atlas.config import AtlasConfig, LLMConfig
from atlas.llm.fake import FakeLLM

DELAY = 0.05  # seconds FakeLLM waits per request
COLUMNS = [
    "backend",
    "concurrency",
    "requests",
    "total_time_s",
    "requests_per_s",
    "output_tokens_per_s",
    "latency_p50_s",
    "latency_p95_s",
]


def _fake_cfg() -> AtlasConfig:
    """A config whose backend is FakeLLM with the 50 ms delay (passed through llm.extra)."""
    return AtlasConfig(
        experiment_name="bench-test",
        llm=LLMConfig(backend="fake", model="fake", extra={"delay_s": DELAY}),
        prompt_id="v001_baseline",
    )


def test_requests_really_run_in_parallel() -> None:
    """16 requests with 8 threads take ~2 x 50 ms, far less than 16 x 50 ms one after another."""
    res = run_level(FakeLLM(delay_s=DELAY), load_prompts(), concurrency=8, requests=16, backend="f")
    assert res.total_time_s < 16 * DELAY * 0.6  # < 0.48 s; sequential would be 0.8 s


def test_csv_has_one_row_per_level(tmp_path: Path, mlflow_store: str) -> None:
    """The CSV starts with the expected columns and holds one row per concurrency level."""
    run_benchmark(_fake_cfg(), [1, 4], requests=4, out_dir=tmp_path)
    with (tmp_path / "bench_fake.csv").open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert reader.fieldnames[: len(COLUMNS)] == COLUMNS  # ttft_p50_s follows as an extra column
    assert [int(r["concurrency"]) for r in rows] == [1, 4]


def test_p95_not_below_p50(tmp_path: Path, mlflow_store: str) -> None:
    """The 95th-percentile latency is never smaller than the median."""
    results = run_benchmark(_fake_cfg(), [1, 2, 4], requests=8, out_dir=tmp_path)
    assert all(r.latency_p95_s >= r.latency_p50_s for r in results)
