"""Throughput and latency benchmark: how fast is a backend at 1, 8, 32 parallel requests?

For each concurrency level it sends N requests from a thread pool (a fixed prompt set, reused
in a cycle) and measures:
    total_time_s         wall-clock time for all N requests
    requests_per_s       N / total_time_s
    output_tokens_per_s  generated tokens / total_time_s (the usual "tok/s" number)
    latency_p50_s/p95_s  per-request latency: median and 95th percentile (the slow tail)
    ttft_p50_s           median time to first token, only for backends that really stream

Each level is logged to MLflow with step=concurrency, so MLflow's charts plot speed against
concurrency, and all levels go to results/bench_<backend>.csv.

    atlas bench --config configs/ollama.yaml --concurrency 1,8,32 --requests 64
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import csv
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from atlas.config import AtlasConfig
from atlas.llm.base import ChatMessage, LLMClient
from atlas.llm.factory import get_llm
from atlas.tracking import log_artifact, log_metrics, start_run

# 20 short biomedical questions, one per line.
DEFAULT_PROMPTS = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "bench_prompts.txt"


@dataclass
class LevelResult:
    """Benchmark numbers for one concurrency level (one CSV row)."""

    backend: str
    concurrency: int
    requests: int
    total_time_s: float
    requests_per_s: float
    output_tokens_per_s: float
    latency_p50_s: float
    latency_p95_s: float
    ttft_p50_s: float | None  # None when the backend doesn't really stream
    adapter: str = "base"  # which served LoRA answered ("base" = no adapter)


def load_prompts(path: Path = DEFAULT_PROMPTS) -> list[str]:
    """Read one prompt per non-empty line."""
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def percentile(values: list[float], q: float) -> float:
    """The q-th percentile (0-100) with linear interpolation between the two nearest values."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    # Position of the percentile in the sorted list, e.g. p50 of 4 values -> index 1.5.
    pos = (len(ordered) - 1) * q / 100
    lower = int(pos)
    upper = min(lower + 1, len(ordered) - 1)
    weight = pos - lower  # how far between the two neighbours
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def streams_for_real(llm: LLMClient) -> bool:
    """True if the backend overrides stream(); the base version just wraps generate()."""
    return type(llm).stream is not LLMClient.stream


def _one_request(llm: LLMClient, prompt: str, stream: bool) -> tuple[float, int, float | None]:
    """Send one prompt; return (latency_s, output_tokens, ttft_s or None)."""
    messages = [ChatMessage("user", prompt)]
    start = time.perf_counter()
    if stream:
        ttft = None
        pieces = []
        for piece in llm.stream(messages):
            if ttft is None:  # first piece: time to first token
                ttft = time.perf_counter() - start
            pieces.append(piece)
        latency = time.perf_counter() - start
        # Streams don't report usage, so count words as an approximation of tokens.
        return latency, len("".join(pieces).split()), ttft

    result = llm.generate(messages)
    latency = time.perf_counter() - start
    # Prefer the backend's exact count; fall back to words if it doesn't report one.
    tokens = result.completion_tokens
    if tokens is None:
        tokens = len(result.text.split())
    return latency, tokens, None


def run_level(
    llm: LLMClient,
    prompts: list[str],
    concurrency: int,
    requests: int,
    backend: str,
    stream: bool | None = None,
) -> LevelResult:
    """Send `requests` prompts with `concurrency` threads and measure the level."""
    if stream is None:  # auto: stream when the backend supports it, to measure ttft
        stream = streams_for_real(llm)
    # Cycle through the prompts: request i uses prompt i mod len(prompts).
    batch = [prompts[i % len(prompts)] for i in range(requests)]

    start = time.perf_counter()
    # max_workers=concurrency: at most that many requests are in flight at once. The threads
    # mostly wait on the network (or sleep, for FakeLLM), so Python's GIL doesn't slow them.
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        outcomes = list(pool.map(lambda p: _one_request(llm, p, stream), batch))
    total = time.perf_counter() - start

    latencies = [o[0] for o in outcomes]
    tokens = sum(o[1] for o in outcomes)
    ttfts = [o[2] for o in outcomes if o[2] is not None]
    return LevelResult(
        backend=backend,
        concurrency=concurrency,
        requests=requests,
        total_time_s=total,
        requests_per_s=requests / total,
        output_tokens_per_s=tokens / total,
        latency_p50_s=percentile(latencies, 50),
        latency_p95_s=percentile(latencies, 95),
        ttft_p50_s=percentile(ttfts, 50) if ttfts else None,
    )


def write_csv(results: list[LevelResult], path: Path) -> None:
    """Write one row per level; columns are the LevelResult fields in order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:  # newline="": csv handles endings
        writer = csv.DictWriter(f, fieldnames=[fld.name for fld in fields(LevelResult)])
        writer.writeheader()
        writer.writerows(asdict(r) for r in results)


def run_benchmark(
    cfg: AtlasConfig,
    concurrency_levels: list[int],
    requests: int,
    out_dir: Path = Path("results"),
    prompts: list[str] | None = None,
    adapters: list[str] | None = None,
) -> list[LevelResult]:
    """Benchmark cfg's backend at each level (per adapter), log to MLflow, write the CSV.

    adapters: served LoRA names to compare, e.g. ["atlas-lora", "atlas-qlora", "base"];
    "base" means no adapter. None benchmarks cfg as it is.
    """
    prompts = prompts or load_prompts()
    backend = cfg.llm.backend
    results = []
    with start_run(cfg, run_name=f"bench-{backend}"):
        for adapter in adapters or [cfg.llm.adapter_name or "base"]:
            name = None if adapter == "base" else adapter
            llm = get_llm(cfg.llm.model_copy(update={"adapter_name": name}))
            for level in concurrency_levels:
                res = run_level(llm, prompts, level, requests, backend)
                res.adapter = adapter
                results.append(res)
                # The float fields are the measurements; step=concurrency is the x-axis of
                # MLflow's charts. Metric names carry the adapter so runs don't overwrite.
                metrics = {
                    f"{adapter}.{k}" if adapters else k: v
                    for k, v in asdict(res).items()
                    if isinstance(v, float)
                }
                log_metrics(metrics, step=level)
        csv_path = out_dir / f"bench_{backend}.csv"
        write_csv(results, csv_path)
        log_artifact(csv_path)  # a copy of the CSV is kept with the run
    return results
