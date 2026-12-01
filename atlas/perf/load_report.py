"""Load-test report: Locust CSVs + cost config + the node-drain result -> stage12_load.md.

    uv run atlas report load --dir results/load --cost configs/cost.yaml

Inputs in --dir:
    u<users>_stats.csv     Locust's --csv output per level (the "Aggregated" row is used)
    cache_u<users>.json    optional {"hit": n, "miss": n} snapshot of atlas_cache_lookups_total
    drain.json             optional {"error_rate": 0.012, "threshold": 0.02, "requests": n}
Cost per 1,000 queries = cluster cost per hour / (requests per hour / 1000), where cluster
cost = gpu_nodes x gpu_hourly_usd + cpu_nodes x node_hourly_usd.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Level:
    """One load level's numbers."""

    users: int
    requests: int
    p50_ms: float
    p95_ms: float
    rps: float
    error_rate: float
    cache_hit_rate: float | None = None


def _num(value: str) -> float:
    """A Locust CSV number; "N/A" (no requests finished) counts as 0."""
    return 0.0 if value in ("", "N/A") else float(value)


def read_level(stats_csv: Path) -> Level:
    """Parse the Aggregated row of a Locust *_stats.csv."""
    users = int(re.search(r"u(\d+)", stats_csv.name).group(1))  # type: ignore[union-attr]
    with stats_csv.open(encoding="utf-8") as f:
        rows = {r["Name"]: r for r in csv.DictReader(f)}
    agg = rows["Aggregated"]
    requests = int(agg["Request Count"])
    failures = int(agg["Failure Count"])
    level = Level(
        users,
        requests,
        _num(agg["50%"]),
        _num(agg["95%"]),
        _num(agg["Requests/s"]),
        failures / requests if requests else 0.0,
    )
    cache = stats_csv.with_name(f"cache_u{users}.json")
    if cache.exists():
        c = json.loads(cache.read_text(encoding="utf-8"))
        total = c.get("hit", 0) + c.get("miss", 0)
        level.cache_hit_rate = c.get("hit", 0) / total if total else None
    return level


def cluster_cost_per_hour(cost: dict[str, Any]) -> float:
    """USD per hour for the whole cluster."""
    return cost.get("gpu_nodes", 0) * cost.get("gpu_hourly_usd", 0.0) + cost.get(
        "cpu_nodes", 0
    ) * cost.get("node_hourly_usd", 0.0)


def cost_per_1k(cost: dict[str, Any], requests_per_hour: float) -> float:
    """USD per 1,000 queries at a given throughput."""
    if requests_per_hour <= 0:
        return float("inf")
    return cluster_cost_per_hour(cost) / (requests_per_hour / 1000)


def drain_verdict(drain: dict[str, Any]) -> str:
    """'passed' when the error rate during the node drain stayed within the threshold."""
    return "passed" if drain["error_rate"] <= drain.get("threshold", 0.02) else "failed"


def drain_error_rate(history_csv: Path, start: float, end: float) -> dict[str, Any]:
    """Error rate between two Unix timestamps from Locust's *_stats_history.csv (cumulative)."""
    with history_csv.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["Name"] == "Aggregated"]
    inside = [r for r in rows if start <= float(r["Timestamp"]) <= end]
    if len(inside) < 2:
        return {"error_rate": 0.0, "requests": 0}
    first, last = inside[0], inside[-1]
    requests = int(last["Total Request Count"]) - int(first["Total Request Count"])
    failures = int(last["Total Failure Count"]) - int(first["Total Failure Count"])
    return {"error_rate": failures / requests if requests else 0.0, "requests": requests}


def build_report(directory: Path, cost: dict[str, Any], out: Path) -> list[Level]:
    """Write the markdown report; returns the levels."""
    levels = sorted((read_level(p) for p in directory.glob("u*_stats.csv")), key=lambda x: x.users)
    lines = [
        "# Stage 12: load test and node-drain drill",
        "",
        "| users | p50 (ms) | p95 (ms) | req/s | errors | cache hit | $ per 1k queries |",
        "|---|---|---|---|---|---|---|",
    ]
    for lv in levels:
        hit = f"{lv.cache_hit_rate:.1%}" if lv.cache_hit_rate is not None else "–"
        if lv.requests == 0:  # saturated: nothing finished inside the run window
            lines.append(f"| {lv.users} | – | – | 0.00 | – | {hit} | – (no request completed) |")
            continue
        lines.append(
            f"| {lv.users} | {lv.p50_ms:.0f} | {lv.p95_ms:.0f} | {lv.rps:.2f} | "
            f"{lv.error_rate:.2%} | {hit} | {cost_per_1k(cost, lv.rps * 3600):.3f} |"
        )
    lines += [
        "",
        f"Cluster cost: ${cluster_cost_per_hour(cost):.2f}/h "
        f"({cost.get('gpu_nodes', 0)} GPU x ${cost.get('gpu_hourly_usd', 0)}/h + "
        f"{cost.get('cpu_nodes', 0)} CPU x ${cost.get('node_hourly_usd', 0)}/h).",
    ]
    drain_path = directory / "drain.json"
    if drain_path.exists():
        drain = json.loads(drain_path.read_text(encoding="utf-8"))
        lines += [
            "",
            "## Node drain",
            "",
            f"Error rate during the drain: {drain['error_rate']:.2%} over "
            f"{drain.get('requests', '?')} requests (threshold "
            f"{drain.get('threshold', 0.02):.0%}): **{drain_verdict(drain)}**.",
        ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return levels


def load_cost(path: Path) -> dict[str, Any]:
    """The cost config YAML."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))
