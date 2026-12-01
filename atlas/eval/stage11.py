"""Stage 11 agent evaluation: the 30-task suite and the multi-hop comparison with the default.

    uv run atlas eval agent --compare-default

Writes eval/reports/stage11_agent.md and logs one MLflow run tagged variant=AGENT.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import contextlib
import logging
from pathlib import Path
from typing import Any

from atlas.eval.stage9 import GOLDEN, ROOT, load_config_or_variant

log = logging.getLogger(__name__)
TASKS = GOLDEN / "agent_tasks.jsonl"
DEFAULT_VARIANT = ROOT / "configs" / "default_variant.yaml"


def default_config_path() -> Path:
    """The Stage 8 default variant if it has been chosen, else configs/default.yaml."""
    return DEFAULT_VARIANT if DEFAULT_VARIANT.exists() else ROOT / "configs" / "default.yaml"


def run_agent_eval(
    config: Path, compare_default: bool = False, limit: int | None = None,
    mcp: bool = True, report_dir: Path | None = None,
) -> dict[str, float]:  # fmt: skip
    """Run the suite (and optionally the comparison); returns every metric."""
    import mlflow

    from atlas.eval.suites.agent_suite import AgentSuite, agent_runner, default_runner, write_report
    from atlas.jsonl import read_jsonl
    from atlas.tracking import log_metrics, start_run

    cfg = load_config_or_variant(config)
    tasks = read_jsonl(TASKS)[:limit]
    cost = float(cfg.agent.get("cost_per_1k_tokens", 0.0))
    with contextlib.ExitStack() as stack:
        manager = None
        if mcp:  # tool tasks need the notes and Slack servers; without them they fail
            try:
                from atlas.mcp_client.manager import MCPManager

                manager = stack.enter_context(
                    MCPManager.from_config(ROOT / "configs/mcp/servers.yaml")
                )
            except Exception as exc:
                log.warning("MCP servers unavailable, tool tasks will fail: %s", exc)
        metrics, rows = AgentSuite(agent_runner(cfg, manager), cost).evaluate(tasks)

    comparison: dict[str, float] | None = None
    if compare_default:
        multi = [t for t in tasks if t["type"] == "multi_hop"]
        default_cfg = load_config_or_variant(default_config_path())
        d_metrics, d_rows = AgentSuite(default_runner(default_cfg), cost).evaluate(multi)
        a_rows = [r for r in rows if r["type"] == "multi_hop"]

        def mean(rs: list[dict[str, Any]], key: str) -> float:
            return sum(float(r[key]) for r in rs) / max(len(rs), 1)

        comparison = {
            "agent": mean(a_rows, "success"), "default": mean(d_rows, "success"),
            "agent_calls": mean(a_rows, "llm_calls"), "default_calls": mean(d_rows, "llm_calls"),
            "agent_tokens": mean(a_rows, "tokens"), "default_tokens": mean(d_rows, "tokens"),
        }  # fmt: skip
        metrics["compare/multi_hop_agent"] = comparison["agent"]
        metrics["compare/multi_hop_default"] = comparison["default"]

    with start_run(cfg, run_name="agent"):
        mlflow.set_tags({"stage": "11", "variant": "AGENT"})
        log_metrics(metrics)
    write_report((report_dir or ROOT / "eval" / "reports") / "stage11_agent.md", metrics, rows,
                 comparison)  # fmt: skip
    return metrics
