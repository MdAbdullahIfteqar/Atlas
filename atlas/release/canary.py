"""Canary controller: step traffic to a new version, compare live metrics, promote or roll back.

    controller = CanaryController(cfg, router, metrics, alert, promote, SqlStateStore(url))
    controller.run()          # blocks until promoted or rolled back (resumes after a restart)

For each traffic step (5 -> 25 -> 50 -> 100 %):
    1. router.set_weight(percent)                      the gateway or prompt A/B admin endpoint
    2. wait step_duration_min, extended (up to max_wait_factor x) until the canary has served
       min_requests - never judge a step on too little data; still too little -> roll back
       with reason "insufficient_traffic"
    3. metrics(window) -> {"stable": {...}, "canary": {...}} and check every guard
    4. any guard fails -> weight 0, state rolled_back, alert (Slack #atlas-approvals);
       otherwise the next step. After 100 %: promote() (MLflow alias "champion" for an
       adapter, status released for a prompt), state promoted.
State (step, status, reason, history) is saved after every change in a SQL table, so a
controller restarted mid-rollout continues at the same step.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

CANARY_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "release" / "canary.yaml"


@dataclass
class CanaryState:
    """Where a rollout is."""

    rollout_id: str
    step_index: int = 0
    status: str = "running"  # running | promoted | rolled_back | aborted
    reason: str = ""
    weight: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)


def load_canary_config(path: Path = CANARY_CONFIG) -> dict[str, Any]:
    """configs/release/canary.yaml."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def check_guards(
    guards: dict[str, float], stable: dict[str, float], canary: dict[str, float]
) -> list[str]:
    """Failed guards as readable reasons ([] = healthy)."""
    failed = []
    for metric in ("verifier_fail_rate", "guard_trigger_rate", "thumbs_down_rate"):
        limit = guards.get(f"{metric}_max_delta")
        if limit is not None:
            delta = canary.get(metric, 0.0) - stable.get(metric, 0.0)
            if delta > limit:
                failed.append(f"{metric} +{delta:.3f} > +{limit}")
    ratio_limit = guards.get("p95_latency_max_ratio")
    if ratio_limit and stable.get("p95_latency"):
        ratio = canary.get("p95_latency", 0.0) / stable["p95_latency"]
        if ratio > ratio_limit:
            failed.append(f"p95_latency x{ratio:.2f} > x{ratio_limit}")
    if "error_rate_max" in guards and canary.get("error_rate", 0.0) > guards["error_rate_max"]:
        failed.append(f"error_rate {canary['error_rate']:.3f} > {guards['error_rate_max']}")
    return failed


class SqlStateStore:
    """Rollout state in one SQL table (Postgres in production, SQLite in tests)."""

    def __init__(self, url: str) -> None:
        from sqlalchemy import Column, MetaData, String, Table, Text, create_engine

        self.engine = create_engine(url)
        meta = MetaData()
        self.table = Table(
            "canary_state",
            meta,
            Column("rollout_id", String(100), primary_key=True),
            Column("state", Text, nullable=False),
        )
        meta.create_all(self.engine)

    def load(self, rollout_id: str) -> CanaryState | None:
        """The saved state, or None for a new rollout."""
        with self.engine.connect() as conn:
            row = conn.execute(
                self.table.select().where(self.table.c.rollout_id == rollout_id)
            ).first()
        return CanaryState(**json.loads(row.state)) if row else None

    def save(self, state: CanaryState) -> None:
        """Insert or replace."""
        with self.engine.begin() as conn:
            conn.execute(self.table.delete().where(self.table.c.rollout_id == state.rollout_id))
            conn.execute(
                self.table.insert().values(
                    rollout_id=state.rollout_id, state=json.dumps(asdict(state))
                )
            )


class CanaryController:
    """Drives one rollout. All side effects are injected, so tests run it with fakes."""

    def __init__(
        self,
        cfg: dict[str, Any],
        router: Any,
        metrics: Callable[[float], dict],
        alert: Callable[[str], Any],
        promote: Callable[[], Any],
        store: Any,
        rollout_id: str = "default",
        sleep: Callable[[float], None] = time.sleep,
        poll_s: float = 60.0,
    ) -> None:
        self.cfg, self.router, self.metrics, self.alert = cfg, router, metrics, alert
        self.promote, self.store, self.sleep, self.poll_s = promote, store, sleep, poll_s
        self.state = store.load(rollout_id) or CanaryState(rollout_id)
        self.store.save(self.state)

    def _set(self, **changes: Any) -> None:
        for k, v in changes.items():
            setattr(self.state, k, v)
        self.store.save(self.state)

    def _rollback(self, reason: str) -> CanaryState:
        self.router.set_weight(0)
        self._set(status="rolled_back", reason=reason, weight=0)
        self.alert(
            f"Canary {self.cfg['canary']} rolled back at step {self.state.step_index + 1} "
            f"({self.cfg['traffic_steps'][self.state.step_index]}%): {reason}. "
            f"Stable {self.cfg['stable']} serves 100%."
        )
        return self.state

    def _wait_for_traffic(self) -> dict[str, Any] | None:
        """Metrics once the step has run long enough with enough canary requests, else None."""
        duration = float(self.cfg["step_duration_min"]) * 60
        max_wait = duration * float(self.cfg.get("max_wait_factor", 2))
        waited = 0.0
        while True:
            step = min(self.poll_s, max(duration - waited, self.poll_s))
            self.sleep(step)
            waited += step
            if waited < duration:
                continue
            snapshot = self.metrics(waited)
            if snapshot["canary"].get("requests", 0) >= self.cfg["min_requests"]:
                return snapshot
            if waited >= max_wait:
                return None  # still too little data: don't decide on it

    def step(self) -> bool:
        """Run the current step; True to continue, False when the rollout ended."""
        steps = self.cfg["traffic_steps"]
        percent = steps[self.state.step_index]
        self.router.set_weight(percent)
        self._set(weight=percent)
        snapshot = self._wait_for_traffic()
        if snapshot is None:
            self._rollback("insufficient_traffic")
            return False
        failed = check_guards(self.cfg["guards"], snapshot["stable"], snapshot["canary"])
        self.state.history.append(
            {
                "step": self.state.step_index,
                "weight": percent,
                "failed": failed,
                "canary": snapshot["canary"],
            }
        )
        if failed:
            self._rollback("; ".join(failed))
            return False
        if self.state.step_index + 1 >= len(steps):
            self.promote()
            self._set(status="promoted", reason="all steps healthy")
            return False
        self._set(step_index=self.state.step_index + 1)
        return True

    def run(self) -> CanaryState:
        """Until promoted or rolled back (a finished rollout returns at once)."""
        while self.state.status == "running" and self.step():
            pass
        return self.state

    def abort(self, reason: str = "aborted by operator") -> CanaryState:
        """Stop now: canary weight 0."""
        self.router.set_weight(0)
        self._set(status="aborted", reason=reason, weight=0)
        return self.state


class HttpRouter:
    """Sets the canary weight through an Atlas admin endpoint (gateway or API)."""

    def __init__(
        self, url: str, payload: dict[str, Any], admin_key: str, weight_field: str = "weight"
    ) -> None:
        self.url, self.payload, self.key, self.field = url, payload, admin_key, weight_field

    def set_weight(self, percent: int) -> None:
        """POST {..., weight: percent/100}."""
        import httpx

        httpx.post(
            self.url,
            json={**self.payload, self.field: percent / 100},
            headers={"X-API-Key": self.key},
            timeout=10,
        ).raise_for_status()


def prometheus_metrics(base_url: str, queries: dict[str, str]) -> Callable[[float], dict]:
    """metrics(window_s) -> {"stable": {...}, "canary": {...}} from Prometheus."""
    import httpx

    def query(expr: str) -> float:
        resp = httpx.get(f"{base_url}/api/v1/query", params={"query": expr}, timeout=10)
        result = resp.json()["data"]["result"]
        return float(result[0]["value"][1]) if result else 0.0

    def metrics(window_s: float) -> dict[str, dict[str, float]]:
        window = f"{max(int(window_s), 60)}s"
        return {
            v: {
                name: query(q.replace("{version}", v).replace("{window}", window))
                for name, q in queries.items()
            }
            for v in ("stable", "canary")
        }

    return metrics


def slack_alert(channel: str) -> Callable[[str], Any]:
    """Post alerts through the Slack MCP server; the policy lets #atlas-approvals through."""

    def alert(text: str) -> None:
        from atlas.mcp_client.manager import MCPManager
        from atlas.safety.approval import PolicyApprove

        args = {"channel": channel, "text": f":rotating_light: {text}"}
        if not PolicyApprove.from_file().request("atlas-slack__post_message", args):
            raise PermissionError(f"policy does not allow alerts to {channel}")
        with MCPManager.from_config("configs/mcp/servers.yaml") as mcp:
            mcp.call("atlas-slack__post_message", args)

    return alert


def promoter(cfg: dict[str, Any]) -> Callable[[], None]:
    """Promotion: adapter -> MLflow alias "champion"; prompt -> status released."""

    def promote() -> None:
        if cfg["target"] == "prompt":
            from atlas.prompts import release

            release(cfg["canary"], cfg["gate_run_id"])
            return
        from mlflow.tracking import MlflowClient

        client = MlflowClient()
        name = cfg.get("registered_model", "atlas-adapter")
        versions = client.search_model_versions(f"name='{name}'")
        match = [v for v in versions if v.tags.get("adapter_name") == cfg["canary"]] or versions
        client.set_registered_model_alias(name, "champion", match[0].version)

    return promote
