"""Tests for the canary controller (Commit 92): fake metrics, fake router, SQLite state."""

import json
from pathlib import Path

import pytest

from atlas.eval.gate import run_gate
from atlas.release.canary import CanaryController, SqlStateStore

CFG = {
    "target": "adapter",
    "stable": "atlas-lora",
    "canary": "atlas-lora-v2",
    "traffic_steps": [5, 25, 50, 100],
    "step_duration_min": 30,
    "min_requests": 200,
    "max_wait_factor": 2,
    "guards": {
        "verifier_fail_rate_max_delta": 0.02,
        "guard_trigger_rate_max_delta": 0.02,
        "p95_latency_max_ratio": 1.2,
        "thumbs_down_rate_max_delta": 0.03,
        "error_rate_max": 0.01,
    },
}
HEALTHY = {
    "requests": 500,
    "verifier_fail_rate": 0.05,
    "guard_trigger_rate": 0.01,
    "p95_latency": 2.0,
    "thumbs_down_rate": 0.05,
    "error_rate": 0.001,
}


class FakeRouter:
    def __init__(self) -> None:
        self.weights: list[int] = []

    def set_weight(self, percent: int) -> None:
        self.weights.append(percent)


class Harness:
    """Controller with fakes; `canary_by_step` overrides the canary metrics per step."""

    def __init__(
        self,
        db: Path,
        canary_by_step: dict[int, dict[str, float]] | None = None,
        fail_at_call: int | None = None,
    ) -> None:
        self.router, self.alerts, self.promoted = FakeRouter(), [], 0
        self.calls, self.canary_by_step, self.fail_at_call = 0, canary_by_step or {}, fail_at_call
        self.store = SqlStateStore(f"sqlite:///{db.as_posix()}")

    def metrics(self, window_s: float) -> dict[str, dict[str, float]]:
        self.calls += 1
        if self.fail_at_call is not None and self.calls == self.fail_at_call:
            raise RuntimeError("controller crashed")
        step = len(self.router.weights) - 1
        return {"stable": HEALTHY, "canary": {**HEALTHY, **self.canary_by_step.get(step, {})}}

    def controller(self) -> CanaryController:
        def promote() -> None:
            self.promoted += 1

        return CanaryController(
            CFG,
            self.router,
            self.metrics,
            self.alerts.append,
            promote,
            self.store,
            sleep=lambda s: None,
            poll_s=600,
        )


def test_healthy_canary_is_promoted(tmp_path: Path) -> None:
    """Healthy at every step: 5 -> 25 -> 50 -> 100, then promote once."""
    h = Harness(tmp_path / "c.db")
    state = h.controller().run()
    assert h.router.weights == [5, 25, 50, 100] and h.promoted == 1
    assert state.status == "promoted" and h.alerts == []


def test_regression_rolls_back(tmp_path: Path) -> None:
    """At 25% the verifier fail rate is +0.05 over stable -> weight 0, rolled back, alert."""
    h = Harness(tmp_path / "c.db", {1: {"verifier_fail_rate": 0.10}})
    state = h.controller().run()
    assert h.router.weights == [5, 25, 0] and state.status == "rolled_back"
    assert "verifier_fail_rate" in state.reason and len(h.alerts) == 1 and h.promoted == 0


def test_too_little_traffic_waits_then_rolls_back(tmp_path: Path) -> None:
    """Under min_requests: the step is extended (no decision), then rolled back."""
    h = Harness(tmp_path / "c.db", {0: {"requests": 50}})
    state = h.controller().run()
    assert h.calls == 4  # judged at 30, 40, 50, 60 minutes (2 x step), never on too little data
    assert state.status == "rolled_back" and state.reason == "insufficient_traffic"


def test_restart_resumes_at_the_same_step(tmp_path: Path) -> None:
    """The controller crashes during step 2; a new one on the same store resumes at step 2."""
    db = tmp_path / "c.db"
    first = Harness(db, fail_at_call=2)
    with pytest.raises(RuntimeError):
        first.controller().run()
    assert first.store.load("default").step_index == 1
    second = Harness(db)
    state = second.controller().run()
    assert second.router.weights == [25, 50, 100] and state.status == "promoted"


def test_bad_prompt_is_blocked_by_the_gate(tmp_path: Path) -> None:
    """The CI half of the demo: a prompt that drops accuracy by 0.1 fails the eval gate."""
    base = tmp_path / "release.json"
    base.write_text(json.dumps({"release": "v1.3", "metrics": {"accuracy/accuracy": 0.76}}))
    rules = tmp_path / "t.yaml"
    rules.write_text("metrics:\n  accuracy/accuracy: {max_drop: 0.02}\n")
    code, text = run_gate({"accuracy/accuracy": 0.66}, base, rules, report=None)
    assert code == 1 and "FAIL" in text
