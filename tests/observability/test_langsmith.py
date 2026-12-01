"""Tests for atlas.observability.langsmith (Commit 40): no network, LangSmith client mocked."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from atlas.jsonl import read_jsonl
from atlas.observability.langsmith import (
    clear_env_cache,
    enable_tracing,
    exact_decision,
    sync_dataset,
)

MINI = Path(__file__).resolve().parents[1] / "fixtures" / "pubmedqa_mini.jsonl"


def _mini_rows() -> list[dict]:
    """The 5-row fixture in the frozen split's normalized shape."""
    from atlas.data.pubmedqa import normalize

    return [normalize(r) for r in read_jsonl(MINI)]


class FakeClient:
    """In-memory stand-in for langsmith.Client: datasets and their examples."""

    def __init__(self) -> None:
        self.datasets: dict[str, list[dict]] = {}

    def has_dataset(self, dataset_name: str) -> bool:
        return dataset_name in self.datasets

    def create_dataset(self, name: str, description: str = "") -> None:
        self.datasets[name] = []

    def list_examples(self, dataset_name: str) -> list:
        return [SimpleNamespace(metadata=e["metadata"]) for e in self.datasets[dataset_name]]

    def create_examples(self, dataset_name: str, examples: list[dict]) -> None:
        self.datasets[dataset_name].extend(examples)


def test_no_key_leaves_tracing_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without LANGSMITH_API_KEY: returns False, sets nothing, doesn't raise."""
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    assert enable_tracing("atlas") is False
    assert "LANGSMITH_TRACING" not in os.environ


def test_key_turns_tracing_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a (fake) key, the tracing and project variables are set."""
    monkeypatch.setenv("LANGSMITH_API_KEY", "fake-key")
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)
    try:
        assert enable_tracing("atlas-test") is True
        assert os.environ["LANGSMITH_TRACING"] == "true"
        assert os.environ["LANGSMITH_PROJECT"] == "atlas-test"
    finally:
        # Turn tracing off again for later tests (monkeypatch restores the variables after
        # this function returns; the cache must not remember the fake key's "on" state).
        monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
        monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
        clear_env_cache()


def test_sync_is_idempotent() -> None:
    """First sync creates 5 examples; the second creates none (same qids)."""
    client = FakeClient()
    assert sync_dataset("t", client=client, rows=_mini_rows()) == 5
    assert sync_dataset("t", client=client, rows=_mini_rows()) == 0
    assert len(client.datasets["t"]) == 5


def test_exact_decision_evaluator() -> None:
    """The decision parsed from the answer is compared with the gold one."""
    assert exact_decision({"answer": "Answer: yes"}, {"decision": "yes"})["score"] == 1
    assert exact_decision({"answer": "Answer: no"}, {"decision": "yes"})["score"] == 0


@pytest.mark.network
@pytest.mark.skipif(not os.environ.get("LANGSMITH_API_KEY"), reason="no LANGSMITH_API_KEY")
def test_real_dataset_round_trip() -> None:
    """With a real key: sync the 5 fixture rows into a fresh dataset, list them back."""
    import uuid

    from langsmith import Client

    client, name = Client(), f"atlas-test-{uuid.uuid4().hex[:8]}"
    try:
        sync_dataset(name, client=client, rows=_mini_rows())
        assert len(list(client.list_examples(dataset_name=name))) == 5
    finally:
        client.delete_dataset(dataset_name=name)
