"""Tests for multi-LoRA serving (Commit 54): resolve CLI, adapter names, per-adapter bench."""

import json
from pathlib import Path

import httpx
import pytest
import respx
from typer.testing import CliRunner

from atlas.bench.throughput import run_benchmark
from atlas.cli import app
from atlas.config import AtlasConfig, LLMConfig
from atlas.finetune import registry
from atlas.llm.base import ChatMessage
from atlas.llm.factory import get_llm

URL = "http://localhost:8000/v1/chat/completions"
REPLY = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}


def test_resolve_prints_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """`atlas finetune resolve models:/...` prints the local folder."""
    monkeypatch.setattr(registry, "resolve_adapter", lambda ref, cache_dir=None: "/cache/lora")
    result = CliRunner().invoke(app, ["finetune", "resolve", "models:/atlas-lora@champion"])
    assert result.exit_code == 0 and "/cache/lora" in result.output


@respx.mock
def test_adapter_name_selects_model() -> None:
    """llm.adapter_name is sent as the model; without it the base model id is sent."""
    route = respx.post(URL).mock(return_value=httpx.Response(200, json=REPLY))
    ping = [ChatMessage("user", "ping")]
    get_llm(LLMConfig(backend="vllm", model="base-id", adapter_name="atlas-qlora")).generate(ping)
    assert json.loads(route.calls.last.request.content)["model"] == "atlas-qlora"
    get_llm(LLMConfig(backend="vllm", model="base-id")).generate(ping)
    assert json.loads(route.calls.last.request.content)["model"] == "base-id"


def test_bench_rows_per_adapter(tmp_path: Path, mlflow_store: str) -> None:
    """Two adapters x two concurrency levels -> four rows, labelled by adapter."""
    cfg = AtlasConfig(
        experiment_name="bench-test",
        llm=LLMConfig(backend="fake", model="fake"),
        prompt_id="v001_baseline",
    )
    rows = run_benchmark(cfg, [1, 2], requests=2, out_dir=tmp_path, adapters=["a", "b"])
    assert [(r.adapter, r.concurrency) for r in rows] == [("a", 1), ("a", 2), ("b", 1), ("b", 2)]
    assert (tmp_path / "bench_fake.csv").read_text(encoding="utf-8").count("\n") == 5


@pytest.mark.gpu
@pytest.mark.integration
def test_live_server_lists_and_answers() -> None:
    """The running multi-LoRA server lists the base and both adapters, and each answers."""
    models = httpx.get("http://localhost:8000/v1/models", timeout=10).json()["data"]
    ids = {m["id"] for m in models}
    assert {"atlas-lora", "atlas-qlora"} <= ids and len(ids) >= 3
    base = next(iter(ids - {"atlas-lora", "atlas-qlora"}))
    for name in ("atlas-lora", "atlas-qlora"):
        llm = get_llm(LLMConfig(backend="vllm", model=base, adapter_name=name))
        assert llm.generate([ChatMessage("user", "Say hello.")]).text.strip()
