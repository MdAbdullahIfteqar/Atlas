"""Tests for the V2 variant (Commit 47): same settings as V0 apart from the adapter, adapter
params logged, and the leakage guard."""

import json
from pathlib import Path

import mlflow
import pytest
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from atlas.cli import app
from atlas.data import pubmedqa
from atlas.data.pubmedqa import freeze_eval, read_jsonl
from atlas.eval import report, variants
from atlas.eval.variants import load_variant
from atlas.finetune import data as ft_data
from atlas.finetune import registry
from atlas.llm import factory
from atlas.llm.fake import FakeLLM
from atlas.tracking import flatten

MINI = Path(__file__).resolve().parents[1] / "fixtures" / "pubmedqa_mini.jsonl"
runner = CliRunner()


def test_v2_differs_from_v0_only_by_adapter() -> None:
    """Everything that shapes generation is equal. Allowed differences: the adapter, the
    backend that can load it, that backend's name for the same base model, the variant, and
    the eval suites (closed-book V2 skips context metrics)."""
    v0, v2 = (flatten(load_variant(v).model_dump()) for v in ("v0", "v2"))
    diff = {k for k in v0.keys() | v2.keys() if v0.get(k) != v2.get(k)}
    backend_fields = {"llm.adapter", "llm.backend", "llm.model", "llm.base_url", "variant"}
    eval_fields = {"eval.suites", "eval.deepeval_metrics", "eval.ragas_metrics"}
    assert diff - eval_fields == backend_fields
    for key in ("llm.temperature", "llm.max_tokens", "prompt_id", "rag.enabled", "eval.seeds"):
        assert v0[key] == v2[key]


@pytest.fixture
def setup(tmp_path: Path, mlflow_store: str, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Mini frozen split, FakeLLM, a fake adapter folder and a matching clean data manifest."""
    freeze_eval(read_jsonl(MINI), eval_dir=tmp_path / "eval")
    monkeypatch.setattr(pubmedqa, "EVAL_DIR", tmp_path / "eval")
    monkeypatch.setattr(report, "REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(factory, "get_llm", lambda cfg: FakeLLM(responses=["Answer: yes"]))
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    meta = {"lora": {"r": 16, "target_modules": ["q_proj"]}, "trainable_pct": 0.4,
            "leakage_checked": True, "data_manifest_sha256": "abc"}  # fmt: skip
    (adapter / "atlas_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(registry, "resolve_adapter", lambda ref, cache_dir=None: str(adapter))
    monkeypatch.setattr(variants, "_adapter_version", lambda ref: "3")
    manifest = {"sha256": "abc", "leakage_checked": True}
    (tmp_path / "sft_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(ft_data, "PROCESSED_DIR", tmp_path)
    return tmp_path


ARGS = [
    "eval",
    "variant",
    "--variant",
    "v2",
    "--limit",
    "5",
    "--suites",
    "accuracy",
    "--seeds",
    "0",
]


def test_logs_adapter_params(setup: Path, mlflow_store: str) -> None:
    """The run records adapter_version and lora_r as params."""
    result = runner.invoke(app, ARGS)
    assert result.exit_code == 0, result.output
    params = (
        MlflowClient(tracking_uri=mlflow_store)
        .get_run(mlflow.last_active_run().info.run_id)
        .data.params
    )
    assert params["adapter_version"] == "3" and params["lora_r"] == "16"


def test_tampered_manifest_refused(setup: Path) -> None:
    """A manifest sha that doesn't match the adapter's makes the eval exit non-zero."""
    (setup / "sft_manifest.json").write_text(
        json.dumps({"sha256": "tampered", "leakage_checked": True}), encoding="utf-8"
    )
    result = runner.invoke(app, ARGS)
    assert result.exit_code != 0
    assert "leakage check" in result.output
