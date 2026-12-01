"""Tests for atlas.finetune.registry (Commit 46), with a temporary MLflow file store."""

import json
from pathlib import Path

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from atlas.finetune.registry import pick_best, register_adapter, resolve_adapter


def _fake_adapter(path: Path, eval_loss: float = 0.8) -> Path:
    """An adapter folder: adapter_config.json, a dummy weights file and atlas_meta.json."""
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text(json.dumps({"r": 16}), encoding="utf-8")
    (path / "adapter_model.safetensors").write_bytes(b"\0" * 128)
    meta = {"method": "lora", "lora": {"r": 16}, "trainable_pct": 0.4, "eval_loss": eval_loss}
    (path / "atlas_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return path


@pytest.fixture
def registry(mlflow_store: str) -> str:
    """Tracking and registry both on the temporary file store."""
    mlflow.set_tracking_uri(mlflow_store)
    mlflow.set_registry_uri(mlflow_store)
    return mlflow_store


def test_register_sets_alias(registry: str, tmp_path: Path) -> None:
    """Registering a folder creates version 1 with alias "candidate"."""
    version = register_adapter(_fake_adapter(tmp_path / "a"), name="atlas-lora")
    assert version == 1
    mv = MlflowClient().get_model_version_by_alias("atlas-lora", "candidate")
    assert int(mv.version) == 1  # the file store returns an int, other stores a str


def test_resolve_by_alias_downloads(registry: str, tmp_path: Path) -> None:
    """models:/atlas-lora@candidate resolves to a local folder with adapter_config.json."""
    register_adapter(_fake_adapter(tmp_path / "a"), name="atlas-lora")
    local = resolve_adapter("models:/atlas-lora@candidate", cache_dir=tmp_path / "cache")
    assert (Path(local) / "adapter_config.json").exists()


def test_pick_best_lowest_loss(tmp_path: Path) -> None:
    """Of three runs with eval_loss 0.9, 0.7, 0.8 the 0.7 one wins."""
    for name, loss in [("r1", 0.9), ("r2", 0.7), ("r3", 0.8)]:
        _fake_adapter(tmp_path / name, loss)
    assert pick_best(tmp_path).name == "r2"


def test_local_path_unchanged() -> None:
    """A plain path is returned as it is."""
    assert resolve_adapter("outputs/lora/base") == "outputs/lora/base"
