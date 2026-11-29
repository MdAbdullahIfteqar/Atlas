"""Shared pytest fixtures. pytest loads this file automatically for every test under tests/."""

from pathlib import Path

import pytest


@pytest.fixture
def mlflow_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Point MLflow at a throwaway file store in tmp_path, with W&B off; returns the URI."""
    uri = (tmp_path / "mlruns").as_uri()  # file:///C:/... on Windows
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")  # MLflow 3.18 needs it for file stores
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    return uri
