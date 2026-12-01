"""Shared pytest fixtures. pytest loads this file automatically for every test under tests/."""

import os
from pathlib import Path

import pytest

# DeepEval 2.9's telemetry (sentry) crashes on import with sentry-sdk 3.x; opting out of
# telemetry skips that code path, and keeps test runs from sending usage data.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")


@pytest.fixture
def mlflow_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Point MLflow at a throwaway file store in tmp_path, with W&B off; returns the URI."""
    uri = (tmp_path / "mlruns").as_uri()  # file:///C:/... on Windows
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")  # MLflow 3.18 needs it for file stores
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    return uri


@pytest.fixture(autouse=True)
def _audit_to_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Audit lines from tests go to tmp_path, never to the repo's data/audit/."""
    monkeypatch.setenv("ATLAS_AUDIT_PATH", str(tmp_path / "audit" / "mcp.jsonl"))


@pytest.fixture(autouse=True)
def _no_production_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    """API tests never write production samples into the repo's data/ folder."""
    monkeypatch.setenv("FEEDBACK_SAMPLE_RATE", "0")
