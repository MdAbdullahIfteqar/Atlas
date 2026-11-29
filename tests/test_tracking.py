"""Tests for atlas.tracking (Commit 05): params, tags and metrics land in MLflow; git failure is ok.

No server needed: each test points MLflow at a file store inside pytest's temp folder.
"""

from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

from atlas import tracking
from atlas.config import load_config
from atlas.tracking import log_metrics, start_run

# configs/hello.yaml, found from this file so tests work from any working directory.
HELLO = Path(__file__).resolve().parents[1] / "configs" / "hello.yaml"


@pytest.fixture
def mlflow_uri(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Point MLflow at a throwaway file store and make sure W&B stays off."""
    # as_uri() gives file:///C:/... on Windows, which MLflow parses reliably.
    uri = (tmp_path / "mlruns").as_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    # MLflow 3.18 refuses file stores without this; setenv also lets monkeypatch undo it after.
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.delenv("WANDB_PROJECT", raising=False)   # raising=False: fine if it isn't set
    return uri


def test_run_logs_params_tags_and_metrics(mlflow_uri: str) -> None:
    """A run records the flattened config, the prompt tags and a logged metric."""
    with start_run(load_config(HELLO)) as run:
        log_metrics({"hello": 1.0})

    # Read the run back from the store, the way the MLflow UI would.
    data = MlflowClient(tracking_uri=mlflow_uri).get_run(run.info.run_id).data
    assert data.params["llm.backend"] == "fake"             # nested key flattened with a dot
    assert data.tags["prompt_id"] == "v001_baseline"
    assert len(data.tags["prompt_hash"]) == 12              # Prompt.hash is 12 hex characters
    assert data.metrics["hello"] == 1.0


def test_git_failure_tags_unknown(mlflow_uri: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """When git can't run, the run still works and git_commit is "unknown"."""

    def fail(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("git")                      # what you get when git isn't installed

    # Replace subprocess.run for this test only; monkeypatch puts the real one back afterwards.
    monkeypatch.setattr(tracking.subprocess, "run", fail)
    with start_run(load_config(HELLO)) as run:
        pass

    tags = MlflowClient(tracking_uri=mlflow_uri).get_run(run.info.run_id).data.tags
    assert tags["git_commit"] == "unknown"
    assert tags["git_dirty"] == "unknown"
