"""Tests for atlas.cli (Commit 06): `atlas run` end to end against a temporary MLflow store."""

import re
from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from atlas.cli import app

# configs/hello.yaml, found from this file so tests work from any working directory.
HELLO = Path(__file__).resolve().parents[1] / "configs" / "hello.yaml"

# CliRunner calls the app in-process and captures its output and exit code (no subprocess).
runner = CliRunner()


@pytest.fixture
def mlflow_uri(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Point MLflow at a throwaway file store and make sure W&B stays off."""
    uri = (tmp_path / "mlruns").as_uri()  # file:///C:/... on Windows
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")  # MLflow 3.18 needs it for file stores
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    return uri


def _run_hello() -> str:
    """Run `atlas run --config hello.yaml --set seed=3`, check it succeeded, return the run id."""
    result = runner.invoke(app, ["run", "--config", str(HELLO), "--set", "seed=3"])
    assert result.exit_code == 0, result.output  # on failure, show what the command printed
    # An MLflow run id is 32 lowercase hex characters; \b keeps it from matching a longer string.
    match = re.search(r"\b[0-9a-f]{32}\b", result.output)
    assert match, f"no run id in output: {result.output!r}"
    return match.group(0)


def test_run_prints_run_id(mlflow_uri: str) -> None:
    """`atlas run` exits 0 and prints a 32-hex run id (both checked inside _run_hello)."""
    _run_hello()


def test_run_logs_metric_and_override(mlflow_uri: str) -> None:
    """The printed run has metric hello == 1.0 and param seed == "3" from --set."""
    data = MlflowClient(tracking_uri=mlflow_uri).get_run(_run_hello()).data
    assert data.metrics["hello"] == 1.0
    assert data.params["seed"] == "3"  # the override took effect; MLflow stores params as text


def test_missing_config_fails_readably(mlflow_uri: str, tmp_path: Path) -> None:
    """A config path that doesn't exist gives a non-zero exit and says so."""
    missing = tmp_path / "nope.yaml"
    result = runner.invoke(app, ["run", "--config", str(missing)])
    assert result.exit_code != 0
    # Typer's own check (exists=True) prints "... does not exist." for the --config option.
    assert "does not exist" in result.output
