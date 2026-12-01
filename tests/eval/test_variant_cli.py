"""Tests for the variant registry and `atlas eval variant` (Commit 42), with FakeLLM."""

from pathlib import Path

import mlflow
import pytest
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from atlas.cli import app
from atlas.data import pubmedqa
from atlas.data.pubmedqa import freeze_eval, read_jsonl
from atlas.eval.variants import load_variant
from atlas.llm import factory
from atlas.llm.fake import FakeLLM

MINI = Path(__file__).resolve().parents[1] / "fixtures" / "pubmedqa_mini.jsonl"
runner = CliRunner()


@pytest.fixture
def fake_setup(tmp_path: Path, mlflow_store: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """Mini fixture as the frozen split, FakeLLM that always says yes, a temp MLflow store."""
    freeze_eval(read_jsonl(MINI), eval_dir=tmp_path / "eval")
    monkeypatch.setattr(pubmedqa, "EVAL_DIR", tmp_path / "eval")
    monkeypatch.setattr(factory, "get_llm", lambda cfg: FakeLLM(responses=["Answer: yes"]))
    from atlas.eval import report

    monkeypatch.setattr(report, "REPORT_DIR", tmp_path / "reports")  # keep reports out of the repo
    monkeypatch.chdir(tmp_path)
    return mlflow_store


def test_variant_yamls_validate() -> None:
    """v0 and v1 load; v1 pulls its retrieval block from configs/default.yaml."""
    v0, v1 = load_variant("v0"), load_variant("v1")
    assert (v0.variant, v0.rag["enabled"]) == ("V0", False)
    assert v1.variant == "V1" and v1.retrieval["mode"] == "hybrid" and "from" not in v1.retrieval


def test_cli_runs_variant(fake_setup: str, tmp_path: Path) -> None:
    """`eval variant --variant v0 --limit 5 --suites accuracy` exits 0 and tags the run V0."""
    args = ["eval", "variant", "--variant", "v0", "--limit", "5", "--suites", "accuracy"]
    result = runner.invoke(app, [*args, "--seeds", "0"])
    assert result.exit_code == 0, result.output
    run = MlflowClient(tracking_uri=fake_setup).get_run(mlflow.last_active_run().info.run_id)
    assert run.data.tags["variant"] == "V0"


@pytest.mark.parametrize(("offset", "code"), [(0.01, 0), (0.05, 1)])
def test_check_against(fake_setup: str, offset: float, code: int) -> None:
    """A reference 0.01 away passes with tolerance 0.02; 0.05 away fails naming the metric."""
    # MLflow's tracking URI and active experiment are process-global: point both at this
    # test's store, or the reference run lands in an experiment from an earlier test's store.
    mlflow.set_tracking_uri(fake_setup)
    mlflow.set_experiment("reference")
    with mlflow.start_run() as ref:  # FakeLLM "yes" on the fixture gives accuracy 0.6
        mlflow.log_metric("accuracy/accuracy_mean", 0.6 + offset)
    args = ["eval", "variant", "--variant", "v0", "--limit", "5", "--suites", "accuracy"]
    result = runner.invoke(
        app, [*args, "--seeds", "0", "--check-against", ref.info.run_id, "--tolerance", "0.02"]
    )
    assert result.exit_code == code, result.output
    if code:
        assert "accuracy/accuracy" in result.output
