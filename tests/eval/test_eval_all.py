"""Tests for `atlas eval all` (Commit 53), with run_variant replaced by a recorder."""

from pathlib import Path

import mlflow
import pytest
from typer.testing import CliRunner

from atlas.cli import app
from atlas.data import pubmedqa
from atlas.data.pubmedqa import freeze_eval, read_jsonl
from atlas.eval import report
from atlas.eval.variants import load_variant
from atlas.tracking import flatten, git_tags

MINI = Path(__file__).resolve().parents[1] / "fixtures" / "pubmedqa_mini.jsonl"
runner = CliRunner()


@pytest.fixture
def calls(tmp_path: Path, mlflow_store: str, monkeypatch: pytest.MonkeyPatch) -> list:
    """Record run_variant calls; each one logs a finished run with the tags a real run has."""
    freeze_eval(read_jsonl(MINI), eval_dir=tmp_path / "eval")
    monkeypatch.setattr(pubmedqa, "EVAL_DIR", tmp_path / "eval")
    monkeypatch.setattr(report, "compare_variants", lambda v: _table(tmp_path))
    mlflow.set_tracking_uri(mlflow_store)
    mlflow.set_experiment("variants")
    seen: list = []

    def fake_run_variant(cfg: object, suites: list, **kw: object) -> dict:
        seen.append(kw)
        with mlflow.start_run():
            mlflow.set_tags({"variant": kw["variant"], "git_commit": git_tags()["git_commit"],
                             **kw["tags"]})  # fmt: skip
        return {"run_id": "x", "metrics": {}}

    monkeypatch.setattr(report, "run_variant", fake_run_variant)
    return seen


def _table(tmp_path: Path) -> Path:
    path = tmp_path / "comparison.md"
    path.write_text("| variant |\n", encoding="utf-8")
    return path


def _run(*extra: str) -> object:
    return runner.invoke(app, ["eval", "all", "--variants", "v0,v1", "--limit", "5", *extra])


def test_runs_in_order_with_same_settings(calls: list) -> None:
    """Two variants, in order, both with seeds [0, 1] and limit 5."""
    result = _run("--seeds", "0,1")
    assert result.exit_code == 0, result.output
    assert [c["variant"] for c in calls] == ["V0", "V1"]
    assert all(c["seeds"] == [0, 1] and c["limit"] == 5 for c in calls)


def test_skip_existing(calls: list) -> None:
    """After a full run, --skip-existing with the same settings skips both; a matching V0 run
    alone (made here by running only v0) means only V1 runs."""
    runner.invoke(app, ["eval", "all", "--variants", "v0", "--limit", "5", "--seeds", "0,1"])
    calls.clear()
    result = _run("--seeds", "0,1", "--skip-existing")
    assert result.exit_code == 0, result.output
    assert [c["variant"] for c in calls] == ["V1"]


def test_new_seeds_new_signature(calls: list) -> None:
    """Different seeds give a different signature, so nothing is skipped."""
    _run("--seeds", "0,1")
    calls.clear()
    _run("--seeds", "0,1,2", "--skip-existing")
    assert [c["variant"] for c in calls] == ["V0", "V1"]


def test_v4_v5_differ_minimally() -> None:
    """V4 = V1 + adapter (on the backend that loads it); V5 = V4 + QLoRA adapter + quant."""
    v1, v4, v5 = (flatten(load_variant(v).model_dump()) for v in ("v1", "v4", "v5"))

    def diff(a: dict, b: dict) -> set:
        keys = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
        return {"llm.quant" if k.startswith("llm.quant") else k for k in keys}

    assert diff(v1, v4) == {"llm.adapter", "llm.backend", "llm.model", "llm.base_url", "variant"}
    assert diff(v4, v5) == {"llm.adapter", "llm.quant", "variant"}
