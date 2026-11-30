"""Tests for atlas.eval.report (Commit 41), with stub suites and a temporary MLflow store."""

from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

from atlas.config import AtlasConfig, LLMConfig
from atlas.data.pubmedqa import freeze_eval, read_jsonl
from atlas.eval.report import compare_variants, run_variant, write_variant_report
from atlas.eval.suites.base import EvalSuite

MINI = Path(__file__).resolve().parents[1] / "fixtures" / "pubmedqa_mini.jsonl"


class SeedSuite(EvalSuite):
    """Returns {"s/a": 0.5} on its first call, then {"s/a": 0.7} (one call per seed)."""

    name = "s"

    def __init__(self, values: list[float], extra: dict | None = None) -> None:
        self.values, self.extra = list(values), extra or {}

    def evaluate(self, rows: list) -> dict[str, float]:
        return {"s/a": self.values.pop(0), **self.extra}


def _cfg(name: str) -> AtlasConfig:
    """Closed-book FakeLLM config (rag disabled)."""
    return AtlasConfig(
        experiment_name=name,
        llm=LLMConfig(backend="fake", model="fake", extra={"responses": ["Answer: yes"]}),
        prompt_id="v002_closed_book",
        rag={"enabled": False},
    )


@pytest.fixture
def eval_dir(tmp_path: Path) -> Path:
    """The 5-row fixture frozen as an eval split."""
    freeze_eval(read_jsonl(MINI), eval_dir=tmp_path / "eval")
    return tmp_path / "eval"


def test_mean_and_sample_std(eval_dir: Path, tmp_path: Path, mlflow_store: str) -> None:
    """Seeds (0, 1) giving 0.5 and 0.7 -> mean 0.6, sample std sqrt(0.02) ≈ 0.1414."""
    out = run_variant(_cfg("V0"), [SeedSuite([0.5, 0.7])], seeds=(0, 1), variant="V0",
                      eval_dir=eval_dir, report_dir=tmp_path / "r")  # fmt: skip
    logged = MlflowClient(tracking_uri=mlflow_store).get_run(out["run_id"]).data.metrics
    assert logged["s/a_mean"] == pytest.approx(0.6)
    assert logged["s/a_std"] == pytest.approx(0.1414, abs=1e-4)


def test_variant_report_table(tmp_path: Path) -> None:
    """The Markdown report is a metric | mean | std table containing s/a."""
    write_variant_report("V0", {"s/a": (0.6, 0.1414)}, tmp_path / "v0.md")
    text = (tmp_path / "v0.md").read_text(encoding="utf-8")
    assert "| metric | mean | std |" in text and "| s/a | 0.6000 | 0.1414 |" in text


def test_compare_marks_missing(eval_dir: Path, tmp_path: Path, mlflow_store: str) -> None:
    """V1 has an extra metric, so V0's cell for it is "—"; one row per variant."""
    run_variant(_cfg("V0"), [SeedSuite([0.5])], variant="V0", eval_dir=eval_dir,
                report_dir=tmp_path / "r")  # fmt: skip
    run_variant(_cfg("V1"), [SeedSuite([0.7], {"s/b": 0.9})], variant="V1", eval_dir=eval_dir,
                report_dir=tmp_path / "r")  # fmt: skip
    text = compare_variants(["V0", "V1"], tmp_path / "comparison.md").read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if line.startswith("| V")]
    assert len(rows) == 2
    assert rows[0].startswith("| V0 |") and rows[0].rstrip().endswith("| — |")
