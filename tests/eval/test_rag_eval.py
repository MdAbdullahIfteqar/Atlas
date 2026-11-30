"""Tests for atlas.eval.rag_eval (Commit 26): RAGAS dataset shape and a stubbed V1 run."""

from pathlib import Path

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from atlas.config import AtlasConfig, LLMConfig
from atlas.data.pubmedqa import freeze_eval, read_jsonl
from atlas.eval import rag_eval
from atlas.eval.rag_eval import build_ragas_dataset, run_rag_eval
from atlas.rag.pipeline import build_rag
from atlas.stores.base import Hit

MINI = Path(__file__).resolve().parents[1] / "fixtures" / "pubmedqa_mini.jsonl"
FIXED = {
    "faithfulness": 0.8,
    "answer_relevancy": 0.7,
    "context_precision": 0.6,
    "context_recall": 0.5,
}


class StubRetriever:
    """Two fixed hits for every question."""

    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        return [Hit("d1::0", "d1", 0.9, "context one"), Hit("d2::0", "d2", 0.8, "context two")]


def _cfg(response: str) -> AtlasConfig:
    """V1 config with FakeLLM giving `response` and a judge configured (RAGAS is stubbed)."""
    return AtlasConfig(
        experiment_name="v1-test",
        llm=LLMConfig(backend="fake", model="fake", extra={"responses": [response]}),
        prompt_id="v003_rag",
        retrieval={"k": 2},
        eval={"judge": {"backend": "fake", "model": "judge"}},
    )


def _run(tmp_path: Path, response: str, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Freeze the fixture, stub RAGAS, run V1 with the stub retriever; return the metrics."""
    freeze_eval(read_jsonl(MINI), eval_dir=tmp_path / "eval")
    monkeypatch.setattr(rag_eval, "compute_ragas", lambda dataset, cfg: dict(FIXED))
    cfg = _cfg(response)
    rag_fn = build_rag(cfg, retriever=StubRetriever())
    return run_rag_eval(
        cfg, eval_dir=tmp_path / "eval", report_dir=tmp_path / "reports", rag_fn=rag_fn
    )


def test_ragas_dataset_columns() -> None:
    """Two rows -> the four ragas columns, with contexts as lists of strings."""
    rows = [
        {
            "question": f"q{i}",
            "text": f"a{i}",
            "reference": f"r{i}",
            "contexts": [{"text": "c1"}, {"text": "c2"}],
        }
        for i in range(2)
    ]
    frame = build_ragas_dataset(rows).to_pandas()
    assert set(frame.columns) == {"user_input", "response", "retrieved_contexts", "reference"}
    assert all(isinstance(c, list) for c in frame["retrieved_contexts"])


def test_v1_logs_accuracy_and_ragas(
    tmp_path: Path, mlflow_store: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Metrics reach MLflow (accuracy + faithfulness 0.8) and v1.md has a V1 table row."""
    _run(tmp_path, "Supported [d1::0].\nAnswer: yes", monkeypatch)
    run = MlflowClient(tracking_uri=mlflow_store).get_run(mlflow.last_active_run().info.run_id)
    assert run.data.metrics["accuracy"] == pytest.approx(3 / 5)  # 3 of 5 golds are "yes"
    assert run.data.metrics["faithfulness"] == pytest.approx(0.8)
    assert run.data.tags["variant"] == "V1"
    assert "| V1 |" in (tmp_path / "reports" / "v1.md").read_text(encoding="utf-8")


def test_unparseable_counts_as_wrong(
    tmp_path: Path, mlflow_store: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Answers without a decision are wrong (accuracy 0), not skipped."""
    metrics = _run(tmp_path, "I cannot tell from this.", monkeypatch)
    assert metrics["accuracy"] == 0
    assert metrics["unparsed_rate"] == 1
    assert metrics["n_questions"] == 5
