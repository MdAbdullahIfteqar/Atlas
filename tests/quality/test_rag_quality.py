"""RAG quality gate (Commit 38): DeepEval metrics on 10 golden questions, as pytest tests.

Marked slow: it runs the real RAG pipeline and a judge LLM (local Ollama by default, so no
network or API key). Run: `uv run pytest tests/quality -m slow`. Each question is its own test
case, so the output shows a pass/fail line per question with DeepEval's reason on failure.
The golden file stores only qids + expected decisions; the question text is read from the
frozen split at runtime, so the test set isn't duplicated in the repo.
"""

import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "eval" / "golden" / "quality_set.jsonl"
CONFIG = Path(os.environ.get("ATLAS_QUALITY_CONFIG", ROOT / "configs" / "rag.yaml"))
GOLDEN_ROWS = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line]

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def pipeline():
    """The configured RAG pipeline, the judge settings, and the frozen rows by qid."""
    from atlas.config import load_config
    from atlas.data.pubmedqa import load_eval
    from atlas.rag.pipeline import build_rag

    cfg = load_config(CONFIG)
    return build_rag(cfg), cfg.eval["judge"], {r["id"]: r for r in load_eval()}


@pytest.mark.parametrize("golden", GOLDEN_ROWS, ids=[g["qid"] for g in GOLDEN_ROWS])
def test_answer_quality(golden: dict, pipeline) -> None:
    """Every DeepEval metric meets its threshold for this golden question."""
    from deepeval import assert_test

    from atlas.eval.suites.base import EvalRow
    from atlas.eval.suites.deepeval_suite import THRESHOLDS, _judge_model, metric_factories
    from atlas.eval.suites.deepeval_suite import test_case as make_case

    rag, judge_cfg, by_qid = pipeline
    row = by_qid[golden["qid"]]
    answer = rag(row["question"])
    case = make_case(
        EvalRow(
            qid=row["id"],
            question=row["question"],
            answer=answer.answer_text,
            decision=answer.decision,
            gold_decision=golden["expected_decision"],
            gold_answer=row["long_answer"],
            contexts=[c["text"] for c in answer.contexts],
        )
    )
    factories = metric_factories(_judge_model(judge_cfg), THRESHOLDS, bool(answer.contexts))
    assert_test(case, [make() for make in factories.values()])  # fails with DeepEval's reasons
