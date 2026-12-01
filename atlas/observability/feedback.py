"""Production feedback: a sampled, PII-redacted slice of live traffic for quality scoring.

    sampler = ProductionSampler(rate=0.02)
    sampler.maybe_record(request_id, question, answer, contexts)   # ~2% of requests
    write_production_report("2026-W48")                             # weekly groundedness

Sampling is deterministic by request id (hash), so the same request is always in or out.
Every record is redacted by the Stage 9 input guard's PII check first (emails, phones, card and
ID numbers become [EMAIL] etc.), then appended to data/production_sample.jsonl and, when
LANGSMITH_API_KEY is set, to the LangSmith dataset "production-sample". The weekly report
scores the sample with RAGAS (faithfulness = groundedness, answer relevancy) and writes
eval/reports/production_<week>.md. Thumbs up/down (POST /v1/feedback) go to
data/feedback.jsonl and the atlas_feedback_total metric (and LangSmith when a run id is given).
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PATH = ROOT / "data" / "production_sample.jsonl"
FEEDBACK_PATH = ROOT / "data" / "feedback.jsonl"
DATASET = "production-sample"


def sampled(request_id: str, rate: float) -> bool:
    """Deterministic: the same id always gets the same answer."""
    bucket = int(hashlib.sha256(request_id.encode("utf-8")).hexdigest()[:8], 16) % 100_000
    return bucket < rate * 100_000


def redact(text: str) -> str:
    """The input guard's PII redaction (emails, phones, card and ID numbers)."""
    from atlas.guardrails.input import PIICheck

    return PIICheck("redact")(text).text


class ProductionSampler:
    """Records a share of requests, redacted, for offline quality scoring."""

    def __init__(self, rate: float = 0.02, path: Path = SAMPLE_PATH) -> None:
        self.rate, self.path = rate, path
        self._lock = threading.Lock()

    def maybe_record(
        self,
        request_id: str,
        question: str,
        answer: dict[str, Any],
        contexts: list[str] | None = None,
    ) -> dict[str, Any] | None:
        """Record this request if it's in the sample; returns the stored record."""
        if not sampled(request_id, self.rate):
            return None
        record = {
            "request_id": request_id,
            "time": datetime.now(UTC).isoformat(),
            "question": redact(question),
            "answer": redact(str(answer.get("answer", ""))),
            "decision": answer.get("decision"),
            "contexts": [redact(c) for c in (contexts or [])],
        }
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if os.environ.get("LANGSMITH_API_KEY"):
            _to_langsmith(record)
        return record


def _to_langsmith(record: dict[str, Any]) -> None:
    """Append one example to the production-sample dataset (best effort)."""
    try:
        from langsmith import Client

        client = Client()
        if not client.has_dataset(dataset_name=DATASET):
            client.create_dataset(DATASET, description="2% PII-redacted production sample")
        client.create_example(
            inputs={"question": record["question"]},
            outputs={"answer": record["answer"], "decision": record["decision"]},
            dataset_name=DATASET,
        )
    except Exception:  # monitoring must never break serving
        return


def record_feedback(
    request_id: str,
    score: int,
    comment: str = "",
    run_id: str | None = None,
    path: Path = FEEDBACK_PATH,
) -> dict[str, Any]:
    """Store a thumbs up (1) / down (-1); also LangSmith feedback when a run id is known."""
    entry = {
        "time": datetime.now(UTC).isoformat(),
        "request_id": request_id,
        "score": score,
        "comment": redact(comment),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    if run_id and os.environ.get("LANGSMITH_API_KEY"):
        try:
            from langsmith import Client

            Client().create_feedback(
                run_id, key="user_score", score=score, comment=entry["comment"]
            )
        except Exception:
            pass
    return entry


def write_production_report(
    week: str, sample: Path = SAMPLE_PATH, judge: dict | None = None, out_dir: Path | None = None
) -> Path:
    """Score the week's sample (RAGAS faithfulness + answer relevancy) into a report."""
    from atlas.eval.suites.base import EvalRow

    rows = [json.loads(line) for line in sample.read_text(encoding="utf-8").splitlines()]
    eval_rows = [
        EvalRow(
            r["request_id"],
            r["question"],
            r["answer"],
            r["decision"],
            "",
            "",
            r.get("contexts", []),
        )
        for r in rows
    ]
    metrics: dict[str, float] = {}
    if judge and eval_rows:
        from atlas.eval.suites.ragas_suite import RagasSuite

        metrics = RagasSuite(judge, metrics=("faithfulness", "answer_relevancy")).evaluate(
            eval_rows
        )
    out = (out_dir or ROOT / "eval" / "reports") / f"production_{week}.md"
    lines = [
        f"# Production sample, week {week}",
        "",
        f"Records: {len(rows)} (2% sample, PII redacted).",
        "",
        "| metric | value |",
        "|---|---|",
        *(f"| {k} | {v:.4f} |" for k, v in metrics.items()),
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
