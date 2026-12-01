"""TruLens as an EvalSuite: the RAG triad, plus records you can browse in a dashboard.

    suite = TruLensSuite({"model": "llama3.2:3b", "base_url": "http://localhost:11434/v1"})
    suite.evaluate(rows)   # {"trulens/context_relevance": .., "trulens/groundedness": .., ...}

The RAG triad:
    context_relevance  is each retrieved context relevant to the question? (averaged per row)
    groundedness       is every statement in the answer supported by the contexts?
    answer_relevance   does the answer address the question?
Scores are 0..1. Context relevance and groundedness need contexts: for closed-book rows they
are left out (not counted as 0). The judge is any OpenAI-compatible server (Ollama's /v1,
vLLM, ...) through TruLens' OpenAI provider. Every row is also stored as a TruLens record
(app "atlas", version = the variant) in db_url; `atlas eval dashboard` shows them.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from atlas.eval.suites.base import EvalRow, EvalSuite

DEFAULT_DB = (
    "sqlite:///" + (Path(__file__).resolve().parents[3] / "data" / "trulens.sqlite").as_posix()
)
log = logging.getLogger(__name__)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


class TruLensSuite(EvalSuite):
    """RAG triad scores via TruLens feedback functions, with each row recorded in TruLens."""

    name = "trulens"

    def __init__(
        self, judge_cfg: dict[str, Any], db_url: str = DEFAULT_DB, app_version: str = "dev"
    ) -> None:
        self.judge_cfg, self.db_url, self.app_version = judge_cfg, db_url, app_version

    def _provider(self) -> Any:
        """TruLens' OpenAI provider pointed at our OpenAI-compatible judge server."""
        from trulens.providers.openai import OpenAI  # lazy: CLAUDE.md rule

        base_url = self.judge_cfg.get("base_url", "http://localhost:11434")
        if not base_url.rstrip("/").endswith("/v1"):  # Ollama serves the OpenAI API under /v1
            base_url = base_url.rstrip("/") + "/v1"
        return OpenAI(
            model_engine=self.judge_cfg["model"],
            base_url=base_url,
            api_key=self.judge_cfg.get("api_key", "none"),  # local servers ignore the key
        )

    def _session(self) -> Any:
        """The TruLens session (creates the sqlite database and its tables if needed)."""
        from trulens.core import TruSession
        from trulens.core.utils.python import SingletonPerNameMeta

        # TruSession is a per-process singleton that ignores a new database_url once created;
        # drop any existing one so this suite really writes to its own db_url.
        SingletonPerNameMeta.delete_singleton(TruSession)
        if self.db_url.startswith("sqlite:///"):
            Path(self.db_url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        return TruSession(database_url=self.db_url)

    def _record(self, session: Any, rows: Sequence[EvalRow], scores: list[dict]) -> None:
        """Store each row as a record of the virtual app "atlas" (best effort: never fatal)."""
        try:
            from trulens.apps.virtual import TruVirtual, VirtualApp, VirtualRecord

            app = TruVirtual(app_name="atlas", app_version=self.app_version, app=VirtualApp())
            for row, s in zip(rows, scores, strict=True):
                app.add_record(
                    VirtualRecord(
                        main_input=row.question,
                        main_output=row.answer,
                        calls={},
                        meta={"qid": row.qid, **s},
                    )
                )
        except Exception as exc:  # the scores are already computed; recording is a bonus
            log.warning("TruLens recording skipped: %s", exc)

    def evaluate(self, rows: Sequence[EvalRow]) -> dict[str, float]:
        """Mean RAG-triad scores over the rows (context metrics only over rows with contexts)."""
        if not rows:
            return {}
        session = self._session()
        provider = self._provider()
        per_row: list[dict] = []
        for row in rows:
            s = {"answer_relevance": float(provider.relevance(row.question, row.answer))}
            if row.contexts:
                s["context_relevance"] = _mean(
                    [float(provider.context_relevance(row.question, c)) for c in row.contexts]
                )
                score, _reasons = provider.groundedness_measure_with_cot_reasons(
                    "\n\n".join(row.contexts), row.answer
                )
                s["groundedness"] = float(score)
            per_row.append(s)
        self._record(session, rows, per_row)
        names = sorted({k for s in per_row for k in s})
        return self._prefixed({n: _mean([s[n] for s in per_row if n in s]) for n in names})


def run_dashboard(db_url: str = DEFAULT_DB, port: int = 8501) -> None:
    """Start the TruLens dashboard (Streamlit) on http://localhost:<port>."""
    from trulens.core import TruSession
    from trulens.dashboard import run_dashboard as _run

    _run(TruSession(database_url=db_url), port=port)
