"""RAGAS as an EvalSuite: faithfulness, answer relevancy, context precision and recall.

    suite = RagasSuite({"backend": "ollama", "model": "llama3.2:3b"})
    suite.evaluate(rows)   # {"ragas/faithfulness": 0.81, ...}

The judge is any registered LLM backend (wrapped for RAGAS through LangChain). When every row
has empty contexts (closed-book variants like V0/V2), the three context metrics make no sense,
so only answer_relevancy is computed.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from atlas.eval.suites.base import EvalRow, EvalSuite

ALL_METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
CONTEXT_METRICS = ("faithfulness", "context_precision", "context_recall")
DEFAULT_EMBED = "sentence-transformers/all-MiniLM-L6-v2"


def ragas_records(rows: Sequence[EvalRow]) -> list[dict[str, Any]]:
    """EvalRows -> RAGAS single-turn records (field names of ragas 0.4)."""
    return [
        {
            "user_input": r.question,
            "response": r.answer,
            "retrieved_contexts": list(r.contexts),  # must be a list of str
            "reference": r.gold_answer,
        }
        for r in rows
    ]


class RagasSuite(EvalSuite):
    """Runs the selected RAGAS metrics with our judge LLM and embedder."""

    name = "ragas"

    def __init__(
        self,
        judge_cfg: dict[str, Any],
        metrics: Sequence[str] = ALL_METRICS,
        embed_model: str = DEFAULT_EMBED,
    ) -> None:
        unknown = set(metrics) - set(ALL_METRICS)
        if unknown:
            raise ValueError(f"unknown RAGAS metrics: {sorted(unknown)}")
        self.judge_cfg, self.metrics, self.embed_model = judge_cfg, tuple(metrics), embed_model

    def selected(self, rows: Sequence[EvalRow]) -> list[str]:
        """The metrics to run: context metrics are dropped when no row has any context."""
        if all(not r.contexts for r in rows):
            return [m for m in self.metrics if m not in CONTEXT_METRICS]
        return list(self.metrics)

    def evaluate(self, rows: Sequence[EvalRow]) -> dict[str, float]:
        """Mean of each selected metric over the rows (NaN samples are skipped)."""
        names = self.selected(rows)
        if not names or not rows:
            return {}
        import ragas  # lazy: CLAUDE.md rule for heavy libraries
        from ragas import EvaluationDataset
        from ragas import metrics as rm
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper

        from atlas.config import LLMConfig
        from atlas.eval.rag_eval import AtlasLCEmbeddings
        from atlas.llm.factory import get_llm
        from atlas.rag.adapters import AtlasChatModel

        judge = get_llm(LLMConfig(**self.judge_cfg))
        result = ragas.evaluate(  # called through the module so tests can monkeypatch it
            EvaluationDataset.from_list(ragas_records(rows)),
            metrics=[getattr(rm, name) for name in names],  # the ready-made metric objects
            llm=LangchainLLMWrapper(AtlasChatModel(llm=judge)),
            embeddings=LangchainEmbeddingsWrapper(AtlasLCEmbeddings(self.embed_model)),
            show_progress=True,
        )
        frame = result.to_pandas()
        return self._prefixed(
            {n: float(frame[n].mean(skipna=True)) for n in names if n in frame.columns}
        )
