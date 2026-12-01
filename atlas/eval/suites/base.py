"""The shared evaluation interface: EvalRow (one answered question) and EvalSuite (a scorer).

Every pipeline (closed-book, RAG, fine-tuned) produces a list of EvalRow; every evaluator turns
that list into metrics named "<suite>/<metric>", e.g. "ragas/faithfulness". Adding an evaluator
means writing one EvalSuite subclass, nothing else changes.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class EvalRow:
    """One test question with the system's answer and the gold labels."""

    qid: str
    question: str
    answer: str  # the full model reply ("ERROR: ..." when the call failed)
    decision: str | None  # parsed yes/no/maybe, None when unparseable
    gold_decision: str
    gold_answer: str  # PubMedQA long_answer
    contexts: list[str] = field(default_factory=list)  # retrieved texts ([] for closed-book)
    cited_ids: list[str] = field(default_factory=list)
    latency_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Plain dict for the predictions JSONL."""
        return asdict(self)


class EvalSuite(ABC):
    """An evaluator: rows in, metrics out (each name prefixed with the suite's name)."""

    name: str = "suite"

    @abstractmethod
    def evaluate(self, rows: Sequence[EvalRow]) -> dict[str, float]:
        """Score the rows; keys look like f"{self.name}/<metric>"."""

    def _prefixed(self, metrics: dict[str, float]) -> dict[str, float]:
        """Add the "<suite>/" prefix to every metric name."""
        return {f"{self.name}/{k}": v for k, v in metrics.items()}


class AccuracySuite(EvalSuite):
    """accuracy, macro-F1 and unparsed rate of the yes/no/maybe decisions."""

    name = "accuracy"

    def evaluate(self, rows: Sequence[EvalRow]) -> dict[str, float]:
        """Exact-match scoring of decisions (an unparsed decision counts as wrong)."""
        from atlas.eval.closed_book import score

        return self._prefixed(score([r.decision for r in rows], [r.gold_decision for r in rows]))


def strip_prefixes(metrics: dict[str, float]) -> dict[str, float]:
    """Drop the suite prefix: "ragas/faithfulness" -> "faithfulness" (Stage 1-3 names)."""
    return {k.split("/", 1)[-1]: v for k, v in metrics.items()}
