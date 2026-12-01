"""DeepEval as an EvalSuite: threshold-based LLM tests that pass or fail like unit tests.

    suite = DeepEvalSuite({"backend": "ollama", "model": "llama3.2:3b"})
    suite.evaluate(rows)   # {"deepeval/answer_relevancy": 0.82, "..._pass_rate": 0.9, ...}

Metrics (each judged by our own LLM through AtlasDeepEvalLLM, so no OpenAI key is needed):
    hallucination      share of retrieved contexts the answer contradicts (LOWER is better;
                       passes when score <= threshold). Needs contexts: skipped for closed-book.
    answer_relevancy   share of the answer's statements that address the question (passes >= t).
    reasoning_rubric   G-Eval with a written rubric: evidence-based reasoning, no invented
                       facts, the final answer follows from the reasoning (passes >= t).
Thresholds default to the THRESHOLDS below; change them per call or in a variant config.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Sequence
from typing import Any

from atlas.eval.suites.base import EvalRow, EvalSuite

THRESHOLDS = {"hallucination": 0.3, "answer_relevancy": 0.7, "reasoning_rubric": 0.6}
LOWER_IS_BETTER = {"hallucination"}
RUBRIC = (
    "The reasoning uses evidence from the context, does not invent facts, and the final answer "
    "follows from the reasoning."
)

# DeepEval phones home by default; opt out unless the user decided otherwise.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")


def _judge_model(judge_cfg: dict[str, Any]) -> Any:
    """Wrap an Atlas LLM backend as a DeepEval judge model."""
    from deepeval.models import DeepEvalBaseLLM

    from atlas.config import LLMConfig
    from atlas.llm.base import ChatMessage
    from atlas.llm.factory import get_llm

    class AtlasDeepEvalLLM(DeepEvalBaseLLM):
        """DeepEval judge backed by any Atlas LLMClient (Ollama, vLLM, ...)."""

        def __init__(self, llm: Any, name: str) -> None:
            self._llm, self._name = llm, name
            super().__init__(model_name=name)

        def load_model(self) -> Any:
            return self._llm

        def generate(self, prompt: str, schema: Any = None) -> Any:
            """Answer the judge prompt; with a pydantic schema, parse the JSON in the reply."""
            text = self._llm.generate([ChatMessage("user", prompt)]).text
            if schema is None:
                return text
            match = re.search(r"\{.*\}", text, re.DOTALL)  # the JSON object inside the reply
            return schema.model_validate(json.loads(match.group(0) if match else text))

        async def a_generate(self, prompt: str, schema: Any = None) -> Any:
            return self.generate(prompt, schema)

        def get_model_name(self) -> str:
            return self._name

    return AtlasDeepEvalLLM(get_llm(LLMConfig(**judge_cfg)), judge_cfg.get("model", "judge"))


def metric_factories(
    judge: Any, thresholds: dict[str, float], with_context: bool
) -> dict[str, Callable[[], Any]]:
    """name -> function creating a fresh metric (metrics keep state, so one per test case)."""
    from deepeval.metrics import AnswerRelevancyMetric, GEval, HallucinationMetric
    from deepeval.test_case import LLMTestCaseParams as P

    params = [P.INPUT, P.ACTUAL_OUTPUT] + ([P.CONTEXT] if with_context else [])
    factories = {
        "answer_relevancy": lambda: AnswerRelevancyMetric(
            threshold=thresholds["answer_relevancy"], model=judge, async_mode=False
        ),
        "reasoning_rubric": lambda: GEval(
            name="reasoning_rubric",
            criteria=RUBRIC,
            evaluation_params=params,
            threshold=thresholds["reasoning_rubric"],
            model=judge,
            async_mode=False,
        ),
    }
    if with_context:  # hallucination is judged against the contexts: none -> not created at all
        factories["hallucination"] = lambda: HallucinationMetric(
            threshold=thresholds["hallucination"], model=judge, async_mode=False
        )
    return factories


def test_case(row: EvalRow) -> Any:
    """EvalRow -> DeepEval LLMTestCase (contexts go in both context fields)."""
    from deepeval.test_case import LLMTestCase

    return LLMTestCase(
        input=row.question,
        actual_output=row.answer,
        expected_output=row.gold_answer,
        context=list(row.contexts) or None,
        retrieval_context=list(row.contexts) or None,
    )


class DeepEvalSuite(EvalSuite):
    """Mean score and pass rate of each DeepEval metric over the rows."""

    name = "deepeval"

    def __init__(
        self,
        judge_cfg: dict[str, Any],
        thresholds: dict[str, float] | None = None,
        metrics: Sequence[str] | None = None,
    ) -> None:
        self.judge_cfg = judge_cfg
        self.thresholds = {**THRESHOLDS, **(thresholds or {})}
        self.metrics = tuple(metrics) if metrics else tuple(THRESHOLDS)

    def passed(self, metric: str, score: float) -> bool:
        """Did one score meet its threshold? (hallucination: lower is better)."""
        t = self.thresholds[metric]
        return score <= t if metric in LOWER_IS_BETTER else score >= t

    def evaluate(self, rows: Sequence[EvalRow]) -> dict[str, float]:
        """Run each metric on each row; returns <metric> (mean) and <metric>_pass_rate."""
        if not rows:
            return {}
        judge = _judge_model(self.judge_cfg)
        scores: dict[str, list[float]] = {}
        for row in rows:
            factories = metric_factories(judge, self.thresholds, with_context=bool(row.contexts))
            case = test_case(row)
            for name, make in factories.items():
                if name not in self.metrics:
                    continue
                metric = make()
                metric.measure(case)  # sets metric.score (0..1)
                scores.setdefault(name, []).append(float(metric.score))
        out: dict[str, float] = {}
        for name, values in scores.items():
            out[name] = sum(values) / len(values)
            out[f"{name}_pass_rate"] = sum(self.passed(name, v) for v in values) / len(values)
        return self._prefixed(out)
