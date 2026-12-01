"""LangSmith: trace every chain run, keep the test set as a dataset, run experiments on it.

    enable_tracing("atlas")                      # no-op (one warning) without LANGSMITH_API_KEY
    sync_dataset("atlas-pubmedqa-test")          # upload the frozen split (idempotent by qid)
    run_experiment(cfg, "atlas-pubmedqa-test")   # score a config, browse every answer online

Tracing: get_llm() wraps every client's generate (run_type "llm"), build_retriever() wraps
retrieve ("retriever") and build_rag() wraps the whole pipeline ("chain"), each with backend,
model, prompt_id and prompt_hash as metadata. With tracing off, the wrappers cost nothing.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)
DEFAULT_DATASET = "atlas-pubmedqa-test"


def enable_tracing(project: str = "atlas") -> bool:
    """Turn LangSmith tracing on when LANGSMITH_API_KEY is set; returns whether it's on."""
    if not os.environ.get("LANGSMITH_API_KEY"):
        log.warning("LANGSMITH_API_KEY not set: LangSmith tracing stays off")
        return False
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_PROJECT"] = project  # runs are grouped by project in the UI
    clear_env_cache()
    return True


def clear_env_cache() -> None:
    """langsmith caches environment lookups; clear the cache so env changes take effect now."""
    from langsmith import utils

    utils.get_env_var.cache_clear()


def traced(fn: Callable, name: str, run_type: str, metadata: dict[str, Any]) -> Callable:
    """Wrap fn with langsmith's @traceable (a cheap pass-through while tracing is off)."""
    from langsmith import traceable

    return traceable(name=name, run_type=run_type, metadata=metadata)(fn)


def trace_llm(client: Any, backend: str, model: str) -> Any:
    """Make client.generate a traced "llm" run (instance attribute, so subclasses are covered)."""
    client.generate = traced(
        client.generate, f"{backend}.generate", "llm", {"backend": backend, "model": model}
    )
    return client


# ---------------------------------------------------------------- dataset + experiments


def _client() -> Any:
    from langsmith import Client  # lazy import

    return Client()


def sync_dataset(
    name: str = DEFAULT_DATASET,
    limit: int | None = None,
    client: Any | None = None,
    rows: list[dict[str, Any]] | None = None,
) -> int:
    """Create/update a LangSmith dataset from the frozen split; returns examples created.

    inputs: {question}; outputs: {decision, long_answer}; metadata: {qid}. Examples whose qid
    is already in the dataset are skipped, so running it twice creates nothing new.
    """
    from atlas.data.pubmedqa import load_eval

    client = client or _client()
    rows = rows if rows is not None else load_eval()
    rows = rows[:limit] if limit is not None else rows
    if not client.has_dataset(dataset_name=name):
        client.create_dataset(name, description="Atlas frozen PubMedQA test split")
        existing: set[str] = set()
    else:
        existing = {
            str((ex.metadata or {}).get("qid")) for ex in client.list_examples(dataset_name=name)
        }
    new = [r for r in rows if str(r["id"]) not in existing]
    if new:
        client.create_examples(
            dataset_name=name,
            examples=[
                {
                    "inputs": {"question": r["question"]},
                    "outputs": {"decision": r["final_decision"], "long_answer": r["long_answer"]},
                    "metadata": {"qid": str(r["id"])},
                }
                for r in new
            ],
        )
    return len(new)


def exact_decision(outputs: dict[str, Any], reference_outputs: dict[str, Any]) -> dict[str, Any]:
    """Evaluator: 1 when the decision parsed from the answer equals the gold decision."""
    from atlas.eval.closed_book import extract_decision

    pred = extract_decision(outputs.get("answer", ""))
    return {"key": "exact_decision", "score": int(pred == reference_outputs["decision"])}


def unparsed(outputs: dict[str, Any]) -> dict[str, Any]:
    """Evaluator: 1 when no yes/no/maybe could be parsed from the answer."""
    from atlas.eval.closed_book import extract_decision

    return {"key": "unparsed", "score": int(extract_decision(outputs.get("answer", "")) is None)}


def _target(cfg: Any) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """question -> {"answer"}: RAG when cfg has retrieval, otherwise closed-book generation."""
    if cfg.retrieval:
        from atlas.rag.pipeline import build_rag

        rag = build_rag(cfg)
        return lambda inputs: {"answer": rag(inputs["question"]).answer_text}

    from atlas.llm.base import ChatMessage
    from atlas.llm.factory import get_llm
    from atlas.prompts import load_prompt

    llm, prompt = get_llm(cfg.llm), load_prompt(cfg.prompt_id)

    def closed_book(inputs: dict[str, Any]) -> dict[str, Any]:
        msgs = [ChatMessage(**m) for m in prompt.render(question=inputs["question"])]
        return {"answer": llm.generate(msgs).text}

    return closed_book


def run_experiment(cfg: Any, dataset_name: str = DEFAULT_DATASET, variant: str = "dev") -> Any:
    """Score cfg on the LangSmith dataset; results appear as an experiment named <variant>-..."""
    from langsmith import evaluate

    enable_tracing(cfg.experiment_name)
    return evaluate(
        _target(cfg),
        data=dataset_name,
        evaluators=[exact_decision, unparsed],
        experiment_prefix=variant,
        metadata={"backend": cfg.llm.backend, "model": cfg.llm.model, "prompt_id": cfg.prompt_id},
    )
