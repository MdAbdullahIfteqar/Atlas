"""Model fallback: try the primary model, then the next ones, when it's slow, failing or wrong.

    llm = FallbackLLM(primary, [base_rag_llm, remote_llm], latency_budget_s=20)
    llm.generate(messages)                      # LLMClient interface: timeout / error fallback
    answer = llm.answer(build, documents, verifier)   # + fallback when verification fails

Reasons (recorded per call in last_model / last_reason, counted in FALLBACKS, and shown to API
clients as the x-atlas-model header):
    timeout       the model took longer than latency_budget_s
    error         it raised (e.g. a 5xx from vLLM or the gateway)
    verification  its answer failed the Verifier even after the retries
    exhausted     every model failed: a refusal is returned instead of an exception
Config: harness: {latency_budget_s: 30, fallback: [<llm config>, ...]}.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any

FALLBACKS: Counter[str] = Counter()  # reason -> count (exported by the API's /metrics)


class AllModelsFailed(RuntimeError):
    """generate(): no model in the chain produced a reply."""


class FallbackLLM:
    """An ordered chain of LLM clients with a latency budget."""

    def __init__(
        self, primary: Any, secondaries: Sequence[Any] = (), latency_budget_s: float = 30.0
    ):
        self.chain = [primary, *secondaries]
        self.latency_budget_s = latency_budget_s
        self._local = threading.local()  # per-request (thread) result: model and reason
        self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="fallback")

    @property
    def model(self) -> str:
        """The primary model's name (what configs and traces refer to)."""
        return getattr(self.chain[0], "model", "unknown")

    @property
    def last_model(self) -> str | None:
        """The model that produced this thread's last result."""
        return getattr(self._local, "model", None)

    @property
    def last_reason(self) -> str | None:
        """Why the last call fell back (None when the primary answered)."""
        return getattr(self._local, "reason", None)

    def _record(self, llm: Any, reason: str | None) -> None:
        self._local.model = getattr(llm, "model", type(llm).__name__) if llm is not None else None
        self._local.reason = reason
        if reason:
            FALLBACKS[reason] += 1

    def _timed(self, fn: Callable[[], Any]) -> Any:
        """fn() with the latency budget (the slow call is abandoned, not killed)."""
        return self._pool.submit(fn).result(timeout=self.latency_budget_s)

    def generate(self, messages: Any, **params: Any) -> Any:
        """First model that answers within the budget without raising."""
        reason = None
        for llm in self.chain:
            try:
                result = self._timed(lambda llm=llm: llm.generate(messages, **params))
            except FutureTimeout:
                reason = "timeout"
                continue
            except Exception:
                reason = "error"
                continue
            self._record(llm, reason)
            return result
        self._record(None, "exhausted")
        raise AllModelsFailed("every model in the fallback chain failed")

    def answer(
        self,
        build: Callable[[Any, str], dict[str, Any] | None],
        documents: Sequence[dict[str, Any]],
        verifier: Any,
    ) -> dict[str, Any]:
        """A verified answer: build(llm, feedback) per model, with the verifier's retries.

        Never raises: when every model fails, the refusal has decision "insufficient".
        """
        from atlas.guardrails.output import build_refusal

        reason, last_reasons = None, ["exhausted"]
        for llm in self.chain:
            try:
                answer, result, _ = self._timed(
                    lambda llm=llm: verifier.run(lambda fb: build(llm, fb), documents)
                )
            except FutureTimeout:
                reason = "timeout"
                continue
            except Exception:
                reason = "error"
                continue
            if result.passed:
                self._record(llm, reason)
                return {**answer, "model": getattr(llm, "model", "?"), "fallback_reason": reason}
            reason, last_reasons = "verification", result.reasons
        self._record(None, "exhausted")
        refusal = build_refusal(last_reasons).model_dump()
        return {**refusal, "model": None, "fallback_reason": "exhausted"}


def build_fallback(cfg: Any) -> Any:
    """FallbackLLM from cfg.harness, or the plain primary client when no chain is configured."""
    from atlas.config import LLMConfig
    from atlas.llm.factory import get_llm

    primary = get_llm(cfg.llm)
    chain = (cfg.harness or {}).get("fallback") or []
    if not chain:
        return primary
    secondaries = [get_llm(LLMConfig(**c)) for c in chain]
    return FallbackLLM(primary, secondaries, float(cfg.harness.get("latency_budget_s", 30)))
