"""FakeLLM: a backend with canned answers, so unit tests never call a real model or the network."""

# Read type hints lazily: allows `list[str] | None` everywhere.
from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from atlas.llm.base import ChatMessage, GenerationResult, LLMClient


class FakeLLM(LLMClient):
    """Returns `responses` in turn (wrapping around), or echoes the last user message."""

    def __init__(
        self,
        responses: list[str | dict[str, Any]] | None = None,
        echo: bool = False,
        delay_s: float = 0.0,
        model: str = "fake",
    ) -> None:
        # Copy the list so later changes to the caller's list don't affect us.
        self.responses = list(responses or [])
        # Echo when asked to, and also when there are no canned responses to give.
        self.echo = echo or not self.responses
        self.delay_s = delay_s  # pretend latency, for testing timing and timeouts
        self.model = model  # reported in GenerationResult.model (the factory passes llm.model)
        self._next = 0  # index of the next canned response

    def generate(self, messages: Sequence[ChatMessage], **params: Any) -> GenerationResult:
        """Return the next canned response (or the echo); params like temperature are ignored."""
        start = time.perf_counter()  # perf_counter: high-resolution clock for measuring durations
        if self.delay_s:
            time.sleep(self.delay_s)

        if self.echo:
            # Walk backwards to find the most recent user message; "" if there is none.
            text = next((m.content for m in reversed(messages) if m.role == "user"), "")
        else:
            # % len: after the last response, start again from the first ("cycles").
            text = self.responses[self._next % len(self.responses)]
            self._next += 1
            if isinstance(text, dict):  # a scripted tool call: {"tool_calls": [{name, arguments}]}
                return self._tool_call_result(text, start, messages)

        return GenerationResult(
            text=text,
            backend="fake",
            model=self.model,
            # Rough token counts: words separated by whitespace. Real backends report real ones.
            prompt_tokens=sum(len(m.content.split()) for m in messages),
            completion_tokens=len(text.split()),
            latency_s=time.perf_counter() - start,
            ttft_s=None,  # generate() isn't streamed, so there's no first-token time
        )

    def _tool_call_result(
        self, script: dict[str, Any], start: float, messages: Sequence[ChatMessage]
    ) -> GenerationResult:
        """A GenerationResult requesting the scripted tool calls."""
        import json

        calls = [
            {
                "id": f"call_{self._next}_{i}",
                "name": c["name"],
                "arguments_json": c["arguments"]
                if isinstance(c["arguments"], str)
                else json.dumps(c["arguments"]),
            }  # fmt: skip
            for i, c in enumerate(script["tool_calls"])
        ]
        return GenerationResult(
            text=script.get("content", ""),
            backend="fake",
            model=self.model,
            prompt_tokens=sum(len(m.content.split()) for m in messages),
            completion_tokens=0,
            latency_s=time.perf_counter() - start,
            ttft_s=None,
            tool_calls=calls,
        )
