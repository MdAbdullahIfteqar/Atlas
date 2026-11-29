"""The one interface every model backend implements: LLMClient, plus its message and result types.

Code that needs an LLM (RAG, eval, agents) only ever talks to LLMClient, so switching from
FakeLLM to Ollama, vLLM or a fine-tuned model is a config change (llm.backend), not a code change.
"""

# Read type hints lazily: allows `int | None` everywhere.
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal

# The four chat roles. "tool" carries a tool's output back to the model (Stage 9).
Role = Literal["system", "user", "assistant", "tool"]


# A dataclass, not a pydantic model, so it can be built positionally: ChatMessage("user", "hi").
# frozen: a message can't be changed after it's created.
@dataclass(frozen=True)
class ChatMessage:
    """One chat message: who said it (role) and what was said (content)."""

    role: Role
    content: str


@dataclass(frozen=True)
class GenerationResult:
    """One model answer plus the numbers we log: tokens and timing."""

    text: str  # the generated answer
    backend: str  # which backend produced it, e.g. "fake", "ollama"
    model: str  # the model name, e.g. "qwen3:4b"
    # Token counts as the backend reports them; None when it doesn't report them.
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_s: float  # seconds from sending the request to the full answer
    # Time to first token, in seconds: how long before streaming text starts arriving.
    # None when it wasn't measured (e.g. a non-streaming call).
    ttft_s: float | None


class LLMClient(ABC):
    """Base class for model backends: subclasses implement generate(), optionally stream()."""

    @abstractmethod
    def generate(self, messages: Sequence[ChatMessage], **params: Any) -> GenerationResult:
        """Send the chat and return the full answer. params: e.g. temperature, max_tokens."""

    def stream(self, messages: Sequence[ChatMessage], **params: Any) -> Iterator[str]:
        """Yield the answer in pieces as it's generated. Default: one piece, the full answer."""
        # Backends that can really stream (Ollama, vLLM) override this to yield tokens as they
        # arrive; this fallback means every backend supports stream() from day one.
        yield self.generate(messages, **params).text
