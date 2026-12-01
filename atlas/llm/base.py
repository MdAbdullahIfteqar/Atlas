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
    # Function calling (OpenAI format): an assistant message may request tool calls, each
    # {"id", "name", "arguments_json"}; a "tool" message answers one call by its id.
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None  # the tool's name, on "tool" messages

    def to_openai(self) -> dict[str, Any]:
        """This message as an OpenAI-style dict (tool fields only when set)."""
        out: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            out["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": c["arguments_json"]},
                }  # fmt: skip
                for c in self.tool_calls
            ]
        if self.tool_call_id:
            out["tool_call_id"] = self.tool_call_id
        if self.name:
            out["name"] = self.name
        return out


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
    # Tool calls the model requested instead of (or before) answering: [{id, name,
    # arguments_json}]. None when it answered in text.
    tool_calls: list[dict[str, Any]] | None = None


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
