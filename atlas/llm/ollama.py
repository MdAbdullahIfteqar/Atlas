"""Ollama backend: talks to a local Ollama server over its REST API (POST /api/chat).

Ollama runs quantized models on CPU or GPU with one command (`ollama pull llama3.2:3b`).
API docs: https://github.com/ollama/ollama/blob/main/docs/api.md

    llm:
      backend: ollama
      model: llama3.2:3b
      base_url: http://localhost:11434   # optional, this is the default
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json  # streamed replies are one JSON object per line (NDJSON)
import time
from collections.abc import Iterator, Sequence
from typing import Any

import httpx  # HTTP client; respx mocks it in unit tests

from atlas.llm.base import ChatMessage, GenerationResult, LLMClient

DEFAULT_BASE_URL = "http://localhost:11434"  # where `ollama serve` listens by default


def _ollama_message(m: ChatMessage) -> dict[str, Any]:
    """A ChatMessage in Ollama's format (tool-call arguments are objects, not JSON strings)."""
    out: dict[str, Any] = {"role": m.role, "content": m.content}
    if m.tool_calls:
        out["tool_calls"] = [
            {"function": {"name": c["name"], "arguments": json.loads(c["arguments_json"] or "{}")}}
            for c in m.tool_calls
        ]
    return out


class OllamaClient(LLMClient):
    """LLMClient for a model served by Ollama."""

    def __init__(
        self,
        model: str,
        base_url: str = DEFAULT_BASE_URL,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout_s: float = 120.0,
    ) -> None:
        self.model = model  # Ollama model tag, e.g. "llama3.2:3b"
        self.temperature = temperature
        self.max_tokens = max_tokens
        # One Client reuses the TCP connection across calls. base_url lets requests use a
        # relative path ("/api/chat"). The timeout is generous: a first call loads the model.
        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s)
        # Time to first token of the most recent stream() call; None until one has run.
        self.last_ttft_s: float | None = None

    def _body(self, messages: Sequence[ChatMessage], stream: bool, **params: Any) -> dict:
        """Build the /api/chat request body; params can override temperature and max_tokens."""
        body = {
            "model": self.model,
            "messages": [_ollama_message(m) for m in messages],
            "stream": stream,
            "options": {
                "temperature": params.get("temperature", self.temperature),
                # Ollama's name for the output-length cap is num_predict.
                "num_predict": params.get("max_tokens", self.max_tokens),
            },
        }
        if params.get("seed") is not None:  # fixed sampling seed, for repeatable runs
            body["options"]["seed"] = params["seed"]
        if params.get("format") is not None:  # "json" or a JSON schema Ollama must follow
            body["format"] = params["format"]
        if params.get("tools"):  # function calling (same OpenAI tool format)
            body["tools"] = params["tools"]
        return body

    @staticmethod
    def _check(response: httpx.Response) -> None:
        """Raise a readable error (status code + backend + server message) on a non-2xx reply."""
        if response.is_error:
            response.read()  # make sure the body is loaded, also for streamed responses
            raise RuntimeError(
                f"ollama returned HTTP {response.status_code}: {response.text[:300]}"
            )

    def generate(self, messages: Sequence[ChatMessage], **params: Any) -> GenerationResult:
        """Send the chat with stream=false and return the whole answer with token counts."""
        start = time.perf_counter()
        response = self._http.post("/api/chat", json=self._body(messages, False, **params))
        self._check(response)
        data = response.json()
        return GenerationResult(
            text=data["message"].get("content") or "",
            backend="ollama",
            model=self.model,
            # Ollama's names: prompt_eval_count = input tokens, eval_count = output tokens.
            # .get(): Ollama can leave prompt_eval_count out when the prompt was cached.
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            latency_s=time.perf_counter() - start,
            ttft_s=None,  # not streamed, so no first-token time
            tool_calls=[
                {
                    "id": f"call_{i}",
                    "name": c["function"]["name"],
                    "arguments_json": json.dumps(c["function"].get("arguments") or {}),
                }  # fmt: skip
                for i, c in enumerate(data["message"].get("tool_calls") or [])
            ]
            or None,
        )

    def stream(self, messages: Sequence[ChatMessage], **params: Any) -> Iterator[str]:
        """Send the chat with stream=true and yield each piece of text as it arrives."""
        start = time.perf_counter()
        self.last_ttft_s = None
        body = self._body(messages, True, **params)
        # client.stream(...) doesn't read the whole body up front, so lines arrive as Ollama
        # writes them. The `with` closes the connection even if the caller stops early.
        with self._http.stream("POST", "/api/chat", json=body) as response:
            self._check(response)
            for line in response.iter_lines():
                if not line.strip():  # skip blank keep-alive lines
                    continue
                chunk = json.loads(line)
                piece = chunk.get("message", {}).get("content", "")
                if piece:
                    if self.last_ttft_s is None:  # first real text: record time to first token
                        self.last_ttft_s = time.perf_counter() - start
                    yield piece
                if chunk.get("done"):  # the final line carries done=true and the stats
                    break
