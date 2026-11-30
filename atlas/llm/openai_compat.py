"""Client for any server that speaks the OpenAI Chat Completions API: llama.cpp, vLLM, ...

Plain httpx, not the openai SDK: one small dependency, and we see exactly what goes over the wire.

    POST {base_url}/chat/completions
    {"model": ..., "messages": [...], "temperature": ..., "max_tokens": ..., "stream": false}

Streaming replies use Server-Sent Events (SSE): lines like `data: {json chunk}`, ending with
`data: [DONE]`.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
import time
from collections.abc import Iterator, Sequence
from typing import Any

import httpx

from atlas.llm.base import ChatMessage, GenerationResult, LLMClient


class OpenAICompatClient(LLMClient):
    """LLMClient over an OpenAI-compatible /chat/completions endpoint."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = "none",
        backend_name: str = "openai_compat",
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout_s: float = 120.0,
    ) -> None:
        self.model = model
        self.backend_name = backend_name  # reported in results and error messages
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),  # e.g. http://localhost:8080/v1
            timeout=timeout_s,
            # Local servers ignore the key, but the OpenAI API format expects the header.
            headers={"Authorization": f"Bearer {api_key}"},
        )
        # Time to first token of the most recent stream() call; None until one has run.
        self.last_ttft_s: float | None = None

    def _model_name(self, **params: Any) -> str:
        """The "model" field to send. Subclasses override it (vLLM sends a LoRA name)."""
        return self.model

    def _body(self, messages: Sequence[ChatMessage], stream: bool, **params: Any) -> dict:
        """Build the request body; params can override temperature and max_tokens."""
        body = {
            "model": self._model_name(**params),
            "messages": [m.to_openai() for m in messages],
            "temperature": params.get("temperature", self.temperature),
            "max_tokens": params.get("max_tokens", self.max_tokens),
            "stream": stream,
        }
        if params.get("seed") is not None:  # OpenAI-style sampling seed, for repeatable runs
            body["seed"] = params["seed"]
        if params.get("response_format"):  # e.g. a JSON schema the server must follow
            body["response_format"] = params["response_format"]
        if params.get("tools"):  # function calling: the tools the model may request
            body["tools"] = params["tools"]
            body["tool_choice"] = params.get("tool_choice", "auto")
        return body

    def _check(self, response: httpx.Response) -> None:
        """Raise RuntimeError with backend name, status code and server message on non-2xx."""
        if response.is_error:
            response.read()  # load the body, also for streamed responses
            raise RuntimeError(
                f"{self.backend_name} returned HTTP {response.status_code}: {response.text[:300]}"
            )

    def generate(self, messages: Sequence[ChatMessage], **params: Any) -> GenerationResult:
        """Send the chat (stream=false) and return the answer with the server's token usage."""
        start = time.perf_counter()
        response = self._http.post("/chat/completions", json=self._body(messages, False, **params))
        self._check(response)
        data = response.json()
        usage = data.get("usage") or {}  # some servers leave usage out
        return GenerationResult(
            text=data["choices"][0]["message"].get("content") or "",  # null with tool calls
            backend=self.backend_name,
            model=self.model,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_s=time.perf_counter() - start,
            ttft_s=None,
            tool_calls=[
                {
                    "id": c["id"],
                    "name": c["function"]["name"],
                    "arguments_json": c["function"].get("arguments") or "{}",
                }  # fmt: skip
                for c in data["choices"][0]["message"].get("tool_calls") or []
            ]
            or None,
        )

    def stream(self, messages: Sequence[ChatMessage], **params: Any) -> Iterator[str]:
        """Send the chat (stream=true) and yield text pieces from the SSE "data:" lines."""
        start = time.perf_counter()
        self.last_ttft_s = None
        body = self._body(messages, True, **params)
        with self._http.stream("POST", "/chat/completions", json=body) as response:
            self._check(response)
            for line in response.iter_lines():
                # SSE also has blank separator lines and comment lines (":" ...); skip them.
                if not line.startswith("data:"):
                    continue
                payload = line[len("data:") :].strip()
                if payload == "[DONE]":  # end-of-stream marker
                    break
                chunk = json.loads(payload)
                choices = chunk.get("choices") or []  # a final usage-only chunk has none
                # Each chunk carries a "delta": the new text since the previous chunk.
                piece = (choices[0].get("delta", {}).get("content") or "") if choices else ""
                if piece:
                    if self.last_ttft_s is None:
                        self.last_ttft_s = time.perf_counter() - start
                    yield piece
