"""llama.cpp backend: GGUF quantized models served by `llama-server` (OpenAI-compatible API).

    llama-server -m models/<file>.gguf --port 8080

llama-server serves one model, the one passed with -m, so the "model" name we send is just a
label (it shows up in results and MLflow).
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from typing import Any

from atlas.llm.openai_compat import OpenAICompatClient

DEFAULT_BASE_URL = "http://localhost:8080/v1"  # llama-server --port 8080; the API lives under /v1


class LlamaCppClient(OpenAICompatClient):
    """OpenAICompatClient preset for llama-server."""

    def __init__(self, model: str, base_url: str = DEFAULT_BASE_URL, **kwargs: Any) -> None:
        # kwargs: api_key, temperature, max_tokens, timeout_s (see OpenAICompatClient).
        super().__init__(model=model, base_url=base_url, backend_name="llamacpp", **kwargs)
