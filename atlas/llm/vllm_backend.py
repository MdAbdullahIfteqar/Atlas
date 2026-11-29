"""vLLM backend: the main model served at high throughput by vLLM's OpenAI-compatible server.

    scripts/serve_vllm.sh meta-llama/Llama-3.1-8B-Instruct     # needs an NVIDIA GPU

vLLM batches concurrent requests on the GPU (continuous batching), so many parallel calls cost
little more than one. It can also serve LoRA adapters next to the base model: a request picks
an adapter by sending its name as "model" (Stage 8).
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from typing import Any

from atlas.llm.openai_compat import OpenAICompatClient

DEFAULT_BASE_URL = "http://localhost:8000/v1"  # `vllm serve ... --port 8000`; API under /v1


class VLLMClient(OpenAICompatClient):
    """OpenAICompatClient preset for vLLM, with optional LoRA adapter selection."""

    def __init__(
        self,
        model: str,
        base_url: str = DEFAULT_BASE_URL,
        lora_name: str | None = None,
        **kwargs: Any,
    ) -> None:
        # kwargs: api_key, temperature, max_tokens, timeout_s (see OpenAICompatClient).
        super().__init__(model=model, base_url=base_url, backend_name="vllm", **kwargs)
        # Name of a LoRA adapter registered with `vllm serve --lora-modules name=path`.
        self.lora_name = lora_name

    def _model_name(self, **params: Any) -> str:
        """Send the LoRA name when one is set (per call or per client), else the base model."""
        return params.get("lora_name") or self.lora_name or self.model
