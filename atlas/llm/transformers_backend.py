"""Hugging Face Transformers backend: loads the model inside this Python process.

No server: weights are downloaded from the Hub (or read from a local folder) and run with
torch. It's slower than vLLM, but it's the same code path fine-tuning uses, and it can load a
LoRA adapter on top of the base model (Stage 6).

Needs the optional extra: `uv sync --extra hf`.

    llm:
      backend: transformers
      model: meta-llama/Llama-3.2-3B-Instruct
      extra: {device: auto, dtype: auto}
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from atlas.llm.base import ChatMessage, GenerationResult, LLMClient


def _format_prompt(tokenizer: Any, messages: Sequence[ChatMessage]) -> str:
    """Turn chat messages into the prompt text the model was trained on."""
    if getattr(tokenizer, "chat_template", None):
        # Chat models ship a template (Jinja) that adds their special role markers.
        # add_generation_prompt=True appends the "assistant turn starts here" marker, so the
        # model answers instead of continuing the user's message.
        return tokenizer.apply_chat_template(
            [{"role": m.role, "content": m.content} for m in messages],
            tokenize=False,
            add_generation_prompt=True,
        )
    # No template (base models, tiny test models): plain "role: content" lines, then an
    # "assistant:" cue for the model to continue from.
    lines = [f"{m.role}: {m.content}" for m in messages]
    return "\n".join([*lines, "assistant:"])


class TransformersClient(LLMClient):
    """LLMClient that runs a Hugging Face causal language model locally."""

    def __init__(
        self,
        model: str,
        device: str = "auto",
        dtype: str = "auto",
        adapter_path: str | None = None,  # a folder or a models:/ registry reference
        quant: dict[str, Any] | None = None,  # 4-bit base model, e.g. {type: nf4}
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> None:
        self.model_id = model  # Hub id ("org/name") or a local folder
        self.device = device  # "auto" (GPU if there is one), "cpu", "cuda", ...
        self.dtype = dtype  # "auto", or a torch dtype name like "bfloat16"
        self.adapter_path = adapter_path  # LoRA adapter folder (Stage 6), or None
        self.quant = quant  # BitsAndBytes settings for 4-bit loading (Stage 7), or None
        self.temperature = temperature
        self.max_tokens = max_tokens
        # Loaded on first use (see _load), so creating a client is instant and needs no torch.
        self._tokenizer: Any = None
        self._model: Any = None

    def _load(self) -> None:
        """Import torch/transformers and load tokenizer + model, once."""
        if self._model is not None:
            return
        # Lazy imports: torch and transformers take seconds to import (CLAUDE.md rule).
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self.dtype == "auto":
            # bf16 halves memory on GPUs that support it; CPUs run float32 fastest and safest.
            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        else:
            dtype = getattr(torch, self.dtype)  # "float16" -> torch.float16

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        # device_map places the weights: "auto" lets accelerate spread them over GPU(s)/CPU.
        kwargs: dict[str, Any] = {"device_map": self.device, "dtype": dtype}
        if self.quant:  # 4-bit base model (V3 evaluates a QLoRA adapter the way it was trained)
            from atlas.finetune.quant import make_bnb_config

            kwargs["quantization_config"] = make_bnb_config(self.quant)
        model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
        if self.adapter_path:
            from peft import PeftModel  # lazy: only needed with an adapter (added in Stage 6)

            from atlas.finetune.registry import resolve_adapter

            # A models:/ reference is downloaded from the MLflow registry first.
            model = PeftModel.from_pretrained(model, resolve_adapter(self.adapter_path))
        model.eval()  # inference mode: turns off dropout
        self._model = model

    def generate(self, messages: Sequence[ChatMessage], **params: Any) -> GenerationResult:
        """Generate an answer; token counts are exact (counted from the tensors)."""
        self._load()
        import torch

        start = time.perf_counter()
        temperature = params.get("temperature", self.temperature)
        max_tokens = params.get("max_tokens", self.max_tokens)

        prompt = _format_prompt(self._tokenizer, messages)
        # A chat template already includes special tokens like <bos>; don't add them twice.
        has_template = bool(getattr(self._tokenizer, "chat_template", None))
        inputs = self._tokenizer(
            prompt, return_tensors="pt", add_special_tokens=not has_template
        ).to(self._model.device)
        prompt_len = inputs["input_ids"].shape[1]  # number of prompt tokens

        sampling = temperature > 0  # temperature 0 -> greedy decoding (always the top token)
        if sampling and params.get("seed") is not None:
            torch.manual_seed(params["seed"])  # repeatable sampling for a given seed
        with torch.no_grad():  # no gradients needed for inference: less memory, faster
            output = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=sampling,
                temperature=temperature if sampling else None,  # None: not used when greedy
                # Some models have no pad token; reuse end-of-sequence to silence the warning.
                pad_token_id=self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
            )
        # output = prompt tokens + new tokens; keep only the new ones.
        new_tokens = output[0, prompt_len:]
        text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
        return GenerationResult(
            text=text,
            backend="transformers",
            model=self.model_id,
            prompt_tokens=int(prompt_len),
            completion_tokens=int(new_tokens.shape[0]),
            latency_s=time.perf_counter() - start,
            ttft_s=None,
        )
