"""Backend registry: maps llm.backend names from the config to functions that build a client.

    llm:
      backend: fake      # -> get_llm(cfg.llm) returns a FakeLLM
      model: fake-1

Registered: "fake" (tests), "ollama", "llamacpp", "transformers", "vllm". New backends are
added with @register("name").
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from collections.abc import Callable

from atlas.config import LLMConfig
from atlas.llm.base import LLMClient

# A builder takes the llm config section and returns a ready client.
Builder = Callable[[LLMConfig], LLMClient]

# Backend name -> builder. Filled in by @register below.
REGISTRY: dict[str, Builder] = {}


def register(name: str) -> Callable[[Builder], Builder]:
    """Decorator that adds a builder to REGISTRY under `name`."""

    def decorator(builder: Builder) -> Builder:
        REGISTRY[name] = builder
        return builder  # return it unchanged, so the function still works on its own

    return decorator


@register("fake")
def _build_fake(cfg: LLMConfig) -> LLMClient:
    """FakeLLM; llm.extra can set responses, echo and delay_s, e.g. extra: {echo: true}."""
    # Import inside the builder: each backend's module (and its heavy libraries, for real
    # backends) is only loaded when that backend is actually used.
    from atlas.llm.fake import FakeLLM

    return FakeLLM(model=cfg.model, **cfg.extra)


@register("ollama")
def _build_ollama(cfg: LLMConfig) -> LLMClient:
    """OllamaClient; base_url defaults to http://localhost:11434, llm.extra can set timeout_s."""
    from atlas.llm.ollama import DEFAULT_BASE_URL, OllamaClient

    return OllamaClient(
        model=cfg.model,
        base_url=cfg.base_url or DEFAULT_BASE_URL,  # None in the config -> Ollama's default
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        **cfg.extra,
    )


@register("llamacpp")
def _build_llamacpp(cfg: LLMConfig) -> LLMClient:
    """LlamaCppClient; base_url defaults to http://localhost:8080/v1."""
    from atlas.llm.llamacpp import DEFAULT_BASE_URL, LlamaCppClient

    return LlamaCppClient(
        model=cfg.model,
        base_url=cfg.base_url or DEFAULT_BASE_URL,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        **cfg.extra,
    )


@register("transformers")
def _build_transformers(cfg: LLMConfig) -> LLMClient:
    """TransformersClient; llm.adapter adds a LoRA adapter, llm.extra can set device and dtype."""
    from atlas.llm.transformers_backend import TransformersClient

    extra = dict(cfg.extra)
    if cfg.adapter:  # llm.adapter (a path or models:/ reference) wins over extra.adapter_path
        extra["adapter_path"] = cfg.adapter
    if cfg.quant:  # llm.quant: load the base model in 4-bit (as QLoRA trained it)
        extra["quant"] = cfg.quant
    return TransformersClient(
        model=cfg.model, temperature=cfg.temperature, max_tokens=cfg.max_tokens, **extra
    )


@register("vllm")
def _build_vllm(cfg: LLMConfig) -> LLMClient:
    """VLLMClient; base_url defaults to http://localhost:8000/v1; llm.adapter_name picks a LoRA."""
    from atlas.llm.vllm_backend import DEFAULT_BASE_URL, VLLMClient

    return VLLMClient(
        model=cfg.model,
        base_url=cfg.base_url or DEFAULT_BASE_URL,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        lora_name=cfg.adapter_name,  # None -> the base model
        **cfg.extra,
    )


def get_llm(cfg: LLMConfig) -> LLMClient:
    """Build the client for cfg.backend; raise ValueError listing the known backends if unknown."""
    try:
        builder = REGISTRY[cfg.backend]
    except KeyError:
        known = ", ".join(sorted(REGISTRY))
        # `from None`: hide the internal KeyError, the ValueError already says everything.
        raise ValueError(f"unknown llm backend {cfg.backend!r}; registered: {known}") from None
    from atlas.observability.langsmith import trace_llm

    # Every client's generate() becomes a LangSmith "llm" run (free while tracing is off).
    return trace_llm(builder(cfg), cfg.backend, cfg.model)
