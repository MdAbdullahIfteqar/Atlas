"""LoRA fine-tuning with PEFT + TRL: train a small adapter on top of a frozen base model.

    atlas finetune lora --config configs/finetune/lora_base.yaml [--set max_steps=20]

LoRA freezes every base weight and learns, for each targeted layer W, a low-rank update
B @ A (rank r, scaled by alpha / r). Only A and B are trained, typically well under 1% of the
parameters, so the saved adapter is a few tens of MB instead of a full model copy.
Training uses TRL's SFTTrainer on prompt/completion pairs, so the loss is computed on the
assistant answer only (the prompt tokens are context, not targets).
Needs `uv sync --extra hf`. Real runs want a CUDA GPU (bf16); tests use a tiny model on CPU.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from typing import Any

from atlas.finetune.common import (  # noqa: F401  (re-exported: tests and qlora use them)
    FALLBACK_CHAT_TEMPLATE,
    apply_lora,
    count_parameters,
    load_sft_datasets,
    load_tokenizer,
    lora_config,
    run_sft,
    sft_config,
    to_prompt_completion,
    write_meta,
)
from atlas.finetune.config import FinetuneConfig


def load_base_model(cfg: FinetuneConfig, use_bf16: bool) -> Any:
    """The full-precision base model: bf16 on a capable GPU, fp32 otherwise."""
    import torch
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if use_bf16 else torch.float32
    return AutoModelForCausalLM.from_pretrained(cfg.base_model, dtype=dtype)


def train_lora(cfg: FinetuneConfig) -> dict[str, Any]:
    """Train a LoRA adapter as cfg describes; returns the atlas_meta.json contents."""
    import torch

    use_bf16 = cfg.train.bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    tokenizer = load_tokenizer(cfg.base_model)
    model = apply_lora(load_base_model(cfg, use_bf16), cfg)
    return run_sft(cfg, model, tokenizer, use_bf16, method="lora")
