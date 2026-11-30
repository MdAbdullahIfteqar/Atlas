"""QLoRA: the same LoRA adapter training, on top of a 4-bit (NF4) base model.

    atlas finetune qlora --config configs/finetune/qlora_base.yaml

Differences from LoRA (everything else is shared code in atlas.finetune.common):
    - the base model is loaded in 4 bits (atlas.finetune.quant), cutting its memory ~4x;
    - the optimizer is paged_adamw_8bit (train.optim in the YAML): 8-bit optimizer states that
      can page to CPU memory during spikes instead of running out of GPU memory.
The adapter itself (rank, alpha, target modules) is identical, so LoRA vs QLoRA compares only
the cost and the quality effect of quantizing the base. Needs a CUDA GPU.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from typing import Any

from atlas.finetune import quant
from atlas.finetune.common import apply_lora, load_tokenizer, run_sft
from atlas.finetune.config import FinetuneConfig


def train_qlora(cfg: FinetuneConfig) -> dict[str, Any]:
    """Train a LoRA adapter on the 4-bit base model; returns the atlas_meta.json contents."""
    if not cfg.quant:
        raise ValueError("QLoRA needs a `quant:` block (e.g. {type: nf4, double_quant: true})")
    import torch

    # bf16 mixed precision when asked for and possible (load_4bit_model insists on CUDA anyway).
    use_bf16 = (
        cfg.train.bf16
        and cfg.quant.get("compute_dtype", "bf16") == "bf16"
        and torch.cuda.is_available()
    )
    tokenizer = load_tokenizer(cfg.base_model)
    model = apply_lora(quant.load_4bit_model(cfg.base_model, cfg.quant), cfg)
    return run_sft(cfg, model, tokenizer, use_bf16, method="qlora")
