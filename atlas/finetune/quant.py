"""4-bit loading with BitsAndBytes, ready for QLoRA training.

    model = load_4bit_model("meta-llama/Llama-3.1-8B-Instruct",
                            {"type": "nf4", "double_quant": True, "compute_dtype": "bf16"})

NF4 ("normal float 4") stores each weight in 4 bits with levels spaced for normally
distributed weights, so it loses less than plain 4-bit ints.
Double quantization also quantizes the per-block scaling constants, saving about 0.4 bits per
weight more.
Matmuls still run in compute_dtype (bf16): weights are de-quantized block by block on the fly.
BitsAndBytes 4-bit needs a CUDA GPU.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from collections import Counter
from typing import Any

QUANT_TYPES = ("nf4", "fp4")
DTYPES = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}


def make_bnb_config(quant: dict[str, Any]) -> Any:
    """{"type": "nf4", "double_quant": true, "compute_dtype": "bf16"} -> BitsAndBytesConfig."""
    import torch
    from transformers import BitsAndBytesConfig

    qtype = quant.get("type", "nf4")
    if qtype not in QUANT_TYPES:
        raise ValueError(f"quant.type must be one of {', '.join(QUANT_TYPES)}, got {qtype!r}")
    dtype_name = quant.get("compute_dtype", "bf16")
    if dtype_name not in DTYPES:
        raise ValueError(f"quant.compute_dtype must be one of {', '.join(DTYPES)}")
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=qtype,
        bnb_4bit_use_double_quant=bool(quant.get("double_quant", True)),
        bnb_4bit_compute_dtype=getattr(torch, DTYPES[dtype_name]),
    )


def load_4bit_model(
    base_model: str, quant: dict[str, Any], prepare_for_training: bool = True
) -> Any:
    """Load base_model in 4 bits on the GPU(s); optionally prepare it for k-bit training."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA needs a CUDA GPU; BitsAndBytes 4-bit is not supported here")
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        base_model, quantization_config=make_bnb_config(quant), device_map="auto"
    )
    if prepare_for_training:
        from peft import prepare_model_for_kbit_training

        # Casts norms to fp32, enables input grads and gradient checkpointing: the standard
        # setup that keeps training a quantized base stable.
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    return model


def model_memory_report(model: Any) -> dict[str, Any]:
    """Bytes and count of parameters, and how many parameters each dtype holds."""
    params = list(model.parameters())
    breakdown = Counter()
    for p in params:
        breakdown[str(p.dtype).removeprefix("torch.")] += p.numel()
    footprint = getattr(model, "get_memory_footprint", None)
    param_bytes = footprint() if footprint else sum(p.numel() * p.element_size() for p in params)
    return {
        "param_bytes": int(param_bytes),
        "param_count": int(sum(p.numel() for p in params)),
        "dtype_breakdown": dict(breakdown),
    }
