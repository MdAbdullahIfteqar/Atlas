"""Tests for atlas.finetune.quant (Commit 49): config mapping, errors, and a real 4-bit load."""

import pytest

from atlas.finetune.quant import load_4bit_model, make_bnb_config


def test_bnb_config_fields() -> None:
    """NF4 + double quant + bf16 compute map onto the BitsAndBytesConfig fields."""
    import torch

    cfg = make_bnb_config({"type": "nf4", "double_quant": True, "compute_dtype": "bf16"})
    assert cfg.load_in_4bit and cfg.bnb_4bit_quant_type == "nf4"
    assert cfg.bnb_4bit_use_double_quant
    assert cfg.bnb_4bit_compute_dtype == torch.bfloat16


def test_invalid_type() -> None:
    """An unknown quantization type is rejected."""
    with pytest.raises(ValueError, match="nf4"):
        make_bnb_config({"type": "int3"})


def test_no_cuda_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without CUDA the loader explains that QLoRA needs a CUDA GPU."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="QLoRA needs a CUDA GPU"):
        load_4bit_model("facebook/opt-125m", {"type": "nf4"})


@pytest.mark.gpu
def test_4bit_is_much_smaller() -> None:
    """facebook/opt-125m in 4-bit takes < 40% of its bf16 memory and still generates."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from atlas.finetune.quant import model_memory_report

    name = "facebook/opt-125m"
    q = load_4bit_model(name, {"type": "nf4", "compute_dtype": "bf16"}, prepare_for_training=False)
    full = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
    assert model_memory_report(q)["param_bytes"] < 0.4 * model_memory_report(full)["param_bytes"]
    tok = AutoTokenizer.from_pretrained(name)
    ids = tok("Hello", return_tensors="pt").to(q.device)
    assert q.generate(**ids, max_new_tokens=3).shape[1] > ids["input_ids"].shape[1]
