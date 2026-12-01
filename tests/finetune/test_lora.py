"""Tests for atlas.finetune.lora (Commit 44). Marked slow: a tiny random model, 3 CPU steps."""

import json
import math
from pathlib import Path

import pytest

from atlas.finetune.config import FinetuneConfig

pytestmark = pytest.mark.slow
TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"
DATA = Path(__file__).resolve().parents[1] / "fixtures" / "sft_tiny.jsonl"  # 16 examples


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, Path]:
    """Train once for all tests in this file: 3 steps, seq len 128, fp32, no loggers."""
    from atlas.finetune.lora import train_lora

    out = tmp_path_factory.mktemp("lora")
    cfg = FinetuneConfig(
        base_model=TINY,
        output_dir=str(out),
        max_steps=3,
        train={
            "batch_size": 2,
            "grad_accum": 1,
            "max_seq_len": 128,
            "bf16": False,
            "gradient_checkpointing": False,
            "report_to": [],
            "save_steps": 1000,
        },  # fmt: skip
        data={"train_path": str(DATA), "val_path": None},
    )
    return train_lora(cfg), out


def test_adapter_saved(run: tuple[dict, Path]) -> None:
    """The adapter config and weights exist; trainable % is between 0 and 100."""
    meta, out = run
    assert (out / "adapter_config.json").exists()
    assert any(p.name.startswith("adapter_model") for p in out.iterdir())
    assert 0 < meta["trainable_pct"] < 100
    assert json.loads((out / "atlas_meta.json").read_text())["method"] == "lora"


def test_only_lora_params_train() -> None:
    """After get_peft_model, every parameter that requires grad is a LoRA parameter."""
    from peft import get_peft_model
    from transformers import AutoModelForCausalLM

    from atlas.finetune.lora import lora_config

    cfg = FinetuneConfig(base_model=TINY, output_dir="unused")
    model = get_peft_model(AutoModelForCausalLM.from_pretrained(TINY), lora_config(cfg))
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)


def test_loss_is_finite(run: tuple[dict, Path]) -> None:
    """The logged training loss is a real number (no NaN/inf)."""
    assert math.isfinite(run[0]["final_train_loss"])


def test_adapter_loads_for_generation(run: tuple[dict, Path]) -> None:
    """TransformersClient(adapter_path=...) loads the adapter and generates text."""
    from atlas.llm.base import ChatMessage
    from atlas.llm.transformers_backend import TransformersClient

    client = TransformersClient(TINY, device="cpu", adapter_path=str(run[1]))
    assert isinstance(client.generate([ChatMessage("user", "hi")], max_tokens=4).text, str)
