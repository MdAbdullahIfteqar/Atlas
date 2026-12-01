"""Fine-tuning config: a typed YAML file (configs/finetune/*.yaml) with --set overrides.

Same loading rules as experiment configs (${VAR} interpolation, dotted overrides), but its own
schema: base model, LoRA settings, training settings and data paths.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel

from atlas.config import apply_overrides, interpolate_env, read_yaml


class LoraSettings(BaseModel):
    """The adapter: rank r, scaling alpha, dropout and which layers get adapters."""

    r: int = 16  # rank of the low-rank update (adapter size grows linearly with r)
    alpha: int = 32  # scaling: the update is multiplied by alpha / r
    dropout: float = 0.05
    target_modules: list[str] = ["q_proj", "k_proj", "v_proj", "o_proj"]  # attention projections
    bias: str = "none"  # don't train bias terms


class TrainSettings(BaseModel):
    """Optimizer and schedule (passed to TRL's SFTConfig)."""

    epochs: float = 1
    lr: float = 2e-4
    batch_size: int = 4  # per device
    grad_accum: int = 4  # effective batch = batch_size * grad_accum
    max_seq_len: int = 1024  # longer examples are truncated
    warmup_ratio: float = 0.03  # share of steps with a rising learning rate
    scheduler: str = "cosine"
    bf16: bool = True  # used only when a CUDA GPU supports it
    gradient_checkpointing: bool = True  # recompute activations: less memory, ~20% slower
    eval_steps: int = 200
    save_steps: int = 200
    logging_steps: int = 10
    seed: int = 42
    optim: str = "adamw_torch"  # QLoRA uses paged_adamw_8bit
    report_to: list[str] | None = None  # None: mlflow (+ wandb when WANDB_PROJECT is set)


class DataSettings(BaseModel):
    """Where the SFT files are (from `atlas finetune build-data`)."""

    train_path: str = "data/processed/sft_train.jsonl"
    val_path: str | None = "data/processed/sft_val.jsonl"


class FinetuneConfig(BaseModel):
    """One fine-tuning run."""

    base_model: str
    output_dir: str
    lora: LoraSettings = LoraSettings()
    train: TrainSettings = TrainSettings()
    data: DataSettings = DataSettings()
    max_steps: int | None = None  # set for smoke runs (e.g. 20); None = full epochs
    quant: dict[str, Any] | None = None  # 4-bit settings (QLoRA, Stage 7)


def load_finetune_config(path: str | Path, overrides: list[str] | None = None) -> FinetuneConfig:
    """Read a fine-tuning YAML, interpolate ${VAR}, apply --set overrides, validate."""
    data = read_yaml(path)  # resolves `extends:` (QLoRA configs extend the LoRA one)
    data = apply_overrides(interpolate_env(data), overrides or [])
    return FinetuneConfig.model_validate(data)
