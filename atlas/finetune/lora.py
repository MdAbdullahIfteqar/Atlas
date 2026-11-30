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

import json
import os
import time
from pathlib import Path
from typing import Any

from atlas.finetune.config import FinetuneConfig

# Used when the tokenizer has none (tiny test models): a plain ChatML-style template.
FALLBACK_CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}\n{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)


def load_tokenizer(base_model: str) -> Any:
    """Tokenizer with a pad token and a chat template (falls back to simple ones)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token  # batching needs a pad token; EOS is the usual choice
    if not getattr(tok, "chat_template", None):
        tok.chat_template = FALLBACK_CHAT_TEMPLATE
    return tok


def to_prompt_completion(example: dict[str, Any]) -> dict[str, Any]:
    """{"messages": [sys, user, assistant]} -> {"prompt": [sys, user], "completion": [assistant]}.

    TRL computes the loss only on the completion for this format (completion_only_loss).
    """
    messages = example["messages"]
    return {"prompt": messages[:-1], "completion": messages[-1:]}


def load_sft_datasets(cfg: FinetuneConfig) -> tuple[Any, Any | None]:
    """Train (and optional val) datasets in prompt/completion form."""
    from datasets import load_dataset

    files = {"train": cfg.data.train_path}
    if cfg.data.val_path and Path(cfg.data.val_path).exists():
        files["validation"] = cfg.data.val_path
    ds = load_dataset("json", data_files=files)
    ds = ds.map(to_prompt_completion, remove_columns=["messages"])
    return ds["train"], ds.get("validation")


def lora_config(cfg: FinetuneConfig) -> Any:
    """The peft LoraConfig for cfg.lora (shared by LoRA and QLoRA)."""
    from peft import LoraConfig

    return LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=list(cfg.lora.target_modules),
        bias=cfg.lora.bias,
        task_type="CAUSAL_LM",
    )


def count_parameters(model: Any) -> tuple[int, int]:
    """(trainable, total) parameter counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def _report_to(cfg: FinetuneConfig) -> list[str]:
    """Where the trainer logs: MLflow always, W&B too when WANDB_PROJECT is set."""
    if cfg.train.report_to is not None:
        return list(cfg.train.report_to)
    return ["mlflow"] + (["wandb"] if os.environ.get("WANDB_PROJECT") else [])


def sft_config(cfg: FinetuneConfig, use_bf16: bool) -> Any:
    """TRL SFTConfig built from cfg.train (shared by LoRA and QLoRA)."""
    from trl import SFTConfig

    t = cfg.train
    has_val = bool(cfg.data.val_path and Path(cfg.data.val_path).exists())
    return SFTConfig(
        output_dir=cfg.output_dir,
        num_train_epochs=t.epochs,
        max_steps=cfg.max_steps if cfg.max_steps else -1,  # -1: run the full epochs
        learning_rate=t.lr,
        per_device_train_batch_size=t.batch_size,
        per_device_eval_batch_size=t.batch_size,
        gradient_accumulation_steps=t.grad_accum,
        max_length=t.max_seq_len,
        warmup_steps=t.warmup_ratio,  # transformers 5: a value < 1 is a fraction of all steps
        lr_scheduler_type=t.scheduler,
        bf16=use_bf16,
        gradient_checkpointing=t.gradient_checkpointing,
        eval_strategy="steps" if has_val else "no",
        eval_steps=t.eval_steps,
        save_steps=t.save_steps,
        logging_steps=t.logging_steps,
        seed=t.seed,
        optim=t.optim,
        report_to=_report_to(cfg),
        completion_only_loss=True,  # loss on the assistant answer only
    )


def write_meta(cfg: FinetuneConfig, out: Path, method: str, extra: dict[str, Any]) -> dict:
    """atlas_meta.json: what produced this adapter (read by the registry and the reports)."""
    from atlas.tracking import git_tags

    manifest_path = Path(cfg.data.train_path).with_name("sft_manifest.json")
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    meta = {
        "method": method,
        "base_model": cfg.base_model,
        "lora": cfg.lora.model_dump(),
        "train": cfg.train.model_dump(),
        "max_steps": cfg.max_steps,
        "quant": cfg.quant,
        "data_manifest_sha256": manifest.get("sha256"),
        "leakage_checked": bool(manifest.get("leakage_checked")),
        "git_commit": git_tags()["git_commit"],
        **extra,
    }
    (out / "atlas_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def train_lora(cfg: FinetuneConfig) -> dict[str, Any]:
    """Train a LoRA adapter as cfg describes; returns the atlas_meta.json contents."""
    import torch
    from peft import get_peft_model
    from transformers import AutoModelForCausalLM

    use_bf16 = cfg.train.bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    tokenizer = load_tokenizer(cfg.base_model)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model, dtype=torch.bfloat16 if use_bf16 else torch.float32
    )
    model = get_peft_model(model, lora_config(cfg))
    return _train(cfg, model, tokenizer, use_bf16, method="lora")


def _train(cfg: FinetuneConfig, model: Any, tokenizer: Any, use_bf16: bool, method: str) -> dict:
    """The shared SFT loop: train, save adapter + tokenizer, write atlas_meta.json."""
    import math

    import torch
    from trl import SFTTrainer

    trainable, total = count_parameters(model)
    trainable_pct = 100 * trainable / total
    print(f"trainable params: {trainable:,} / {total:,} ({trainable_pct:.3f}%)")
    train_ds, val_ds = load_sft_datasets(cfg)
    trainer = SFTTrainer(
        model=model,
        args=sft_config(cfg, use_bf16),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train()
    hours = (time.perf_counter() - start) / 3600
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0

    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(out)  # adapter_config.json + adapter weights only
    tokenizer.save_pretrained(out)
    history = trainer.state.log_history
    # Per-step "loss" entries (every logging_steps), else the end-of-training average.
    losses = [h["loss"] for h in history if "loss" in h] or [
        h["train_loss"] for h in history if "train_loss" in h
    ]
    eval_losses = [h["eval_loss"] for h in history if "eval_loss" in h]
    return write_meta(
        cfg,
        out,
        method,
        {
            "trainable_params": trainable,
            "total_params": total,
            "trainable_pct": trainable_pct,
            "final_train_loss": losses[-1] if losses else math.nan,
            "eval_loss": eval_losses[-1] if eval_losses else None,
            "peak_vram_gb": peak_gb,
            "train_hours": hours,
        },
    )
