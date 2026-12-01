"""LoRA hyperparameter sweep with Weights & Biases: rank, target modules, learning rate.

    atlas finetune sweep --count 12        # spec + base config default to configs/finetune/
    atlas finetune sweep --dry-run         # print the override sets only

W&B picks the next combination (a grid here). Our agent function turns it into dotted
overrides on the base config (deriving lora.alpha = 2 * r and expanding module-set names),
trains one adapter into outputs/sweeps/<run_id> and reports eval_loss back to the sweep.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import yaml

# Short names in the sweep spec -> the real module lists (Llama-style layer names).
MODULE_SETS = {
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "attn_mlp": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


def _wandb() -> Any:
    """The wandb module (a function, so tests can swap it out)."""
    import wandb  # lazy and optional: only sweeps need it

    return wandb


def load_spec(path: str | Path) -> dict[str, Any]:
    """Read a W&B sweep spec YAML."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def expand_overrides(params: dict[str, Any]) -> list[str]:
    """Sweep parameters -> dotted --set overrides (alpha derived, module sets expanded)."""
    out = []
    for key, value in params.items():
        if key == "lora.target_modules":
            value = MODULE_SETS.get(value, value)  # "attn_mlp" -> its 7 module names
        if isinstance(value, list):
            value = "[" + ", ".join(map(str, value)) + "]"  # YAML list syntax for the override
        out.append(f"{key}={value}")
    if "lora.r" in params:
        out.append(f"lora.alpha={2 * int(params['lora.r'])}")  # keep alpha / r = 2
    return out


def grid(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Every combination of the spec's parameter values (what a grid sweep runs)."""
    names = list(spec["parameters"])
    values = [spec["parameters"][n]["values"] for n in names]
    return [dict(zip(names, combo, strict=True)) for combo in itertools.product(*values)]


def run_trial(base_config: str | Path) -> dict[str, Any]:
    """The W&B agent's function: one sweep run = one adapter trained with that run's params."""
    from atlas.finetune import lora
    from atlas.finetune.config import load_finetune_config

    wandb = _wandb()
    with wandb.init() as run:
        overrides = expand_overrides(dict(run.config))
        overrides.append(f"output_dir=outputs/sweeps/{run.id}")
        meta = lora.train_lora(load_finetune_config(base_config, overrides))
        run.log({"eval_loss": meta.get("eval_loss"), "trainable_pct": meta["trainable_pct"]})
        return meta


def run_sweep(
    spec_path: str | Path,
    base_config: str | Path,
    count: int,
    project: str = "atlas",
    sweep_id: str | None = None,
) -> str:
    """Create (or join) the sweep and run `count` trials in this process; returns its id."""
    wandb = _wandb()
    sweep_id = sweep_id or wandb.sweep(load_spec(spec_path), project=project)
    wandb.agent(sweep_id, function=lambda: run_trial(base_config), count=count, project=project)
    return sweep_id
