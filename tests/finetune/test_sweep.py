"""Tests for atlas.finetune.sweep (Commit 45): override expansion, dry run, the agent function."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from atlas.cli import app
from atlas.finetune import lora, sweep

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "configs" / "finetune" / "sweep_lora.yaml"
BASE = ROOT / "configs" / "finetune" / "lora_base.yaml"


def test_expand_overrides() -> None:
    """alpha is derived as 2r; "attn_mlp" expands to 7 module names."""
    params = {"lora.r": 16, "lora.target_modules": "attn_mlp", "train.lr": 1e-4}
    out = sweep.expand_overrides(params)
    assert "lora.alpha=32" in out and "train.lr=0.0001" in out
    modules = next(o for o in out if o.startswith("lora.target_modules="))
    assert modules.count("_proj") == 7


def test_dry_run_lists_grid() -> None:
    """--dry-run prints 12 override sets (3 ranks x 2 module sets x 2 learning rates)."""
    args = ["finetune", "sweep", "--spec", str(SPEC), "--base", str(BASE), "--dry-run"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "12 override sets" in result.output


class FakeRun:
    """What wandb.init() returns: a context manager with id, config and log()."""

    id = "abc123"
    config = {"lora.r": 8, "lora.target_modules": "attn", "train.lr": 2e-4}

    def __enter__(self) -> "FakeRun":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def log(self, data: dict) -> None:
        self.logged = data


def test_agent_trains_into_run_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    """The agent function trains with output_dir outputs/sweeps/<run id> and alpha = 2r."""
    seen = {}

    def fake_train(cfg: object) -> dict:
        seen["cfg"] = cfg
        return {"trainable_pct": 0.5, "eval_loss": 1.2}

    monkeypatch.setattr(sweep, "_wandb", lambda: SimpleNamespace(init=FakeRun))
    monkeypatch.setattr(lora, "train_lora", fake_train)
    sweep.run_trial(BASE)
    assert "abc123" in seen["cfg"].output_dir
    assert seen["cfg"].lora.alpha == 16
