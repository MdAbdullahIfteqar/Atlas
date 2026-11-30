"""Tests for QLoRA (Commit 50): config inheritance, same LoRA setup as LoRA, a GPU smoke run."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from atlas.finetune import common, lora, qlora, quant
from atlas.finetune.config import load_finetune_config

ROOT = Path(__file__).resolve().parents[2]
QLORA_YAML = ROOT / "configs" / "finetune" / "qlora_base.yaml"


def test_extends_merges_parent(tmp_path: Path) -> None:
    """A child YAML overriding lora.r keeps every other key from its parent."""
    (tmp_path / "parent.yaml").write_text(
        "base_model: m\noutput_dir: o\nlora: {r: 16, alpha: 32}\ntrain: {lr: 0.0002}\n",
        encoding="utf-8",
    )
    (tmp_path / "child.yaml").write_text("extends: parent.yaml\nlora: {r: 8}\n", encoding="utf-8")
    cfg = load_finetune_config(tmp_path / "child.yaml")
    assert (cfg.lora.r, cfg.lora.alpha, cfg.train.lr, cfg.base_model) == (8, 32, 2e-4, "m")


class StubTrainer:
    """Stands in for SFTTrainer: records its arguments, 'trains' instantly."""

    calls: list = []

    def __init__(self, model: object, args: object, **kwargs: object) -> None:
        StubTrainer.calls.append(args)
        self.model = SimpleNamespace(save_pretrained=lambda out: None)
        self.state = SimpleNamespace(log_history=[{"train_loss": 1.0}])

    def train(self) -> None:
        return None


def test_qlora_matches_lora_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Same base config -> identical LoraConfig; QLoRA adds optim paged_adamw_8bit."""
    seen_lora = []
    dummy = torch.nn.Linear(2, 2)  # something with parameters() for the trainable count
    tok = SimpleNamespace(save_pretrained=lambda out: None)
    monkeypatch.setattr(
        common, "apply_lora", lambda m, cfg: seen_lora.append(common.lora_config(cfg)) or dummy
    )  # noqa: E501
    for mod in (lora, qlora):
        monkeypatch.setattr(mod, "apply_lora", common.apply_lora)
        monkeypatch.setattr(mod, "load_tokenizer", lambda name: tok)
    monkeypatch.setattr(lora, "load_base_model", lambda cfg, bf16: dummy)
    monkeypatch.setattr(quant, "load_4bit_model", lambda name, q: dummy)
    monkeypatch.setattr(common, "load_sft_datasets", lambda cfg: ([], None))
    import trl

    monkeypatch.setattr(trl, "SFTTrainer", StubTrainer)
    StubTrainer.calls = []
    q_cfg = load_finetune_config(QLORA_YAML, [f"output_dir={tmp_path / 'q'}", "train.report_to=[]"])
    l_cfg = q_cfg.model_copy(update={"quant": None, "output_dir": str(tmp_path / "l")})
    l_cfg.train = l_cfg.train.model_copy(update={"optim": "adamw_torch"})
    lora.train_lora(l_cfg)
    qlora.train_qlora(q_cfg)
    assert seen_lora[0] == seen_lora[1]  # the same adapter definition for both
    assert StubTrainer.calls[1].optim == "paged_adamw_8bit"
    assert StubTrainer.calls[0].optim != "paged_adamw_8bit"


@pytest.mark.gpu
def test_qlora_smoke_run(tmp_path: Path) -> None:
    """A 5-step QLoRA run on a small model saves an adapter and records peak VRAM."""
    data = ROOT / "tests" / "fixtures" / "sft_tiny.jsonl"
    cfg = load_finetune_config(
        QLORA_YAML,
        [
            "base_model=facebook/opt-125m",
            f"output_dir={tmp_path}",
            "max_steps=5",
            "lora.target_modules=[q_proj, v_proj]",
            "train.max_seq_len=128",
            "train.report_to=[]",
            f"data.train_path={data.as_posix()}",
            "data.val_path=null",
        ],
    )
    meta = qlora.train_qlora(cfg)
    assert (tmp_path / "adapter_config.json").exists()
    assert json.loads((tmp_path / "atlas_meta.json").read_text())["peak_vram_gb"] > 0
    assert meta["method"] == "qlora"
