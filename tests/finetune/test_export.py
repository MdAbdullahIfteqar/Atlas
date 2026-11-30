"""Tests for atlas.finetune.export (Commit 55): exact merge, GGUF steps, missing llama.cpp."""

import json
import subprocess
from pathlib import Path

import pytest

from atlas.finetune import export

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


@pytest.mark.slow
def test_merge_matches_peft_logits(tmp_path: Path) -> None:
    """Merged weights give the same logits as base + adapter, and no adapter files remain."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    torch.manual_seed(0)
    peft_model = get_peft_model(
        AutoModelForCausalLM.from_pretrained(TINY),
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
    )
    with torch.no_grad():  # B starts at zero (a no-op adapter): randomize it so merging matters
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.normal_(0, 0.5)
    adapter = tmp_path / "adapter"
    peft_model.save_pretrained(adapter)
    (adapter / "atlas_meta.json").write_text(json.dumps({"base_model": TINY}), encoding="utf-8")

    merged_dir = export.merge_adapter(adapter, tmp_path / "merged", dtype="float32")
    merged = AutoModelForCausalLM.from_pretrained(merged_dir)
    ids = torch.tensor([[1, 5, 9, 13]])
    with torch.no_grad():
        expected = peft_model(ids).logits
        actual = merged(ids).logits
    assert torch.allclose(expected, actual, atol=1e-4)
    assert not (merged_dir / "adapter_config.json").exists()


def _fake_llamacpp(root: Path) -> Path:
    """A folder that looks like a built llama.cpp checkout."""
    (root / "build" / "bin").mkdir(parents=True)
    (root / "convert_hf_to_gguf.py").write_text("# fake", encoding="utf-8")
    (root / "build" / "bin" / "llama-quantize").write_text("fake", encoding="utf-8")
    return root


def test_gguf_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One convert call and one quantize call per type; export_meta lists 2 GGUF files."""
    calls = []

    def fake_run(cmd: list, check: bool) -> None:
        calls.append(cmd)
        out = cmd[cmd.index("--outfile") + 1] if "--outfile" in cmd else cmd[2]
        Path(out).write_bytes(b"GGUF")  # the file the real tool would write

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(export, "resolve_adapter", lambda ref: str(tmp_path / "adapter"))
    monkeypatch.setattr(export, "base_model_of", lambda d: TINY)
    monkeypatch.setattr(
        export, "merge_adapter", lambda a, out, dtype="bfloat16": out.mkdir(parents=True) or out
    )
    meta = export.export("models:/atlas-lora@champion", tmp_path / "out" / "atlas-lora",
                         ["q4_k_m", "q8_0"], _fake_llamacpp(tmp_path / "llama.cpp"))  # fmt: skip
    assert sum("convert_hf_to_gguf.py" in " ".join(c) for c in calls) == 1
    assert [c[-1] for c in calls[1:]] == ["Q4_K_M", "Q8_0"]
    written = json.loads((tmp_path / "out" / "atlas-lora" / "export_meta.json").read_text())
    assert len(written["gguf"]) == 2 == len(meta["gguf"])


def test_missing_llamacpp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a llama.cpp folder the error tells you to set LLAMACPP_DIR."""
    monkeypatch.delenv("LLAMACPP_DIR", raising=False)
    with pytest.raises(FileNotFoundError, match="LLAMACPP_DIR"):
        export.find_llamacpp(tmp_path / "nope")
