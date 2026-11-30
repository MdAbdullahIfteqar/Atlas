"""Merge a LoRA adapter into its base model and export GGUF files for llama.cpp / Ollama.

    atlas finetune export --adapter models:/atlas-lora@champion --out outputs/merged/atlas-lora \
        --gguf q4_k_m,q8_0 --llamacpp-dir ~/llama.cpp

1. Merge: load the base in bf16, apply the adapter, merge_and_unload() folds B @ A into the
   base weights, save a plain model (no adapter files). The base is NOT loaded in 4-bit:
   merging into quantized weights would round the update away and lose quality.
2. GGUF: llama.cpp's convert_hf_to_gguf.py writes an f16 GGUF, then llama-quantize makes each
   requested type (Q4_K_M ~4.8 bits/weight, Q8_0 ~8.5).
3. export_meta.json records the adapter, base model, and each GGUF's size and sha256.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from atlas.finetune.registry import resolve_adapter


def base_model_of(adapter_dir: Path) -> str:
    """The base model id the adapter was trained on (atlas_meta.json, else adapter_config.json)."""
    meta = adapter_dir / "atlas_meta.json"
    if meta.exists():
        return json.loads(meta.read_text(encoding="utf-8"))["base_model"]
    return json.loads((adapter_dir / "adapter_config.json").read_text())["base_model_name_or_path"]


def merge_adapter(adapter_dir: Path, out_dir: Path, dtype: str = "bfloat16") -> Path:
    """Fold the adapter into the base weights and save a standalone model to out_dir."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = base_model_of(adapter_dir)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=getattr(torch, dtype))
    merged = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out_dir, safe_serialization=True)  # .safetensors, no pickle
    AutoTokenizer.from_pretrained(base).save_pretrained(out_dir)
    return out_dir


def find_llamacpp(llamacpp_dir: str | Path | None) -> tuple[Path, str]:
    """(convert_hf_to_gguf.py, llama-quantize executable) from --llamacpp-dir or LLAMACPP_DIR."""
    root = llamacpp_dir or os.environ.get("LLAMACPP_DIR")
    if not root or not Path(root).expanduser().is_dir():
        raise FileNotFoundError(
            "llama.cpp not found: pass --llamacpp-dir or set LLAMACPP_DIR to a llama.cpp checkout "
            "(with convert_hf_to_gguf.py and a built llama-quantize)"
        )
    root = Path(root).expanduser()
    convert = root / "convert_hf_to_gguf.py"
    if not convert.exists():
        raise FileNotFoundError(f"{convert} is missing; is LLAMACPP_DIR a llama.cpp checkout?")
    # Built binaries live in build/bin (CMake) or the root; fall back to one on PATH.
    for cand in ("build/bin/llama-quantize", "build/bin/Release/llama-quantize", "llama-quantize"):
        for suffix in ("", ".exe"):
            if (root / f"{cand}{suffix}").exists():
                return convert, str(root / f"{cand}{suffix}")
    on_path = shutil.which("llama-quantize")
    if on_path:
        return convert, on_path
    raise FileNotFoundError(f"llama-quantize not found under {root}/build/bin or on PATH")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def to_gguf(
    merged_dir: Path, name: str, types: Sequence[str], llamacpp_dir: str | Path | None
) -> list[Path]:
    """Convert merged_dir to an f16 GGUF, then quantize it to each type; returns the files."""
    convert, quantize = find_llamacpp(llamacpp_dir)
    f16 = merged_dir / f"{name}-f16.gguf"
    # check=True: a failed step raises CalledProcessError instead of silently continuing.
    # Output isn't captured, so the tools' progress streams to the terminal.
    subprocess.run(
        [sys.executable, str(convert), str(merged_dir), "--outfile", str(f16), "--outtype", "f16"],
        check=True,
    )
    files = []
    for qtype in types:
        out = merged_dir / f"{name}-{qtype.lower()}.gguf"
        subprocess.run([quantize, str(f16), str(out), qtype.upper()], check=True)
        files.append(out)
    return files


def export(
    adapter: str,
    out_dir: str | Path,
    gguf_types: Sequence[str] = ("q4_k_m", "q8_0"),
    llamacpp_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Merge the adapter, export the GGUF types, write export_meta.json; returns the meta."""
    adapter_dir = Path(resolve_adapter(adapter))
    out = Path(out_dir)
    if gguf_types:  # fail before the (slow) merge if llama.cpp isn't available
        find_llamacpp(llamacpp_dir)
    merge_adapter(adapter_dir, out)
    files = to_gguf(out, out.name, gguf_types, llamacpp_dir) if gguf_types else []
    meta = {
        "adapter": adapter,
        "base_model": base_model_of(adapter_dir),
        "gguf": [
            {"file": f.name, "sha256": _sha256(f), "size_mb": round(f.stat().st_size / 2**20, 2)}
            for f in files
        ],
    }
    (out / "export_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
