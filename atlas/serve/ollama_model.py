"""Turn an exported GGUF into an Ollama model: write a Modelfile, run `ollama create`.

    atlas serve ollama-create --gguf outputs/merged/atlas-lora/atlas-lora-q4_k_m.gguf
    ollama run atlas-lora

The Modelfile says which weights to use (FROM), how to lay out a chat for this model family
(TEMPLATE, copied from the base model in Ollama when available), the default system message
(SYSTEM: the same text as prompt v002, so it matches training), deterministic sampling, and the
family's end-of-turn token (stop), so answers end where they should.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from atlas.prompts import load_prompt

# Llama 3 chat format: used when `ollama show <base> --template` isn't available.
LLAMA3_TEMPLATE = (
    "{{ if .System }}<|start_header_id|>system<|end_header_id|>\n\n{{ .System }}<|eot_id|>{{ end }}"
    "{{ if .Prompt }}<|start_header_id|>user<|end_header_id|>\n\n{{ .Prompt }}<|eot_id|>{{ end }}"
    "<|start_header_id|>assistant<|end_header_id|>\n\n{{ .Response }}<|eot_id|>"
)
LLAMA3_STOP = "<|eot_id|>"


def base_template(base: str = "llama3.2:3b") -> str:
    """The chat template Ollama uses for `base`, or the documented Llama 3 default."""
    if shutil.which("ollama"):
        try:
            out = subprocess.run(
                ["ollama", "show", base, "--template"],
                capture_output=True, text=True, check=True, timeout=30,
            )  # fmt: skip
            if out.stdout.strip():
                return out.stdout.strip()
        except (subprocess.SubprocessError, OSError):
            pass  # model not pulled or Ollama not running: use the default below
    return LLAMA3_TEMPLATE


def write_modelfile(gguf: str | Path, template: str | None = None) -> Path:
    """Write <gguf folder>/Modelfile and return its path."""
    gguf = Path(gguf).resolve()
    system = load_prompt("v002_closed_book").system or ""
    lines = [
        f"FROM {gguf.as_posix()}",
        f'TEMPLATE """{template or LLAMA3_TEMPLATE}"""',
        f'SYSTEM """{system}"""',
        "PARAMETER temperature 0",  # deterministic answers, like every Atlas eval
        f'PARAMETER stop "{LLAMA3_STOP}"',
    ]
    path = gguf.parent / "Modelfile"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def create_model(gguf: str | Path, name: str, base: str = "llama3.2:3b") -> Path:
    """Write the Modelfile (template from `base`) and register it in Ollama as `name`."""
    modelfile = write_modelfile(gguf, base_template(base))
    subprocess.run(["ollama", "create", name, "-f", str(modelfile)], check=True)
    return modelfile
