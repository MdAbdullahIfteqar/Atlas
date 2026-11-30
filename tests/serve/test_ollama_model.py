"""Tests for atlas.serve.ollama_model (Commit 56): Modelfile, ollama create, a live model."""

import subprocess
from pathlib import Path

import pytest

from atlas.serve import ollama_model


def test_modelfile_contents(tmp_path: Path) -> None:
    """First line FROM <gguf>; it sets SYSTEM and temperature 0."""
    gguf = tmp_path / "atlas-lora-q4_k_m.gguf"
    gguf.write_bytes(b"GGUF")
    text = ollama_model.write_modelfile(gguf).read_text(encoding="utf-8")
    assert text.splitlines()[0].startswith("FROM ")
    assert "SYSTEM" in text and "PARAMETER temperature 0" in text


def test_create_calls_ollama(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`ollama create atlas-lora -f <Modelfile>` is run."""
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    calls = []
    monkeypatch.setattr(ollama_model, "base_template", lambda base: "TEMPLATE")
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: calls.append(cmd))
    modelfile = ollama_model.create_model(gguf, "atlas-lora")
    assert calls == [["ollama", "create", "atlas-lora", "-f", str(modelfile)]]


@pytest.mark.integration
def test_live_model_answers() -> None:
    """The created atlas-lora model answers a fixture question with a parseable decision."""
    from atlas.eval.closed_book import extract_decision
    from atlas.llm.base import ChatMessage
    from atlas.llm.ollama import OllamaClient
    from atlas.prompts import load_prompt

    messages = load_prompt("v002_closed_book").render(
        question="Does daily walking lower resting blood pressure in adults?"
    )
    text = OllamaClient(model="atlas-lora").generate([ChatMessage(**m) for m in messages]).text
    assert extract_decision(text) is not None
