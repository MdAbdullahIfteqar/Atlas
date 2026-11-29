"""Tests for atlas.config (Commit 03): loading, overrides, env interpolation, validation."""

from pathlib import Path

import pydantic
import pytest

from atlas.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def _write(tmp_path: Path, text: str) -> Path:
    """Write a YAML file into pytest's temporary folder (a new one per test) and return its path."""
    path = tmp_path / "cfg.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_hello_yaml() -> None:
    """The repo's example config loads, and unset fields get their defaults."""
    cfg = load_config(ROOT / "configs" / "hello.yaml")
    assert cfg.llm.backend == "fake"
    assert cfg.seed == 42  # not in hello.yaml, so it's the AtlasConfig default


def test_overrides_are_typed() -> None:
    """Override values are parsed as YAML, so they come back as float and int, not strings."""
    cfg = load_config(ROOT / "configs" / "hello.yaml", ["llm.temperature=0.5", "seed=7"])
    assert cfg.llm.temperature == 0.5 and isinstance(cfg.llm.temperature, float)
    assert cfg.seed == 7 and isinstance(cfg.seed, int)


def test_env_interpolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """${VAR:-default} uses the default when VAR is unset, and VAR's value when it's set."""
    path = _write(
        tmp_path,
        "experiment_name: env\n"
        "prompt_id: p\n"
        "llm:\n"
        "  backend: ollama\n"
        "  model: m\n"
        '  base_url: "${OLLAMA_URL:-http://localhost:11434}"\n',
    )
    # monkeypatch changes the environment for this test only and undoes it afterwards.
    # Make sure it's unset; raising=False means no error if it already is.
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    assert load_config(path).llm.base_url == "http://localhost:11434"

    monkeypatch.setenv("OLLAMA_URL", "http://gpu-box:11434")
    assert load_config(path).llm.base_url == "http://gpu-box:11434"


def test_missing_model_fails_validation(tmp_path: Path) -> None:
    """llm.model is required, so leaving it out raises pydantic.ValidationError."""
    path = _write(tmp_path, "experiment_name: bad\nprompt_id: p\nllm:\n  backend: fake\n")
    with pytest.raises(pydantic.ValidationError):  # the test passes only if this error is raised
        load_config(path)
