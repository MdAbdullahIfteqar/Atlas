"""Typed experiment config loaded from YAML, with ${VAR} interpolation and dotted overrides."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

# ${VAR} or ${VAR:-default}
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class LLMConfig(BaseModel):
    """Which model to call and how."""

    backend: str
    model: str
    base_url: str | None = None
    temperature: float = 0.0
    max_tokens: int = 512
    extra: dict[str, Any] = {}


class AtlasConfig(BaseModel):
    """One experiment: model, prompt, seed and optional retrieval settings."""

    experiment_name: str
    llm: LLMConfig
    prompt_id: str
    seed: int = 42
    retrieval: dict[str, Any] | None = None
    extra: dict[str, Any] = {}


def interpolate_env(value: Any, env: Mapping[str, str] | None = None) -> Any:
    """Replace ${VAR} and ${VAR:-default} in every string inside `value`."""
    env = os.environ if env is None else env
    if isinstance(value, dict):
        return {k: interpolate_env(v, env) for k, v in value.items()}
    if isinstance(value, list):
        return [interpolate_env(v, env) for v in value]
    if not isinstance(value, str):
        return value

    def _sub(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        if name in env:
            return env[name]
        if default is not None:
            return default
        raise ValueError(f"environment variable {name} is not set and has no default")

    return _ENV_PATTERN.sub(_sub, value)


def apply_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply "dotted.key=value" overrides in place; values are typed with yaml.safe_load."""
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"override must look like key=value, got {item!r}")
        *parents, leaf = key.strip().split(".")
        node = data
        for part in parents:
            child = node.setdefault(part, {})
            if not isinstance(child, dict):
                raise ValueError(f"cannot set {key!r}: {part!r} is not a mapping")
            node = child
        node[leaf] = yaml.safe_load(raw)
    return data


def load_config(path: str | Path, overrides: list[str] | None = None) -> AtlasConfig:
    """Load a YAML config, interpolate env vars, apply overrides, and validate it."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    data = interpolate_env(data)
    data = apply_overrides(data, overrides or [])
    return AtlasConfig.model_validate(data)
