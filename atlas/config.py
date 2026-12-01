"""Typed experiment config loaded from YAML, with ${VAR} interpolation and dotted overrides.

Loading happens in three steps, in this order:
    1. read the YAML file into a plain dict
    2. replace ${VAR} / ${VAR:-default} in string values with environment variables
    3. apply "dotted.key=value" overrides (e.g. from the CLI's --set, wired in Commit 06)
then validate the result into an AtlasConfig. Validation runs last, so overrides are checked too.
"""

# Read type hints lazily: allows `str | None` and forward references everywhere.
from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

# Matches ${NAME} or ${NAME:-default}.
#   group 1: the variable name (a letter or _, then letters, digits or _)
#   group 2: the default after ":-" (anything up to "}"), or None when there is no ":-"
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class LLMConfig(BaseModel):
    """Which model to call and how."""

    backend: str  # required: "fake", "ollama", "vllm", ...
    model: str  # required: the model name the backend knows, e.g. "qwen3:4b"
    base_url: str | None = None  # server URL; None lets the backend use its default
    adapter: str | None = None  # LoRA adapter: a folder or "models:/atlas-lora@champion"
    quant: dict[str, Any] | None = None  # load the base model in 4-bit, e.g. {type: nf4}
    adapter_name: str | None = None  # a LoRA served by vLLM, picked by name per request
    temperature: float = 0.0  # 0.0 = deterministic, best for repeatable experiments
    max_tokens: int = 512  # cap on the response length
    extra: dict[str, Any] = {}  # backend-specific options (pydantic copies it per instance)


class AtlasConfig(BaseModel):
    """One experiment: model, prompt, seed and optional retrieval settings."""

    experiment_name: str  # required: groups runs in MLflow
    variant: str | None = None  # evaluation variant name (V0, V1, ...); tags MLflow runs
    llm: LLMConfig  # nested model, validated recursively
    prompt_id: str  # required: prompt version in prompts/, e.g. "v001_baseline"
    seed: int = 42  # random seed, for reproducible runs
    retrieval: dict[str, Any] | None = None  # RAG settings; None = no retrieval (until Stage 3)
    rag: dict[str, Any] = {}  # RAG pipeline options, e.g. {"framework": "llamaindex"}
    eval: dict[str, Any] = {}  # evaluation options, e.g. {"judge": {backend, model, base_url}}
    guardrails: dict[str, Any] = {}  # {"input": {...}, "output": {...}} checks (Stage 9)
    # A/B of two prompt versions in the API: {"id", "a", "b", "split"} (Stage 13).
    prompt_ab: dict[str, Any] = {}
    agent: dict[str, Any] = {}
    # Harness (Stage 13): {"latency_budget_s": 30, "fallback": [<llm config>, ...]}.
    harness: dict[
        str, Any
    ] = {}  # LangGraph agent settings, e.g. {"grade_threshold": 0.0} (Stage 11)
    extra: dict[str, Any] = {}  # anything else an experiment needs


def interpolate_env(value: Any, env: Mapping[str, str] | None = None) -> Any:
    """Replace ${VAR} and ${VAR:-default} in every string inside `value`."""
    # Use the real environment unless the caller passes one (handy in tests).
    env = os.environ if env is None else env

    # Walk the parsed YAML recursively: dicts and lists hold the strings we care about.
    if isinstance(value, dict):
        return {k: interpolate_env(v, env) for k, v in value.items()}
    if isinstance(value, list):
        return [interpolate_env(v, env) for v in value]
    # Numbers, bools and None have nothing to interpolate.
    if not isinstance(value, str):
        return value

    # Called by re.sub once for each ${...} found in the string; returns the replacement text.
    def _sub(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        if name in env:  # variable is set: use its value (even if it's empty)
            return env[name]
        if default is not None:  # unset, but the YAML gave a default
            return default
        # Unset with no default: fail now rather than run an experiment with a blank setting.
        raise ValueError(f"environment variable {name} is not set and has no default")

    return _ENV_PATTERN.sub(_sub, value)


def apply_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply "dotted.key=value" overrides in place; values are typed with yaml.safe_load."""
    for item in overrides:
        # Split at the first "=" only, so values may contain "=".
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"override must look like key=value, got {item!r}")

        # "llm.temperature" -> parents ["llm"], leaf "temperature"
        *parents, leaf = key.strip().split(".")

        # Walk down to the dict that holds `leaf`, creating missing levels as empty dicts.
        node = data
        for part in parents:
            child = node.setdefault(part, {})
            if not isinstance(child, dict):  # e.g. "seed.x=1" when seed is an int
                raise ValueError(f"cannot set {key!r}: {part!r} is not a mapping")
            node = child

        # Parse the value as YAML so it gets a real type:
        # "0.5" -> 0.5, "7" -> 7, "true" -> True, "[a, b]" -> list, "hi" -> "hi", "" -> None
        node[leaf] = yaml.safe_load(raw)
    return data


def deep_merge(base: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    """Merge child into base: nested dicts merge key by key, anything else in child wins."""
    out = dict(base)
    for key, value in child.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def read_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML mapping; `extends: other.yaml` (relative to this file) is merged in first.

    The parent is read the same way, so chains of extends work; the child's keys win.
    """
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    parent = data.pop("extends", None)
    if parent:
        data = deep_merge(read_yaml(path.parent / parent), data)
    return data


def load_config(path: str | Path, overrides: list[str] | None = None) -> AtlasConfig:
    """Load a YAML config, interpolate env vars, apply overrides, and validate it."""
    # step 1: safe_load (plain Python types only, never runs code), plus `extends:` parents.
    data = read_yaml(path)

    data = interpolate_env(data)  # step 2: ${VAR}
    data = apply_overrides(data, overrides or [])  # step 3: key=value overrides
    # Check types and required fields; raises pydantic.ValidationError listing every problem.
    return AtlasConfig.model_validate(data)
