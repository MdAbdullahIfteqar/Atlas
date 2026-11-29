"""Experiment tracking: one context manager that logs config, git state and prompt hash to MLflow.

Every experiment in Atlas runs inside start_run(cfg), so each MLflow run records:
    params  - the whole config, flattened: llm.backend, llm.model, llm.temperature, seed, ...
    tags    - git_commit, git_dirty, prompt_id, prompt_hash
so any result can be traced back to the exact code, settings and prompt wording behind it.

Usage:
    cfg = load_config("configs/hello.yaml")
    with start_run(cfg, run_name="first-try") as run:
        log_metrics({"accuracy": 0.81})
        log_artifact("outputs/answers.jsonl")
    print(run.info.run_id)

Where runs go: env MLFLOW_TRACKING_URI (http://localhost:5000 for the Docker stack in .env),
or a local ./mlruns folder when it isn't set.
W&B mirroring: if WANDB_PROJECT is set and the wandb package is installed, the same config
and metrics also go to Weights & Biases. Otherwise W&B is skipped silently.
"""

# Read type hints lazily: allows `str | None` everywhere.
from __future__ import annotations

import os
import subprocess  # runs git to read the current commit
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlflow

from atlas.config import AtlasConfig
from atlas.prompts import load_prompt

# Used when MLFLOW_TRACKING_URI isn't set: a folder named mlruns in the current directory
# (ignored by git, see .gitignore).
DEFAULT_TRACKING_URI = "file:./mlruns"

# The W&B run opened by start_run, so log_metrics can mirror to it. None when W&B is off.
# Module-level because log_metrics is called without a run object.
_wandb_run: Any = None


def flatten(data: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested dicts into dotted keys: {"llm": {"model": "x"}} -> {"llm.model": "x"}."""
    flat: dict[str, Any] = {}
    for key, value in data.items():
        name = f"{prefix}{key}"                     # e.g. "llm." + "model"
        if isinstance(value, Mapping):
            # Go one level deeper. An empty dict (e.g. extra={}) adds nothing.
            flat.update(flatten(value, prefix=f"{name}."))
        else:
            flat[name] = value                      # leaf value: str, number, bool, None, list
    return flat


def _git(*args: str) -> str | None:
    """Run a git command and return its trimmed output, or None if git fails or isn't installed."""
    try:
        result = subprocess.run(
            ["git", *args],
            capture_output=True,    # keep git's output out of the console
            text=True,              # decode stdout to str
            check=True,             # non-zero exit (e.g. not a git repo) -> CalledProcessError
            timeout=10,             # never hang a run on git
        )
    # OSError covers "git not installed" (FileNotFoundError); the other two are failures above.
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip()


def git_tags() -> dict[str, str]:
    """Return {"git_commit": sha or "unknown", "git_dirty": "true"/"false"/"unknown"}."""
    commit = _git("rev-parse", "HEAD")              # full 40-character sha of the checkout
    # --porcelain prints one line per changed or untracked file; empty output = clean tree.
    status = _git("status", "--porcelain")
    if status is None:
        dirty = "unknown"                           # git failed, so we can't tell
    else:
        dirty = "true" if status else "false"
    return {"git_commit": commit or "unknown", "git_dirty": dirty}


def _start_wandb(cfg: AtlasConfig, params: dict[str, Any], run_name: str | None) -> Any:
    """Open a W&B run if WANDB_PROJECT is set and wandb is installed; otherwise return None."""
    project = os.environ.get("WANDB_PROJECT")
    if not project:                                 # unset or empty -> W&B off
        return None
    try:
        import wandb  # lazy and optional: not a dependency of Atlas
    except ImportError:
        return None
    # WANDB_API_KEY is read from the environment by wandb itself.
    return wandb.init(project=project, name=run_name, group=cfg.experiment_name, config=params)


@contextmanager
def start_run(cfg: AtlasConfig, run_name: str | None = None) -> Iterator[mlflow.ActiveRun]:
    """Open an MLflow run for `cfg`, log its params and tags, and yield the run."""
    global _wandb_run

    # Read the URI on every call (not at import), so tests can change it with monkeypatch.
    uri = os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
    if uri.startswith("file:"):
        # MLflow 3.18 put the plain-folder store in "maintenance mode" and refuses it unless
        # MLFLOW_ALLOW_FILE_STORE=true. We still want it for offline runs and unit tests (the
        # SQLite alternative needs SQLAlchemy's compiled extension, which Windows Application
        # Control blocks on this machine). setdefault: an explicit user setting wins.
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(uri)
    # Picks the experiment by name, creating it the first time it's used.
    mlflow.set_experiment(cfg.experiment_name)

    # model_dump() turns the pydantic config into plain dicts, then flatten makes dotted keys.
    params = flatten(cfg.model_dump())
    prompt = load_prompt(cfg.prompt_id)             # raises KeyError if the prompt doesn't exist
    tags = {**git_tags(), "prompt_id": prompt.id, "prompt_hash": prompt.hash}

    # mlflow.start_run ends the run when the block exits: FINISHED normally, FAILED on error.
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)                   # values are stored as strings
        mlflow.set_tags(tags)
        _wandb_run = _start_wandb(cfg, params, run_name)
        try:
            yield run                               # the caller's `with` body runs here
        finally:
            # Always close W&B, even if the body raised, so the next run starts clean.
            if _wandb_run is not None:
                _wandb_run.finish()
            _wandb_run = None


def log_metrics(metrics: Mapping[str, float], step: int | None = None) -> None:
    """Log metrics to the active MLflow run, and to W&B when it's on."""
    mlflow.log_metrics(dict(metrics), step=step)    # step: e.g. the epoch; None = MLflow default
    if _wandb_run is not None:
        _wandb_run.log(dict(metrics), step=step)


def log_artifact(path: str | Path) -> None:
    """Copy a file into the active MLflow run's artifacts."""
    mlflow.log_artifact(str(path))
