"""Adapter registry: LoRA adapters as versioned models in MLflow, loadable by alias.

    v = register_adapter("outputs/sweeps/abc123", name="atlas-lora", alias="candidate")
    promote("atlas-lora", v, "champion")
    path = resolve_adapter("models:/atlas-lora@champion")   # downloads to a local cache folder

Any LLM config can then say `llm.adapter: models:/atlas-lora@champion`, and the Transformers
backend loads that adapter on top of the base model.
How it's stored: the adapter folder is logged as artifacts of an MLflow run (with the
atlas_meta.json values as params), and a model version points at those artifacts. Aliases
("candidate", "champion") are movable labels on versions.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

CACHE_DIR = Path(__file__).resolve().parents[2] / "outputs" / "adapter_cache"


def _flat_params(meta: dict[str, Any]) -> dict[str, Any]:
    """atlas_meta.json -> flat MLflow params (lora.r, train.lr, trainable_pct, ...)."""
    from atlas.tracking import flatten

    return {k: v for k, v in flatten(meta).items() if not isinstance(v, dict)}


def register_adapter(
    output_dir: str | Path, name: str = "atlas-lora", alias: str | None = "candidate"
) -> int:
    """Log the adapter folder to MLflow, register a new model version, set the alias."""
    import mlflow
    from mlflow.tracking import MlflowClient

    output_dir = Path(output_dir)
    meta = json.loads((output_dir / "atlas_meta.json").read_text(encoding="utf-8"))
    mlflow.set_experiment("adapters")
    with mlflow.start_run(run_name=f"register-{name}") as run:
        mlflow.log_params(_flat_params(meta))
        mlflow.log_artifacts(str(output_dir), artifact_path="adapter")
    client = MlflowClient()
    if not client.search_registered_models(filter_string=f"name = '{name}'"):
        client.create_registered_model(name, description="Atlas LoRA adapters")
    # A version points straight at the run's artifact folder (an adapter isn't an MLflow
    # "logged model", so register_model() doesn't apply).
    version = client.create_model_version(
        name, source=f"{run.info.artifact_uri}/adapter", run_id=run.info.run_id
    )
    if alias:
        client.set_registered_model_alias(name, alias, version.version)
    return int(version.version)


def promote(name: str, version: int, alias: str = "champion") -> None:
    """Point `alias` (e.g. champion) at a version."""
    from mlflow.tracking import MlflowClient

    MlflowClient().set_registered_model_alias(name, alias, str(version))


def resolve_adapter(ref: str, cache_dir: Path | None = None) -> str:
    """A local folder for an adapter reference.

    "models:/name@alias" or "models:/name/3" -> downloaded into the cache; any other value is
    treated as a local path and returned unchanged.
    """
    if not ref.startswith("models:/"):
        return ref
    import mlflow

    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", ref.removeprefix("models:/"))  # folder-safe name
    dst = (cache_dir or CACHE_DIR) / safe
    dst.mkdir(parents=True, exist_ok=True)
    # An alias can move to a new version, so always download (MLflow overwrites the files).
    return mlflow.artifacts.download_artifacts(artifact_uri=ref, dst_path=str(dst))


def pick_best(sweep_dir: str | Path, metric: str = "eval_loss") -> Path:
    """The run folder (with atlas_meta.json) whose `metric` is lowest."""
    candidates = []
    for meta_path in Path(sweep_dir).glob("*/atlas_meta.json"):
        value = json.loads(meta_path.read_text(encoding="utf-8")).get(metric)
        if value is not None:
            candidates.append((float(value), meta_path.parent))
    if not candidates:
        raise FileNotFoundError(f"no run in {sweep_dir} has {metric} in atlas_meta.json")
    return min(candidates)[1]
