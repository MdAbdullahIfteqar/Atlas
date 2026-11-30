"""Variant registry: configs/variants/<v>.yaml -> config, suites and a reproducibility check.

cfg = load_variant("v1")                       # resolves retrieval.from
suites = build_suites(cfg, ["accuracy", "ragas"])
problems = check_against(new_metrics, reference_run_id, tolerance=0.02)
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from atlas.config import AtlasConfig, load_config

ROOT = Path(__file__).resolve().parents[2]
VARIANTS_DIR = ROOT / "configs" / "variants"
SUITES = ("accuracy", "ragas", "deepeval", "trulens")


def load_variant(name: str, overrides: list[str] | None = None) -> AtlasConfig:
    """Load configs/variants/<name>.yaml; `retrieval: {from: path}` copies that config's block."""
    cfg = load_config(VARIANTS_DIR / f"{name.lower()}.yaml", overrides)
    retrieval = dict(cfg.retrieval or {})
    source = retrieval.pop("from", None)
    if source:
        # The referenced config's retrieval block, with any keys set here taking precedence.
        base = load_config(ROOT / source).retrieval or {}
        cfg = cfg.model_copy(update={"retrieval": {**base, **retrieval}})
    return cfg


def build_suites(cfg: AtlasConfig, names: Sequence[str] | None = None) -> list[Any]:
    """Suites by name (default: the variant's eval.suites), all judged by eval.judge."""
    from atlas.eval.suites.base import AccuracySuite

    names = list(names or cfg.eval.get("suites", ["accuracy"]))
    unknown = set(names) - set(SUITES)
    if unknown:
        raise ValueError(f"unknown suites {sorted(unknown)}; choose from {', '.join(SUITES)}")
    judge = cfg.eval.get("judge", {})
    suites: list[Any] = []
    for name in names:
        if name == "accuracy":
            suites.append(AccuracySuite())
        elif name == "ragas":
            from atlas.eval.suites.ragas_suite import RagasSuite

            metrics = cfg.eval.get("ragas_metrics")
            kwargs = {"metrics": metrics} if metrics else {}
            suites.append(RagasSuite(judge, embed_model=cfg.eval.get("embed_model",
                          "sentence-transformers/all-MiniLM-L6-v2"), **kwargs))  # fmt: skip
        elif name == "deepeval":
            from atlas.eval.suites.deepeval_suite import DeepEvalSuite

            suites.append(DeepEvalSuite(judge, metrics=cfg.eval.get("deepeval_metrics")))
        else:
            from atlas.eval.suites.trulens_suite import TruLensSuite

            suites.append(TruLensSuite(judge, app_version=cfg.variant or "dev"))
    return suites


def check_against(
    metrics: dict[str, tuple[float, float]], run_id: str, tolerance: float = 0.02
) -> list[str]:
    """Shared metrics whose mean differs from the reference run by more than `tolerance`."""
    from mlflow.tracking import MlflowClient

    reference = MlflowClient().get_run(run_id).data.metrics
    problems = []
    for name, (mean, _std) in metrics.items():
        ref = reference.get(f"{name}_mean")
        if ref is not None and abs(mean - ref) > tolerance:
            problems.append(f"{name}: {mean:.4f} vs reference {ref:.4f} (|diff| > {tolerance})")
    return problems


def _adapter_version(ref: str) -> str:
    """Registry version behind a models:/ reference ("local" for a plain folder)."""
    if not ref.startswith("models:/"):
        return "local"
    from mlflow.tracking import MlflowClient

    name, _, rest = ref.removeprefix("models:/").partition("@")
    if rest:  # models:/name@alias
        return str(MlflowClient().get_model_version_by_alias(name, rest).version)
    return ref.rsplit("/", 1)[-1]  # models:/name/3


def adapter_params(cfg: AtlasConfig, manifest_path: Path | None = None) -> dict[str, Any]:
    """MLflow params describing cfg's adapter, after checking it was trained on clean data.

    The guard: the adapter's atlas_meta.json must name the data manifest it was trained on,
    that manifest must say leakage_checked, and its sha256 must match. Otherwise evaluating
    would risk scoring a model that saw test questions, so this raises.
    """
    import json

    from atlas.finetune import data as ft_data
    from atlas.finetune.registry import resolve_adapter

    ref = cfg.llm.adapter
    if not ref:
        return {}
    meta = json.loads((Path(resolve_adapter(ref)) / "atlas_meta.json").read_text(encoding="utf-8"))
    manifest_path = manifest_path or ft_data.PROCESSED_DIR / "sft_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    if not (
        meta.get("leakage_checked")
        and manifest.get("leakage_checked")
        and meta.get("data_manifest_sha256")
        and meta["data_manifest_sha256"] == manifest.get("sha256")
    ):
        raise RuntimeError(
            f"adapter {ref} failed the leakage check: its training data manifest sha "
            f"{meta.get('data_manifest_sha256')} doesn't match a leakage-checked manifest "
            f"({manifest_path}); rebuild the data with `atlas finetune build-data` and retrain"
        )
    return {
        "adapter": ref,
        "adapter_version": _adapter_version(ref),
        "lora_r": meta.get("lora", {}).get("r"),
        "lora_target_modules": ",".join(meta.get("lora", {}).get("target_modules", [])),
        "trainable_pct": meta.get("trainable_pct"),
        # 4-bit inference changes quality and latency, so it's part of the variant's identity.
        "inference_quant": json.dumps(cfg.llm.quant) if cfg.llm.quant else "none",
    }
