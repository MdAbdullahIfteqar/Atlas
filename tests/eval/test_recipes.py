"""Tests for atlas.eval.recipes and configs/default.yaml (Commit 36), with stubbed evaluators."""

import json
from pathlib import Path

import pytest

from atlas.config import load_config
from atlas.eval.recipes import compare_recipes
from atlas.retrieve import pipeline
from atlas.stores.base import Hit

ROOT = Path(__file__).resolve().parents[2]
RECIPES = [
    ROOT / "configs" / "retrieval" / f"{n}.yaml" for n in ("dense", "hybrid", "hybrid_rerank")
]
FIXED = {"dense": 0.60, "hybrid": 0.70, "hybrid_rerank": 0.75}  # recall@5 per recipe


def test_summary_names_best_recipe(tmp_path: Path) -> None:
    """One entry per recipe, and "best" is the recipe with the highest recall@5."""

    def fake_retrieval_eval(cfg: object, limit: int) -> dict[str, float]:
        name = cfg.experiment_name.removeprefix("recipe-")
        return {"recall_at_5": FIXED[name], "mrr": FIXED[name] / 2}

    compare_recipes(
        RECIPES,
        limit=10,
        retrieval_eval=fake_retrieval_eval,
        rag_eval=lambda cfg, limit: {"accuracy": 0.5},
        report_dir=tmp_path,
        bakeoff_csv=tmp_path / "missing.csv",
    )
    summary = json.loads((tmp_path / "stage4_summary.json").read_text(encoding="utf-8"))
    assert set(summary["recipes"]) == set(FIXED)
    assert summary["best"] == "hybrid_rerank"
    assert "(best)" in (tmp_path / "stage4.md").read_text(encoding="utf-8")


def test_default_config_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    """configs/default.yaml loads, and build_retriever works on it (components stubbed)."""

    class Stub:
        def retrieve(self, query: str, k: int = 5) -> list[Hit]:
            return []

        def search(self, vec: object, k: int = 5, where: object = None) -> list[Hit]:
            return []

        def encode_query(self, text: str) -> list[float]:
            return [0.0]

        def rerank(self, query: str, hits: list, top_n: int = 5) -> list:
            return hits[:top_n]

    monkeypatch.setattr(pipeline, "_make_embedder", lambda model: Stub())
    monkeypatch.setattr(pipeline, "_make_store", lambda cfg, chunker, emb: Stub())
    monkeypatch.setattr(pipeline, "_make_bm25", lambda chunker: Stub())
    monkeypatch.setattr(pipeline, "_make_reranker", lambda model: Stub())
    cfg = load_config(ROOT / "configs" / "default.yaml")
    assert cfg.retrieval["mode"] == "hybrid"
    assert pipeline.build_retriever(cfg).retrieve("q") == []
