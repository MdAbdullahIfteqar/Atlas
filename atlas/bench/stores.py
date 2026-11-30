"""Vector store bake-off: the same vectors in every store, timed and checked side by side.

    atlas bench stores --stores faiss,chroma,pgvector,weaviate,milvus,pinecone --n-queries 200

For each store: reset it, time add() for all vectors (index_time_s), time each query (p50/p95
in ms), measure recall@10 against an exact FAISS flat search (the ground truth), and check that
a metadata filter returns only matching chunks (filter_ok). A store whose service isn't running
or whose key is missing gets a "skipped: <reason>" row instead of failing the whole run.
Results go to results/bench_stores.csv and MLflow (tag stage=4).
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import csv
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from atlas.bench.throughput import percentile
from atlas.stores.faiss_store import FaissStore

COLUMNS = [
    "store",
    "n_vectors",
    "index_time_s",
    "query_p50_ms",
    "query_p95_ms",
    "recall_at_10",
    "filter_ok",
    "status",
]
FILTER_KEY, FILTER_VALUE = "bucket", 3  # every chunk gets metadata bucket = i % 10


def default_store_settings(name: str, dim: int) -> dict[str, Any]:
    """Settings for each store in the bake-off (separate tables/collections from real data)."""
    return {
        # FAISS flat is exact: the in-process baseline the databases are compared against.
        "faiss": {"type": "faiss", "dim": dim, "index_type": "flat"},
        "chroma": {"type": "chroma", "collection": "atlas-bench", "in_memory": True},
        "pgvector": {"type": "pgvector", "table": "atlas_bench", "dim": dim},
        "weaviate": {"type": "weaviate", "collection": "AtlasBench"},
        "milvus": {"type": "milvus", "collection": "atlas_bench", "dim": dim},
        "pinecone": {"type": "pinecone", "index_name": "atlas", "namespace": "bench", "dim": dim},
    }[name]


def _with_bucket(chunks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy chunks, adding metadata bucket = i % 10 for the filter check."""
    return [
        {**c, "metadata": {**(c.get("metadata") or {}), FILTER_KEY: i % 10}}
        for i, c in enumerate(chunks)
    ]


def _ground_truth(chunks: list[dict], vecs: np.ndarray, queries: np.ndarray, k: int) -> list[set]:
    """Exact top-k chunk ids per query (FAISS flat compares against every vector)."""
    exact = FaissStore(dim=vecs.shape[1], index_type="flat")
    exact.build(chunks, vecs)
    return [{h.chunk_id for h in exact.search(q, k)} for q in queries]


def bench_one(
    store: Any,
    chunks: list[dict[str, Any]],
    vecs: np.ndarray,
    queries: np.ndarray,
    truth: list[set],
    k: int = 10,
) -> dict[str, Any]:
    """Measure one ready store; returns a CSV row (without the store name)."""
    store.reset()
    start = time.perf_counter()
    store.add(chunks, vecs)
    if hasattr(store, "wait_for_count"):  # eventually consistent: wait until all are counted
        store.wait_for_count(len(chunks), timeout_s=120)
    index_time = time.perf_counter() - start

    latencies, recalls = [], []
    for q, expected in zip(queries, truth, strict=True):
        t0 = time.perf_counter()
        hits = store.search(q, k)
        latencies.append((time.perf_counter() - t0) * 1000)  # milliseconds
        recalls.append(len({h.chunk_id for h in hits} & expected) / len(expected))

    filtered = store.search(queries[0], k, where={FILTER_KEY: FILTER_VALUE})
    filter_ok = bool(filtered) and all(h.metadata.get(FILTER_KEY) == FILTER_VALUE for h in filtered)
    return {
        "n_vectors": len(chunks),
        "index_time_s": index_time,
        "query_p50_ms": percentile(latencies, 50),
        "query_p95_ms": percentile(latencies, 95),
        "recall_at_10": float(np.mean(recalls)),
        "filter_ok": filter_ok,
        "status": "ok",
    }


def run_store_bench(
    stores: Sequence[str],
    chunks: Sequence[dict[str, Any]],
    vecs: np.ndarray,
    queries: np.ndarray,
    out_path: Path = Path("results/bench_stores.csv"),
    make_store: Callable[[dict[str, Any]], Any] | None = None,
    k: int = 10,
) -> list[dict[str, Any]]:
    """Bench every store in `stores`; write the CSV and return its rows."""
    from atlas.stores.factory import get_store

    make_store = make_store or get_store
    chunks = _with_bucket(chunks)
    vecs = np.asarray(vecs, dtype=np.float32)
    truth = _ground_truth(chunks, vecs, queries, k)
    rows = []
    for name in stores:
        empty = dict.fromkeys(COLUMNS[1:-1], "")
        try:
            store = make_store(default_store_settings(name, vecs.shape[1]))
        except Exception as exc:  # service down, client missing, no API key...
            reason = str(exc).splitlines()[0][:120] if str(exc) else type(exc).__name__
            rows.append({"store": name, **empty, "status": f"skipped: {reason}"})
            continue
        try:
            rows.append({"store": name, **bench_one(store, chunks, vecs, queries, truth, k)})
        except Exception as exc:  # the store started but something failed mid-run
            rows.append({"store": name, **empty, "status": f"error: {str(exc)[:120]}"})
        finally:
            if hasattr(store, "drop"):  # remove the bench table/collection again
                try:
                    store.drop()
                except Exception:  # cleanup is best effort; don't hide the measured row
                    pass

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def log_store_bench(rows: list[dict[str, Any]], csv_path: Path) -> None:
    """Log each measured store's numbers to one MLflow run (tag stage=4)."""
    import mlflow

    from atlas.config import AtlasConfig, LLMConfig
    from atlas.tracking import log_artifact, log_metrics, start_run

    cfg = AtlasConfig(
        experiment_name="stage4-store-bench",
        llm=LLMConfig(backend="none", model="none"),  # no LLM involved
        prompt_id="v001_baseline",
        retrieval={"stores": [r["store"] for r in rows]},
    )
    with start_run(cfg, run_name="store-bake-off"):
        mlflow.set_tag("stage", "4")
        for r in rows:
            if r["status"] == "ok":
                log_metrics({f"{r['store']}.{c}": float(r[c]) for c in COLUMNS[2:6]})
        log_artifact(csv_path)
