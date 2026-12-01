"""Answer and question drift: is production traffic moving away from what we evaluated on?

    report = compute_drift(prod_vecs, ref_vecs, prod_decisions, eval_decisions, off_topic_share)
    export(report, registry)   # gauges atlas_drift_embedding, atlas_drift_decision_l1, ...

Run daily (a Kubernetes CronJob: `atlas report drift`) over the last 24 h of questions:
    embedding drift   1 - cosine(mean production question embedding, mean test-split one):
                      0 when the topics match, larger as they move apart
    decision L1       sum over yes/no/maybe/insufficient of |production share - eval share|:
                      0 for the same mix, up to 2 for disjoint ones
    off-topic share   the share of production questions the input guard blocked as off-topic
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

DECISIONS = ("yes", "no", "maybe", "insufficient")


def embedding_drift(prod: np.ndarray, ref: np.ndarray) -> float:
    """1 - cosine similarity of the two mean embeddings."""
    a, b = (
        np.asarray(prod, dtype=np.float64).mean(axis=0),
        np.asarray(ref, dtype=np.float64).mean(axis=0),
    )
    cos = float(a @ b / ((np.linalg.norm(a) * np.linalg.norm(b)) or 1.0))
    return max(0.0, 1.0 - cos)


def distribution(decisions: Sequence[str | None]) -> dict[str, float]:
    """Share of each decision (unparsed counts as insufficient)."""
    counts = Counter(d if d in DECISIONS else "insufficient" for d in decisions)
    total = sum(counts.values()) or 1
    return {d: counts[d] / total for d in DECISIONS}


def decision_l1(prod: dict[str, float], ref: dict[str, float]) -> float:
    """L1 distance between two decision distributions."""
    return float(sum(abs(prod.get(d, 0.0) - ref.get(d, 0.0)) for d in DECISIONS))


def compute_drift(
    prod_vecs: np.ndarray,
    ref_vecs: np.ndarray,
    prod_decisions: Sequence[str | None],
    eval_decisions: Sequence[str | None],
    off_topic_share: float = 0.0,
) -> dict[str, float]:
    """All drift numbers for one window."""
    return {
        "embedding": embedding_drift(prod_vecs, ref_vecs),
        "decision_l1": decision_l1(distribution(prod_decisions), distribution(eval_decisions)),
        "off_topic_share": off_topic_share,
    }


def export(report: dict[str, float], registry: Any = None) -> Any:
    """Set the Prometheus gauges (atlas_drift_embedding, atlas_drift_decision_l1, ...)."""
    from prometheus_client import CollectorRegistry, Gauge

    registry = registry or CollectorRegistry()
    for name, value in report.items():
        Gauge(f"atlas_drift_{name}", f"Drift: {name} (daily window).", registry=registry).set(value)
    return registry
