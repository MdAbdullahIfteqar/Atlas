"""Statistics for comparing variants on the same questions.

paired_bootstrap: is variant A really more accurate than B, or is the gap noise?
Both answered the same questions, so we resample QUESTIONS (with replacement) many times and
recompute the accuracy difference each time. The middle 95% of those differences is the
confidence interval: if it excludes 0, the gain is unlikely to be chance.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def paired_bootstrap(
    preds_a: Sequence[str | None],
    preds_b: Sequence[str | None],
    golds: Sequence[str],
    n: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Accuracy(A) - Accuracy(B) with a 95% bootstrap CI and an approximate two-sided p-value."""
    if not (len(preds_a) == len(preds_b) == len(golds)) or not golds:
        raise ValueError("need the same, non-zero number of predictions and golds")
    a = np.array([p == g for p, g in zip(preds_a, golds, strict=True)], dtype=float)
    b = np.array([p == g for p, g in zip(preds_b, golds, strict=True)], dtype=float)
    diff = a - b  # per question: +1 A right/B wrong, -1 the reverse, 0 both same
    rng = np.random.default_rng(seed)  # seeded: the same inputs give the same CI
    idx = rng.integers(0, len(diff), size=(n, len(diff)))  # n resamples of the question set
    deltas = diff[idx].mean(axis=1)
    # Two-sided: how often the resampled gap lands on the other side of 0 (doubled, capped at 1).
    p = 2 * min(float((deltas <= 0).mean()), float((deltas >= 0).mean()))
    return {
        "delta_mean": float(diff.mean()),  # the observed gap (doesn't depend on the seed)
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "p_value_approx": min(p, 1.0),
    }
