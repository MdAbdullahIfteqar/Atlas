"""Tests for atlas.eval.stats.paired_bootstrap (Commit 48), on synthetic predictions."""

import pytest

from atlas.eval.stats import paired_bootstrap

GOLDS = ["yes", "no"] * 25  # 50 questions


def test_identical_predictions() -> None:
    """Same predictions -> delta 0 and the CI contains 0."""
    preds = ["yes"] * 50
    out = paired_bootstrap(preds, preds, GOLDS)
    assert out["delta_mean"] == 0 and out["ci_low"] <= 0 <= out["ci_high"]


def test_always_right_vs_always_wrong() -> None:
    """A right everywhere, B wrong everywhere -> delta 1.0 and the CI sits near 1."""
    wrong = ["maybe"] * 50
    out = paired_bootstrap(GOLDS, wrong, GOLDS)
    assert out["delta_mean"] == pytest.approx(1.0)
    assert out["ci_low"] > 0.9


def test_seed_controls_ci_not_delta() -> None:
    """Same seed -> identical output; another seed may move the CI but never the delta."""
    a = ["yes" if i % 3 else "no" for i in range(50)]
    b = ["yes"] * 50
    assert paired_bootstrap(a, b, GOLDS, seed=1) == paired_bootstrap(a, b, GOLDS, seed=1)
    assert (
        paired_bootstrap(a, b, GOLDS, seed=1)["delta_mean"]
        == paired_bootstrap(a, b, GOLDS, seed=2)["delta_mean"]
    )
