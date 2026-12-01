"""Run every variant with one harness: same seeds, same limit, same frozen questions.

    atlas eval all --variants v0,v1,v2,v3,v4,v5 --limit 300 --seeds 0,1,2 [--skip-existing]

Each run is tagged eval_signature = hash(seeds, limit, frozen test manifest sha). With
--skip-existing, a variant that already has a FINISHED run with the same signature at the
current git commit is not run again, so an interrupted run-all can resume cheaply.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from typing import Any

from atlas.eval import report


def eval_signature(seeds: Sequence[int], limit: int | None) -> str:
    """12 hex chars identifying (seeds, limit, test split): equal signature = comparable runs."""
    from atlas.data.pubmedqa import assert_frozen

    manifest_sha = assert_frozen()["sha256"]
    payload = json.dumps({"seeds": list(seeds), "limit": limit, "test": manifest_sha})
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def already_done(variant: str, signature: str) -> bool:
    """True if a finished run of `variant` with this signature exists at the current commit."""
    from mlflow.tracking import MlflowClient

    from atlas.tracking import git_tags

    client = MlflowClient()
    exp_ids = [e.experiment_id for e in client.search_experiments()]
    runs = client.search_runs(
        exp_ids,
        filter_string=(
            f"tags.variant = '{variant}' and tags.eval_signature = '{signature}' "
            f"and tags.git_commit = '{git_tags()['git_commit']}' and attributes.status = 'FINISHED'"
        ),
        max_results=1,
    )
    return bool(runs)


def run_all(
    variants: Sequence[str],
    limit: int | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    skip_existing: bool = False,
    runner: Callable[..., dict[str, Any]] | None = None,
) -> list[str]:
    """Evaluate the variants in order; returns the variant tags that were (or had been) run."""
    from atlas.eval.variants import adapter_params, build_suites, load_variant

    runner = runner or report.run_variant
    signature = eval_signature(seeds, limit)
    done = []
    for name in variants:
        cfg = load_variant(name)
        tag = cfg.variant or name.upper()
        if skip_existing and already_done(tag, signature):
            print(f"{tag}: skipped (finished run with signature {signature} exists)")
        else:
            runner(
                cfg,
                build_suites(cfg),
                limit=limit,
                seeds=list(seeds),
                variant=tag,
                extra_params=adapter_params(cfg),
                tags={"eval_signature": signature},
            )
        done.append(tag)
    return done
