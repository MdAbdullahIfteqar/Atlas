"""Smoke tests for the repo skeleton (Commit 01): the package imports and the layout exists."""

import tomllib  # standard-library TOML parser (Python 3.11+), used to read pyproject.toml
from pathlib import Path

# This file is tests/test_smoke.py, so parents[1] is the repo root.
ROOT = Path(__file__).resolve().parents[1]

# Every folder Commit 01 creates. Folders under atlas/ must also contain __init__.py.
SKELETON = [
    "configs",
    "data/raw",
    "data/processed",
    "data/eval",
    "prompts",
    # The 14 atlas subpackages, expanded into "atlas/llm", "atlas/ingest", ...
    *(
        f"atlas/{pkg}"
        for pkg in (
            "llm",
            "ingest",
            "embed",
            "stores",
            "retrieve",
            "rag",
            "finetune",
            "tools",
            "guardrails",
            "agents",
            "mcp_servers",
            "eval",
            "bench",
            "data",
        )
    ),
    "eval/reports",
    "deploy",
    "tests/fixtures",
    ".github/workflows",
]


def test_import_and_version() -> None:
    """The package imports, and its version matches the release."""
    import atlas  # imported inside the test so an import error fails this test only

    assert atlas.__version__ == "0.0.1"


def test_markers_registered() -> None:
    """Every custom pytest marker is registered in pyproject.toml."""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    markers = pyproject["tool"]["pytest"]["ini_options"]["markers"]
    for name in ("integration", "gpu", "network", "slow"):
        # Entries look like "gpu: needs a GPU", so check the start of each one.
        assert any(m.startswith(name) for m in markers), f"marker {name!r} not registered"


def test_layout() -> None:
    """Every skeleton folder exists, and every atlas subpackage has an __init__.py."""
    # Collect every problem first, so one failure reports all of them.
    missing = [f for f in SKELETON if not (ROOT / f).is_dir()]
    missing += [
        f"{f}/__init__.py"
        for f in SKELETON
        if f.startswith("atlas/") and not (ROOT / f / "__init__.py").is_file()
    ]
    assert not missing, f"missing: {missing}"
