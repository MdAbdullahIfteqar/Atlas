"""Smoke tests for the repo skeleton (Commit 01)."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SKELETON = [
    "configs",
    "data/raw",
    "data/processed",
    "data/eval",
    "prompts",
    *(
        f"atlas/{pkg}"
        for pkg in (
            "llm", "ingest", "embed", "stores", "retrieve", "rag", "finetune",
            "tools", "guardrails", "agents", "mcp_servers", "eval", "bench", "data",
        )
    ),
    "eval/reports",
    "deploy",
    "tests/fixtures",
    ".github/workflows",
]


def test_import_and_version() -> None:
    import atlas

    assert atlas.__version__ == "0.0.1"


def test_markers_registered() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    markers = pyproject["tool"]["pytest"]["ini_options"]["markers"]
    for name in ("integration", "gpu", "network", "slow"):
        assert any(m.startswith(name) for m in markers), f"marker {name!r} not registered"


def test_layout() -> None:
    missing = [f for f in SKELETON if not (ROOT / f).is_dir()]
    missing += [
        f"{f}/__init__.py"
        for f in SKELETON
        if f.startswith("atlas/") and not (ROOT / f / "__init__.py").is_file()
    ]
    assert not missing, f"missing: {missing}"
