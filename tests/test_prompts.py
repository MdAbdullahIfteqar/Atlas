"""Tests for atlas.prompts (Commit 04): rendering, missing placeholders, hashing, duplicates."""

import shutil  # copies the real prompt file into a temp folder
from pathlib import Path

import pytest

# Import the module itself (for monkeypatch.setattr) and the function under test.
from atlas import prompts
from atlas.prompts import load_prompt

# The repo's real prompts/ folder: tests/ -> parents[1] is the repo root.
REPO_PROMPTS = Path(__file__).resolve().parents[1] / "prompts"


def test_render_baseline() -> None:
    """The baseline prompt renders to [system, user], with the question as the user message."""
    messages = load_prompt("v001_baseline").render(question="What is insulin?")
    assert len(messages) == 2                                   # system + user
    assert messages[0]["role"] == "system"                      # system comes first
    assert messages[1] == {"role": "user", "content": "What is insulin?"}


def test_render_missing_placeholder() -> None:
    """Calling render() without the question raises KeyError that names the placeholder."""
    # Passes only if KeyError is raised and its message contains "question" (match is a regex).
    with pytest.raises(KeyError, match="question"):
        load_prompt("v001_baseline").render()


def test_hash_is_stable_and_tracks_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same file always gives the same hash; editing the template changes it."""
    # Work on a copy in pytest's per-test temp folder, so the real prompt file is never touched.
    copy = tmp_path / "v001_baseline.yaml"
    shutil.copy(REPO_PROMPTS / "v001_baseline.yaml", copy)
    # Point the registry at tmp_path for this test only (monkeypatch restores it afterwards).
    monkeypatch.setattr(prompts, "PROMPTS_DIR", tmp_path)

    first = load_prompt("v001_baseline").hash
    assert load_prompt("v001_baseline").hash == first     # stable across loads
    assert len(first) == 12                                # first 12 hex chars of sha256

    # Edit the template in the copy, "{question}" -> "Q: {question}", then reload.
    copy.write_text(
        copy.read_text(encoding="utf-8").replace('"{question}"', '"Q: {question}"'),
        encoding="utf-8",
    )
    assert load_prompt("v001_baseline").hash != first     # content changed, so the hash changed


def test_duplicate_ids_raise(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two files declaring the same id are rejected, naming both files."""
    # A minimal valid prompt; both files get the same id "dup".
    body = "id: dup\nversion: 1.0.0\ntemplate: '{q}'\n"
    (tmp_path / "a.yaml").write_text(body, encoding="utf-8")
    (tmp_path / "b.yaml").write_text(body, encoding="utf-8")
    monkeypatch.setattr(prompts, "PROMPTS_DIR", tmp_path)

    # load_prompt reads every file, so the duplicate is found while loading.
    with pytest.raises(ValueError, match="duplicate prompt id 'dup'"):
        load_prompt("dup")
