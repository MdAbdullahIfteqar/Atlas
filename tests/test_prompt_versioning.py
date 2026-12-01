"""Tests for prompt versioning, eval-linked releases and A/B (Commit 86). Temp prompt dirs."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from atlas import prompts
from atlas.prompts import ab_choice, bump, load_prompt, release

V1 = """# a released prompt
id: p_rag
version: 1.0.0
description: test prompt
system: Answer from the context.
template: |
  {question}
"""


@pytest.fixture
def pdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A prompts dir with p_rag 1.0.0 in its per-id folder."""
    (tmp_path / "p_rag").mkdir()
    (tmp_path / "p_rag" / "1.0.0.yaml").write_text(V1, encoding="utf-8")
    monkeypatch.setattr(prompts, "PROMPTS_DIR", tmp_path)
    return tmp_path


class FakeMlflow:
    """get_run(run_id) with fixed tags and metrics."""

    def __init__(self, tags: dict[str, str]) -> None:
        self.tags = tags

    def get_run(self, run_id: str) -> SimpleNamespace:
        data = SimpleNamespace(tags=self.tags, metrics={"accuracy/accuracy": 0.761234})
        return SimpleNamespace(data=data)


def test_bump_creates_a_draft(pdir: Path) -> None:
    """minor bump of 1.0.0 -> 1.1.0 as draft; the original is untouched."""
    before = (pdir / "p_rag" / "1.0.0.yaml").read_text(encoding="utf-8")
    path = bump("p_rag", "minor")
    assert path == pdir / "p_rag" / "1.1.0.yaml"
    new = load_prompt("p_rag@1.1.0")
    assert new.status == "draft" and new.template == load_prompt("p_rag@1.0.0").template
    assert (pdir / "p_rag" / "1.0.0.yaml").read_text(encoding="utf-8") == before


def test_release_requires_a_passed_gate(pdir: Path) -> None:
    """No gate=passed tag -> refused; with it -> released with an evals entry."""
    bump("p_rag", "minor")
    with pytest.raises(PermissionError):
        release("p_rag@1.1.0", "run1", client=FakeMlflow({"gate": "failed"}))
    release("p_rag@1.1.0", "run2", client=FakeMlflow({"gate": "passed", "variant": "V2"}))
    p = load_prompt("p_rag@1.1.0")
    assert p.status == "released"
    assert (
        p.evals[0]["run_id"] == "run2"
        and p.evals[0]["metrics_summary"]["accuracy/accuracy"] == 0.7612
    )


def test_unpinned_id_resolves_to_latest_released(pdir: Path) -> None:
    """A draft 1.1.0 doesn't change what "p_rag" means; "@1.0.0" pins."""
    bump("p_rag", "minor")
    assert load_prompt("p_rag").version == "1.0.0"
    assert load_prompt("p_rag@1.1.0").version == "1.1.0"
    release("p_rag@1.1.0", "r", client=FakeMlflow({"gate": "passed"}))
    assert load_prompt("p_rag").version == "1.1.0" and load_prompt("p_rag@1.0.0").version == "1.0.0"


def test_ab_split_is_deterministic() -> None:
    """split 0.1 over 10,000 ids -> 8.5%-11.5% get b; the same id always gets the same version."""
    ab = {"id": "p_rag", "a": "1.0.0", "b": "1.1.0", "split": 0.1}
    picks = [ab_choice(ab, f"req-{i}") for i in range(10_000)]
    share_b = picks.count("p_rag@1.1.0") / len(picks)
    assert 0.085 <= share_b <= 0.115
    assert all(ab_choice(ab, f"req-{i}") == picks[i] for i in range(0, 10_000, 97))


def test_flat_files_still_load(pdir: Path) -> None:
    """An old flat prompts/<id>.yaml (no status) loads as a released version."""
    flat = V1.replace("p_rag", "old_flat")
    (pdir / "old_flat.yaml").write_text(flat, encoding="utf-8")
    p = load_prompt("old_flat")
    assert p.version == "1.0.0" and p.status == "released"
    assert load_prompt("old_flat@1.0.0").hash == p.hash
