"""Versioned prompt registry: prompts live in prompts/<id>.yaml and carry a content hash.

Every experiment config names a prompt_id. Logging the prompt's hash next to each result
means you can always tell exactly which wording produced it, even if someone breaks the
"never edit a released prompt" rule.

File format (prompts/v001_baseline.yaml):
    id: v001_baseline            # must be unique across all files; by convention = file name
    version: 1.0.0               # semantic version of this prompt
    description: ...             # optional, one line
    system: ...                  # optional system message
    template: "{question}"       # user message; {name} placeholders are filled by render()

Usage:
    p = load_prompt("v001_baseline")
    p.hash                                  # e.g. "3f9a1c0b7d2e", logged with every result
    p.render(question="What is insulin?")   # -> [{"role": "system", ...}, {"role": "user", ...}]
"""

# Read type hints lazily: allows `str | None` everywhere.
from __future__ import annotations

import hashlib  # sha256 for the content hash
import re  # version-format check
import string  # string.Formatter finds {placeholders}
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Folder that holds the prompt files: atlas/prompts.py -> parents[1] is the repo root.
# Functions read this module attribute every time they run (it isn't copied anywhere), so
# tests can point it at a temporary folder with monkeypatch.setattr(prompts, "PROMPTS_DIR", ...).
PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"

# Semantic version "major.minor.patch", e.g. "1.0.0" or "2.13.4". Rejects "1.0" and "v1".
_SEMVER = re.compile(r"\d+\.\d+\.\d+")


@dataclass(frozen=True)  # frozen: a loaded prompt can't be changed, so its hash can't drift
class Prompt:
    """One prompt version: optional system message plus a user template with {placeholders}."""

    id: str                         # unique name, e.g. "v001_baseline"
    version: str                    # semantic version, e.g. "1.0.0"
    description: str                # one-line summary; "" if the file has none
    system: str | None              # system message, or None for no system message
    template: str                   # user message with {placeholders}, e.g. "{question}"
    # init=False: not a constructor argument. It's computed from system + template in
    # __post_init__, so it always matches the content and can't be set wrong.
    hash: str = field(init=False)

    def __post_init__(self) -> None:
        # Runs automatically right after the dataclass is built.
        # No system message counts as "". The \x00 (null character) separator keeps
        # system "ab" + template "c" from hashing the same as "a" + "bc".
        content = f"{self.system or ''}\x00{self.template}"
        # sha256 -> 64 hex characters; the first 12 are short enough to log and still
        # practically unique.
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
        # A frozen dataclass blocks `self.hash = ...`; object.__setattr__ is the standard way
        # to set a field from inside it.
        object.__setattr__(self, "hash", digest)

    @property
    def placeholders(self) -> set[str]:
        """Names of the {placeholders} in the template, e.g. {"question"}."""
        # Formatter.parse("Q: {question}") yields ("Q: ", "question", "", None), i.e.
        # (literal_text, field_name, format_spec, conversion). field_name is None for plain
        # text and for escaped braces {{ }}, so `if name` skips those.
        return {name for _, name, _, _ in string.Formatter().parse(self.template) if name}

    def render(self, **kwargs: object) -> list[dict[str, str]]:
        """Fill the template and return chat messages: system first (if any), then user."""
        # Placeholders the template needs minus the ones the caller gave. Check them all up
        # front, so the error lists every missing name, not just the first.
        missing = sorted(self.placeholders - kwargs.keys())
        if missing:
            raise KeyError(f"prompt {self.id!r} is missing placeholder(s): {', '.join(missing)}")

        # OpenAI-style chat messages: the format the Stage 1 LLM client will take.
        messages: list[dict[str, str]] = []
        if self.system:
            messages.append({"role": "system", "content": self.system})   # used as written
        # str.format fills each {name} with kwargs[name]; extra kwargs are ignored.
        messages.append({"role": "user", "content": self.template.format(**kwargs)})
        return messages


def _parse(path: Path) -> Prompt:
    """Read one prompt file into a Prompt, checking the required fields."""
    # safe_load builds plain Python types only. An empty file gives None, so fall back to {}.
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for key in ("id", "version", "template"):
        if key not in data:
            raise ValueError(f"{path.name}: missing required field {key!r}")

    # str(): YAML would read a version written as 1.0 as a float, so turn it back into text
    # before checking it's X.Y.Z.
    version = str(data["version"])
    if not _SEMVER.fullmatch(version):              # fullmatch: the whole string must match
        raise ValueError(f"{path.name}: version must look like 1.0.0, got {version!r}")

    return Prompt(
        id=str(data["id"]),
        version=version,
        description=str(data.get("description", "")),   # optional, defaults to ""
        system=data.get("system"),                       # optional, defaults to None
        template=str(data["template"]),
    )


def _load_all() -> dict[str, Prompt]:
    """Load every prompts/*.yaml, keyed by id; raise ValueError if two files share an id."""
    prompts: dict[str, Prompt] = {}
    seen_in: dict[str, str] = {}            # id -> file name, for a helpful duplicate error
    # sorted(): read files in a fixed order. The glob only matches *.yaml, so .gitkeep is skipped.
    for path in sorted(PROMPTS_DIR.glob("*.yaml")):
        prompt = _parse(path)
        if prompt.id in prompts:
            # e.g. "duplicate prompt id 'dup' in a.yaml and b.yaml"
            raise ValueError(
                f"duplicate prompt id {prompt.id!r} in {seen_in[prompt.id]} and {path.name}"
            )
        prompts[prompt.id] = prompt
        seen_in[prompt.id] = path.name
    return prompts


def list_prompts() -> list[str]:
    """All prompt ids, sorted."""
    return sorted(_load_all())              # sorting a dict sorts its keys (the ids)


def load_prompt(prompt_id: str) -> Prompt:
    """Load one prompt by id. Every file is checked, so a duplicate id anywhere is reported."""
    # Look the prompt up by the id declared inside the file. File names should match their
    # ids (see README), but that isn't enforced here.
    prompts = _load_all()
    if prompt_id not in prompts:
        raise KeyError(f"unknown prompt {prompt_id!r}; available: {', '.join(sorted(prompts))}")
    return prompts[prompt_id]
