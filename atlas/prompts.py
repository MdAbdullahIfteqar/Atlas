"""Versioned prompt registry: prompts/<id>/<version>.yaml, each with a content hash and status.

Stage 13 layout: one folder per prompt id, one file per version (prompts/v003_rag/1.0.0.yaml).
Old flat files (prompts/<id>.yaml) still load, as one version of that id. Each version has
`status: draft | released | deprecated` (flat files without one count as released) and
`evals: [{run_id, variant, metrics_summary}]`, the eval runs it was released on.
    load_prompt("v003_rag")          the latest *released* version
    load_prompt("v003_rag@1.1.0")    exactly that version (any status)
    bump("v003_rag", "minor")        copy the latest version to 1.1.0 as a draft
    release("v003_rag@1.1.0", run)   only if that MLflow run passed the eval gate (tag gate=passed)
    diff("v003_rag@1.0.0", "v003_rag@1.1.0")
    ab_choice(ab_cfg, request_id)    deterministic A/B pick between two versions

Every experiment config names a prompt_id. Logging the prompt's hash next to each result
means you can always tell exactly which wording produced it, even if someone breaks the
"never edit a released prompt" rule.

File format (prompts/v001_baseline/1.0.0.yaml):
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
STATUSES = ("draft", "released", "deprecated")


@dataclass(frozen=True)  # frozen: a loaded prompt can't be changed, so its hash can't drift
class Prompt:
    """One prompt version: optional system message plus a user template with {placeholders}."""

    id: str  # unique name, e.g. "v001_baseline"
    version: str  # semantic version, e.g. "1.0.0"
    description: str  # one-line summary; "" if the file has none
    system: str | None  # system message, or None for no system message
    template: str  # user message with {placeholders}, e.g. "{question}"
    status: str = "released"  # draft | released | deprecated (flat files: released)
    evals: tuple = ()  # eval runs this version was released on (dicts)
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
            messages.append({"role": "system", "content": self.system})  # used as written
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
    if not _SEMVER.fullmatch(version):  # fullmatch: the whole string must match
        raise ValueError(f"{path.name}: version must look like 1.0.0, got {version!r}")

    status = str(data.get("status", "released"))
    if status not in STATUSES:
        raise ValueError(f"{path.name}: status must be one of {', '.join(STATUSES)}")
    return Prompt(
        id=str(data["id"]),
        version=version,
        description=str(data.get("description", "")),  # optional, defaults to ""
        system=data.get("system"),  # optional, defaults to None
        template=str(data["template"]),
        status=status,
        evals=tuple(data.get("evals") or ()),
    )


def _vkey(version: str) -> tuple[int, ...]:
    """ "1.10.0" -> (1, 10, 0): numeric order, so 1.10.0 sorts after 1.9.0."""
    return tuple(int(x) for x in version.split("."))


def _load_versions() -> dict[str, dict[str, tuple[Prompt, Path]]]:
    """id -> version -> (Prompt, file): flat prompts/*.yaml plus prompts/<id>/*.yaml."""
    out: dict[str, dict[str, tuple[Prompt, Path]]] = {}
    files = sorted(PROMPTS_DIR.glob("*.yaml")) + sorted(PROMPTS_DIR.glob("*/*.yaml"))
    for path in files:
        prompt = _parse(path)
        versions = out.setdefault(prompt.id, {})
        if prompt.version in versions:
            # e.g. "duplicate prompt id 'dup' 1.0.0 in a.yaml and b.yaml"
            raise ValueError(
                f"duplicate prompt id {prompt.id!r} {prompt.version} in "
                f"{versions[prompt.version][1].name} and {path.name}"
            )
        versions[prompt.version] = (prompt, path)
    return out


def _latest(versions: dict[str, tuple[Prompt, Path]], released_only: bool) -> Prompt | None:
    ordered = sorted(versions.values(), key=lambda vp: _vkey(vp[0].version))
    if released_only:
        ordered = [vp for vp in ordered if vp[0].status == "released"]
    return ordered[-1][0] if ordered else None


def _load_all() -> dict[str, Prompt]:
    """The latest released version of every prompt id (what an unpinned id resolves to)."""
    out = {}
    for pid, versions in _load_versions().items():
        latest = _latest(versions, released_only=True)
        if latest is not None:
            out[pid] = latest
    return out


def list_prompts() -> list[str]:
    """All prompt ids, sorted."""
    return sorted(_load_all())  # sorting a dict sorts its keys (the ids)


def load_prompt(prompt_id: str) -> Prompt:
    """ "id" -> its latest released version; "id@1.2.0" -> exactly that version."""
    pid, _, version = prompt_id.partition("@")
    versions = _load_versions()
    if pid not in versions:
        raise KeyError(f"unknown prompt {pid!r}; available: {', '.join(sorted(versions))}")
    if version:
        if version not in versions[pid]:
            raise KeyError(
                f"prompt {pid!r} has no version {version}; "
                f"available: {', '.join(sorted(versions[pid], key=_vkey))}"
            )
        return versions[pid][version][0]
    latest = _latest(versions[pid], released_only=True)
    if latest is None:
        raise KeyError(f"prompt {pid!r} has no released version yet (only drafts)")
    return latest


def prompt_file(ref: str) -> Path:
    """The file holding "id@version" (or the latest released version of "id")."""
    prompt = load_prompt(ref)
    return _load_versions()[prompt.id][prompt.version][1]


def bump(prompt_id: str, part: str = "minor") -> Path:
    """Copy the newest version of a prompt to the next version as a draft; returns the file."""
    versions = _load_versions()
    if prompt_id not in versions:
        raise KeyError(f"unknown prompt {prompt_id!r}")
    newest = max(versions[prompt_id], key=_vkey)
    major, minor, patch = _vkey(newest)
    new = {
        "major": f"{major + 1}.0.0",
        "minor": f"{major}.{minor + 1}.0",
        "patch": f"{major}.{minor}.{patch + 1}",
    }[part]
    source = versions[prompt_id][newest][1].read_text(encoding="utf-8")
    text = re.sub(r"(?m)^version:.*$", f"version: {new}", source, count=1)
    text = re.sub(r"(?m)^status:.*\n", "", text)
    text = re.sub(r"(?ms)^evals:.*\Z", "", text).rstrip("\n") + "\n"
    text = re.sub(r"(?m)^(version: .*)$", r"\1\nstatus: draft", text, count=1)
    out = PROMPTS_DIR / prompt_id / f"{new}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    return out


def release(ref: str, run_id: str, client: object | None = None) -> Path:
    """Mark a version released, linking the MLflow run that passed the eval gate.

    Refuses unless the run has the tag gate=passed (set by `atlas eval gate` in CI).
    """
    if "@" not in ref:
        raise ValueError("release needs an exact version: <id>@<version>")
    if client is None:
        from mlflow.tracking import MlflowClient

        client = MlflowClient()
    run = client.get_run(run_id)  # type: ignore[attr-defined]
    if run.data.tags.get("gate") != "passed":
        raise PermissionError(f"run {run_id} did not pass the eval gate (needs tag gate=passed)")
    path = prompt_file(ref)
    text = path.read_text(encoding="utf-8")
    if re.search(r"(?m)^status:", text):
        text = re.sub(r"(?m)^status:.*$", "status: released", text, count=1)
    else:
        text = re.sub(r"(?m)^(version: .*)$", r"\1\nstatus: released", text, count=1)
    summary = {k: round(v, 4) for k, v in sorted(run.data.metrics.items())[:12]}
    entry = {
        "run_id": run_id,
        "variant": run.data.tags.get("variant", ""),
        "metrics_summary": summary,
    }
    if not re.search(r"(?m)^evals:", text):
        text = text.rstrip("\n") + "\nevals:\n"
    text = text.rstrip("\n") + "\n" + yaml.safe_dump([entry], sort_keys=False, width=1000)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def diff(ref_a: str, ref_b: str) -> str:
    """Unified diff between two prompt versions' files."""
    import difflib

    a, b = prompt_file(ref_a), prompt_file(ref_b)
    return "".join(
        difflib.unified_diff(
            a.read_text(encoding="utf-8").splitlines(keepends=True),
            b.read_text(encoding="utf-8").splitlines(keepends=True),
            fromfile=ref_a,
            tofile=ref_b,
        )
    )


def ab_choice(ab: dict, request_id: str) -> str:
    """ "<id>@<version>" for this request: b for a `split` share of ids, deterministically.

    ab = {"id": "v003_rag", "a": "1.0.0", "b": "1.1.0", "split": 0.1}. The same request (or
    thread) id always gets the same version, so a conversation never switches mid-way.
    """
    bucket = int(hashlib.sha256(request_id.encode("utf-8")).hexdigest()[:8], 16) % 10_000
    version = ab["b"] if bucket < float(ab.get("split", 0.0)) * 10_000 else ab["a"]
    return f"{ab['id']}@{version}"
