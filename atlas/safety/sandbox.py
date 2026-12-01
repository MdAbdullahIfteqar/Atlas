"""Run a tool function in a separate, limited process.

    run_sandboxed("atlas.tools.builtin:safe_eval", {"expression": "2*(3+4)"}, timeout_s=5)

The child process gets:
    - JSON in (module:function, args) on stdin and JSON out on stdout, nothing else shared;
    - a minimal environment (PATH and what Python needs to start), so no API tokens or
      passwords from the parent are visible to it;
    - a wall-clock timeout (the process is killed) and, on Linux, an address-space limit of
      mem_mb (resource.setrlimit) so a runaway allocation fails inside the child.
The calculate tool runs here; any future code-execution tool must too.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SAFE_ENV = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "LANG", "LC_ALL")
_CHILD = r"""
import importlib, json, sys
sys.path.insert(0, ROOT_PATH)
req =json.loads(sys.stdin.read())
module, _, name = req["func"].partition(":")
fn = getattr(importlib.import_module(module), name)
args = req["args"]
try:
    result = fn(*args) if isinstance(args, list) else fn(**args)
    print(json.dumps({"ok": True, "result": result}, default=str))
except MemoryError:
    print(json.dumps({"ok": False, "kind": "memory", "error": "MemoryError"}))
except Exception as exc:
    print(json.dumps({"ok": False, "kind": type(exc).__name__, "error": str(exc)}))
"""


class SandboxError(RuntimeError):
    """The sandboxed call failed."""


class SandboxTimeout(SandboxError, TimeoutError):
    """The call ran past its timeout and was killed."""


class SandboxMemoryError(SandboxError, MemoryError):
    """The call hit the memory limit."""


def _limits(mem_mb: int) -> Any:
    """preexec_fn for Linux: cap the child's address space."""
    if not sys.platform.startswith("linux"):
        return None

    def apply() -> None:
        import resource

        limit = mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    return apply


def run_sandboxed(
    func: str, args: dict[str, Any] | list[Any], timeout_s: float = 5.0, mem_mb: int = 256
) -> Any:
    """func(**args) (or func(*args) for a list) in a child process; returns its JSON result."""
    env = {k: os.environ[k] for k in SAFE_ENV if k in os.environ}
    # -I (isolated): no PYTHONPATH, no user site-packages; the child adds only the repo itself.
    child = _CHILD.replace("ROOT_PATH", repr(str(ROOT)))
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", child],
            input=json.dumps({"func": func, "args": args}),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
            preexec_fn=_limits(mem_mb),  # noqa: PLW1509
        )
    except subprocess.TimeoutExpired as exc:
        raise SandboxTimeout(f"{func} timed out after {timeout_s}s") from exc
    lines = proc.stdout.strip().splitlines()
    if not lines:
        if "MemoryError" in proc.stderr or proc.returncode in (-9, 137):
            raise SandboxMemoryError(f"{func} ran out of memory (limit {mem_mb} MB)")
        raise SandboxError(f"{func} crashed (exit {proc.returncode}): {proc.stderr[-300:]}")
    out = json.loads(lines[-1])
    if out["ok"]:
        return out["result"]
    if out["kind"] == "memory":
        raise SandboxMemoryError(f"{func} ran out of memory (limit {mem_mb} MB)")
    if out["kind"] == "ToolArgError":  # keep the tool's own message for the model
        from atlas.tools.registry import ToolArgError

        raise ToolArgError(out["error"])
    raise SandboxError(f"{func}: {out['kind']}: {out['error']}")
