"""Small JSONL helpers: one JSON object per line, UTF-8, "\n" line endings on every OS."""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def write_jsonl(rows: Iterable[dict[str, Any]], path: Path) -> int:
    """Write rows to `path` (creating its folder) and return how many were written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, ensure_ascii=False) + "\n" for row in rows]
    # write_bytes, not text mode: text mode on Windows would turn "\n" into "\r\n".
    path.write_bytes("".join(lines).encode("utf-8"))
    return len(lines)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read every row of a JSONL file."""
    # split("\n"), not splitlines(): abstracts can contain U+2028, which splitlines() splits on.
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    return [json.loads(line) for line in lines if line.strip()]
