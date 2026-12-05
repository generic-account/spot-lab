"""Read the index and sidecars shared by the planner and analysis."""
from __future__ import annotations

import json
import sys
import tomllib
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path


def read_run_index(
    runs_dir: Path, *, key: str = "planner_key", recover_tail: bool = False, log: Callable[[str], None] | None = None,
) -> tuple[dict, int | None]:
    """Last entry per key, in first-key order, and the byte offset of a recoverable tail.

    Recovery validates index keys and reports byte offsets so the runner can truncate an
    unparsable final nonblank line on resume. Reading without recovery uses text semantics.
    """
    path = runs_dir / "index.jsonl"
    latest = {}
    if not path.exists():
        return latest, None
    if recover_tail:
        lines = []
        offset = 0
        for lineno, raw in enumerate(path.read_bytes().splitlines(keepends=True), 1):
            if raw.strip():
                lines.append((lineno, offset, raw))
            offset += len(raw)
    else:
        lines = [(lineno, None, line) for lineno, line in enumerate(path.read_text().splitlines(), 1)
                 if line.strip()]
    for i, (lineno, offset, line) in enumerate(lines):
        try:
            entry = json.loads(line.decode("utf-8") if recover_tail else line)
            if recover_tail and (not isinstance(entry, dict) or not isinstance(entry.get(key), str)):
                raise ValueError(f"index entry must be a JSON object with string {key!r}")
        except ValueError as exc:
            if not recover_tail:
                raise
            if i == len(lines) - 1:
                warn = log or (lambda s: print(s, file=sys.stderr, flush=True))
                warn(f"warning: ignoring unparsable last line in {path}:{lineno} (will rerun on resume): {exc}")
                return latest, offset
            raise ValueError(f"{path}:{lineno}: unparsable index line: {exc}") from None
        latest[entry[key]] = entry
    return latest, None


def run_dirs(runs_dir: Path, *, by_summary: bool = False) -> Iterator[Path]:
    """Find run directories in name order, including legacy summary-only runs on request."""
    if by_summary:
        yield from (d for d in sorted(d for d in runs_dir.iterdir() if d.is_dir()) if (d / "summary.json").exists())
    else:
        yield from (p.parent for p in sorted(runs_dir.glob("*/manifest.json")))


def _read_optional(parse, path: Path, *, strict: bool = False, default=None):
    """Read a JSON or TOML sidecar, with an optional default for absent files.

    The research readers propagate read and parse errors for existing files.
    """
    if strict and not path.exists():
        return default
    try:
        return parse(path.read_text())
    except (OSError, ValueError):
        if strict:
            raise
        return default


read_json = partial(_read_optional, json.loads)
read_toml = partial(_read_optional, tomllib.loads)
