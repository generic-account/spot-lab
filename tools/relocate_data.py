#!/usr/bin/env python3
"""Update known path-bearing inputs in a copied SpotLab data directory.

Pass the directory containing data/ as --data-root, as with SPOTLAB_DATA_ROOT.
Pass the previous checkout directory (or its data/ directory) as --old.
Checkout paths are rebased to the script's checkout or SPOTLAB_ROOT.
The command lists changes by default (--dry-run). Use --apply to write absolute paths.
Only known input files are touched; provenance, ledgers, reports and run outputs are not.

The AISim systems marker (.aisim-default-systems.json) is rewritten too, but its
``root`` is informational: pinned AISim only checks that the marker exists.
"""

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path
from stat import S_IMODE
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.paths import repo_root


# The systems marker's root is informational (AISim checks only that the marker exists).
# The benchmark preparer loads the cached spec path into new simulator configs.
JSON_FIELDS = {
    ".aisim-default-systems.json": (("root",),),
    ".kv.json": (("spec",),),
    "aisim.yaml": (("traffic", "source", "paths"),),
    "params.json": (
        ("il_model",), ("workload",), ("spec",), ("systems",), ("provider",),
        ("weka_trace",), ("session_workload",), ("speculation", "draft_config"),
    ),
}
TOML_PATH = re.compile(
    r'(?m)^(?P<assignment>[ \t]*(?:workload|provider|model|hardware|spec|systems|file)[ \t]*=[ \t]*)'
    r'(?P<value>"(?:[^"\\\r\n]|\\.)*"|\'[^\'\r\n]*\')(?=[ \t]*(?:#|$))'
)


def input_files(data: Path):
    yield from sorted(data.glob("vendor/aisim_data_cache/systems/*/.aisim-default-systems.json"))
    yield from sorted(data.glob("validation/benchmarks/spec/*.kv.json"))
    for pattern in ("validation/ff-*/*", "validation/benchmarks/runs/*"):
        for run in sorted(data.glob(pattern)):
            if run.name != "out":
                for name in ("params.json", "il.toml", "run.toml", "aisim.yaml"):
                    yield run / name


def rewrite_json(text: str, fields, rewrite) -> str:
    document = json.loads(text)
    changed = False
    for *parents, key in fields:
        obj = document
        for parent in parents:
            obj = obj.get(parent) if isinstance(obj, dict) else None
        if not isinstance(obj, dict) or key not in obj:
            continue
        old = obj[key]
        field = ".".join([*parents, key])
        if isinstance(old, list):
            new = [rewrite(f"{field}[{i}]", value) for i, value in enumerate(old)]
        else:
            new = rewrite(field, old)
        changed |= old != new
        obj[key] = new
    if not changed:
        return text
    indentation = re.search(r'\n( +)"', text)
    indent = len(indentation[1]) if indentation else None
    return json.dumps(document, indent=indent, ensure_ascii=False) + "\n"


def rewrite_toml(text: str, rewrite) -> str:
    def substitute(match):
        raw = match["value"]
        old = tomllib.loads(f"value = {raw}")["value"]
        assignment = match["assignment"]
        new = rewrite(assignment.split("=")[0].strip(), old)
        return assignment + json.dumps(new, ensure_ascii=False) if old != new else match[0]

    return TOML_PATH.sub(substitute, text)


def rebased(current: Path, old: Path, new: Path) -> Path | None:
    if not current.is_relative_to(old):
        return None
    if old != new and new.is_relative_to(old) and current.is_relative_to(new):
        return current
    return new / current.relative_to(old)


def write_file(path: Path, text: str) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        staging = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            staging.chmod(S_IMODE(path.stat().st_mode))
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="directory containing data/")
    parser.add_argument("--old", type=Path, required=True, help="absolute path to the old checkout or data/ directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="list changes (default)")
    mode.add_argument("--apply", action="store_true", help="write changes")
    args = parser.parse_args()
    if not args.old.is_absolute():
        parser.error("--old must be an absolute path")
    old_repo = None if args.old.name == "data" else args.old
    old_data = old_repo / "data" if old_repo else args.old
    new_data = (args.data_root / "data").resolve()
    new_repo = repo_root()
    if not new_data.is_dir():
        parser.error(f"data directory does not exist: {new_data}")

    changes = 0
    for path in input_files(new_data):
        if not path.is_file() or path.resolve() != path:
            continue

        def rewrite(field, value):
            nonlocal changes
            if not isinstance(value, str):
                return value
            current = Path(value)
            target = rebased(current, old_data, new_data)
            if target is None and current.is_relative_to(new_data):
                return value
            if target is None and old_repo and current.is_relative_to(old_repo):
                relative = current.relative_to(old_repo)
                # Some imported configs were prepared in linked worktrees.
                if relative.parts[:2] == (".claude", "worktrees") and len(relative.parts) > 3:
                    target = new_repo.joinpath(*relative.parts[3:])
                else:
                    target = rebased(current, old_repo, new_repo)
            if target is not None and current != target:
                print(f"{path.relative_to(new_data.parent)} [{field}] {value} -> {target}")
                changes += 1
                return str(target)
            return value

        original = path.read_text(encoding="utf-8")
        if path.suffix == ".toml":
            updated = rewrite_toml(original, rewrite)
        else:
            name = ".kv.json" if path.name.endswith(".kv.json") else path.name
            updated = rewrite_json(original, JSON_FIELDS[name], rewrite)
        if args.apply and original != updated:
            write_file(path, updated)
    print(f"{changes} path(s) {'updated' if args.apply else 'would change'}")


if __name__ == "__main__":
    main()
