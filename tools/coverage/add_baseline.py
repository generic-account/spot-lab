#!/usr/bin/env python
"""Append the PP1 baseline tuples (`candidates.PP1_BASELINE`) to an existing coverage.json.

    python tools/coverage/coverage.py --out data/coverage --worker h100_sxm --models qwen3-235b-a22b --extra-ep
    python tools/coverage/add_baseline.py --out data/coverage

`coverage.py` appends the evaluated rows to `<out>/parts-pin/<gpu>.jsonl`. This copies each
PP1_BASELINE row from those parts into the `tuples` list of `<out>/coverage.json` (schema
`spotlab.coverage/1`, the list the planner reads), unless a row with the same key is already
there. Nothing else in the file changes: no re-merge of the parts, the same `indent=1`
serialization, and the legacy `entries` view is left as it is (the planner does not read it for
this schema). A rerun is a no-op.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.coverage import candidates as C  # noqa: E402

LEGACY_SCHEMA = "spotlab.coverage/1"


def row_key(r: dict) -> tuple:
    return (r["label"], r["gpu"], r["backend"], int(r["tp"]), int(r.get("ep") or 1), int(r.get("pp") or 1))


def baseline_keys() -> set:
    return {(x["label"], x["gpu"], x["backend"], x["tp"], x["ep"], x["pp"]) for x in C.PP1_BASELINE}


def add(out: Path, mode: str = "pin") -> list:
    path = out / "coverage.json"
    raw = path.read_text()
    doc = json.loads(raw)
    if doc.get("schema") != LEGACY_SCHEMA:
        raise SystemExit(f"{path}: schema {doc.get('schema')!r}, expected {LEGACY_SCHEMA!r}")
    if json.dumps(doc, indent=1) != raw:
        raise SystemExit(f"{path}: not in the indent=1 serialization; refusing to rewrite it")
    want = baseline_keys()
    have = {row_key(r) for r in doc["tuples"]}
    rows = []
    for f in sorted((out / f"parts-{mode}").glob("*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                k = row_key(r)
                if k in want and k not in have:
                    rows.append(r)
                    have.add(k)
    missing = want - have
    if missing:
        raise SystemExit(f"PP1_BASELINE keys not evaluated yet (run coverage.py --worker ...): {sorted(missing)}")
    if rows:
        doc["tuples"].extend(rows)
        path.write_text(json.dumps(doc, indent=1))
    for r in rows:
        print(f"added {row_key(r)} usable={r.get('usable')} spec={r.get('spec_path')}")
    print(f"{path}: {len(rows)} tuple(s) added, {len(doc['tuples'])} total")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/coverage")
    add(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
