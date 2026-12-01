#!/usr/bin/env python3
"""Mooncake trace -> ``workload.request.v2`` (docs/schemas.md §1.1-1.2).

Mooncake rows are ``{"timestamp": ms, "input_length", "output_length",
"hash_ids"}`` with prefix-chained block ids at 512 tokens. The adapter:

* applies the context policy ``filter_requests`` at ``--max-context``: a
  request whose ``input_length + output_length`` exceeds it is dropped
  (vLLM's ``max_model_len`` bounds prompt plus generated tokens);
* keeps file order (the trace is sorted by timestamp; ties keep file order);
* assigns ``id`` = zero-padded line index *of the output file* (8 digits);
* checks ``len(hash_ids) == ceil(input_length / 512)`` and that no id used as
  a partial final block is also used as a full block (schemas §1.2).

Writes ``<out-dir>/<source>.c<max_context>.jsonl`` and its ``.meta.json``.
Standard library only; run it with any Python >= 3.10 (e.g. a project venv).

    python tools/adapters/mooncake.py \\
        --input data/raw/mooncake/conversation_trace.jsonl \\
        --source mooncake-conversation --max-context 40960 --out-dir data/workloads
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

BLOCK_SIZE = 512


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "--short=12", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert(rows: list[dict], max_context: int) -> tuple[list[dict], dict]:
    """Filter and convert rows; returns (requests, stats)."""
    partial_ids: set[int] = set()
    full_ids: set[int] = set()
    for n, r in enumerate(rows):
        want = math.ceil(r["input_length"] / BLOCK_SIZE)
        if len(r["hash_ids"]) != want:
            raise ValueError(f"row {n}: {len(r['hash_ids'])} hash_ids for {r['input_length']} tokens")
        ids = r["hash_ids"]
        partial = r["input_length"] % BLOCK_SIZE != 0
        full_ids.update(ids[:-1] if partial else ids)
        if partial:
            partial_ids.add(ids[-1])
    clash = partial_ids & full_ids
    if clash:
        raise ValueError(f"{len(clash)} hash ids are used both as partial and as full blocks")

    out: list[dict] = []
    removed_tokens = 0
    total_tokens = 0
    for r in rows:
        tokens = r["input_length"] + r["output_length"]
        total_tokens += tokens
        if tokens > max_context:
            removed_tokens += tokens
            continue
        out.append({
            "id": f"{len(out):08d}",
            "arrival_s": r["timestamp"] / 1000.0,
            "input_tokens": r["input_length"],
            "output_tokens": r["output_length"],
            "blocks": r["hash_ids"],
        })
    stats = {
        "requests_in": len(rows),
        "requests_out": len(out),
        "requests_frac": 1.0 - len(out) / len(rows) if rows else 0.0,
        "tokens_frac": removed_tokens / total_tokens if total_tokens else 0.0,
    }
    return out, stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--source", required=True, help="e.g. mooncake-conversation")
    ap.add_argument("--max-context", type=int, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.input.open() if line.strip()]
    reqs, stats = convert(rows, args.max_context)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.source}.c{args.max_context}"
    data = args.out_dir / f"{stem}.jsonl"
    with data.open("w") as f:
        for r in reqs:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    meta = {
        "schema": "workload.request.v2",
        "source": args.source,
        "source_version": f"sha256:{sha256(args.input)}",
        "source_file": args.input.name,
        "adapter": f"tools/adapters/mooncake.py@{git_sha()}",
        "block_size": BLOCK_SIZE,
        "hash_scope": "global",
        "max_context": args.max_context,
        "context_policy": "filter_requests",
        "idle_gap_policy": {"name": "none", "g_idle_s": None},
        "model_policy": "serve_all_as_experiment_model",
        "gap_definition": "none (open loop)",
        "dependency_inference": "none",
        "time_base": "trace",
        "counts": {
            "units_in": stats["requests_in"], "units_out": stats["requests_out"],
            "requests_in": stats["requests_in"], "requests_out": stats["requests_out"],
        },
        "removed": {
            "requests_frac": stats["requests_frac"], "tokens_frac": stats["tokens_frac"],
            "sessions_frac": 0.0, "gaps_split": 0, "wall_time_removed_frac": 0.0, "by_model": {},
        },
        "duration_s": rows[-1]["timestamp"] / 1000.0 if rows else 0.0,
    }
    (args.out_dir / f"{stem}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"out": str(data), **stats}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
