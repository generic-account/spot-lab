#!/usr/bin/env python3
"""Cut a small AgentX subset for both sides of a failure-free check.

    python -I tools/validation/agentx_subset.py OUT_DIR SESSION_FILE TRACES LINE[,LINE...]

- ``OUT_DIR/agentx_subset.weka.jsonl``: the given 1-based lines of the raw
  Weka/AgentX ``traces.jsonl`` (AISim ``format: weka``, ``client: agentx``).
- ``OUT_DIR/agentx_subset.jsonl`` + ``.meta.json``: the ``workload.session.v2``
  sessions (from SESSION_FILE, ``.jsonl.zst``) whose ``hash_ns_key`` is one of
  those traces' ids, in trace order. Use source sessions that the adapter's
  idle split leaves whole (one part), so both sides see the same session.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def main() -> int:
    out_dir, session_file, traces, lines_arg = sys.argv[1:]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    want = sorted(int(x) for x in lines_arg.split(","))
    ids: list[str] = []
    with open(traces, "rb") as f, (out / "agentx_subset.weka.jsonl").open("wb") as w:
        for n, line in enumerate(f, 1):
            if n in want:
                w.write(line)
                ids.append(json.loads(line)["id"])
            if n >= want[-1]:
                break
    sess = subprocess.run(["zstd", "-dc", session_file], capture_output=True, text=True, check=True).stdout
    by_key: dict[str, list[str]] = {}
    for line in sess.splitlines():
        s = json.loads(line)
        by_key.setdefault(s["hash_ns_key"], []).append(line)
    kept = []
    for i in ids:
        parts = by_key.get(i, [])
        if len(parts) != 1:
            raise SystemExit(f"trace {i}: {len(parts)} session parts (need exactly 1)")
        kept.append(parts[0])
    (out / "agentx_subset.jsonl").write_text("\n".join(kept) + "\n")
    meta_src = Path(session_file.removesuffix(".jsonl.zst") + ".meta.json")
    meta = json.loads(meta_src.read_text())
    nreq = sum(len(json.loads(x)["requests"]) for x in kept)
    meta["counts"] = {"units_in": len(kept), "units_out": len(kept), "requests_in": nreq, "requests_out": nreq}
    meta["subset_of"] = session_file
    meta["subset_trace_lines_1based"] = want
    meta["subset_trace_ids"] = ids
    (out / "agentx_subset.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{len(kept)} sessions, {nreq} requests: {ids}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
