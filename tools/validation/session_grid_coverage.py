#!/usr/bin/env python
"""Approximate measured-grid coverage of a session-form (spotlab-run) run, which
has no per-step log: rebuilds the steps from IL's per-request records.

    AISIM_OP_LATENCY_LOCAL=... .venvs/aisim/bin/python -I tools/validation/session_grid_coverage.py \
        REQUESTS_JSONL_ZST --model HF --gpu h100_sxm --tp 8 --family dsv4 [--chunk 8192] [--dt 0.05]

- Prefill: each request's uncached prompt in ``chunk``-token pieces at batch 1;
  a piece is outside when ``ctx_ok(1, piece, prefix)`` fails.
- Decode: the timeline is sampled every ``dt`` seconds; at each sample the
  decoding requests (first token .. completion) form one step of batch ``b`` at
  their mean context (prompt + linearly interpolated output), checked by
  ``gen_ok``. Samples with no decoder are skipped.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "coverage"))
import long_context as LC  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("requests")
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--backend", default="vllm")
    ap.add_argument("--version", default="0.32.0")
    ap.add_argument("--tp", type=int, required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--out")
    a = ap.parse_args()
    grid = LC.Grid(a.gpu, a.backend, a.version, a.family, LC.hf_config(a.model), a.tp)
    raw = subprocess.run(["zstd", "-dc", a.requests], capture_output=True, text=True, check=True).stdout
    reqs = [json.loads(x) for x in raw.splitlines() if x.strip()]
    pieces = outside_p = 0
    dec = []
    for r in reqs:
        p, c = r["input_tokens"], (r["cached_tokens_per_attempt"] or [0])[-1]
        pos = c
        while pos < p:
            n = min(a.chunk, p - pos)
            pieces += 1
            outside_p += not grid.ctx_ok(1, n, pos)
            pos += n
        t0 = r["release_s"] + r["ttft_s"]
        t1 = r["release_s"] + r["e2e_s"]
        if t1 > t0:
            dec.append((t0, t1, p, r["output_tokens_delivered"]))
    dec.sort()
    end = max(d[1] for d in dec)
    samples = outside_d = 0
    memo: dict = {}
    t, k, active = 0.0, 0, []
    while t < end:
        while k < len(dec) and dec[k][0] <= t:
            active.append(dec[k])
            k += 1
        active = [d for d in active if d[1] > t]
        if active:
            ctx = [d[2] + d[3] * (t - d[0]) / (d[1] - d[0]) for d in active]
            key = (len(active), int(sum(ctx) / len(ctx)))
            if key not in memo:
                memo[key] = grid.gen_ok(*key)
            samples += 1
            outside_d += memo[key] is False
        t += a.dt
    res = {"prefill_pieces": pieces, "prefill_outside_frac": outside_p / max(pieces, 1),
           "decode_samples": samples, "decode_outside_frac": outside_d / max(samples, 1),
           "grid": grid.envelope()}
    s = json.dumps(res, indent=1, default=str)
    if a.out:
        Path(a.out).write_text(s + "\n")
    print(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
