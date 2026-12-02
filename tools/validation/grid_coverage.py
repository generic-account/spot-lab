#!/usr/bin/env python
"""Fraction of priced steps that fall outside AISim's measured tables.

    AISIM_OP_LATENCY_LOCAL=... .venvs/aisim/bin/python -I tools/validation/grid_coverage.py \
        STEP_LOG --model HF --gpu h100_sxm --backend vllm --version 0.32.0 --tp 8 --family dsv4|gqa

STEP_LOG is written by ``spotlab-run --mode ff`` with ``SPOTLAB_FF_STEP_LOG=<path>``: one
line per priced rank, ``prefill_reqs prefill_tokens prefill_kv decode_reqs
decode_kv decode_max_context``. Each step is checked against the measured grid
of the family's attention tables (``tools/coverage/long_context.py`` ``Grid``):
prefill at (batch, per-request chunk, per-request prefix) by ``ctx_ok``, decode
at (batch, mean context) by ``gen_ok`` (AISim prices decode at the integer mean
context), and the GEMM token count against the GEMM table's max m. AISim keeps a
``silicon`` label when it extrapolates past these grids, so this is the only
way to see extrapolation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "coverage"))
import long_context as LC  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step_log")
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--backend", default="vllm")
    ap.add_argument("--version", default="0.32.0")
    ap.add_argument("--tp", type=int, required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = LC.hf_config(a.model)
    grid = LC.Grid(a.gpu, a.backend, a.version, a.family, cfg, a.tp)
    n = 0
    bad = {"prefill_attn": 0, "decode_attn": 0, "gemm": 0, "any": 0}
    have = {"prefill": 0, "decode": 0}
    unknown = 0
    memo: dict = {}
    with open(a.step_log) as f:
        for line in f:
            np_, pt, pkv, nd, dkv, _mx = map(int, line.split())
            n += 1
            miss = False
            if np_ and pt:
                have["prefill"] += 1
                key = ("c", np_, -(-pt // np_), -(-pkv // np_) if pkv else 0)
                if key not in memo:
                    memo[key] = grid.ctx_ok(key[1], key[2], key[3])
                ok = memo[key]
                if ok is None:
                    unknown += 1
                elif not ok:
                    bad["prefill_attn"] += 1
                    miss = True
            if nd:
                have["decode"] += 1
                key = ("g", nd, dkv // nd)
                if key not in memo:
                    memo[key] = grid.gen_ok(key[1], key[2])
                ok = memo[key]
                if ok is False:
                    bad["decode_attn"] += 1
                    miss = True
            if grid.gemm_max_m is not None and pt + nd > grid.gemm_max_m:
                bad["gemm"] += 1
                miss = True
            bad["any"] += miss
    res = {
        "steps": n,
        "steps_with_prefill": have["prefill"],
        "steps_with_decode": have["decode"],
        "outside": bad,
        "frac_outside_any": bad["any"] / max(n, 1),
        "frac_prefill_steps_outside": bad["prefill_attn"] / max(have["prefill"], 1),
        "frac_decode_steps_outside": bad["decode_attn"] / max(have["decode"], 1),
        "unknown_prefill": unknown,
        "grid": grid.envelope(),
    }
    s = json.dumps(res, indent=1, default=str)
    if a.out:
        Path(a.out).write_text(s + "\n")
    print(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
