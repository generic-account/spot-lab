#!/usr/bin/env python3
"""AISim step times T for the PP validation ladder (docs/design/pp-exp1.md §7, steps 2-3).

Prices one rank's ForwardPassMetrics exactly as `AisimPricer::encode` builds it (verify width 1;
decode rows at the integer mean context incl. the current token), through the pinned AISim
`RustForwardPassPerfModel` for one (model, system, TP) tuple of the whole model (pp = 1). The
ladder checks divide by P for the equal-stage split (`analysis.pp_ladder`).

    AISIM_DATA_CACHE=$PWD/data/vendor/aisim_data_cache AISIM_DATA_OFFLINE=1 \
    AISIM_OP_LATENCY_LOCAL=$AISIM_DATA_CACHE/ai-dynamo__aisim-data/c231f32bf3510fcd1addfe613d14619a79a4c24e \
    .venvs/aisim/bin/python experiments/pp_ladder/aisim_tb.py --model meta-llama/Meta-Llama-3.1-70B \
        --system l40s --tp 1 --systems data/vendor/aisim_data_cache/systems/local-1532e7b8a25266a9-7874681bc00f \
        --out experiments/pp_ladder/tb_llama70b_l40s_tp1.json

Output (``pp_ladder.tb.v1``): ``prefill_ms[str(n)]`` = one uncached n-token prefill pass;
``decode_ms[str(ctx)][str(b)]`` = b decode rows at mean context ctx.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PREFILL = [128, 1024]
DECODE_CTX = [384, 640, 1088]     # sat: mean of 128 + U(0, 512) = 384 (640 is the end-of-life context); lone: 1024 + ~64
DECODE_B = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256]


def fpm(prefill: int, n_decode: int, ctx: int) -> dict:
    s = {}
    if prefill:
        s.update(num_prefill_requests=1, sum_prefill_tokens=prefill, sum_prefill_kv_tokens=0)
    if n_decode:
        s.update(num_decode_requests=n_decode, sum_decode_kv_tokens=n_decode * ctx)
    return {"scheduled_requests": s}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--backend-version", default="0.32.0")
    ap.add_argument("--kv-block-size", type=int, default=16)
    ap.add_argument("--systems", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from aisim_core import RustForwardPassPerfModel

    cfg = {"model": a.model, "system": a.system, "backend": "vllm", "backend_version": a.backend_version,
           "worker_type": "aggregated", "estimation_mode": "op_level", "kv_block_size": a.kv_block_size,
           "tp": a.tp, "attention_dp": 1, "systems_paths": [str(Path(a.systems).resolve())]}
    m = RustForwardPassPerfModel.best_available(json.dumps(cfg))

    def ms(p: int, b: int, c: int) -> float:
        return float(m.estimate_forward_pass_time_ms(json.dumps(fpm(p, b, c))))

    out = {"schema": "pp_ladder.tb.v1", "tuple": {k: cfg[k] for k in ("model", "system", "backend",
                                                                       "backend_version", "tp", "kv_block_size")},
           "prefill_ms": {str(n): ms(n, 0, 0) for n in PREFILL},
           "decode_ms": {str(c): {str(b): ms(0, b, c) for b in DECODE_B} for c in DECODE_CTX}}
    a.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"prefill_ms": out["prefill_ms"], "decode_1": {c: v["1"] for c, v in out["decode_ms"].items()}}))


if __name__ == "__main__":
    main()
