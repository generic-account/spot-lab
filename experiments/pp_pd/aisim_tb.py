#!/usr/bin/env python3
"""AISim pass times for the PP P/D acceptance closed forms (docs/design/pp.md §6.7, package 4).

Prices the whole-model (pp = 1) passes a lone 8k request takes through the pinned AISim
`RustForwardPassPerfModel`, independently of spotlab-run's pricer (same AISim tuple):

* ``prefill_chunks_ms``: the prefill role's chunks of the prompt under the 2048-token budget, each
  an uncached ``n``-token prefill over ``kv`` earlier tokens (the PP2 stage split is applied by
  the test from the stage layers and AISim end ops);
* ``decoder_row_ms``: the decoder's recompute of the last prompt row (1 token over IN - 1 cached),
  whose sample is the first token (NIXL);
* ``decode_ms[ctx]``: one decode row at context ``ctx`` (incl. the current token), for every
  context the lone request decodes at.

    AISIM_DATA_CACHE=$PWD/data/vendor/aisim_data_cache AISIM_DATA_OFFLINE=1 \
    AISIM_OP_LATENCY_LOCAL=$AISIM_DATA_CACHE/ai-dynamo__aisim-data/c231f32bf3510fcd1addfe613d14619a79a4c24e \
    .venvs/aisim/bin/python experiments/pp_pd/aisim_tb.py \
        --systems data/vendor/aisim_data_cache/systems/local-1532e7b8a25266a9-7874681bc00f \
        --out experiments/pp_pd/tb_llama8b_l40s_tp1_8k.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

IN, OUT, BUDGET = 8064, 128, 2048


def fpm(prefill: int, kv: int, n_decode: int, ctx: int) -> dict:
    s = {}
    if prefill:
        s.update(num_prefill_requests=1, sum_prefill_tokens=prefill, sum_prefill_kv_tokens=kv)
    if n_decode:
        s.update(num_decode_requests=n_decode, sum_decode_kv_tokens=n_decode * ctx)
    return {"scheduled_requests": s}


def chunks(n: int, budget: int) -> list:
    out, done = [], 0
    while done < n:
        c = min(budget, n - done)
        out.append((c, done))
        done += c
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Meta-Llama-3.1-8B")
    ap.add_argument("--system", default="l40s")
    ap.add_argument("--systems", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from aisim_core import RustForwardPassPerfModel

    cfg = {"model": a.model, "system": a.system, "backend": "vllm", "backend_version": "0.32.0",
           "worker_type": "aggregated", "estimation_mode": "op_level", "kv_block_size": 16,
           "tp": 1, "attention_dp": 1, "systems_paths": [str(Path(a.systems).resolve())]}
    m = RustForwardPassPerfModel.best_available(json.dumps(cfg))

    def ms(p: int, kv: int, b: int, c: int) -> float:
        return float(m.estimate_forward_pass_time_ms(json.dumps(fpm(p, kv, b, c))))

    out = {
        "schema": "pp_pd.tb.v1",
        "tuple": {k: cfg[k] for k in ("model", "system", "backend", "backend_version", "tp", "kv_block_size")},
        "request": {"input_tokens": IN, "output_tokens": OUT, "budget": BUDGET},
        "prefill_chunks_ms": [[n, kv, ms(n, kv, 0, 0)] for n, kv in chunks(IN, BUDGET)],
        "decoder_row_ms": ms(1, IN - 1, 0, 0),
        # The k-th decode pass (k = 1..OUT-1) runs at context IN + k (incl. its current token).
        "decode_ms": {str(IN + k): ms(0, 0, 1, IN + k) for k in range(1, OUT)},
    }
    a.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"prefill_chunks_ms": out["prefill_chunks_ms"], "decoder_row_ms": out["decoder_row_ms"],
                      "decode_first_last": [out["decode_ms"][str(IN + 1)], out["decode_ms"][str(IN + OUT - 1)]]}))


if __name__ == "__main__":
    main()
