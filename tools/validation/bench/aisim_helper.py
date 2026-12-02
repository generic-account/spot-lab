#!/usr/bin/env python3
"""AISim-side helper for the independent benchmark validation (bench.py).
Runs inside the AISim venv (.venvs/aisim) with the pinned dataset env of
tools/validation/run_ff.sh.

    python -I aisim_helper.py '<json tuple>' SPEC_OUT

Compiles the engine spec (if SPEC_OUT does not exist) through
tools/aisim_probe/compile_spec.py and prints a JSON line with AISim's KV
capacity estimate at vLLM's default gpu_memory_utilization (0.9):
{"kv_tokens": ..., "kv_blocks": ..., "kv_bytes_per_token": ..., "weights_bytes": ...}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "aisim_probe"))


def main() -> int:
    t = json.loads(sys.argv[1])
    out = Path(sys.argv[2])
    moe = t.get("moe") or {}
    if not out.exists():
        from compile_spec import compile_spec

        spec, meta = compile_spec(
            t["hf"], t["system"], "vllm", backend_version="0.32.0", tp=t["tp"],
            moe_tp=moe.get("moe_tp"), moe_ep=moe.get("moe_ep"), kv_block_size=t["block"],
            gemm_quant_mode=t.get("gemm_quant_mode"),
        )
        out.write_bytes(spec)
        out.with_suffix(out.suffix + ".json").write_text(json.dumps(meta, indent=2) + "\n")
    from aisim.capacity import estimate_num_gpu_blocks

    diag: dict = {}
    kw = {}
    if moe:
        kw = dict(moe_tp_size=moe.get("moe_tp"), moe_ep_size=moe.get("moe_ep"))
    blocks = estimate_num_gpu_blocks(
        backend_name="vllm", system=t["system"], model_path=t["hf"], tp_size=t["tp"], pp_size=1,
        block_size=t["block"], max_num_batched_tokens=t.get("mnbt", 8192), backend_version="0.32.0",
        systems_path=None, diagnostics=diag, gemm_dtype=t.get("gemm_quant_mode"), **kw,
    )
    print(json.dumps({
        "kv_blocks": int(blocks),
        "kv_tokens": int(diag.get("total_kv_size_tokens") or blocks * t["block"]),
        "kv_bytes_per_token": diag.get("kv_size_per_token_bytes"),
        "weights_bytes": diag.get("memory_breakdown", {}).get("weights_bytes"),
        "kvcache_dtype": diag.get("kvcache_quant_mode"),
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
