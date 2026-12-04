#!/usr/bin/env python3
"""Check A4 on the pinned H200 routing probe (cp.md §4.3).

Run with the A1+A4 AISim wheel and c231f32b systems data:

    AISIM_DATA_OFFLINE=1 .venvs/aisim/bin/python tools/validation/cp/mix_routing_probe.py \
        --systems /path/to/systems

Prices rank telemetry through RustForwardPassPerfModel, checks the SDK's
mixed-pass op ledger, and prints before/after times in JSON. A mismatch fails
the command. The Colab Rust gate runs the same rank cells with pre-A4 specs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import struct
from collections import Counter
from pathlib import Path

# (label, HF id, tp, moe_tp, moe_ep)
MODELS = [
    ("kimi-k2.5 (MLA)", "moonshotai/Kimi-K2.5", 8, 1, 8),
    ("deepseek-v3 (MLA)", "deepseek-ai/DeepSeek-V3", 8, 1, 8),
    ("llama-3.1-70b (GQA control)", "meta-llama/Meta-Llama-3.1-70B", 8, None, None),
]
SYSTEM = "h200_sxm"
BACKEND = "vllm"
VERSION = "0.32.0"
KV_BLOCK = 16
PREFILL_CHUNK = 2048  # fixed new prefill tokens (one request, no cached prefix)
DECODE_BATCH = 32
DECODE_CTX = [1024, 16384, 65536, 262144]  # per-request decode KV (incl. current token)


def fpm(prefill: int, n_decode: int, ctx: int) -> dict:
    """One rank's ForwardPassMetrics, encoded as `AisimPricer::encode` does (verify width 1)."""
    s = {}
    if prefill:
        s.update(num_prefill_requests=1, sum_prefill_tokens=prefill, sum_prefill_kv_tokens=0)
    if n_decode:
        s.update(num_decode_requests=n_decode, sum_decode_kv_tokens=n_decode * ctx)
    return {"scheduled_requests": s}


def op_name(op: dict) -> tuple[str, str]:
    ((kind, body),) = op.items()
    return kind, body.get("name", "?")


def bits(value: float) -> int:
    return struct.unpack(">Q", struct.pack(">d", value))[0]


def from_bits(value: int) -> float:
    return struct.unpack(">d", struct.pack(">Q", value))[0]


def probe(label: str, hf: str, tp: int, moe_tp, moe_ep, systems: str) -> dict:
    import aisim_core._native as native
    from aisim_core import RustForwardPassPerfModel

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "aisim_probe"))
    from compile_spec import compile_spec

    spec, meta = compile_spec(hf, SYSTEM, BACKEND, backend_version=VERSION, tp=tp, moe_tp=moe_tp,
                              moe_ep=moe_ep, kv_block_size=KV_BLOCK, systems_path=systems)
    spec_json = json.loads(native.engine_spec_json_from_bincode(spec))
    config = {
        "model": hf, "system": SYSTEM, "backend": BACKEND, "backend_version": VERSION,
        "worker_type": "aggregated", "estimation_mode": "op_level", "kv_block_size": KV_BLOCK,
        "tp": tp, "attention_dp": 1, "systems_paths": [systems],
    }
    if moe_ep is not None:
        config.update(moe_tp_size=moe_tp, moe_ep_size=moe_ep)
    model = RustForwardPassPerfModel.best_available(json.dumps(config))

    def ms(p: int, b: int, c: int) -> float:
        return model.estimate_forward_pass_time_ms(json.dumps(fpm(p, b, c)))

    pinned = json.loads(Path(__file__).with_name("mix_routing_pinned.json").read_text())
    key = label.split("-", 1)[0]
    baseline = pinned[key]
    assert meta["spec_sha256"] == baseline["spec_sha256"], label

    engine = native.AicEngine.from_spec(spec, systems)
    ctx_names = [op_name(op)[1] for op in spec_json["context_ops"]]
    gen_names = [op_name(op)[1] for op in spec_json["generation_ops"]]
    is_mla = key != "llama"
    ctx_attention = "context_mla_block" if is_mla else "context_attention"
    gen_attention = "generation_mla_block" if is_mla else "generation_attention"
    shared, context, generation = engine.mixed_step_breakdown_per_op(
        PREFILL_CHUNK, DECODE_BATCH, PREFILL_CHUNK, 2
    )
    assert Counter(op[0] for op in [*shared, *context]) == Counter(ctx_names), label
    assert [op[0] for op in context] == [ctx_attention], label
    assert [op[0] for op in generation] == [gen_attention], label

    prefill_only = ms(PREFILL_CHUNK, 0, 0)
    assert bits(prefill_only) == baseline["prefill_bits"], label
    previous = 0.0
    rows = []
    for index, kv in enumerate(DECODE_CTX):
        mixed = ms(PREFILL_CHUNK, DECODE_BATCH, kv)
        decode = ms(0, DECODE_BATCH, kv)
        assert bits(decode) == baseline["decode_bits"][index], (label, kv)
        old_mixed = from_bits(baseline["mixed_bits"][index])
        if is_mla:
            assert mixed > previous and mixed >= max(decode, prefill_only), (label, kv)
        else:
            assert bits(mixed) == baseline["mixed_bits"][index], (label, kv)
        rows.append({"decode_ctx": kv, "old_mixed_ms": old_mixed, "mixed_ms": mixed,
                     "decode_only_ms": decode, "prefill_only_ms": prefill_only})
        previous = mixed
    residual_ms = None
    if is_mla:
        module_index = gen_names.index(gen_attention)
        residual_ms = engine.evaluate_generation_ops([module_index], DECODE_BATCH, 2)[0][1]
    return {
        "label": label,
        "spec_sha256": meta["spec_sha256"],
        "rows": rows,
        "mla_module_split_projection_ms_bound": residual_ms,
        "passes": {
            "shared": [op[0] for op in shared],
            "context": [op[0] for op in context],
            "generation": [op[0] for op in generation],
        },
    }

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", default=os.environ.get("AICONFIGURATOR_SYSTEMS_PATH"))
    ap.add_argument("--only", help="substring filter on the model label")
    args = ap.parse_args()
    if not args.systems:
        sys.exit("--systems or AICONFIGURATOR_SYSTEMS_PATH is required")
    os.environ.setdefault("AISIM_DATA_OFFLINE", "1")
    out = []
    for m in MODELS:
        if args.only and args.only not in m[0]:
            continue
        out.append(probe(*m, systems=args.systems))
    if not out:
        ap.error("--only did not match any model")
    json.dump(out, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
