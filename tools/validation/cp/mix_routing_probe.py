#!/usr/bin/env python3
"""Probe: does the pinned AISim mixed-step composition see decode KV for MLA?

cp.md §4.3 C1 / OQ 13. A light, single-process probe (a few dozen step-time
queries). It prices each step through AISim's ForwardPassMetrics rank path
(`Engine::forward_pass_time_ms` -> `rank_latency_ms` -> `get_mix_step_ops`),
the same path `spotlab::pricer::AisimPricer` calls, via the op-level
`RustForwardPassPerfModel` (no observations, so no correction is applied).

For each model it fixes a prefill chunk and a decode batch, sweeps the
per-request decode context, and prices:
  * the mixed step (prefill chunk + decode set);
  * the pure-decode step (the same decode set alone);
  * the pure-prefill step (the chunk alone).
It also records the op names each pass of `get_mix_step_ops` selects, by
applying AISim's name rule (`op.rs` `is_context_attention` /
`is_generation_attention`: exact names "context_attention" /
"generation_attention") to the compiled spec's top-level op lists.

Run with the AISim venv:

    AICONFIGURATOR_SYSTEMS_PATH=<data>/vendor/aisim_data_cache/systems/local-... \
    AISIM_DATA_OFFLINE=1 .venvs/aisim/bin/python tools/validation/cp/mix_routing_probe.py

Prints a JSON report. Verdict rule: a model is "insensitive" when the mixed
step changes by < 1% across the sweep while the pure-decode step changes by
> 10%. Exit status 0 always; the regression test (S1-A4) asserts on the
report.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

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


def passes(spec_json: dict) -> dict:
    """The top-level ops each `get_mix_step_ops` pass selects, by AISim's name rule."""
    ctx = [op_name(o) for o in spec_json["context_ops"]]
    gen = [op_name(o) for o in spec_json["generation_ops"]]
    return {
        "pass1_shared_non_attention": [n for _, n in ctx if n != "context_attention"],
        "pass2_context_attention": [n for _, n in ctx if n == "context_attention"],
        "pass3_decode_attention": [n for _, n in gen if n == "generation_attention"],
        "attention_like_ops_in_pass1": [f"{k}:{n}" for k, n in ctx if "attention" in n or "mla" in n],
        "generation_attention_like_ops_never_priced_on_mixed": [
            f"{k}:{n}" for k, n in gen if ("attention" in n or "mla" in n) and n != "generation_attention"
        ],
    }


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

    # Role-routed estimate (what A4 part (a) does at DCP1, with aggregate
    # metrics): move the MLA module ops out of Pass 1, price the context
    # module at the prefill shape (Pass 2) and the generation module at the
    # decode shape (Pass 3). Only for specs whose attention hides in a
    # differently named op; None otherwise.
    engine = native.AicEngine.from_spec(spec, systems)
    ctx_names = [op_name(o)[1] for o in spec_json["context_ops"]]
    gen_names = [op_name(o)[1] for o in spec_json["generation_ops"]]
    ctx_mla = [i for i, n in enumerate(ctx_names) if n == "context_mla_block"]
    gen_mla = [i for i, n in enumerate(gen_names) if n == "generation_mla_block"]

    def ctx_module(batch: int, s: int) -> float:
        return sum(v[1] for v in engine.evaluate_context_ops(ctx_mla, batch, s, 0)) if ctx_mla else 0.0

    def gen_module(batch: int, kv: int) -> float:
        return sum(v[1] for v in engine.evaluate_generation_ops(gen_mla, batch, kv)) if gen_mla else 0.0

    prefill_only = ms(PREFILL_CHUNK, 0, 0)
    rows = []
    for c in DECODE_CTX:
        mixed, decode = ms(PREFILL_CHUNK, DECODE_BATCH, c), ms(0, DECODE_BATCH, c)
        row = {"decode_ctx": c, "mixed_ms": mixed, "decode_only_ms": decode,
               "prefill_only_ms": prefill_only, "mixed_minus_prefill_ms": mixed - prefill_only}
        if ctx_mla and gen_mla:
            pass1_module = ctx_module(1, PREFILL_CHUNK + DECODE_BATCH)
            routed = mixed - pass1_module + ctx_module(1, PREFILL_CHUNK) + gen_module(DECODE_BATCH, c)
            row.update(pass1_ctx_module_ms=pass1_module, gen_module_ms=gen_module(DECODE_BATCH, c),
                       role_routed_estimate_ms=routed, routed_over_pinned=routed / mixed)
        rows.append(row)

    def span(key: str) -> float:
        return rows[-1][key] / rows[0][key] - 1.0

    mixed_span, decode_span = span("mixed_ms"), span("decode_only_ms")
    return {
        "label": label, "model": hf, "spec_sha256": meta["spec_sha256"],
        "tp": tp, "moe_tp": moe_tp, "moe_ep": moe_ep,
        "prefill_chunk": PREFILL_CHUNK, "decode_batch": DECODE_BATCH,
        "rows": rows,
        "mixed_rel_change_1k_to_max": mixed_span,
        "decode_only_rel_change_1k_to_max": decode_span,
        "mixed_insensitive_to_decode_kv": abs(mixed_span) < 0.01 and decode_span > 0.10,
        "passes": passes(spec_json),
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
        try:
            out.append(probe(*m, systems=args.systems))
        except Exception as e:  # one model's coverage gap is reported, not fatal
            out.append({"label": m[0], "model": m[1], "error": f"{type(e).__name__}: {e}"})
    json.dump(out, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
