#!/usr/bin/env python3
"""AISim step times T for the PP validation ladder (docs/design/pp-exp1.md §7, steps 2-3).

Prices one rank's ForwardPassMetrics exactly as `AisimPricer::encode` builds it (verify width 1;
decode rows at the integer mean context incl. the current token), through the pinned AISim
`RustForwardPassPerfModel` for one (model, system, TP) tuple of the whole model (pp = 1). The
ladder checks split T over the stages (`analysis.pp_ladder`) as each run's manifest records it
(layers and extras). ``--spec`` adds the AISim embedding / lm_head extras ``stage_extras_ms`` for
reference (pp.md §3.3 A7); the checks take the extras from the manifest, not from this table.

    AISIM_DATA_CACHE=$PWD/data/vendor/aisim_data_cache AISIM_DATA_OFFLINE=1 \
    AISIM_OP_LATENCY_LOCAL=$AISIM_DATA_CACHE/ai-dynamo__aisim-data/c231f32bf3510fcd1addfe613d14619a79a4c24e \
    .venvs/aisim/bin/python experiments/pp_ladder/aisim_tb.py --model meta-llama/Meta-Llama-3.1-70B \
        --system l40s --tp 1 --systems data/vendor/aisim_data_cache/systems/local-1532e7b8a25266a9-7874681bc00f \
        --out experiments/pp_ladder/tb_llama70b_l40s_tp1.json

Big-model tuples (docs/design/pp-big-models.md) add ``--moe-tp/--moe-ep`` (stage-local EP of an MoE
model), ``--gemm-quant-mode fp8`` (FP8-dynamic GEMMs, coverage labels ``*-fp8``/``*-fp8dyn``) and
``--max-batch`` (decode batch points up to 1024 for 1,024-sequence tiers); without them the
config and batch points are the original ones, so the committed tables reproduce bit for bit.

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
# --max-batch > 256. 513..576: AISim's dense decode step has a jump between 512 and 513 rows (e.g.
# Llama-3.1-405B FP8 H100 TP8: 84.9 -> 123.9 ms), which linear interpolation must not smooth over.
DECODE_B_BIG = [320, 384, 448, 512, 513, 520, 528, 536, 544, 576, 640, 768, 896, 1024]


def fpm(prefill: int, n_decode: int, ctx: int) -> dict:
    s = {}
    if prefill:
        s.update(num_prefill_requests=1, sum_prefill_tokens=prefill, sum_prefill_kv_tokens=0)
    if n_decode:
        s.update(num_decode_requests=n_decode, sum_decode_kv_tokens=n_decode * ctx)
    return {"scheduled_requests": s}


def end_ops_ms(spec: Path, systems: str) -> dict:
    """The per-stage split's extras (pp.md §3.2): AISim's embedding (+ its TP all-reduce) and
    lm_head (logits GEMM) ops of one decode step (b = 1, isl 1024), the point spotlab-run's
    `AisimPricer::end_ops` reads on the same compiled spec."""
    from aisim_core import AicEngine

    e = AicEngine.from_spec(spec.read_bytes(), str(Path(systems).resolve()))
    ops = e.decode_step_per_op(1, 1024, 2)
    emb = sum(o[1] for o in ops if o[0].endswith("_embedding") or o[0].endswith("_embedding_ar"))
    lm = sum(o[1] for o in ops if o[0].endswith("_logits_gemm"))
    return {"embedding": emb, "lm_head": lm,
            "source": "AicEngine.decode_step_per_op(1, 1024, 2): *_embedding + *_embedding_ar, *_logits_gemm"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--backend-version", default="0.32.0")
    ap.add_argument("--kv-block-size", type=int, default=16)
    ap.add_argument("--systems", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--moe-tp", type=int, default=None, help="MoE: expert TP (TP / EP)")
    ap.add_argument("--moe-ep", type=int, default=None, help="MoE: expert parallel size (stage-local EP)")
    ap.add_argument("--gemm-quant-mode", default=None, help='e.g. "fp8": dynamic FP8 GEMMs (as compile_spec.py)')
    ap.add_argument("--max-batch", type=int, default=256, help="largest decode batch point (256 or up to 1024)")
    ap.add_argument("--spec", type=Path, default=None,
                    help="compiled AISim spec of the same tuple: adds stage_extras_ms (per-stage split)")
    a = ap.parse_args()
    for flag, v in (("--tp", a.tp), ("--moe-tp", a.moe_tp), ("--moe-ep", a.moe_ep)):
        if v is not None and v < 1:
            ap.error(f"{flag} must be a positive integer (got {v})")
    if a.moe_tp is not None and a.moe_ep is None:
        ap.error("--moe-tp needs --moe-ep (expert TP is set together with the stage-local EP)")
    if a.moe_ep is not None and a.tp % a.moe_ep:
        ap.error(f"--moe-ep {a.moe_ep} does not divide --tp {a.tp}")
    if a.moe_ep is not None and a.moe_tp is not None and a.moe_tp * a.moe_ep != a.tp:
        ap.error(f"--moe-tp {a.moe_tp} x --moe-ep {a.moe_ep} != --tp {a.tp}")
    grid = [DECODE_B[-1]] + DECODE_B_BIG
    if a.max_batch not in grid:
        ap.error(f"--max-batch {a.max_batch} is not a batch point; use one of {grid}")
    from aisim_core import RustForwardPassPerfModel

    cfg = {"model": a.model, "system": a.system, "backend": "vllm", "backend_version": a.backend_version,
           "worker_type": "aggregated", "estimation_mode": "op_level", "kv_block_size": a.kv_block_size,
           "tp": a.tp, "attention_dp": 1, "systems_paths": [str(Path(a.systems).resolve())]}
    if a.moe_ep is not None:
        cfg.update(moe_tp_size=a.moe_tp if a.moe_tp is not None else a.tp // a.moe_ep, moe_ep_size=a.moe_ep)
    if a.gemm_quant_mode:
        cfg["gemm_quant_mode"] = a.gemm_quant_mode
    batches = DECODE_B + [b for b in DECODE_B_BIG if b <= a.max_batch]
    m = RustForwardPassPerfModel.best_available(json.dumps(cfg))

    def ms(p: int, b: int, c: int) -> float:
        return float(m.estimate_forward_pass_time_ms(json.dumps(fpm(p, b, c))))

    keys = ("model", "system", "backend", "backend_version", "tp", "kv_block_size", "moe_tp_size", "moe_ep_size",
            "gemm_quant_mode")
    out = {"schema": "pp_ladder.tb.v1", "tuple": {k: cfg[k] for k in keys if k in cfg},
           "prefill_ms": {str(n): ms(n, 0, 0) for n in PREFILL},
           "decode_ms": {str(c): {str(b): ms(0, b, c) for b in batches} for c in DECODE_CTX}}
    if a.spec is not None:
        out["stage_extras_ms"] = end_ops_ms(a.spec, a.systems)
    a.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"prefill_ms": out["prefill_ms"], "decode_1": {c: v["1"] for c, v in out["decode_ms"].items()}}))


if __name__ == "__main__":
    main()
