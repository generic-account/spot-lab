#!/usr/bin/env python
"""SpotLab step-0 coverage report (arch.md §4.2 "P3 Timing compiler + coverage").

For each candidate key (model, gpu, backend, backend_version, precision, TP, EP, PP,
kv_block_size, worker_type, database_mode, nextn=0) this script

1. checks static memory feasibility with AISim's own AIC memory model
   (`aisim.capacity.estimate_num_gpu_blocks`), pruning keys whose weights leave no KV;
2. compiles the AISim op-level engine spec (`aisim_core.sdk.engine.compile_engine`),
   first with database_mode=SILICON, falling back to HYBRID;
3. evaluates per-op latency and source at representative prefill/decode points
   (`EngineHandle.run_static_per_op`) and reports latency-weighted provenance;
4. reads the AIC parquet grids to state where measured data exists for the tuple's
   per-rank attention / GEMM / MoE shape, and flags extrapolated points;
5. probes mixed prefill+decode pricing (`mixed_step_latency`) and times compile,
   engine load, first query (lazy parquet load) and per-call cost.

`dispatch_kind` is left null: it needs a Rust accessor on the compiled spec
(arch.md §4.2; a separate Rust step fills it).

Run with the durable AISim venv (see README.md):

    AICONFIGURATOR_SYSTEMS_PATH=... AISIM_DATA_OFFLINE=1 \
      .venvs/aisim/bin/python tools/coverage/coverage.py --out data/coverage

Each GPU runs in its own subprocess (bounded RAM); results are merged into
coverage.json and the tables of coverage.md.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import hashlib
import io
import json
import logging
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import candidates as C  # noqa: E402

if str(Path(__file__).resolve().parents[2]) not in sys.path:  # tools.aisim_probe when run as a script
    sys.path.append(str(Path(__file__).resolve().parents[2]))

SOURCE_CATEGORY = {
    "silicon": "silicon",
    "empirical": "empirical",
    "mixed": "mixed",
    "sol": "analytical",
    "estimated": "analytical",
}


# --------------------------------------------------------------------------- helpers


DATA_MODE = os.environ.get("SPOTLAB_COVERAGE_DATA", "pin")  # "pin" (AISim-pinned aisim-data) or "aic"


def systems_path() -> str | None:
    """AIC-repo mode passes the systems directory; pin mode lets AISim resolve its pinned dataset."""
    if DATA_MODE == "pin":
        return None
    sp = os.environ.get("AICONFIGURATOR_SYSTEMS_PATH")
    if not sp:
        sys.exit("AICONFIGURATOR_SYSTEMS_PATH must point at the AIC systems directory (aic mode)")
    return sp


def data_root() -> Path:
    if DATA_MODE == "pin":
        local = os.environ.get("AISIM_OP_LATENCY_LOCAL")
        if not local:
            sys.exit("pin mode needs AISIM_OP_LATENCY_LOCAL=<aisim-data revision root> (see README.md)")
        return Path(local) / "data" / "op-latency"
    return Path(systems_path()) / "data"


_VERSIONS: dict = {}


def backend_version(gpu: str, backend: str) -> str:
    """aic mode: the fixed versions in candidates.BACKENDS; pin mode: AISim's current slot."""
    if DATA_MODE != "pin":
        return C.BACKENDS[backend]
    if (gpu, backend) not in _VERSIONS:
        from aisim_core.sdk.perf_database import get_latest_database_version

        _VERSIONS[(gpu, backend)] = get_latest_database_version(gpu, backend)
    return _VERSIONS[(gpu, backend)]


def model_config(hf_id: str) -> dict:
    import aisim_core

    path = Path(aisim_core.__file__).parent / "model_configs" / (hf_id.replace("/", "--") + "_config.json")
    cfg = json.loads(path.read_text())
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else None
    merged = dict(cfg)
    if text:
        merged.update(text)
    return merged


def arch_info(hf_id: str) -> dict:
    c = model_config(hf_id)
    heads = c.get("num_attention_heads")
    hidden = c.get("hidden_size")
    hd = c.get("head_dim") or (hidden // heads if hidden and heads else None)
    experts = c.get("num_experts") or c.get("n_routed_experts") or c.get("num_local_experts")
    return {
        "architecture": (c.get("architectures") or [None])[0],
        "max_position_embeddings": c.get("max_position_embeddings"),
        "num_layers": c.get("num_hidden_layers"),
        "num_attention_heads": heads,
        "num_key_value_heads": c.get("num_key_value_heads"),
        "head_dim": hd,
        "hidden_size": hidden,
        "num_experts": experts,
        "experts_per_token": c.get("num_experts_per_tok") or c.get("moe_topk"),
        "moe_intermediate_size": c.get("moe_intermediate_size"),
        "kv_lora_rank": c.get("kv_lora_rank"),
        "full_attention_interval": c.get("full_attention_interval"),
        "sliding_window": c.get("sliding_window"),
    }


_SUPPORT = {}


def support_matrix_status(hf_id: str, gpu: str, backend: str, version: str):
    import aisim_core

    if gpu not in _SUPPORT:
        p = Path(aisim_core.__file__).parent / "systems" / "fpe_support_matrix" / f"{gpu}.csv"
        rows = {}
        if p.exists():
            with p.open() as f:
                for r in csv.DictReader(f):
                    rows[(r["HuggingFaceID"], r["Backend"], r["Version"])] = (r["Status"], r.get("Source") or None)
        _SUPPORT[gpu] = rows
    st = _SUPPORT[gpu].get((hf_id, backend, version))
    return {"status": st[0], "source": st[1]} if st else None


# ------------------------------------------------------------------ AIC grid envelope

_TABLES: dict = {}


def _table(gpu, backend, version, rel):
    import pyarrow.parquet as pq

    key = (gpu, backend, version, rel)
    if key not in _TABLES:
        p = data_root() / gpu / rel.format(b=backend, v=version)
        _TABLES[key] = pq.read_table(p).to_pandas() if p.exists() else None
    return _TABLES[key]


def grid_envelope(gpu, backend, version, info, tp, ep) -> dict:
    """Where measured AIC rows exist for this tuple's per-rank shapes."""
    env = {}
    g = _table(gpu, backend, version, "gemm/{b}/{v}/gemm_perf.parquet")
    env["gemm_max_m_tokens"] = int(g.m.max()) if g is not None else None
    if info.get("kv_lora_rank"):  # MLA
        ctx = _table(gpu, backend, version, "mla/{b}/{v}/context_mla_perf.parquet")
        gen = _table(gpu, backend, version, "mla/{b}/{v}/generation_mla_perf.parquet")
        h = max(1, (info["num_attention_heads"] or 1) // tp)
        env["attention_table"] = "mla"
        if ctx is not None:
            sel = ctx[ctx.num_heads == h]
            env["attn_shape_exact"] = bool(len(sel))
            sel = sel if len(sel) else ctx
            env["ctx_attn_max_isl_b1"] = int(sel[sel.batch_size == 1].isl.max()) if (sel.batch_size == 1).any() else None
            env["ctx_attn_max_tokens"] = int((sel.batch_size * sel.isl).max())
        if gen is not None:
            sel = gen[gen.num_heads == h]
            sel = sel if len(sel) else gen
            env["gen_attn_max_kv_by_batch"] = {int(k): int(v) for k, v in sel.groupby("batch_size").step.max().items()}
    else:
        ctx = _table(gpu, backend, version, "attention/{b}/{v}/context_attention_perf.parquet")
        gen = _table(gpu, backend, version, "attention/{b}/{v}/generation_attention_perf.parquet")
        h = max(1, (info["num_attention_heads"] or 1) // tp)
        kv = max(1, (info["num_key_value_heads"] or 1) // tp)
        hd = info["head_dim"]
        env["attention_table"] = "gqa"
        env["attn_rank_shape"] = [h, kv, hd]
        for name, t in (("ctx", ctx), ("gen", gen)):
            if t is None:
                continue
            # Older tables (e.g. A100 vLLM 0.14.0) have no window_size column: no sliding windows.
            full = (t.window_size == 0) if "window_size" in t.columns else True
            sel = t[(t.num_heads == h) & (t.num_key_value_heads == kv) & (t.head_dim == hd) & full]
            env[f"{name}_attn_shape_exact"] = bool(len(sel))
            if not len(sel):
                sel = t[(t.head_dim == hd) & full]
                if not len(sel):
                    sel = t
            if name == "ctx":
                b1 = sel[sel.batch_size == 1]
                env["ctx_attn_max_isl_b1"] = int(b1.isl.max()) if len(b1) else None
                env["ctx_attn_max_tokens"] = int((sel.batch_size * sel.isl).max())
            else:
                env["gen_attn_max_kv_by_batch"] = {
                    int(k): int(v) for k, v in sel.groupby("batch_size").step.max().items()
                }
    if info.get("full_attention_interval"):
        gdn = _table(gpu, backend, version, "linear_attention/{b}/{v}/gdn_perf.parquet")
        if gdn is not None:
            env["gdn_max_seq_len"] = int(gdn.seq_len.max())
    if info.get("num_experts"):
        m = _table(gpu, backend, version, "moe/{b}/{v}/moe_perf.parquet")
        if m is not None:
            moe_tp = tp // ep
            sel = m[
                (m.hidden_size == info["hidden_size"])
                & (m.num_experts == info["num_experts"])
                & (m.topk == info["experts_per_token"])
                & (m.moe_tp_size == moe_tp)
                & (m.moe_ep_size == ep)
            ]
            env["moe_shape_exact"] = bool(len(sel))
            env["moe_max_tokens"] = int((sel if len(sel) else m).num_tokens.max())
            env["moe_dtypes_measured"] = sorted(set((sel if len(sel) else m).moe_dtype))
    return env


def gen_kv_limit(env, batch):
    """Measured max KV length at the smallest measured batch >= `batch`."""
    tab = {int(b): kv for b, kv in (env.get("gen_attn_max_kv_by_batch") or {}).items()}
    bigger = [b for b in tab if b >= batch]
    return tab[min(bigger)] if bigger else None


# --------------------------------------------------------------------------- per tuple


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.msgs = collections.Counter()

    def emit(self, record):
        msg = record.getMessage()
        if "low-fidelity fallback rows" in msg:
            msg = "low-fidelity fallback rows loaded (trtllm MLA/DSA tables)"
        self.msgs[msg[:240]] += 1


def fractions(ops):
    acc = collections.Counter()
    for op in ops:
        acc[SOURCE_CATEGORY.get(op[3], op[3])] += float(op[1])
    tot = sum(acc.values())
    return ({k: round(v / tot, 4) for k, v in sorted(acc.items())} if tot > 0 else {}), tot


def top_non_silicon(ops, total, n=4):
    rows = [(op[0], op[3], float(op[1]) / total) for op in ops if op[3] != "silicon" and total > 0 and op[1] > 0]
    rows.sort(key=lambda r: -r[2])
    return [{"op": a, "source": b, "share": round(c, 4)} for a, b, c in rows[:n]]


def mean_fracs(list_of_dicts):
    acc = collections.Counter()
    for d in list_of_dicts:
        for k, v in d.items():
            acc[k] += v
    n = max(1, len(list_of_dicts))
    return {k: round(v / n, 4) for k, v in sorted(acc.items())}


def probe(eng, env, maxctx, comp) -> dict:
    """Evaluate representative prefill/decode/mixed points on a compiled engine."""
    prefill, decode, errs = [], [], []
    first = True
    for isl in [x for x in C.PREFILL_ISL if x <= maxctx]:
        t0 = time.time()
        try:
            ctx_ops, _ = eng.run_static_per_op(batch_size=1, isl=isl, osl=2)
        except Exception as e:  # noqa: BLE001
            errs.append(f"prefill isl={isl}: {type(e).__name__}: {str(e)[:200]}")
            continue
        if first:
            comp["first_query_s"] = round(time.time() - t0, 3)
            first = False
        fr, tot = fractions(ctx_ops)
        attn = sum(float(o[1]) for o in ctx_ops if ("attention" in o[0] or "mla" in o[0]) and "gdn" not in o[0])
        lim = env.get("ctx_attn_max_isl_b1")
        prefill.append({
            "batch": 1, "isl": isl, "latency_ms": round(tot, 3), "attention_ms": round(attn, 3),
            "fractions": fr, "top_non_silicon": top_non_silicon(ctx_ops, tot),
            "attn_in_grid": (isl <= lim) if lim else None,
            "gemm_in_grid": isl <= (env.get("gemm_max_m_tokens") or 0),
        })
    for b, kvlen in [(b, k) for b, k in C.DECODE_POINTS if k <= maxctx]:
        try:
            _, gen_ops = eng.run_static_per_op(batch_size=b, isl=kvlen, osl=2)
        except Exception as e:  # noqa: BLE001
            errs.append(f"decode b={b} kv={kvlen}: {type(e).__name__}: {str(e)[:200]}")
            continue
        fr, tot = fractions(gen_ops)
        lim = gen_kv_limit(env, b)
        decode.append({
            "batch": b, "context": kvlen, "step_ms": round(tot, 4), "fractions": fr,
            "top_non_silicon": top_non_silicon(gen_ops, tot),
            "attn_in_grid": (kvlen <= lim) if lim else None,
        })
    m = C.MIXED_POINT
    try:
        lat = eng.mixed_step_latency(m["ctx_tokens"], m["gen_tokens"], m["isl"], m["osl"])
        shared, cattn, dattn = eng.mixed_step_breakdown_per_op(m["ctx_tokens"], m["gen_tokens"], m["isl"], m["osl"])
        fr, _ = fractions(list(shared) + list(cattn) + list(dattn))
        n = 50
        t1 = time.time()
        for i in range(n):
            eng.mixed_step_latency(m["ctx_tokens"], m["gen_tokens"] + i, m["isl"], m["osl"])
        t_mixed = (time.time() - t1) / n
        t1 = time.time()
        for i in range(n):
            eng.decode_step_latency(32 + i, 8192, 256)
        t_dec = (time.time() - t1) / n
        mixed = {"supported": True, "point": m, "latency_ms": round(lat, 3), "fractions": fr,
                 "py_call_us_mixed": round(t_mixed * 1e6, 1), "py_call_us_decode": round(t_dec * 1e6, 1)}
    except Exception as e:  # noqa: BLE001
        mixed = {"supported": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
    return {"prefill": prefill, "decode": decode, "errs": errs, "mixed": mixed}


def pp_stage_memory(estimate, kwargs, max_pp) -> dict:
    """PP-stage relaxation of the whole-model memory check (docs/design/pp.md §7 "Feasibility").

    AISim's own memory model at ``pp_size = P`` for P = 1, 2, ... ``max_pp``: the smallest P whose
    per-stage weights leave a KV budget. Informational only: the planner sizes stages with its own
    §4 layout (tools/planner/pp.py), not with these figures."""
    for p in range(1, max_pp + 1):
        diag: dict = {}
        try:
            blocks = estimate(pp_size=p, diagnostics=diag, **kwargs)
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {str(e)[:200]}"
            continue
        mb = diag.get("memory_breakdown", {})
        return {
            "fits": True,
            "aisim_min_pp": p,
            "weights_gib_per_rank": round(mb.get("weights_bytes", 0) / 2**30, 2),
            "kv_tokens_per_replica": int(diag.get("total_kv_size_tokens") or blocks * kwargs["block_size"]),
            "source": "aisim.capacity.estimate_num_gpu_blocks(pp_size=P), whole model split over P",
        }
    return {"fits": False, "scanned_max_pp": max_pp, "last_reason": last}


def evaluate(label, hf_id, family, extra, gpu, backend, tp, ep, pp, worker_types, cap, *, pp_stage=False) -> dict:
    """One coverage key. ``pp_stage=True`` (tools/coverage/pp_coverage.py) compiles the PP1 compute
    spec even when the whole-model memory check fails, records that check instead of gating on it,
    and tags the record PP-only. ``pp_stage=False`` is the legacy path, unchanged."""
    from aisim.capacity import estimate_num_gpu_blocks
    from tools.aisim_probe.compile_spec import runtime_spec_bytes
    from aisim_core.sdk.engine import EngineHandle, compile_engine

    sp = systems_path()
    version = backend_version(gpu, backend)
    info = arch_info(hf_id)
    moe = bool(info.get("num_experts"))
    rec = {
        "label": label,
        "model": hf_id,
        "family": family,
        "gpu": gpu,
        "backend": backend,
        "backend_version": version,
        "precision": extra.get("gemm_quant_mode") or "checkpoint",
        "tp": tp,
        "ep": ep if moe else None,
        "pp": pp,
        "worker_types": worker_types,
        "kv_block_size": C.KV_BLOCK_SIZE[backend],
        "nextn": 0,
        "data_source": DATA_MODE,
        "dispatch_kind": None,
        "model_max_context": info["max_position_embeddings"],
        "arch": info,
        "aisim_support_matrix": support_matrix_status(hf_id, gpu, backend, version),
    }
    cap.msgs.clear()
    # ---- memory
    diag: dict = {}
    t0 = time.time()
    try:
        blocks = estimate_num_gpu_blocks(
            backend_name=backend, system=gpu, model_path=hf_id, tp_size=tp, pp_size=pp,
            block_size=C.KV_BLOCK_SIZE[backend], max_num_batched_tokens=8192, backend_version=version,
            systems_path=sp, diagnostics=diag,
            moe_tp_size=(tp // ep) if moe else None, moe_ep_size=ep if moe else None,
            gemm_dtype=extra.get("gemm_quant_mode"),
        )
        mb = diag.get("memory_breakdown", {})
        kv_tokens = int(diag.get("total_kv_size_tokens") or blocks * C.KV_BLOCK_SIZE[backend])
        rec["memory"] = {
            "fits": True,
            "gpu_capacity_gib": round(diag.get("total_gpu_capacity_bytes", 0) / 2**30, 1),
            "weights_gib_per_rank": round(mb.get("weights_bytes", 0) / 2**30, 2),
            "kv_gib_per_rank": round(diag.get("total_kv_size_bytes", 0) / 2**30, 2),
            "kv_bytes_per_token_per_rank": diag.get("kv_size_per_token_bytes"),
            "kvcache_dtype": diag.get("kvcache_quant_mode"),
            "kv_tokens_per_replica": kv_tokens,
            "fits_one_max_context_request": kv_tokens >= (info["max_position_embeddings"] or 0),
            "fits_agentx_median_main_turn": kv_tokens >= C.AGENTX_MAIN_TURN_MEDIAN,
        }
    except Exception as e:  # noqa: BLE001
        rec["memory"] = {"fits": False, "reason": f"{type(e).__name__}: {str(e)[:300]}"}
    rec["memory"]["estimate_s"] = round(time.time() - t0, 3)
    if pp_stage:
        if pp != 1:
            raise ValueError("pp_stage compiles the PP1 compute spec (pp = 1)")
        # Tag only: the key stays the PP1 tuple's key, so lookups use the legacy key fields.
        rec["coverage_scope"] = "pp_stage"
        rec["pp_only"] = not rec["memory"]["fits"]
        rec["memory"]["gate"] = "relaxed_pp_stage"
        rec["pp_stage_memory"] = pp_stage_memory(estimate_num_gpu_blocks, dict(
            backend_name=backend, system=gpu, model_path=hf_id, tp_size=tp, block_size=C.KV_BLOCK_SIZE[backend],
            max_num_batched_tokens=8192, backend_version=version, systems_path=sp,
            moe_tp_size=(tp // ep) if moe else None, moe_ep_size=ep if moe else None,
            gemm_dtype=extra.get("gemm_quant_mode"),
        ), int(info["num_layers"] or 1))
    elif not rec["memory"]["fits"]:
        rec["compile"] = {"attempted": False}
        return rec
    # ---- compile
    kwargs = dict(tp_size=tp, pp_size=pp, kv_block_size=C.KV_BLOCK_SIZE[backend], systems_path=sp, **extra)
    if moe:
        kwargs.update(moe_tp_size=tp // ep, moe_ep_size=ep)
    if pp > 1:
        kwargs["worker_type"] = worker_types[0]
    env = grid_envelope(gpu, backend, version, info, tp, ep if moe else 1)
    rec["silicon_grid"] = env
    maxctx = info["max_position_embeddings"] or 131072
    attempts = {}
    best = None
    for mode in ("SILICON", "HYBRID"):
        t0 = time.time()
        try:
            spec = compile_engine(hf_id, gpu, backend, version, database_mode=mode, **kwargs)
        except Exception as e:  # noqa: BLE001
            attempts[mode] = {"compile_ok": False, "error": f"{type(e).__name__}: {str(e)[:400]}"}
            continue
        # Digest of the runtime artifact (systems_path cleared, as compile_spec writes it): the
        # planner looks the spec up as <timing-dir>/<probe_sha256_16>.bin. Identical to the raw
        # bytes in pin mode, where no systems_path is set.
        runtime = runtime_spec_bytes(spec)
        comp = {"ok": True, "database_mode": mode, "compile_s": round(time.time() - t0, 3),
                "spec_bytes": len(runtime), "probe_sha256_16": hashlib.sha256(runtime).hexdigest()[:16]}
        t0 = time.time()
        eng = EngineHandle(spec, systems_path=sp)
        comp["engine_load_s"] = round(time.time() - t0, 4)
        res = probe(eng, env, maxctx, comp)
        n_err = len(res["errs"]) + (0 if res["mixed"].get("supported") else 1)
        attempts[mode] = {"compile_ok": True, "query_errors": len(res["errs"]),
                          "first_error": res["errs"][0] if res["errs"] else None}
        if best is None or n_err < best[2]:
            best = (comp, res, n_err)
        if n_err == 0:
            break
    rec["compile_attempts"] = attempts
    if best is None:
        rec["compile"] = {"ok": False}
        rec["usable"] = False
        rec["warnings"] = dict(cap.msgs)
        return rec
    comp, res, n_err = best
    rec["compile"] = comp
    # Preserve the historical filename used to stage the separately compiled runtime spec.
    rec["spec_path"] = f"{comp['probe_sha256_16']}.bin"
    rec["usable"] = n_err == 0
    prefill, decode, errs = res["prefill"], res["decode"], res["errs"]
    rec["prefill_points"] = prefill
    rec["decode_points"] = decode
    if errs:
        rec["point_errors"] = errs
    by = {p["isl"]: p for p in prefill}
    if 16384 in by and 131072 in by and by[16384]["attention_ms"] > 0:
        rec["prefill_attention_ratio_128k_over_16k"] = round(by[131072]["attention_ms"] / by[16384]["attention_ms"], 2)
    rec["mixed"] = res["mixed"]
    # ---- per worker type provenance
    pf = mean_fracs([p["fractions"] for p in prefill if p["attn_in_grid"] is not False]) or mean_fracs(
        [p["fractions"] for p in prefill])
    df = mean_fracs([d["fractions"] for d in decode])
    rec["provenance"] = {
        "prefill": pf,
        "decode": df,
        "aggregated": mean_fracs([pf, df] + ([rec["mixed"]["fractions"]] if rec["mixed"].get("supported") else [])),
        "prefill_all_points_incl_extrapolated": mean_fracs([p["fractions"] for p in prefill]),
    }
    rec["supported_ranges"] = {
        "prefill_context_measured_max": env.get("ctx_attn_max_isl_b1"),
        "prefill_tokens_per_step_measured_max": min(
            x for x in [env.get("ctx_attn_max_tokens"), env.get("gemm_max_m_tokens"), env.get("moe_max_tokens")] if x
        ),
        "decode_kv_measured_max_by_batch": env.get("gen_attn_max_kv_by_batch"),
        "decode_batch_measured_max": max((env.get("gen_attn_max_kv_by_batch") or {0: 0}).keys()),
        "model_max_context": maxctx,
        "beyond_measured": "AISim keeps the tuple's source label (silicon/mixed) when it extrapolates past the "
                           "grid; treat contexts above the measured max as extrapolated",
    }
    rec["warnings"] = dict(cap.msgs)
    return rec


# --------------------------------------------------------------------------- drivers


def candidate_list(gpus, labels):
    out = []
    for label, hf_id, family, extra in C.MODELS:
        if labels and label not in labels:
            continue
        info = arch_info(hf_id)
        moe = bool(info.get("num_experts"))
        for gpu in gpus:
            for backend in C.BACKENDS:
                for tp in C.TPS:
                    eps = sorted({1, tp}) if moe else [1]
                    for ep in eps:
                        if moe and info["num_experts"] % ep:
                            continue
                        out.append((label, hf_id, family, extra, gpu, backend, tp, ep, 1,
                                    ["aggregated", "prefill", "decode"]))
    models = {m[0]: m for m in C.MODELS + C.PP_STAGE_MODELS}
    for x in C.EXTRA + C.PP1_BASELINE:
        if x["gpu"] in gpus and (not labels or x["label"] in labels):
            label, hf_id, family, extra = models[x["label"]]
            out.append((label, hf_id, family, extra, x["gpu"], x["backend"], x["tp"], x["ep"], x["pp"],
                        x["worker_types"]))
    return out


def run_worker(gpu, labels, out_path, extra_eps):
    cap = _Capture()
    logging.getLogger().addHandler(cap)
    logging.getLogger().setLevel(logging.WARNING)
    cands = candidate_list([gpu], labels)
    if extra_eps:
        # intermediate EP values for selected MoE labels
        models = {m[0]: m for m in C.MODELS}
        for label in extra_eps:
            lab, hf_id, family, extra = models[label]
            n = arch_info(hf_id)["num_experts"]
            for backend in C.BACKENDS:
                for tp in C.TPS:
                    for ep in range(2, tp):
                        if tp % ep == 0 and n % ep == 0:
                            cands.append((lab, hf_id, family, extra, gpu, backend, tp, ep, 1,
                                          ["aggregated", "prefill", "decode"]))
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["label"], r["gpu"], r["backend"], r["tp"], r["ep"] or 1, r["pp"]))
    t_start = time.time()
    with out_path.open("a") as f:
        for i, c in enumerate(cands):
            key = (c[0], c[4], c[5], c[6], c[7], c[8])
            if key in done:
                continue
            t0 = time.time()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rec = evaluate(*c, cap=cap)
            rec["eval_wall_s"] = round(time.time() - t0, 2)
            rec["rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            status = "nofit" if not rec["memory"]["fits"] else ("ok" if rec["compile"].get("ok") else "FAIL")
            print(f"[{gpu}] {i + 1}/{len(cands)} {c[0]} {c[5]} tp{c[6]} ep{c[7]} pp{c[8]}: {status} "
                  f"{rec['eval_wall_s']}s rss={rec['rss_mb']}MB", flush=True)
    print(f"[{gpu}] done in {time.time() - t_start:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/coverage")
    ap.add_argument("--gpus", nargs="*", default=list(C.GPUS))
    ap.add_argument("--models", nargs="*", default=None, help="model labels (default: all)")
    ap.add_argument("--extra-ep", nargs="*", default=["qwen3-30b-a3b-fp8", "qwen3-235b-a22b-fp8", "gpt-oss-120b"],
                    help="MoE labels that also get intermediate EP values")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--parallel", type=int, default=2)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"parts-{DATA_MODE}").mkdir(exist_ok=True)
    if args.worker:
        run_worker(args.worker, args.models, out / f"parts-{DATA_MODE}" / f"{args.worker}.jsonl", args.extra_ep)
        return
    procs = []
    pending = list(args.gpus)
    while pending or procs:
        while pending and len(procs) < args.parallel:
            g = pending.pop(0)
            cmd = [sys.executable, __file__, "--out", str(out), "--worker", g, "--extra-ep", *args.extra_ep]
            if args.models:
                cmd += ["--models", *args.models]
            log = open(out / f"parts-{DATA_MODE}" / f"{g}.log", "a")
            procs.append((g, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)))
        time.sleep(2)
        for g, p in list(procs):
            if p.poll() is not None:
                print(f"{g}: exit {p.returncode}", flush=True)
                procs.remove((g, p))


if __name__ == "__main__":
    main()
