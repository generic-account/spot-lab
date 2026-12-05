#!/usr/bin/env python
"""Long-context (>= 512k) model coverage for SpotLab (AgentX workload B; arch.md §12.1, §12.5).

Extends the step-0 coverage report (`coverage.py`) to models whose context window exceeds
262,144 tokens. For each candidate and (gpu, backend, tp, ep) key it

1. sizes memory with AISim's native estimator (`KVCacheEstimator.from_request`) and evaluates
   the model's own per-sequence KV curve (`get_kvcache_rank_bytes_per_sequence`) at 256k / 512k / 1M,
   so windowed / compressed / recurrent state is counted the way AISim's capacity model counts it;
2. compiles the op-level engine (SILICON, then HYBRID) and probes
   - chunked prefill: one 8,192-token chunk at prefixes reaching 8k ... 1M (what an engine with
     chunked prefill actually executes), and the chunked TTFT of one 256k / 512k / 1M request;
   - monolithic prefill (batch 1) at 16k ... 1M, for comparison;
   - decode steps up to (batch 1, 1M) and (batch 4, 256k);
3. checks every probe point against the measured grid of the attention table the family uses
   (GQA `attention`, DeepSeek-V4 `sparse_attention/dsv4_*`, GLM-5.3 `glm53_attention`,
   MiniMax-M3 `msa`, linear `gdn`/`kda`), because AISim keeps a `silicon` source label when it
   extrapolates past the grid. `measured_frac` = latency share whose source is silicon AND whose
   table point is inside the grid;
4. compares AISim's KV bytes with the IL ModelSpec TOML (Python port of `src/config/model.rs`
   kv_content/kv_window/per_sequence_state) when one is given.

Usage (pin-mode env as in README.md):

    .venvs/aisim/bin/python tools/coverage/long_context.py --out data/coverage [--models dsv4-flash-fp8 ...]

Writes `<out>/parts-long/<label>.jsonl` (resumable) and `<out>/long_context.json`.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import io
import json
import logging
import os
import resource
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import candidates as C  # noqa: E402

REPO = HERE.parent.parent
if not __package__:
    sys.path.insert(0, str(REPO))
from tools.coverage.records import SCHEMA, coverage_entry

K = 1024
CHUNK = 8192
CHUNK_ENDS = [8 * K, 64 * K, 128 * K, 256 * K, 512 * K, 1024 * K]
TTFT_LENGTHS = [256 * K, 512 * K, 1024 * K]
MONO_ISL = [16 * K, 128 * K, 256 * K, 512 * K, 1024 * K]
DECODE_POINTS = [(1, 64 * K), (1, 256 * K), (1, 512 * K), (1, 1024 * K), (2, 256 * K), (4, 256 * K),
                 (8, 128 * K), (32, 32 * K)]
BUCKETS = [(1, 16 * K), (16 * K + 1, 64 * K), (64 * K + 1, 128 * K), (128 * K + 1, 256 * K),
           (256 * K + 1, 512 * K), (512 * K + 1, 1024 * K)]
AGENTX_MAIN_MEDIAN = C.AGENTX_MAIN_TURN_MEDIAN

# (label, hf_id, attention family, max context, context source, compile extra, memory extra,
#  [(gpu, tp, eps)], backends, IL TOML (repo-relative) or None, role)
CANDIDATES = [
    dict(
        label="dsv4-flash-fp8", hf="sgl-project/DeepSeek-V4-Flash-FP8", family="dsv4",
        max_context=1_048_576,
        context_source="native: HF config max_position_embeddings 1048576 (YaRN factor 16 over 65536 "
                       "is part of the released model); DeepSeek-V4 release / vLLM recipe serve 1M",
        extra={}, mem_extra={}, il_toml="spotlab/configs/models/deepseek-v4-flash-fp8.toml",
        keys=[("h100_sxm", 8, [1, 8]), ("h200_sxm", 4, [1, 4]), ("h200_sxm", 8, [1, 8]),
              ("rtx_pro_6000_server", 4, [4]), ("rtx_pro_6000_server", 8, [8]), ("b200_sxm", 4, [4])],
        backends=["vllm", "sglang", "trtllm"], role="primary",
    ),
    dict(
        label="glm-5.3-flash", hf="zai-org/GLM-5.3-Flash", family="glm53",
        max_context=1_048_576,
        context_source="native: HF config max_position_embeddings 1048576; Z.ai docs list 1M context",
        # The pinned glm53 module tables are measured with a bf16 KV cache only, and SILICON refuses the
        # shared (older-version) allreduce layer for this model.
        extra={"shared_layer": False, "kvcache_quant_mode": "bfloat16"},
        mem_extra={"kv_cache_dtype": "bfloat16"}, il_toml="catalog/models/glm-5.3-flash.toml",
        keys=[("h100_sxm", 8, [1, 8]), ("h200_sxm", 4, [1, 4]), ("h200_sxm", 8, [1, 8]),
              ("rtx_pro_6000_server", 4, [4]), ("rtx_pro_6000_server", 8, [8])],
        backends=["vllm", "sglang"], role="fallback",
    ),
    dict(
        label="qwen3.5-27b-yarn1m", hf="Qwen/Qwen3.5-27B", family="gqa+gdn",
        max_context=1_010_000,
        context_source="vendor-documented YaRN: model card 'native 262,144, extensible up to 1,010,000' "
                       "(rope_parameters rope_type=yarn, factor 4.0, original 262144). Not native",
        extra={}, mem_extra={}, il_toml="spotlab/configs/models/qwen3.5-27b-1m.toml",
        keys=[("h100_sxm", 1, [1]), ("h100_sxm", 2, [1]), ("h100_sxm", 4, [1]), ("h200_sxm", 1, [1]),
              ("h200_sxm", 2, [1]), ("rtx_pro_6000_server", 1, [1]), ("rtx_pro_6000_server", 2, [1])],
        backends=["vllm", "sglang", "trtllm"], role="dense alternative",
    ),
    # ---- screened out (recorded for the report)
    dict(
        label="llama4-scout", hf="meta-llama/Llama-4-Scout-17B-16E-Instruct", family="gqa",
        max_context=10_485_760, context_source="native: HF config 10485760 (Meta model card: 10M)",
        extra={}, mem_extra={}, il_toml=None,
        keys=[("h100_sxm", 4, [1]), ("h100_sxm", 8, [1]), ("h200_sxm", 4, [1])],
        backends=["vllm"], role="screened",
    ),
    dict(
        label="minimax-m3", hf="MiniMaxAI/MiniMax-M3", family="msa",
        max_context=1_048_576, context_source="native: HF config 1048576",
        extra={"kvcache_quant_mode": "fp8"}, mem_extra={"kv_cache_dtype": "fp8"}, il_toml=None,
        keys=[("h200_sxm", 8, [8]), ("h100_sxm", 8, [8])],
        backends=["vllm"], role="screened",
    ),
    dict(
        label="kimi-k3", hf="moonshotai/Kimi-K3", family="kda+mla",
        max_context=1_048_576, context_source="native: HF config 1048576",
        extra={}, mem_extra={}, il_toml="catalog/models/kimi-k3.toml",
        keys=[("h200_sxm", 8, [8])], backends=["vllm"], role="screened",
    ),
]

RECOMMENDATION = {
    "primary": {"label": "dsv4-flash-fp8", "tuples": [
        "h100_sxm vllm TP8 EP1 (p5.48xlarge, 1 replica/instance)",
        "h200_sxm vllm TP4 EP1 (p5e/p5en.48xlarge, 2 replicas/instance)"],
        "why": "native 1M; DSV4 attention modules measured to prefix 524,288 (8k chunks, batch 1) and decode KV "
               "1,048,575 (batch 1); prefill 98-100% silicon; 8-16 concurrent 1M requests per replica; IL TOML "
               "maps the SWA+CSA+HCA layout directly"},
    "fallback": {"label": "glm-5.3-flash", "tuples": [
        "h100_sxm vllm TP8 (SILICON)", "h200_sxm vllm TP4 (SILICON)"],
        "why": "native 1M; glm53 module measured to prefix 1,032,192 (8k chunks) and decode 1,048,575; but only "
               "vLLM at exactly H100 TP8 / H200 TP4 with bf16 KV is SILICON, and 40-60% of latency is 'mixed' "
               "(MoE); IL TOML already in catalog"},
    "dense_alternative": {"label": "qwen3.5-27b-yarn1m", "tuples": ["h200_sxm vllm TP2", "h100_sxm vllm TP4"],
                          "why": "YaRN 1,010,000 is vendor-documented; architecture identical to the 262k "
                                 "tuple already in use; but GQA attention is measured only to 16k prefill / "
                                 "131k decode, so >256k timing is mostly extrapolated"},
}

VALIDATION = [
    {"model": "DeepSeek-V4 (Flash, H200 TP4 per Fig. 1 setup)", "metric": "decode tok/s vs context, SGLang",
     "value": "H200 266 -> 240 tok/s from 4K to ~900K context (<10% drop); B200 199 -> 180",
     "conditions": "single batch, 1000/TPOT; EAGLE MTP (accept ~2.5) likely on, so absolute TPOT not comparable",
     "url": "https://lmsys.org/blog/2026-04-25-deepseek-v4/", "use": "context-sensitivity of decode: AISim H200 "
     "sglang TP4 b1 6.78 ms @64k -> 7.32 ms @1M (+8%)"},
    {"model": "DeepSeek-V4-Flash", "metric": "KV size at 1M", "value": "10% of DeepSeek-V3.2's KV cache at 1M",
     "url": "https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4-Flash?variant=fp8",
     "use": "V3.2 fp8_ds_mla ~ (656 + 132 indexer) B x 61 layers = 48 KB/token -> ~4.8 KB/token; IL 3,786, AISim 3,104"},
    {"model": "DeepSeek-V4-Flash", "metric": "deployment feasibility",
     "value": "vLLM recipe 8x H200 TP8+EP, fp8 KV, block 256, 1M; NVIDIA Dynamo recipe 4x H200 DP4+EP at 1,048,576",
     "url": "https://docs.nvidia.com/dynamo/dev/recipes/deepseek-v4-flash", "use": "memory fit only (no timings published)"},
    {"model": "GLM-5.3-Flash", "metric": "context / KV", "value": "1M context; KV 4.44x and attention compute 3.01x "
     "smaller than GLM-5.3", "url": "https://docs.z.ai/guides/llm/glm-5.3-flash", "use": "context source"},
    {"model": "Qwen3.5-27B", "metric": "context", "value": "native 262,144, extensible to 1,010,000 with YaRN",
     "url": "https://huggingface.co/Qwen/Qwen3.5-27B", "use": "context source (no long-context timings found)"},
]

SOURCE_CATEGORY = {"silicon": "silicon", "empirical": "empirical", "mixed": "mixed",
                   "sol": "analytical", "estimated": "analytical"}


# ------------------------------------------------------------------------------- data grid

def data_root() -> Path:
    local = os.environ.get("AISIM_OP_LATENCY_LOCAL")
    if not local:
        sys.exit("needs AISIM_OP_LATENCY_LOCAL (pin mode, see README.md)")
    return Path(local) / "data" / "op-latency"


_T: dict = {}


def table(gpu, rel):
    import pyarrow.parquet as pq

    p = data_root() / gpu / rel
    if p not in _T:
        _T[p] = pq.read_table(p).to_pandas() if p.exists() else None
    return _T[p]


def latest_version_with(gpu, sub, backend, fname, want):
    """`want` if that version has the table, else the newest version directory that has it."""
    base = data_root() / gpu / sub / backend
    if (base / want / fname).exists():
        return want
    have = sorted(d.name for d in base.iterdir() if (d / fname).exists()) if base.exists() else []
    return have[-1] if have else None


class Grid:
    """Measured envelope of the family's attention tables for one (gpu, backend, version, tp)."""

    def __init__(self, gpu, backend, version, family, cfg, tp):
        self.desc = {}
        self.ctx = None  # list of (batch, isl_max_or_x, prefix_max) rows
        self.gen = None  # {batch: max kv}
        self.linear_seq_max = None
        self.gemm_max_m = None
        g = table(gpu, f"gemm/{backend}/{version}/gemm_perf.parquet")
        self.gemm_max_m = int(g.m.max()) if g is not None else None
        heads = cfg.get("num_attention_heads") or 1
        h = max(1, heads // tp)
        if family == "dsv4":
            self._step_tables(gpu, backend, version, "sparse_attention", "dsv4_csa", h, cfg)
        elif family == "msa":
            self._step_tables(gpu, backend, version, "msa", "msa", h, cfg)
        elif family == "glm53":
            v = latest_version_with(gpu, "glm53_attention", backend, "glm53_attention_module_perf.parquet", version)
            t = table(gpu, f"glm53_attention/{backend}/{v}/glm53_attention_module_perf.parquet") if v else None
            if t is not None:
                geo = t.geometry.map(json.loads)
                sel = t[geo.map(lambda d: d.get("num_heads") == h)]
                isctx = sel.geometry.map(lambda s: json.loads(s).get("is_context"))
                c, d = sel[isctx == True], sel[isctx == False]  # noqa: E712
                self.ctx = [(int(b), int(x), int(p)) for b, x, p in zip(c.batch_size, c.x, c.prefix)]
                self.gen = {int(b): int(m) for b, m in d.groupby("batch_size").x.max().items()}
                self.desc = {"table": f"glm53_attention/{backend}/{v}", "rank_heads": h, "rows": len(sel)}
            kv = latest_version_with(gpu, "kda", backend, "kda_perf.parquet", version)
            t = table(gpu, f"kda/{backend}/{kv}/kda_perf.parquet") if kv else None
            if t is not None:
                self.linear_seq_max = int(t.seq_len.max())
        if family.startswith("gqa"):
            hd = cfg.get("head_dim") or cfg["hidden_size"] // heads
            kvh = max(1, (cfg.get("num_key_value_heads") or 1) // tp)
            ctx = table(gpu, f"attention/{backend}/{version}/context_attention_perf.parquet")
            gen = table(gpu, f"attention/{backend}/{version}/generation_attention_perf.parquet")
            exact = {}
            for name, t in (("ctx", ctx), ("gen", gen)):
                if t is None:
                    continue
                sel = t[(t.num_heads == h) & (t.num_key_value_heads == kvh) & (t.head_dim == hd) & (t.window_size == 0)]
                exact[name] = bool(len(sel))
                if not len(sel):
                    sel = t[(t.head_dim == hd) & (t.window_size == 0)]
                if name == "ctx":
                    step = sel.step if "step" in sel else 0
                    self.ctx = [(int(b), int(i), int(s)) for b, i, s in zip(sel.batch_size, sel.isl, step)]
                else:
                    self.gen = {int(b): int(m) for b, m in sel.groupby("batch_size").step.max().items()}
            self.desc = {"table": f"attention/{backend}/{version}", "rank_shape": [h, kvh, hd], "shape_exact": exact}
            if "gdn" in family:
                gt = table(gpu, f"linear_attention/{backend}/{version}/gdn_perf.parquet")
                if gt is not None:
                    self.linear_seq_max = int(gt.seq_len.max())

    def _step_tables(self, gpu, backend, version, sub, prefix, h, cfg):
        v = latest_version_with(gpu, sub, backend, f"{prefix}_context_module_perf.parquet", version)
        if not v:
            self.desc = {"table": None}
            return
        c = table(gpu, f"{sub}/{backend}/{v}/{prefix}_context_module_perf.parquet")
        d = table(gpu, f"{sub}/{backend}/{v}/{prefix}_generation_module_perf.parquet")
        if "model" in c:
            c = c[c.model.str.contains(cfg["_hf_short"], regex=False)] if c.model.str.contains(
                cfg["_hf_short"], regex=False).any() else c
            d = d[d.model.str.contains(cfg["_hf_short"], regex=False)] if d is not None and d.model.str.contains(
                cfg["_hf_short"], regex=False).any() else d
        cs = c[c.num_heads == h] if (c.num_heads == h).any() else c
        self.ctx = [(int(b), int(i), int(s)) for b, i, s in zip(cs.batch_size, cs.isl, cs.step)]
        if d is not None:
            ds = d[d.num_heads == h] if (d.num_heads == h).any() else d
            self.gen = {int(b): int(m) for b, m in ds.groupby("batch_size").step.max().items()}
        self.desc = {"table": f"{sub}/{backend}/{v}/{prefix}_*", "rank_heads": h, "heads_exact": bool((c.num_heads == h).any())}

    def ctx_ok(self, batch, isl, prefix):
        if not self.ctx:
            return None
        return any(b == batch and i >= isl and p >= prefix - 1 for b, i, p in self.ctx) or (
            prefix == 0 and any(b == batch and i >= isl for b, i, p in self.ctx))

    def gen_ok(self, batch, kv):
        if not self.gen:
            return None
        bigger = [b for b in self.gen if b >= batch]
        return bool(bigger) and self.gen[min(bigger)] >= kv - 1  # tables stop at 2^k - 1

    def envelope(self):
        out = dict(self.desc)
        if self.ctx:
            b1 = [(i, p) for b, i, p in self.ctx if b == 1]
            out["ctx_b1_max_chunk"] = max(i for i, _ in b1) if b1 else None
            out["ctx_b1_max_prefix_at_chunk_8192"] = max((p for i, p in b1 if i >= CHUNK), default=None)
            out["ctx_b1_max_isl_no_prefix"] = max((i for i, p in b1), default=None)
        out["gen_max_kv_by_batch"] = self.gen
        out["linear_seq_len_max"] = self.linear_seq_max
        out["gemm_max_m"] = self.gemm_max_m
        return out


# ------------------------------------------------------------------------------- helpers

def is_attention(name):
    n = name.lower()
    return ("attention" in n or n.startswith("attn") or "mla" in n or "msa" in n) and not any(
        k in n for k in ("norm", "gemm", "proj", "qkv"))


def is_linear(name):
    n = name.lower()
    return any(k in n for k in ("gdn_scan", "gdn_conv", "kda", "linear_attn", "mamba")) and "gemm" not in n


def is_tokenwise(name):
    n = name.lower()
    return any(k in n for k in ("gemm", "moe", "mlp", "ffn", "dispatch", "allreduce", "mhc"))


def summarize(ops, attn_ok, lin_ok, tok_ok):
    acc = collections.Counter()
    measured = 0.0
    attn = 0.0
    for o in ops:
        name, lat, src = o[0], float(o[1]), o[3]
        cat = SOURCE_CATEGORY.get(src, src)
        acc[cat] += lat
        if is_attention(name):
            attn += lat
            ok = attn_ok
        elif is_linear(name):
            ok = lin_ok
        elif is_tokenwise(name):
            ok = tok_ok
        else:
            ok = True
        if cat == "silicon" and ok is not False:
            measured += lat
    tot = sum(acc.values())
    if tot <= 0:
        return {"latency_ms": 0.0}
    return {"latency_ms": round(tot, 3), "attention_ms": round(attn, 3),
            "fractions": {k: round(v / tot, 4) for k, v in sorted(acc.items())},
            "measured_frac": round(measured / tot, 4)}


def bucket_of(ctx):
    for lo, hi in BUCKETS:
        if lo <= ctx <= hi:
            return f"{lo}-{hi}"
    return f">{BUCKETS[-1][1]}"


def il_kv(toml_rel, L):
    """Python port of IL ModelSpec kv_content_bytes / kv_window_bytes / per_sequence_state_bytes
    (src/config/model.rs) for a whole (unsharded) model at context L."""
    spec = tomllib.loads((REPO / toml_rel).read_text())
    pv = {"bf16": 2, "fp16": 2, "fp8": 1, "fp4": 0.5, "fp32": 4, "int8": 1}
    content = window = state = 0.0
    for l in spec["layers"]:
        n = l["count"]
        if l["kind"] == "linear":
            state += n * l["state_bytes"]
            continue
        if l["kind"] == "attention":
            per = (1 if l.get("kv_shared") else 2) * l["kv_heads"] * l["head_dim"] * pv[l["kv_precision"]]
        else:
            per = (l["latent_dim"] + l.get("rope_dim", 0)) * pv[l["kv_precision"]]
        w = l.get("window", 0)
        h = l.get("history")
        if h:
            content += n * per * L / h["compress_ratio"]
            ix = h.get("indexer")
            if ix:
                content += n * L / h["compress_ratio"] * ix["head_dim"] * pv[ix["kv_precision"]]
        elif not w:
            content += n * per * L
        if w:
            window += n * per * min(L, w)
    return {"content_bytes": int(content), "window_bytes": int(window), "state_bytes": int(state),
            "total_bytes": int(content + window + state), "max_seq_len": spec["max_seq_len"]}


def hf_config(hf):
    import aisim_core

    p = Path(aisim_core.__file__).parent / "model_configs" / (hf.replace("/", "--") + "_config.json")
    c = json.loads(p.read_text())
    m = dict(c)
    if isinstance(c.get("text_config"), dict):
        m.update(c["text_config"])
    m["_hf_short"] = hf
    return m


# ------------------------------------------------------------------------------- evaluate

def memory(cand, gpu, backend, version, tp, ep, moe):
    from aisim.capacity import _quant_mode_name, estimate_num_gpu_blocks
    from aisim_core.sdk.memory.kv_cache import KVCacheEstimator

    bs = C.KV_BLOCK_SIZE[backend]
    kvd = cand["mem_extra"].get("kv_cache_dtype")
    gq = cand["extra"].get("gemm_quant_mode")
    mkw = dict(moe_tp_size=tp // ep, moe_ep_size=ep) if moe else {}
    diag: dict = {}
    out = {}
    try:
        estimate_num_gpu_blocks(backend_name=backend, system=gpu, model_path=cand["hf"], tp_size=tp, pp_size=1,
                                block_size=bs, max_num_batched_tokens=CHUNK, backend_version=version,
                                systems_path=None, diagnostics=diag, gemm_dtype=gq, kv_cache_dtype=kvd, **mkw)
    except Exception as e:  # noqa: BLE001
        return {"fits": False, "reason": f"{type(e).__name__}: {str(e)[:300]}"}
    mb = diag.get("memory_breakdown", {})
    kv_tokens = int(diag.get("total_kv_size_tokens") or 0)
    out.update(fits=True, gpu_capacity_gib=round(diag.get("total_gpu_capacity_bytes", 0) / 2**30, 1),
               weights_gib_per_rank=round(mb.get("weights_bytes", 0) / 2**30, 2),
               kv_budget_gib_per_rank=round(diag.get("total_kv_size_bytes", 0) / 2**30, 2),
               kv_bytes_per_token_slope_at_1=diag.get("kv_size_per_token_bytes"),
               kvcache_dtype=diag.get("kvcache_quant_mode"),
               kv_tokens_per_replica=kv_tokens)
    # the model's own per-sequence KV curve
    try:
        est = KVCacheEstimator.from_request(
            cand["hf"], gpu, backend, version, max_num_tokens=CHUNK, max_batch_size=256, tp_size=tp, **mkw,
            gemm_quant_mode=_quant_mode_name("gemm", gq), kvcache_quant_mode=_quant_mode_name("kvcache", kvd))
        fn = est.breakdown["tokens_from_kv_bytes"]
        model = next(c.cell_contents for c in fn.__closure__ if hasattr(c.cell_contents, "get_kvcache_bytes_per_sequence"))
        per_seq = getattr(model, "get_kvcache_rank_bytes_per_sequence", model.get_kvcache_bytes_per_sequence)
        budget = diag.get("total_kv_size_bytes", 0)
        curve = {}
        for L in (AGENTX_MAIN_MEDIAN, 256 * K, 512 * K, 1024 * K):
            b = float(per_seq(L))
            curve[str(L)] = {"rank_bytes": int(b), "requests_per_replica": int(budget // b) if b > 0 else None}
        out["aisim_kv_curve_per_rank"] = curve
        out["aisim_kv_bytes_per_token_per_rank_asymptotic"] = round((per_seq(1024 * K) - per_seq(512 * K)) / (512 * K), 1)
        out["aisim_fixed_bytes_per_seq_per_rank"] = int(per_seq(1024 * K) - 2 * (per_seq(1024 * K) - per_seq(512 * K)))
    except Exception as e:  # noqa: BLE001
        out["aisim_kv_curve_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    out["fits_one_1m_request"] = (out.get("aisim_kv_curve_per_rank", {}).get(str(1024 * K), {}).get(
        "requests_per_replica") or 0) >= 1
    out["fits_one_max_context_request"] = out["fits_one_1m_request"] if cand["max_context"] >= 1024 * K else None
    return out


def probe(eng, grid):
    res = {"chunked_prefill": [], "monolithic_prefill": [], "decode": [], "ttft_chunked": [], "errors": []}
    for end in CHUNK_ENDS:
        pre = end - CHUNK
        try:
            ctx, _ = eng.run_static_per_op(batch_size=1, isl=end, osl=2, prefix=pre)  # isl includes prefix
        except Exception as e:  # noqa: BLE001
            res["errors"].append(f"chunk prefix={pre}: {type(e).__name__}: {str(e)[:200]}")
            continue
        a_ok = grid.ctx_ok(1, CHUNK, pre)
        lin_ok = None if grid.linear_seq_max is None else CHUNK <= grid.linear_seq_max
        tok_ok = None if grid.gemm_max_m is None else CHUNK <= grid.gemm_max_m
        res["chunked_prefill"].append({"context_end": end, "chunk": CHUNK, "prefix": pre, "attn_in_grid": a_ok,
                                       **summarize(ctx, a_ok, lin_ok, tok_ok)})
    for L in TTFT_LENGTHS:
        try:
            t = sum(eng.predict_prefill_latency(1, min(p + CHUNK, L), p) for p in range(0, L, CHUNK))
            res["ttft_chunked"].append({"input": L, "chunk": CHUNK, "ttft_s": round(t / 1000, 3)})
        except Exception as e:  # noqa: BLE001
            res["errors"].append(f"ttft L={L}: {type(e).__name__}: {str(e)[:200]}")
    for L in MONO_ISL:
        try:
            ctx, _ = eng.run_static_per_op(batch_size=1, isl=L, osl=2)
        except Exception as e:  # noqa: BLE001
            res["errors"].append(f"mono isl={L}: {type(e).__name__}: {str(e)[:200]}")
            continue
        a_ok = grid.ctx_ok(1, L, 0)
        lin_ok = None if grid.linear_seq_max is None else L <= grid.linear_seq_max
        tok_ok = None if grid.gemm_max_m is None else L <= grid.gemm_max_m
        res["monolithic_prefill"].append({"isl": L, "attn_in_grid": a_ok, **summarize(ctx, a_ok, lin_ok, tok_ok)})
    for b, kv in DECODE_POINTS:
        try:
            _, gen = eng.run_static_per_op(batch_size=b, isl=kv, osl=2)
        except Exception as e:  # noqa: BLE001
            res["errors"].append(f"decode b={b} kv={kv}: {type(e).__name__}: {str(e)[:200]}")
            continue
        a_ok = grid.gen_ok(b, kv)
        res["decode"].append({"batch": b, "context": kv, "attn_in_grid": a_ok, **summarize(gen, a_ok, True, True)})
    m = C.MIXED_POINT
    try:
        res["mixed_ms"] = round(eng.mixed_step_latency(m["ctx_tokens"], m["gen_tokens"], m["isl"], m["osl"]), 3)
    except Exception as e:  # noqa: BLE001
        res["errors"].append(f"mixed: {type(e).__name__}: {str(e)[:200]}")
    return res


def provenance_by_bucket(res):
    """timing.coverage.v2-style buckets: chunked prefill (by context end) and decode (by context)."""
    out = []
    for phase, pts, key in (("prefill_chunked", res["chunked_prefill"], "context_end"), ("decode", res["decode"], "context")):
        by = collections.defaultdict(list)
        for p in pts:
            if "fractions" in p:
                by[bucket_of(p[key])].append(p)
        for bk, ps in by.items():
            lo, hi = bk.split("-") if "-" in bk else (bk, bk)
            out.append({"phase": phase, "context": [int(lo), int(hi)] if "-" in bk else bk,
                        "batch": sorted({p.get("batch", 1) for p in ps}),
                        "silicon_frac": round(sum(p["fractions"].get("silicon", 0) for p in ps) / len(ps), 4),
                        "measured_frac": round(sum(p["measured_frac"] for p in ps) / len(ps), 4),
                        "analytical_frac": round(sum(p["fractions"].get("analytical", 0) for p in ps) / len(ps), 4),
                        "attn_in_grid": [p["attn_in_grid"] for p in ps]})
    return out


def evaluate(cand, gpu, backend, tp, ep):
    from aisim_core.sdk.engine import EngineHandle, compile_engine
    from aisim_core.sdk.perf_database import get_latest_database_version

    cfg = hf_config(cand["hf"])
    moe = bool(cfg.get("n_routed_experts") or cfg.get("num_experts") or cfg.get("num_local_experts"))
    version = get_latest_database_version(gpu, backend)
    rec = {"label": cand["label"], "model": cand["hf"], "gpu": gpu, "backend": backend, "backend_version": version,
           "tp": tp, "ep": ep if moe else None, "pp": 1, "kv_block_size": C.KV_BLOCK_SIZE[backend],
           "compile_extra": {k: v for k, v in cand["extra"].items()}, "model_max_context": cand["max_context"]}
    rec["memory"] = memory(cand, gpu, backend, version, tp, ep, moe)
    if not rec["memory"]["fits"]:
        rec["usable"] = False
        return rec
    grid = Grid(gpu, backend, version, cand["family"], cfg, tp)
    rec["silicon_grid"] = grid.envelope()
    kw = dict(tp_size=tp, pp_size=1, kv_block_size=C.KV_BLOCK_SIZE[backend], systems_path=None, **cand["extra"])
    if moe:
        kw.update(moe_tp_size=tp // ep, moe_ep_size=ep)
    best = None
    attempts = {}
    for mode in ("SILICON", "HYBRID"):
        try:
            spec = compile_engine(cand["hf"], gpu, backend, version, database_mode=mode, **kw)
            eng = EngineHandle(spec, systems_path=None)
        except Exception as e:  # noqa: BLE001
            attempts[mode] = f"{type(e).__name__}: {str(e)[:300]}"
            continue
        res = probe(eng, grid)
        attempts[mode] = f"ok, {len(res['errors'])} query errors"
        if best is None or len(res["errors"]) < len(best[1]["errors"]):
            best = (mode, res)
        if not res["errors"]:
            break
    rec["compile_attempts"] = attempts
    if best is None:
        rec["usable"] = False
        return rec
    rec["database_mode"], res = best
    rec["usable"] = not res["errors"]
    rec.update(res)
    rec["provenance_by_context"] = provenance_by_bucket(res)
    return rec


def il_section(cand):
    if not cand["il_toml"] or not (REPO / cand["il_toml"]).exists():
        return None
    out = {"toml": cand["il_toml"]}
    for L in (AGENTX_MAIN_MEDIAN, 256 * K, 512 * K, 1024 * K):
        out[str(L)] = il_kv(cand["il_toml"], L)
    d = il_kv(cand["il_toml"], 1024 * K)["content_bytes"] - il_kv(cand["il_toml"], 512 * K)["content_bytes"]
    out["content_bytes_per_token"] = round(d / (512 * K), 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/coverage")
    ap.add_argument("--models", nargs="*")
    args = ap.parse_args()
    out = Path(args.out)
    parts = out / "parts-long"
    parts.mkdir(parents=True, exist_ok=True)
    logging.getLogger().setLevel(logging.ERROR)
    for cand in CANDIDATES:
        if args.models and cand["label"] not in args.models:
            continue
        path = parts / f"{cand['label']}.jsonl"
        done = set()
        if path.exists():
            for line in path.read_text().splitlines():
                r = json.loads(line)
                done.add((r["gpu"], r["backend"], r["tp"], r["ep"] or 1))
        with path.open("a") as f:
            for gpu, tp, eps in cand["keys"]:
                for backend in cand["backends"]:
                    for ep in eps:
                        if (gpu, backend, tp, ep) in done:
                            continue
                        t0 = time.time()
                        with contextlib.redirect_stdout(io.StringIO()):
                            rec = evaluate(cand, gpu, backend, tp, ep)
                        rec["eval_wall_s"] = round(time.time() - t0, 2)
                        rec["rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
                        f.write(json.dumps(rec) + "\n")
                        f.flush()
                        print(f"{cand['label']} {gpu} {backend} tp{tp} ep{ep}: "
                              f"{'nofit' if not rec['memory']['fits'] else ('ok' if rec['usable'] else 'FAIL')} "
                              f"{rec['eval_wall_s']}s rss={rec['rss_mb']}MB", flush=True)
    # merge
    import aisim

    result = {"schema": SCHEMA, "aisim_version": getattr(aisim, "__version__", None),
              "aisim_commit": "8d4c500a", "data_pin": "ai-dynamo/aisim-data@c231f32bf3510fcd1addfe613d14619a79a4c24e",
              "probe": {"chunk": CHUNK, "chunk_context_ends": CHUNK_ENDS, "monolithic_isl": MONO_ISL,
                        "decode_points": DECODE_POINTS, "ttft_lengths": TTFT_LENGTHS},
              "measured_frac_definition": "latency share with source 'silicon' whose op lies inside the measured "
                                          "table grid (attention/linear by family table, GEMM/MoE by m <= gemm max)",
              "recommendation": RECOMMENDATION, "validation_points": VALIDATION,
              "agentx_at_1m": {"workload": "data/workloads/agentx/agentx_mc1048576_trunc_split1800_allmodels.jsonl.zst",
                               "requests_kept_frac": 1.0, "max_input": 989824, "max_input_plus_output": 996579,
                               "input_p50_p90_p99": [142016, 549504, 863488],
                               "over_262144": {"requests": 0.3019, "tokens": 0.6717},
                               "over_524288": {"requests": 0.1122, "tokens": 0.3495},
                               "over_786432": {"requests": 0.024, "tokens": 0.0938}},
              "candidates": [], "entries": []}
    for cand in CANDIDATES:
        path = parts / f"{cand['label']}.jsonl"
        recs = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        result["candidates"].append({
            "label": cand["label"], "model": cand["hf"], "family": cand["family"], "role": cand["role"],
            "max_context": cand["max_context"], "context_source": cand["context_source"],
            "compile_extra": cand["extra"], "il": il_section(cand)})
        result["entries"].extend(coverage_entry(row, long_context=True) for row in recs)
    (out / "long_context.json").write_text(json.dumps(result, indent=1))
    print("wrote", out / "long_context.json")


if __name__ == "__main__":
    main()
