#!/usr/bin/env python3
"""Independent validation (arch.md §9, "2–3 published benchmark points per kept
tuple"): SpotLab failure-free (IL + AisimPricer, vLLM ``full_sequence``
admission) and AISim native replay vs published throughput/latency points.

    python -I tools/validation/bench/bench.py prepare  [IDS...]   # specs, KV, workloads, configs
    python -I tools/validation/bench/bench.py run      [IDS...]   # both simulators (pool of 3)
    python -I tools/validation/bench/bench.py collect             # results.json + table

Scenarios are in ``points.json`` (next to this file). Each scenario is one
synthetic workload with fixed ISL/OSL and one of three load shapes:

- ``closed``  ``{concurrency C, n N}``: a closed loop of C clients, N requests in
  total (``vllm bench serve --max-concurrency C --num-prompts N``). SpotLab side:
  ``workload.session.v2`` with C sessions of chained zero-gap turns, run by
  ``spotlab-run`` in ``mode = "failure_free"`` (bit-identical to ``spotlab-run --mode ff``,
  arch.md rev 4.6). AISim side: ``traffic.source.type = synthetic`` with
  ``load.type = concurrency``.
- ``offline`` ``{n N}``: N requests all arriving at t = 0 (MLPerf Offline,
  trtllm-bench). ``workload.request.v2`` -> ``spotlab-run --mode ff``; the same Mooncake trace
  -> AISim.
- ``poisson`` ``{rate, n, seed}``: open-loop Poisson arrivals at ``rate`` req/s
  (MLPerf Server). Same files as offline.

Every request has unique prompt blocks (no prefix reuse), as in random-token
benchmarks. Outputs: ``data/validation/benchmarks/runs/<id>/`` and
``data/validation/benchmarks/results.json``.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paths import data_root, repo_root  # noqa: E402

REPO = repo_root()
HERE = Path(__file__).resolve().parent
DATA = data_root(REPO) / "data"
OUT = DATA / "validation/benchmarks"
SPECS = OUT / "spec"
SYSTEMS = DATA / "vendor/aisim_data_cache/systems/local-1532e7b8a25266a9-7874681bc00f"
AISIM_PY = REPO / ".venvs/aisim/bin/python"
AISIM_BIN = REPO / ".venvs/aisim/bin/aisim"
DSV4_DIR = DATA / "validation/ff-dsv4-flash-fp8-h100-vllm-tp8/spec"

# model key -> (HF id, IL ModelSpec TOML, KV block size, MoE)
MODELS = {
    "llama3.1-8b": ("meta-llama/Meta-Llama-3.1-8B", REPO / "catalog/models/llama-3.1-8b-instruct.toml", 64, False),
    "llama3.1-70b": ("meta-llama/Meta-Llama-3.1-70B", REPO / "spotlab/configs/models/llama-3.1-70b.toml", 64, False),
    "gpt-oss-120b": ("openai/gpt-oss-120b", REPO / "catalog/models/gpt-oss-120b.toml", 64, True),
    "qwen3-32b": ("Qwen/Qwen3-32B", HERE / "models/qwen3-32b.toml", 64, False),
    "dsv4-flash-fp8": ("sgl-project/DeepSeek-V4-Flash-FP8", DSV4_DIR / "deepseek-v4-flash-fp8.content-only.toml", 256, True),
}
# AISim system -> (IL hardware, HBM GiB, {gpus: AWS instance})
GPUS = {
    "h100_sxm": ("h100", 80, {1: "p5.48xlarge", 2: "p5.48xlarge", 4: "p5.48xlarge", 8: "p5.48xlarge"}),
    "h200_sxm": ("h200", 141, {1: "p5e.48xlarge", 2: "p5e.48xlarge", 4: "p5e.48xlarge", 8: "p5e.48xlarge"}),
    "l40s": ("l40s", 48, {1: "g6e.xlarge", 4: "g6e.12xlarge", 8: "g6e.48xlarge"}),
    "rtx_pro_6000_server": ("rtx-pro-6000", 96, {1: "g7e.2xlarge", 2: "g7e.12xlarge", 4: "g7e.24xlarge"}),
}
# HF vocab_size per model: the dummy sampler run of vLLM's memory profile (tools/kv_sizing.py).
VOCAB = {"llama3.1-8b": 128256, "llama3.1-70b": 128256, "gpt-oss-120b": 201088, "qwen3-32b": 151936}
# Model key of tools/kv_sizing.LOADED_WEIGHT_GIB (logged "Model loading took") per bench model.
WEIGHT_KEY = {"gpt-oss-120b": "gpt-oss-120b"}
# Pinned DSV4 tuple from the consistency runs (SUMMARY.md): reuse spec and capacity.
DSV4_FIXED = {("h100_sxm", 8): (DSV4_DIR / "dsv4flash_h100_vllm_tp8_kv256.bin", 28418)}


def aisim_env() -> dict:
    env = dict(os.environ)
    cache = DATA / "vendor/aisim_data_cache"
    env.update(AISIM_DATA_CACHE=str(cache), AISIM_DATA_OFFLINE="1",
               AISIM_OP_LATENCY_LOCAL=str(cache / "ai-dynamo__aisim-data/c231f32bf3510fcd1addfe613d14619a79a4c24e"))
    env.pop("AICONFIGURATOR_SYSTEMS_PATH", None)
    return env


def load_points() -> list[dict]:
    return json.loads((HERE / "points.json").read_text())["scenarios"]


def sched_defaults(p: dict) -> tuple[int, int]:
    """vLLM V1 defaults (engine/arg_utils.py `_set_default_args`): GPUs with
    >= 70 GiB get max_num_seqs 1024 and max_num_batched_tokens 16384 (LLM class,
    offline) / 8192 (API server); smaller GPUs 256 and 8192 / 2048. A scenario
    may override with ``max_num_seqs`` / ``max_num_batched_tokens``."""
    big = GPUS[p["gpu"]][1] >= 70
    offline = p["load"]["type"] == "offline"
    mnbt = (16384 if offline else 8192) if big else (8192 if offline else 2048)
    seqs = 1024 if big else 256
    return p.get("max_num_batched_tokens", mnbt), p.get("max_num_seqs", seqs)


def tuple_key(p: dict) -> str:
    q = f"-{p['gemm_quant_mode']}" if p.get("gemm_quant_mode") else ""
    return f"{p['model']}{q}_{p['gpu']}_tp{p['tp']}"


def prepare_tuple(p: dict, *, cached_only: bool = False) -> dict:
    """Compile (cached) and size KV for one (model, quant, GPU, TP) point. KV is AISim's
    estimate_num_gpu_blocks unless the point names a tools/kv_sizing profile (``kv_sizing``);
    ``kv_sizing`` / ``kv_sizing_fallback`` record what was used. ``cached_only``: read-only
    (see `aisim_tuple`)."""
    from tools import kv_sizing as K

    info = aisim_tuple(p, cached_only=cached_only)
    name = K.check_name(p.get("kv_sizing", "aisim"))
    if name == "aisim":
        return dict(info, kv_sizing="aisim")
    why = None
    if p["model"] not in VOCAB:
        why = "no_vocab_size"
    else:
        mnbt, _ = sched_defaults(p)
        why = K.PROFILES[name].unsupported(p["gpu"], p["tp"], mnbt)
    if why is not None:
        return dict(info, kv_sizing="aisim", kv_sizing_fallback=why)
    return dict(info, **vllm_kv(p, info, K.PROFILES[name]))


def vllm_kv(p: dict, info: dict, prof) -> dict:
    """vLLM's KV pool for the point (tools/kv_sizing.py; docs/design/ttft-kv-sizing.md) in the
    bench's block size: weights as loaded (logged for the checkpoint precision, else AISim's
    per-rank weight bytes, which carry the GEMM precision), the profile reserve at the point's
    scheduler limits, and the IL model's full-attention bytes per token (sliding windows are
    charged per sequence by both simulators' KV managers)."""
    from tools import kv_sizing as K
    from tools.planner.catalog import load_il_model

    _, il_toml, block, _ = MODELS[p["model"]]
    tp = p["tp"]
    mnbt, seqs = sched_defaults(p)
    fallback = K.Weights(float(info["weights_bytes"]), "aisim_coverage")
    label = None if p.get("gemm_quant_mode") else WEIGHT_KEY.get(p["model"])
    w = K.resolve_weights(prof, label, p["gpu"], tp, 1, fallback)
    m = load_il_model(il_toml)
    big = 10 * m.max_seq_len
    full = m.kv_bytes_per_rank(big + 1, tp) - m.kv_bytes_per_rank(big, tp)
    pool = K.size_pool(prof, total_gib=K.DEVICE_TOTAL_GIB[p["gpu"]], weights=w, max_num_seqs=seqs,
                       max_num_batched_tokens=mnbt, vocab=VOCAB[p["model"]], full_bytes_per_token=full,
                       block_size=block)
    return {"kv_blocks": pool.blocks, "kv_tokens": pool.tokens, **pool.meta(),
            "aisim_kv_blocks": info["kv_blocks"], "aisim_kv_tokens": info["kv_tokens"]}


def aisim_tuple(p: dict, *, cached_only: bool = False) -> dict:
    """Compile (cached) the AISim spec and AISim's own KV estimate for one (model, quant, GPU, TP).
    ``cached_only``: write nothing; FileNotFoundError when the tuple was never compiled."""
    hf, _, block, moe = MODELS[p["model"]]
    key = tuple_key(p)
    cache = SPECS / f"{key}.kv.json"
    if p["model"] == "dsv4-flash-fp8":
        spec, blocks = DSV4_FIXED[(p["gpu"], p["tp"])]
        info = {"spec": str(spec), "kv_blocks": blocks, "kv_tokens": blocks * block,
                "note": "spec and kv_blocks of ff-dsv4-flash-fp8-h100-vllm-tp8 (content-only)"}
        if not cached_only:
            SPECS.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(info, indent=1) + "\n")
        return info
    if cache.exists():
        return json.loads(cache.read_text())
    if cached_only:
        raise FileNotFoundError(cache)
    SPECS.mkdir(parents=True, exist_ok=True)
    spec = SPECS / f"{key}_kv{block}.bin"
    t = {"hf": hf, "system": p["gpu"], "tp": p["tp"], "block": block,
         "gemm_quant_mode": p.get("gemm_quant_mode"),
         "moe": {"moe_tp": p["tp"], "moe_ep": 1} if moe else None}
    res = subprocess.run([str(AISIM_PY), "-I", str(HERE / "aisim_helper.py"), json.dumps(t), str(spec)],
                         env=aisim_env(), capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit(f"aisim_helper failed for {key}:\n{res.stderr[-3000:]}")
    info = json.loads(res.stdout.strip().splitlines()[-1])
    info["spec"] = str(spec)
    cache.write_text(json.dumps(info, indent=1) + "\n")
    return info


def meta(schema: str, block: int, max_ctx: int, n: int, units: int, dur: float) -> dict:
    return {
        "schema": schema, "source": "synthetic-fixed-isl-osl", "source_version": "bench.py",
        "adapter": "tools/validation/bench/bench.py", "block_size": block,
        "hash_scope": "global" if schema.endswith("request.v2") else "session",
        "max_context": max_ctx, "context_policy": "none",
        "idle_gap_policy": {"name": "none", "g_idle_s": None},
        "model_policy": "serve_all_as_experiment_model",
        "gap_definition": "none (open loop)" if schema.endswith("request.v2") else "t_next - (t + api_time)",
        "dependency_inference": "none", "time_base": "trace",
        "counts": {"units_in": units, "units_out": units, "requests_in": n, "requests_out": n},
        "removed": {"requests_frac": 0.0, "tokens_frac": 0.0, "sessions_frac": 0.0, "gaps_split": 0,
                    "wall_time_removed_frac": 0.0, "by_model": {}},
        "duration_s": dur,
    }


def model_max_ctx(model: str) -> int:
    for line in MODELS[model][1].read_text().splitlines():
        if line.startswith("max_seq_len"):
            return int(line.split("=")[1])
    raise SystemExit(f"no max_seq_len in {MODELS[model][1]}")


def arrivals(p: dict) -> list[float]:
    ld = p["load"]
    if ld["type"] == "offline":
        return [0.0] * ld["n"]
    rng = random.Random(ld.get("seed", 1))
    t, out = 0.0, []
    for _ in range(ld["n"]):
        out.append(round(t, 3))  # integer ms: the Mooncake copy for AISim is exact
        t += rng.expovariate(ld["rate"])
    return out


def write_request_form(run: Path, p: dict, block: int, max_ctx: int) -> None:
    isl, osl = p["isl"], p["osl"]
    nb = math.ceil(isl / block)
    arr = arrivals(p)
    with (run / "workload.jsonl").open("w") as f, (run / "trace.mooncake.jsonl").open("w") as g:
        for i, a in enumerate(arr):
            blocks = list(range(i * nb, (i + 1) * nb))
            f.write(json.dumps({"id": f"{i:08d}", "arrival_s": a, "input_tokens": isl, "output_tokens": osl,
                                "blocks": blocks}, separators=(",", ":")) + "\n")
            g.write(json.dumps({"timestamp": round(a * 1000), "input_length": isl, "output_length": osl,
                                "hash_ids": blocks}) + "\n")
    m = meta("workload.request.v2", block, max_ctx, len(arr), len(arr), arr[-1] if arr else 0.0)
    (run / "workload.meta.json").write_text(json.dumps(m, indent=2) + "\n")


def write_session_form(run: Path, p: dict, block: int, max_ctx: int) -> None:
    """C sessions; session c holds requests c, c + C, ... chained with zero gaps,
    so exactly C requests are in flight until the tail (a closed loop)."""
    isl, osl = p["isl"], p["osl"]
    c, n = p["load"]["concurrency"], p["load"]["n"]
    nb = math.ceil(isl / block)
    with (run / "workload.session.jsonl").open("w") as f:
        for s in range(c):
            ids = list(range(s, n, c))
            parents, reqs = [], []
            for k, rid in enumerate(ids):
                base = len(parents)
                parents += [-1] + [base + j for j in range(nb - 1)]
                reqs.append({
                    "id": f"s{s}:{k}", "thread": "main", "group": None, "model": "bench", "streaming": True,
                    "input_tokens": isl, "output_tokens": osl, "leaf_block": base + nb - 1, "ext_leaf_block": None,
                    "rec_arrival_s": 0.0, "rec_service_s": 0.0, "rec_ttft_s": None,
                    "preds": [{"id": f"s{s}:{k - 1}", "gap_s": 0.0}] if k else [], "anchor": None,
                })
            f.write(json.dumps({"session": f"s{s}", "hash_ns_key": f"s{s}", "rec_start_offset_s": 0.0,
                                "block_parents": parents, "block_ids": list(range(len(parents))),
                                "requests": reqs}, separators=(",", ":")) + "\n")
    m = meta("workload.session.v2", block, max_ctx, n, c, 0.0)
    (run / "workload.session.meta.json").write_text(json.dumps(m, indent=2) + "\n")


def sched_lines(p: dict, block: int) -> list[str]:
    mnbt, seqs = sched_defaults(p)
    return [f"max_num_batched_tokens = {mnbt}", f"max_num_seqs = {seqs}", 'policy = "fcfs"',
            "enable_chunked_prefill = true", "mix_prefill_with_decode = true",
            "long_prefill_token_threshold = 0", "max_num_partial_prefills = 1",
            f"block_size = {block}", 'admission = "full_sequence"']


def aisim_yaml(run: Path, p: dict, info: dict) -> dict:
    hf, _, block, moe = MODELS[p["model"]]
    mnbt, seqs = sched_defaults(p)
    par = {"replicas": 1, "tensor": p["tp"]}
    if moe:
        par.update(moe_tensor=p["tp"], moe_expert=1)
    eng = {
        "mode": "aggregated", "model": hf, "hardware": p["gpu"], "backend": "vllm", "backend_version": "0.32.0",
        "context_length": model_max_ctx(p["model"]), "enable_chunked_prefill": True,
        "workers": {"aggregated": {
            "parallelism": par,
            "scheduler": {"max_batched_tokens": mnbt, "max_sequences": seqs, "async_scheduling": False},
            "kv_cache": {"block_size": block, "prefix_caching": True,
                         "capacity": {"type": "fixed", "blocks": info["kv_blocks"]}},
        }},
    }
    if p.get("gemm_quant_mode"):
        eng["gemm_quant_mode"] = p["gemm_quant_mode"]
    if p["load"]["type"] == "closed":
        traffic = {"source": {"type": "synthetic", "input_tokens": p["isl"], "output_tokens": p["osl"]},
                   "load": {"type": "concurrency", "concurrency": p["load"]["concurrency"]},
                   "stop": {"requests": p["load"]["n"]}}
    else:
        traffic = {"source": {"type": "trace", "paths": [str(run / "trace.mooncake.jsonl")], "format": "mooncake",
                              "block_size": block},
                   "load": {"type": "trace_timestamps", "speedup": 1.0}}
    return {"engine": eng, "traffic": traffic}


def bench_provider() -> Path:
    """aws.toml plus synthetic single-replica instance types ``bench-<gpu>-x<n>``
    (n = 1, 2, 4, 8 GPUs, on-demand price prorated from the 8-GPU or largest
    shape). spotlab-run packs replicas into whole instances, so a TP1 closed
    loop on a p5.48xlarge would need 8 replicas; cost is irrelevant here."""
    base = (REPO / "providers/aws.toml").read_text()
    extra = []
    for gpu, (_, hbm, _) in GPUS.items():
        for n in (1, 2, 4, 8):
            extra += ["", "[[instance_type]]", f'name = "bench-{gpu}-x{n}"', f'gpu = "{gpu}"', f"gpus = {n}",
                      f"hbm_gib_per_gpu = {hbm}", 'intra_node = "nvlink"', "nic_total_gbps = 100",
                      "single_flow_gbps = { ip = 5 }", f"on_demand_per_hour = {n * 7.0}", "weight_source_gbps = 48"]
    out = OUT / "bench_provider.toml"
    out.write_text(base + "\n# ---- synthetic shapes for tools/validation/bench (not real AWS types)" + "\n".join(extra) + "\n")
    return out


def bench_hardware(hw: str, n: int) -> Path:
    """IL catalog hardware with ``gpus_per_node = n``, so one TP-n replica fills
    one synthetic instance (timing comes from the AISim spec, not from this)."""
    import re

    src = (REPO / "catalog/hardware" / f"{hw}.toml").read_text()
    dst = OUT / "hw" / f"{hw}-x{n}.toml"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(re.sub(r"(?m)^gpus_per_node = \d+", f"gpus_per_node = {n}", src))
    return dst


def prepare(p: dict) -> None:
    info = prepare_tuple(p)
    _, il_model, block, _ = MODELS[p["model"]]
    hw, _, inst = GPUS[p["gpu"]]
    max_ctx = model_max_ctx(p["model"])
    run = OUT / "runs" / p["id"]
    run.mkdir(parents=True, exist_ok=True)
    (run / "scenario.json").write_text(json.dumps({**p, "tuple": info}, indent=1) + "\n")
    (run / "aisim.yaml").write_text(json.dumps(aisim_yaml(run, p, info), indent=2) + "\n")
    common = [f'model = "{il_model}"', f'hardware = "{hw}"', f'kv_blocks = {info["kv_blocks"]}',
              f'spec = "{info["spec"]}"', f'systems = "{SYSTEMS}"']
    if p["load"]["type"] == "closed":
        write_session_form(run, p, block, max_ctx)
        common[1] = f'hardware = "{bench_hardware(hw, p["tp"])}"'
        big = 1.0e9
        lines = ['schema = "run.v2"', f'experiment = "bench-{p["id"]}"', 'mode = "failure_free"', "rep = 0",
                 "seed_base = 1", f'provider = "{bench_provider()}"', 'zone = "us-east-1a"', "",
                 "[engine]", *common, "[engine.scheduler]", *sched_lines(p, block),
                 "[engine.router]", 'policy = "round_robin"', "",
                 "[workload]", f'file = "{run / "workload.session.jsonl"}"', 'form = "session"',
                 'composition = { op = "replay" }', "",
                 "[windows]", "t_warm_s = 0", f"t_end_s = {big}", f"t_sess_max_s = {big}", f"max_tail_s = {big}", "",
                 "[[slo]]", 'name = "loose"', "ttft = { a_s = 1.0e9, b_s_per_input_token = 0.0 }",
                 "tpot_max_s = 1.0e9", "", "[timeouts]", f"t_abandon_s = {big}", f"t_gap_s = {big}", "",
                 "[candidate]", 'policy = "drain"', "[candidate.aggregated]",
                 f'instance_type = "bench-{p["gpu"]}-x{p["tp"]}"', f'tp = {p["tp"]}', "replicas = 1", "spot_fraction = 0.0",
                 "standby = 0", "", "[environment]", 'process = { name = "none" }', 'victim = "fraction"',
                 'availability = "always"', "", "[runs]", 'artifacts = { requests = "full", sessions = "full" }']
        (run / "run.toml").write_text("\n".join(lines) + "\n")
    else:
        write_request_form(run, p, block, max_ctx)
        lines = [f'workload = "{run / "workload.jsonl"}"', *common, f'tp = {p["tp"]}', "replicas = 1", "",
                 "[scheduler]", *sched_lines(p, block)]
        (run / "il.toml").write_text("\n".join(lines) + "\n")
    print(f"prepared {p['id']}: kv_blocks {info['kv_blocks']} ({info['kv_tokens']} tok)")


def run_one(p: dict) -> str:
    run = OUT / "runs" / p["id"]
    msgs = []
    if p["load"]["type"] == "closed":
        cmd = [str(REPO / "bin/spotlab-run"), str(run / "run.toml"), str(run / "il")]
    else:
        cmd = [str(REPO / "bin/spotlab-run"), "--mode", "ff", str(run / "il.toml"), str(run / "il")]
    with (run / "il.stderr.log").open("w") as e:
        r = subprocess.run(cmd, stdout=e, stderr=e)
    msgs.append(f"il={r.returncode}")
    with (run / "aisim.stdout.json").open("w") as o, (run / "aisim.stderr.log").open("w") as e:
        r = subprocess.run([str(AISIM_BIN), "predict", "-c", str(run / "aisim.yaml"), "--stack", "engine",
                            "--capture-per-request", "--output-dir", str(run / "aisim"), "--overwrite",
                            "--format", "json"], stdout=o, stderr=e, env=aisim_env())
    msgs.append(f"aisim={r.returncode}")
    return f"{p['id']}: " + " ".join(msgs)


def read_jsonl(path: Path) -> list[dict]:
    if path.suffix == ".zst":
        txt = subprocess.run(["zstd", "-dc", str(path)], capture_output=True, text=True, check=True).stdout
    else:
        txt = path.read_text()
    return [json.loads(x) for x in txt.splitlines() if x.strip()]


def q(xs: list[float], f: float) -> float | None:
    xs = sorted(xs)
    if not xs:
        return None
    pos = f * (len(xs) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def metrics(rows: list[tuple[float, float, float, float | None, int]], p: dict) -> dict:
    """rows: (start_s, ttft_s, e2e_s, tpot_s, output_tokens) per request."""
    if not rows:
        return {}
    t0 = min(r[0] for r in rows)
    t1 = max(r[0] + r[2] for r in rows)
    out = sum(r[4] for r in rows)
    gpus = p["tp"]
    ttft = [r[1] for r in rows]
    tpot = [r[3] for r in rows if r[3] is not None]
    dur = t1 - t0
    m = {
        "n": len(rows), "duration_s": dur,
        "out_tok_s": out / dur, "out_tok_s_per_gpu": out / dur / gpus,
        "total_tok_s_per_gpu": (out + p["isl"] * len(rows)) / dur / gpus,
        "ttft_mean_ms": 1000 * sum(ttft) / len(ttft), "ttft_p50_ms": 1000 * q(ttft, 0.5),
        "ttft_p99_ms": 1000 * q(ttft, 0.99),
        "e2e_mean_s": sum(r[2] for r in rows) / len(rows), "e2e_p50_s": q([r[2] for r in rows], 0.5),
        "req_out_tok_s_mean": sum(r[4] / r[2] for r in rows) / len(rows),
    }
    if tpot:
        m.update(tpot_mean_ms=1000 * sum(tpot) / len(tpot), tpot_p50_ms=1000 * q(tpot, 0.5),
                 itl_mean_ms=1000 * sum(tpot) / len(tpot), tok_s_per_user_mean=len(tpot) / sum(tpot))
    return m


def il_rows(run: Path, p: dict) -> list[tuple]:
    if p["load"]["type"] == "closed":
        rows = read_jsonl(run / "il/requests.jsonl.zst")
        return [(r["release_s"], r["ttft_s"], r["e2e_s"], r["tpot_s"], r["output_tokens_delivered"])
                for r in rows if r["status"] == "completed"]
    rows = read_jsonl(run / "il/requests.jsonl")
    return [(r["arrival_s"], r["ttft_s"], r["e2e_s"], r["tpot_s"], r["output_tokens"]) for r in rows]


def aisim_rows(run: Path) -> list[tuple]:
    rows = read_jsonl(run / "aisim/requests.jsonl")
    out = []
    for r in rows:
        if r.get("terminal_status") != "completed":
            continue
        start = r["arrival_time_ms"] / 1000.0
        tpot = r["itl_ms"] / 1000.0 if r["output_length"] > 1 else None
        out.append((start, r["ttft_ms"] / 1000.0, r["e2e_latency_ms"] / 1000.0, tpot, r["output_length"]))
    return out


def stale_reason(run: Path, p: dict) -> str | None:
    """Why a run directory does not reflect the current point (None = current): its
    scenario.json differs from points.json or from today's KV sizing, or its simulator outputs
    predate the config they should have been produced from."""
    try:
        have = json.loads((run / "scenario.json").read_text())
    except FileNotFoundError:
        return "not_prepared"
    tup = have.pop("tuple", {})  # prepare() stores the sized tuple over the point's "tuple" label
    if have != {k: v for k, v in p.items() if k != "tuple"}:
        return "point_changed"
    if (SPECS / f"{tuple_key(p)}.kv.json").exists() or p["model"] == "dsv4-flash-fp8":
        if prepare_tuple(p, cached_only=True).get("kv_blocks") != tup.get("kv_blocks"):
            return "kv_sizing_changed"
    cfg = run / ("run.toml" if p["load"]["type"] == "closed" else "il.toml")
    if not cfg.exists():
        return "not_prepared"
    outs = [run / "il" / ("requests.jsonl.zst" if p["load"]["type"] == "closed" else "requests.jsonl"),
            run / "aisim/requests.jsonl"]
    if any(o.exists() and o.stat().st_mtime < cfg.stat().st_mtime for o in outs):
        return "outputs_older_than_config"
    return None


def collect() -> list[dict]:
    res = []
    for p in load_points():
        run = OUT / "runs" / p["id"]
        stale = stale_reason(run, p)
        try:
            kv = json.loads((run / "scenario.json").read_text())["tuple"]
        except (FileNotFoundError, KeyError):
            kv = {}
        try:
            il = metrics(il_rows(run, p), p)
        except Exception as e:  # noqa: BLE001
            il = {"error": f"{type(e).__name__}: {e}"}
        try:
            ai = metrics(aisim_rows(run), p)
        except Exception as e:  # noqa: BLE001
            ai = {"error": f"{type(e).__name__}: {e}"}
        mnbt, seqs = sched_defaults(p)
        for pub in p["published"]:
            k = pub["metric"]
            s, a = il.get(k), ai.get(k)
            res.append({
                "id": f"{p['id']}:{k}", "scenario": p["id"], "tuple": p["tuple"], "source": p["source"],
                "config": {"model": MODELS[p["model"]][0], "precision_published": p["precision"],
                           "precision_simulated": p.get("gemm_quant_mode") or "checkpoint (BF16/native)",
                           "gpu": p["gpu"], "tp": p["tp"], "isl": p["isl"], "osl": p["osl"], "load": p["load"],
                           "sim_engine": "vLLM 0.32.0 op data (AISim pin c231f32b), admission full_sequence",
                           "max_num_batched_tokens": mnbt, "max_num_seqs": seqs},
                "metric": k, "published": pub["value"], "unit": pub.get("unit", ""),
                "simulated_spotlab": s, "simulated_aisim": a,
                "rel_err": (s - pub["value"]) / pub["value"] if s is not None else None,
                "rel_err_aisim": (a - pub["value"]) / pub["value"] if a is not None else None,
                "spotlab_vs_aisim": (s - a) / a if (s is not None and a) else None,
                "class": p["class"], "uncertain": p.get("uncertain", False), "notes": p.get("notes", ""),
                "kv_blocks": kv.get("kv_blocks"), "kv_sizing": kv.get("kv_sizing", "aisim"),
                "kv_sizing_fallback": kv.get("kv_sizing_fallback"), "stale": stale,
            })
    (OUT / "results.json").write_text(json.dumps({
        "schema": "spotlab.bench_validation/1",
        "method": "tools/validation/bench/bench.py; rel_err = (simulated_spotlab - published) / published",
        "points": res}, indent=1) + "\n")
    for r in res:
        f = lambda x: "-" if x is None else f"{x:.4g}"  # noqa: E731
        e = lambda x: "-" if x is None else f"{x * 100:+.1f}%"  # noqa: E731
        print(f"{r['id']:<44} pub {f(r['published']):>9} sl {f(r['simulated_spotlab']):>9} "
              f"ai {f(r['simulated_aisim']):>9} err {e(r['rel_err']):>8} sl/ai {e(r['spotlab_vs_aisim']):>8}"
              + (f"  STALE:{r['stale']}" if r["stale"] else ""))
    return res


def main() -> int:
    cmd, *ids = sys.argv[1:] or ["help"]
    pts = [p for p in load_points() if not ids or p["id"] in ids]
    if cmd == "prepare":
        for p in pts:
            prepare(p)
    elif cmd == "run":
        with ThreadPoolExecutor(max_workers=int(os.environ.get("BENCH_JOBS", "3"))) as ex:
            for msg in ex.map(run_one, pts):
                print(msg, flush=True)
    elif cmd == "collect":
        collect()
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
