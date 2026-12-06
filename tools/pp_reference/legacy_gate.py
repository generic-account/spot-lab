"""Legacy (non-pipelined, "PP1") serving gate: the stage-event reference at P = 1, Q = 1 against
a legacy single-instance ``spotlab-run`` replica, on identical inputs, compared request by request.

    python -m tools.pp_reference.legacy_gate --out DIR [--bin bin/spotlab-run] [--cases a,b]
                                             [--mooncake data/workloads/mooncake-conversation.c131072.jsonl]
                                             [--scale 1] [--seed 0]

For every case this writes, from one shared description:

* ``ref_spec.json``: the reference spec (P = 1, Q = 1, no hops, ``engine.loop = "vllm"``), which
  models one vLLM 0.32 engine (pp.md §3.3; DECISIONS.md D27);
* ``run.toml`` + ``workload.jsonl`` (+ ``.meta.json``) + ``model.toml`` + ``hw.toml``: a legacy
  run.v2 config (``mode = "failure_free"``, one ``g6e.xlarge`` TP1 replica, no PP keys), run with
  ``spotlab-run --outputs full`` and ``[runs] artifacts = { requests = "full" }``;

then runs both and pairs requests by id. ``DIR/report.json`` collects everything.

Shared timing (no Rust hook needed). The legacy path prices steps with IL's roofline when
``[engine]`` has no AISim ``spec``, on the hardware file given as ``[engine] hardware``. The gate
model is dense BF16 (active = resident params ``A``) with ``attention_precision = "fp8"`` and a
BF16 KV cache, and the gate hardware has ``flops_fp8 = 1e30``, no fabric and no memory stores.
IL's roofline (``src/compute/engine.rs`` ``step_cost_ranked``) then reduces to

    T(b) = max(W / bw, N · 2A / R_bf16) + (kv_bytes_per_position / bw) · Σ_e (start_e + ⌈count_e / 2⌉)

(weight stream: compute vs weight read; attention stream: one KV read per entry at its mean causal
context; attention FLOPs at 1e30 FLOP/s vanish; TP1 has no collectives; no ``time_correction``).
The reference gets the same function as ``stage_time.kind = "il_roofline"`` (DECISIONS.md D28),
with constants computed here from the same numbers.

Shared prefix identity. Legacy hashes a prompt's full KV block ``m`` from its source block
``x = blocks[m // k]`` and offset ``j = m % k`` (``spotlab/src/workload/blocks.rs``); the reference
gets ``block_hashes = [[x, j], ...]`` per arrival (DECISIONS.md D29). Output blocks are hashed by
the reference (vLLM) and not by legacy: the known divergence (pp.md §9).

Comparison. Legacy writes per-request ``ttft_s``, ``tpot_s`` (mean inter-token interval),
``max_gap_s`` and ``e2e_s`` but no per-token times, so the ITL stratum is paired per request on
TPOT and on max gap (a per-(request, token) pairing would need committed-token times in
``requests.jsonl.zst``). Strata use the §8.3 statistic: paired absolute relative error,
p50 ≤ 10 % and p95 ≤ 25 %, an item on one side only fails the stratum. Gated: TTFT, long-prompt
TTFT, TPOT, max gap, completion counts. Reported: e2e, throughput, exact-match fractions.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from . import run_spec
from . import workloads as W
from .compare import P50_MAX, P95_MAX, quantile, rel_err
from .spec import LEGACY_QUIRKS, parse

REPO = Path(__file__).resolve().parents[2]
BS = 16  # engine KV block size (legacy hashing block size is max(b_kv, 16))
INSTANCE = "g6e.xlarge"  # 1 GPU, so a hardware file with gpus_per_node = 1 fits
EXACT_TOL = 1e-6

# ---- shared timing ------------------------------------------------------------------------------
# Gate model: Llama-3.1-8B-class dense BF16 (catalog/models/llama-3.1-8b-instruct.toml shapes).
A_PARAMS = 8_030_000_000
LAYERS, KV_HEADS, HEAD_DIM, HEADS, HIDDEN = 32, 8, 128, 32, 4096
W_BYTES = int(A_PARAMS * 2.0)  # bf16 weights read once per step (WeightStream::bytes_per_step)
KV_BPP = LAYERS * 2 * KV_HEADS * HEAD_DIM * 2  # bytes per position, K and V, bf16

# Timing profiles: (memory bandwidth B/s, bf16 FLOP/s).
PROFILES = {
    # L40S datasheet (catalog/hardware/l40s.toml): T ≈ max(18.6 ms, 44 µs·N) + 0.15 µs·ctx
    "l40s_8b": (8.64e11, 3.6205e14),
    # the workloads.py illustrative scale: T ≈ max(0.16 s, 0.8 ms·N) + 1.3 µs·ctx
    "slow": (W_BYTES / 0.16, 2 * A_PARAMS / 8e-4),
}


def roofline_stage_time(profile: str) -> dict:
    bw, r = PROFILES[profile]
    return {"kind": "il_roofline", "floor_s": W_BYTES / bw, "per_token_s": 2 * A_PARAMS / r,
            "per_ctx_s": KV_BPP / bw}


def hw_toml(profile: str) -> str:
    bw, r = PROFILES[profile]
    return (f'name = "legacy-gate-{profile}"\nflops_fp8 = 1e30\nflops_bf16 = {r!r}\n'
            f'flops_fp16 = {r!r}\nmemory_bandwidth = {bw!r}\nmemory_capacity = 1000000000000\n')


def model_toml(max_seq_len: int) -> str:
    return f'''name = "legacy-gate-dense8b"
hidden_dim = {HIDDEN}
max_seq_len = {max_seq_len}
attention_precision = "fp8"

[[weights]]
precision = "bf16"
active_params = {A_PARAMS}
resident_params = {A_PARAMS}

[[layers]]
kind = "attention"
count = {LAYERS}
heads = {HEADS}
head_dim = {HEAD_DIM}
kv_heads = {KV_HEADS}
kv_precision = "bf16"
'''


# ---- cases ----------------------------------------------------------------------------------------
def _legacy_spec(d: dict, profile: str) -> dict:
    """A workloads.py / fixture spec turned into the legacy configuration: P = Q = 1, no network,
    shared roofline timing."""
    s = copy.deepcopy(d)
    s["pipeline"] = {"P": 1, "Q": 1}
    s["network"] = {"hop_latency_s": 0.0, "link_rate_Bps": None,
                    "cudagraph": {"mode": "eager"}}
    s["stage_time"] = roofline_stage_time(profile)
    s["engine"] = {"loop": "vllm"}
    s["budgets"]["max_num_scheduled_tokens"] = None
    s["budgets"]["max_model_len"] = None
    s["kv"]["block_size"] = BS
    s["kv"]["prefix_caching"] = True
    s["profile"] = profile
    return s


def workload_cases(scale: float, seed: int) -> list[dict]:
    out = []
    for name, f in W.CASES.items():
        d = f(scale=scale, seed=seed, P=1)
        # link_bound's point is a fast stage behind a slow link; at P = 1 it is the fast profile
        out.append(_legacy_spec(d, "l40s_8b" if name == "link_bound" else "slow"))
    return out


def _fx(name, blocks, cap, arrivals, thr=0, seqs=256):
    d = {"case": name, "pipeline": {"P": 1, "Q": 1},
         "budgets": {"max_num_batched_tokens": cap, "long_prefill_token_threshold": thr,
                     "max_num_seqs": seqs},
         "kv": {"num_blocks": blocks, "block_size": BS}, "arrivals": arrivals}
    return _legacy_spec(d, "slow")


def _a(id, t, prompt, output=1, **kw):
    return {"id": id, "t": t, "prompt": prompt, "output": output, **kw}


def fixture_cases() -> list[dict]:
    """Small deterministic P = 1 cases for the rules pp.md §3.3 names (diagnostics)."""
    pv = {"id": "pv", "len": 32}
    pre = {"id": "sys", "len": 64}
    return [
        # whole-sequence admission + chunk carry under the token cap
        _fx("fx_cap10_carry", 1000, 10, [_a(n, 0.0, 6, 2) for n in "ABC"]),
        # threshold clips both passes when running + waiting > 1
        _fx("fx_threshold", 1000, 16, [_a("a", 0.0, 20, 2), _a("b", 0.0, 20, 2)], thr=4),
        # a lone request is not clipped (vLLM: threshold only when running + waiting > 1)
        _fx("fx_threshold_lone", 1000, 64, [_a("a", 0.0, 40, 2)], thr=8),
        # schedule-time publication of full blocks only: B shares A's prefix but A's first chunk
        # is 10 tokens, so B has no hit at its admission
        _fx("fx_prefix_partial_block", 1000, 64,
            [_a("A", 0.0, 64, 1, prefix=pre), _a("B", 0.0, 64, 1, prefix=pre)], thr=10),
        # num_tokens − 1 hit cap: B is an exact repeat of A's 64-token prompt
        _fx("fx_hit_cap", 1000, 64, [_a("A", 0.0, 64, 1, prefix=pre), _a("B", 1.0, 64, 1, prefix=pre)]),
        # KV pressure: tail preemption and recompute (pp.md §8.3 fixture, block size 16)
        _fx("fx_kv_pressure", 5, 32, [_a("A", 0.0, 16, 4), _a("B", 0.0, 64, 2), _a("C", 0.5, 8, 1)]),
        # decode growth preempts the FCFS tail with delivered output kept
        _fx("fx_decode_preempt", 8, 64, [_a("A", 0.0, 40, 60), _a("B", 0.0, 40, 60)]),
        # freed output blocks: hashed (LRU tail) in vLLM, unhashed (head) in legacy (pp.md §9)
        _fx("fx_output_block_lru", 6, 64, [_a("V", 0.0, 32, 1, prefix=pv), _a("F", 100.0, 16, 18),
                                           _a("N", 200.0, 48, 1), _a("W", 300.0, 33, 1, prefix=pv)]),
    ]


def mooncake_case(path: Path, name: str, *, t0: float, window_s: float, stretch: float,
                  profile: str, cap: int, seqs: int, blocks: int, max_requests: int | None) -> dict:
    """A contiguous slice of the Stage 1 Mooncake conversation trace (request form, 512-token
    source blocks, global hash scope), arrivals shifted to 0 and stretched by `stretch` (which
    keeps every prefix relation; thinning would not)."""
    meta = json.loads(Path(str(path).removesuffix(".jsonl") + ".meta.json").read_text())
    b_in = int(meta["block_size"])
    arr = []
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            if r["arrival_s"] < t0:
                continue
            if r["arrival_s"] >= t0 + window_s or (max_requests and len(arr) >= max_requests):
                break
            arr.append({"id": r["id"], "t": round((r["arrival_s"] - t0) * stretch, 6),
                        "prompt": int(r["input_tokens"]), "output": int(r["output_tokens"]),
                        "source_blocks": [int(x) for x in r["blocks"]], "b_in": b_in})
    d = {"case": name, "pipeline": {"P": 1, "Q": 1},
         "budgets": {"max_num_batched_tokens": cap, "long_prefill_token_threshold": 0,
                     "max_num_seqs": seqs},
         "kv": {"num_blocks": blocks, "block_size": BS}, "arrivals": arr,
         "source": {"file": str(path), "t0": t0, "window_s": window_s, "stretch": stretch,
                    "max_context": int(meta["max_context"])}}
    return _legacy_spec(d, profile)


def mooncake_cases(path: Path | None) -> list[dict]:
    if path is None or not path.exists():
        return []
    # vLLM 0.32 batch tiers (tools/planner/registry.toml): L40S "small" 2048/256, H100+ "ge70"
    # 8192/1024. 12,000 blocks ≈ an 8B model's KV on one 44 GiB L40S at 0.9 utilisation.
    # The first 400 requests (141 s of trace). Stretch 8: loaded but stable (reference TTFT p50
    # ≈ 3.8 s, p95 ≈ 23 s); stretch 4: overloaded, a growing queue.
    common = dict(t0=0.0, window_s=600.0, max_requests=400, profile="l40s_8b")
    return [
        mooncake_case(path, "mooncake_small_tier", stretch=8.0, cap=2048, seqs=256,
                      blocks=12_000, **common),
        mooncake_case(path, "mooncake_ge70_tier", stretch=8.0, cap=8192, seqs=1024,
                      blocks=12_000, **common),
        mooncake_case(path, "mooncake_saturated", stretch=4.0, cap=2048, seqs=256,
                      blocks=12_000, **common),
        # KV-tight: preemption and recompute under the real prefix structure
        mooncake_case(path, "mooncake_kv_tight", stretch=4.0, cap=2048, seqs=256,
                      blocks=9_000, **common),
    ]


# ---- shared inputs ----------------------------------------------------------------------------------
def _source_blocks(i: int, a: dict, prefix_ids: dict) -> tuple[list[int], int]:
    """Source block ids (at block size 16) for a synthetic arrival: a shared prefix maps to
    shared ids for its full blocks, the rest is unique (as tools/pp_reference gate_run)."""
    if "source_blocks" in a:
        return a["source_blocks"], a["b_in"]
    n = math.ceil(a["prompt"] / BS)
    out, shared = [], 0
    pre = a.get("prefix")
    if pre:
        shared = min(pre["len"], a["prompt"]) // BS
        base = prefix_ids.setdefault(pre["id"], 10_000_000 * (len(prefix_ids) + 1))
        out = [base + j for j in range(shared)]
    uniq = 1_000_000_000 + i * 100_000
    return out + [uniq + j for j in range(shared, n)], BS


def kv_block_identity(blocks: list[int], b_in: int, prompt: int) -> list[list[int]]:
    """Identity of each full KV block of the prompt, as legacy hashes it
    (spotlab/src/workload/blocks.rs full_block_hashes, b_in a multiple of b_kv)."""
    if b_in % BS:
        raise ValueError(f"source block size {b_in} is not a multiple of {BS}")
    k = b_in // BS
    return [[blocks[m // k], m % k] for m in range(prompt // BS)]


def shared_inputs(spec: dict) -> tuple[dict, list[dict], int]:
    """(reference spec, legacy request lines, source block size)."""
    s = copy.deepcopy(spec)
    if s.get("arrivals"):
        s["arrivals"] = sorted(s["arrivals"], key=lambda a: a["t"])  # stable on both sides
    timeouts = {a.get("timeout_s") for a in s.get("arrivals", [])}
    if len(timeouts) > 1:
        raise ValueError("per-request timeouts differ; legacy has one t_abandon_s")
    prefix_ids: dict = {}
    lines, b_ins = [], set()
    for i, a in enumerate(s.get("arrivals", [])):
        blocks, b_in = _source_blocks(i, a, prefix_ids)
        b_ins.add(b_in)
        a["block_hashes"] = kv_block_identity(blocks, b_in, a["prompt"])
        lines.append({"id": a["id"], "arrival_s": a["t"], "input_tokens": a["prompt"],
                      "output_tokens": a["output"], "blocks": blocks})
        a.pop("source_blocks", None)
        a.pop("b_in", None)
    if len(b_ins) > 1:
        raise ValueError("mixed source block sizes")
    return s, lines, (b_ins.pop() if b_ins else BS)


def write_legacy_inputs(d: Path, spec: dict, lines: list[dict], b_in: int) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    b = spec["budgets"]
    blocks = spec["kv"]["num_blocks"]
    max_len = max(blocks * BS, spec.get("source", {}).get("max_context", 0))
    # The reference serves at the legacy run's max_model_len (its max_seq_len): both refuse a
    # prompt of it or more and stop a request there (DECISIONS.md D22).
    b["max_model_len"] = max_len
    (d / "model.toml").write_text(model_toml(max_len))
    (d / "hw.toml").write_text(hw_toml(spec["profile"]))
    if "clients" in spec:
        form, body, meta, last_t = _session_lines(spec["clients"], max_len)
    else:
        form = "request"
        body = [json.dumps(x) for x in lines]
        last_t = max([x["arrival_s"] for x in lines] or [0.0])
        meta = {"schema": "workload.request.v2", "source": "legacy-gate", "block_size": b_in,
                "hash_scope": "global", "max_context": max_len,
                "context_policy": "filter_requests", "duration_s": last_t}
    (d / "workload.jsonl").write_text("\n".join(body) + "\n")
    (d / "workload.meta.json").write_text(json.dumps(meta))
    timeouts = {a.get("timeout_s") for a in spec.get("arrivals", [])} - {None}
    t_abandon = timeouts.pop() if timeouts else 1e9
    toml = f'''schema = "run.v2"
experiment = "legacy-gate"
mode = "failure_free"
rep = 0
seed_base = 1
provider = "{REPO / 'providers/aws.toml'}"
zone = "us-east-1a"

[engine]
model = "{d / 'model.toml'}"
hardware = "{d / 'hw.toml'}"
kv_blocks = {blocks}
[engine.scheduler]
max_num_batched_tokens = {b['max_num_batched_tokens']}
max_num_seqs = {b['max_num_seqs']}
policy = "fcfs"
enable_chunked_prefill = true
long_prefill_token_threshold = {b.get('long_prefill_token_threshold', 0)}
block_size = {BS}
admission = "full_sequence"
enable_prefix_caching = true

[workload]
file = "{d / 'workload.jsonl'}"
form = "{form}"
composition = {{ op = "replay" }}

[windows]
t_warm_s = 0
t_end_s = {last_t + 1.0!r}

[[slo]]
name = "interactive"
ttft = {{ a_s = 1e9, b_s_per_input_token = 0.0 }}
tpot_max_s = 1e9

[timeouts]
t_abandon_s = {t_abandon!r}

[candidate]
policy = "drain"
[candidate.aggregated]
instance_type = "{INSTANCE}"
tp = 1
replicas = 1
spot_fraction = 0.0
standby = 0

[lifecycle]
boot_s = 10
init_s = 5
promotion_latency_s = 3

[runs]
artifacts = {{ requests = "full" }}

[environment]
process = {{ name = "none" }}
victim = "fraction"
discount = 0.6
'''
    p = d / "run.toml"
    p.write_text(toml)
    return p


def _session_lines(c: dict, max_len: int):
    """Closed-loop clients as session form: one session per client, turns chained by `preds`
    with gap_s = think_s (tools/pp_reference gate_run)."""
    lines, last_t = [], 0.0
    for k in range(c["count"]):
        reqs, parents, ids = [], [], []
        for j in range(c["requests_per_client"]):
            n = math.ceil(c["prompt"] / BS)
            root = len(parents)
            for m in range(n):
                parents.append(-1 if m == 0 else root + m - 1)
                ids.append(len(ids))
            reqs.append({"id": f"c{k}_{j}", "thread": "main", "group": None, "model": "gate",
                         "streaming": True, "input_tokens": c["prompt"],
                         "output_tokens": c["output"], "leaf_block": root + n - 1,
                         "ext_leaf_block": None, "rec_arrival_s": 0.0, "rec_service_s": 0.0,
                         "rec_ttft_s": None,
                         "preds": [] if j == 0 else [{"id": f"c{k}_{j - 1}",
                                                      "gap_s": c.get("think_s", 0.0)}],
                         "anchor": None})
        start = c.get("start_t", 0.0) + k * c.get("stagger_s", 0.0)
        last_t = max(last_t, start)
        lines.append(json.dumps({"session": f"c{k}", "hash_ns_key": f"c{k}",
                                 "rec_start_offset_s": start, "block_parents": parents,
                                 "block_ids": ids, "requests": reqs}))
    meta = {"schema": "workload.session.v2", "source": "legacy-gate", "block_size": BS,
            "hash_scope": "session", "max_context": max_len, "context_policy": "none",
            "duration_s": last_t}
    return "session", lines, meta, last_t


# ---- running ----------------------------------------------------------------------------------------
def run_reference(spec: dict, out: Path) -> tuple[float, list[dict], dict]:
    t0 = time.time()
    sim = run_spec(parse(spec))
    sim.write(out)
    return time.time() - t0, sim.request_records(), sim.summary()


def run_legacy(binary: Path, cfg: Path, outdir: Path) -> tuple[float, list[dict], dict]:
    t0 = time.time()
    p = subprocess.run([str(binary), "--outputs", "full", str(cfg), str(outdir)],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"spotlab-run failed ({p.returncode}): {p.stderr[-4000:]}")
    import zstandard
    raw = zstandard.ZstdDecompressor().stream_reader((outdir / "requests.jsonl.zst").open("rb")).read()
    recs = [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
    summary = json.loads((outdir / "summary.json").read_text())
    return time.time() - t0, recs, summary


# ---- comparison -----------------------------------------------------------------------------------
def ref_metrics(r: dict) -> dict:
    tt = r["token_times"]
    done = r["status"] == "finished"
    return {"status": "completed" if done else r["status"], "arrival": r["arrival"],
            "prompt": r["prompt"], "tokens": len(tt), "ttft": r["ttft"],
            "tpot": (tt[-1] - tt[0]) / (len(tt) - 1) if done and len(tt) > 1 else None,
            "max_gap": max(r["itl"]) if r["itl"] else (0.0 if tt else None),
            "e2e": tt[-1] - r["arrival"] if done else None,
            "end": tt[-1] if done else None, "preemptions": r.get("preemptions", 0)}


def legacy_metrics(r: dict) -> dict:
    return {"status": r["status"], "arrival": r["release_s"], "prompt": r["input_tokens"],
            "tokens": r["output_tokens_delivered"], "ttft": r["ttft_s"], "tpot": r["tpot_s"],
            "max_gap": r["max_gap_s"], "e2e": r["e2e_s"],
            "end": None if r["e2e_s"] is None else r["release_s"] + r["e2e_s"]}


def legacy_id(rid: str) -> str:
    """`<copy>/<id>` (request form) or `<copy>/<session>/<id>`: the source id is the last part."""
    return rid.rsplit("/", 1)[-1]


def stratum(pairs: list[tuple[float, float]], unmatched: int) -> dict:
    errs = [rel_err(s, r) for r, s in pairs]
    out = {"n": len(pairs), "unmatched": unmatched}
    if not pairs:
        out.update(applicable=False, passed=unmatched == 0)
        return out
    p50, p95 = quantile(errs, 0.5), quantile(errs, 0.95)
    out.update(applicable=True, err_p50=p50, err_p95=p95, err_max=max(errs),
               exact_frac=sum(e <= EXACT_TOL for e in errs) / len(errs),
               passed=p50 <= P50_MAX and p95 <= P95_MAX and unmatched == 0,
               ref_p50=quantile([r for r, _ in pairs], 0.5), sim_p50=quantile([s for _, s in pairs], 0.5),
               ref_p95=quantile([r for r, _ in pairs], 0.95), sim_p95=quantile([s for _, s in pairs], 0.95))
    return out


def throughput(ms: dict) -> dict:
    done = [m for m in ms.values() if m["status"] == "completed"]
    if not done:
        return {"completed": 0}
    t0 = min(m["arrival"] for m in ms.values())
    t1 = max(m["end"] for m in done)
    tok = sum(m["tokens"] for m in done)
    return {"completed": len(done), "output_tokens": tok, "makespan": t1 - t0,
            "output_tok_s": tok / (t1 - t0) if t1 > t0 else float("nan"),
            "requests_s": len(done) / (t1 - t0) if t1 > t0 else float("nan")}


GATED = ("ttft", "ttft_long", "tpot", "max_gap")


def gate(ref: dict[str, dict], sim: dict[str, dict], long_tokens: int) -> dict:
    pairs = {k: [] for k in ("ttft", "ttft_long", "tpot", "max_gap", "e2e")}
    miss = {k: 0 for k in pairs}
    worst = []
    for rid, r in ref.items():
        s = sim.get(rid)
        for k in ("ttft", "tpot", "max_gap", "e2e"):
            key = "ttft_long" if k == "ttft" and r["prompt"] >= long_tokens else k
            rv, sv = r[k], (s or {}).get(k)
            if rv is None and sv is None:
                continue
            if rv is None or sv is None:
                miss[key] += 1
                continue
            pairs[key].append((rv, sv))
        if s and r["ttft"] is not None and s["ttft"] is not None:
            worst.append((rel_err(s["ttft"], r["ttft"]), rid))
    miss_ids = sorted(set(sim) - set(ref))
    strata = {k: stratum(v, miss[k]) for k, v in pairs.items()}
    rs = {k: sum(1 for m in ref.values() if m["status"] == k) for k in ("completed", "rejected", "cancelled")}
    ss = {}
    for m in sim.values():
        ss[m["status"]] = ss.get(m["status"], 0) + 1
    counts_ok = rs["completed"] == ss.get("completed", 0) and not miss_ids and len(ref) == len(sim)
    tr, ts = throughput(ref), throughput(sim)
    thr = {"ref": tr, "sim": ts}
    if tr.get("completed") and ts.get("completed"):
        thr["output_tok_s_rel_err"] = rel_err(ts["output_tok_s"], tr["output_tok_s"])
    worst.sort(reverse=True)
    return {"passed": counts_ok and all(strata[k]["passed"] for k in GATED),
            "strata": strata, "counts": {"ref": rs, "sim": ss, "ref_requests": len(ref),
                                         "sim_requests": len(sim), "sim_only_ids": miss_ids[:20],
                                         "passed": counts_ok},
            "throughput": thr, "worst_ttft": [{"id": i, "rel_err": e} for e, i in worst[:10]]}


# ---- main -------------------------------------------------------------------------------------------
def run_case(spec: dict, root: Path, binary: Path) -> dict:
    name = spec["case"]
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    rep = {"case": name, "profile": spec["profile"], "stage_time": spec["stage_time"],
           "budgets": spec["budgets"], "kv_blocks": spec["kv"]["num_blocks"]}
    try:
        ref_spec, lines, b_in = shared_inputs(spec)
    except ValueError as e:
        rep.update(status="blocked", reason=str(e))
        return rep
    cfg = write_legacy_inputs(d, ref_spec, lines, b_in)
    (d / "ref_spec.json").write_text(json.dumps(ref_spec))
    rep["ref_wall_s"], ref_reqs, ref_summary = run_reference(ref_spec, d / "ref.jsonl")
    rep["ref_summary"] = {k: ref_summary.get(k) for k in ("num_batches", "finished", "cancelled",
                                                           "rejected", "preemptions")}
    try:
        rep["legacy_wall_s"], leg, leg_summary = run_legacy(binary, cfg, d / "legacy_out")
    except RuntimeError as e:
        rep.update(status="legacy_error", reason=str(e))
        return rep
    ref = {r["id"]: ref_metrics(r) for r in ref_reqs}
    sim = {legacy_id(r["id"]): legacy_metrics(r) for r in leg}
    with (d / "paired.jsonl").open("w") as f:
        for rid, r in ref.items():
            f.write(json.dumps({"id": rid, "ref": r, "legacy": sim.get(rid)}) + "\n")
    g = gate(ref, sim, ref_spec.get("long_prompt_tokens", 262_144))
    rep["gate"] = g
    # Attribution (DECISIONS.md D30): the same reference with every identified legacy quirk
    # emulated. Exact agreement here means the vLLM-reference residues are fully explained.
    q_spec = dict(ref_spec, legacy_quirks={k: True for k in LEGACY_QUIRKS})
    _, q_reqs, q_summary = run_reference(q_spec, d / "ref_quirks.jsonl")
    qref = {r["id"]: ref_metrics(r) for r in q_reqs}
    rep["attribution"] = gate(qref, sim, ref_spec.get("long_prompt_tokens", 262_144))
    rep["attribution"]["quirks"] = list(LEGACY_QUIRKS)
    rep["attribution"]["ref_preemptions"] = q_summary.get("preemptions")
    rep["passed"] = g["passed"]
    rep["status"] = "pass" if g["passed"] else "fail"
    return rep


def all_cases(scale: float, seed: int, mooncake: Path | None) -> list[dict]:
    return fixture_cases() + workload_cases(scale, seed) + mooncake_cases(mooncake)


def _line(r: dict) -> str:
    s = f"[{r['case']}] {r['status'].upper()}"
    g = r.get("gate")
    if g:
        for k in ("ttft", "ttft_long", "tpot", "max_gap", "e2e"):
            st = g["strata"][k]
            if st.get("applicable"):
                s += f" {k}:p50={st['err_p50']:.3g},p95={st['err_p95']:.3g},exact={st['exact_frac']:.2f}"
            if st.get("unmatched"):
                s += f" {k}:unmatched={st['unmatched']}"
        c = g["counts"]
        s += f" done={c['ref']['completed']}/{c['sim'].get('completed', 0)}"
        t = g["throughput"]
        if "output_tok_s_rel_err" in t:
            s += f" thr_err={t['output_tok_s_rel_err']:.3g}"
    a = r.get("attribution")
    if a:
        ex = min((a["strata"][k].get("exact_frac", 1.0) for k in ("ttft", "ttft_long", "tpot", "max_gap", "e2e")
                  if a["strata"][k].get("applicable")), default=1.0)
        s += f" | quirks-ref: {'PASS' if a['passed'] else 'FAIL'} min_exact={ex:.2f}"
    if r.get("reason"):
        s += f" reason={r['reason'][:300]}"
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.pp_reference.legacy_gate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin", default=str(REPO / "bin/spotlab-run"))
    ap.add_argument("--cases", help="comma-separated case names (default: all)")
    ap.add_argument("--mooncake", default=str(REPO / "data/workloads/mooncake-conversation.c131072.jsonl"))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    cases = all_cases(a.scale, a.seed, Path(a.mooncake) if a.mooncake else None)
    if a.cases:
        want = set(a.cases.split(","))
        cases = [c for c in cases if c["case"] in want]
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    reports = []
    for c in cases:
        t0 = time.time()
        try:
            r = run_case(c, root, Path(a.bin))
        except Exception as e:  # keep going; record the failure
            import traceback
            r = {"case": c["case"], "status": "driver_error", "reason": f"{type(e).__name__}: {e}",
                 "traceback": traceback.format_exc()}
        r["wall_s"] = time.time() - t0
        reports.append(r)
        (root / "report.json").write_text(json.dumps(reports, indent=1, default=str))
        print(_line(r), flush=True)
    return 0 if all(r.get("passed") for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
