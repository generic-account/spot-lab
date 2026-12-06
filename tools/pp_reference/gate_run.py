"""PP stage-event gate driver (docs/design/pp.md §8 item 3, §8.3/§8.4).

    python -m tools.pp_reference.gate_run --out DIR [--cases a,b,...] [--scale 1] [--seed 0]
                                          [--bin bin/spotlab-run] [--fixtures-only|--workloads-only]
                                          [--stage-timing per_stage|equal]
                                          [--runner sync_v1|async_v2]

For every case this writes BOTH inputs from one shared description:

* ``ref_spec.json``: the reference spec (tools/pp_reference);
* ``run.toml`` + ``workload.jsonl`` (+ ``.meta.json``) + ``model.toml``: an equivalent run.v2
  config for ``spotlab-run`` with ``SPOTLAB_PP_TRACE`` set;

then runs both, maps the Rust trace onto pp_trace.v1 (``compare.adapt_spotlab``) and compares
(deterministic fixtures: batch-level event equality plus the pp.md closed forms; workload cases:
the §8.3 TTFT/ITL gate, with throughput and occupancy alongside). ``DIR/report.json`` collects
everything; ``DIR/<case>/`` keeps the inputs and both traces.

Shared-input translation (every number is computed once here and written to both sides):

* **Link.** The Rust hop rate is ``min(NIC tx, NIC rx, single_flow × streams × TP) ×
  transport_efficiency`` from the provider catalog (protocol-less g6e: NIC total and
  ``single_flow_gbps.ip_placement_group``). The driver picks ``transport_efficiency`` so that it
  equals the spec's ``link_rate_Bps`` and writes the resulting value (computed with the Rust
  operations) into the reference spec. A spec with an infinite link (``link_rate_Bps`` null)
  gets the instance's full rate on both sides and a fixture model with ``hidden_dim = 1``, so the
  wire term is ~1e-9 of a stage time and the pp.md closed forms (written for ``x = 0``) are
  checked against ``λ + bytes / r`` explicitly.
* **Hop latency.** ``pp_hop_latency_us = λ·1e6``; the reference gets ``us × 1e-6``.
* **Stage time.** Rust takes a full-traversal T (constant, or a [[tokens, T]] table, clamped at
  both ends). Reference ``constant τ`` becomes ``T = τ·P`` (the reference then gets
  ``(τ·P)/P``). Reference ``affine`` (base + per_token·N + per_context_token·ctx) has no Rust
  form: both sides get the table ``[[0, base], [cap, base + per_token·cap]]`` (exact for every
  N ≤ cap); the per-context term is dropped on both sides (labelled in the report).
* **Stage timing** (``--stage-timing``, pp.md §3.2). ``equal``: Rust ``stage_timing = "equal"``,
  the reference's default ``tau = T/P``. ``per_stage`` (default): both sides get the stage layers
  of the solved layout and the same extras ``e_s`` (Rust ``analytic_stage_extras_s``, reference
  ``stage_split``): a case's own ``stage_extras_s``, else zero for constant-``tau`` fixtures (their
  closed forms are written for equal stages; P = 3 still splits 27/27/26 layers), else for
  workload cases ``e_0 = 0.02·T_min`` and ``e_last = 0.15·T_min`` (``T_min`` = the smallest
  traversal of the case's T table), so every workload runs on unequal stages.
* **Runner** (``--runner``, pp.md §3.3 A8, DECISIONS.md D32). Cases that do not pin
  ``pipeline.runner`` run under the chosen runner: ``async_v2`` sets ``Q = P + 1`` and the
  default stop (``eos``) on both sides (Rust ``runner``/``async_stop`` in the pipeline section
  and the ``[roles.aggregated.pp]`` table). A sync spec with ``Q = P + 1`` is the depth-only
  sensitivity (Rust ``queue_depth``). Closed forms count batches that carry useful work: a
  batch whose every entry belongs to a request that had already finished when it retired
  (async EOS waste) is excluded and checked separately (``wasted``).
* **KV.** ``[engine].kv_blocks`` must equal the PP layout the Rust side recomputes from the
  model and HBM. The driver solves ``workspace_bytes`` (planner ``resolve_layout``, the same f64
  arithmetic) so the tightest stage holds exactly the spec's ``num_blocks``. The gate model's
  ``max_seq_len`` (the serving ``max_model_len``) is the spec's ``budgets.max_model_len``, by
  default ``num_blocks × block_size``. Rust's hashing block size is at least 16
  (``spotlab::workload::blocks``), so fixtures run at block size 16 (the KV-pressure fixture is
  rescaled ×4 in prompt tokens and caps).
* **CUDA graphs.** Capture sizes are filtered to ``min(2·max_num_seqs, 512,
  max_num_batched_tokens)`` here and passed explicitly to both sides.
* **Arrivals.** Request form (``workload.request.v2``, block size 16; a shared ``prefix``
  maps to shared block ids for its full blocks). Closed-loop clients become session form
  (one session per client, starting at ``start_t + i·stagger_s``, turns chained by
  ``preds`` with ``gap_s = think_s``), replayed with ``composition = { op = "replay" }``.
* **Timeouts.** Rust has one ``[timeouts] t_abandon_s``; only specs whose requests all share
  one ``timeout_s`` (or none) translate.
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
import tomllib
from pathlib import Path

from . import compare as C
from . import load as load_spec
from . import run_spec
from . import workloads as W
from .spec import RUNNERS

REPO = Path(__file__).resolve().parents[2]
BS = 16  # engine / hashing block size used on both sides
CLOSED_FORM_TOL = 1e-9

# ---- catalog ---------------------------------------------------------------------------------
_AWS = None


def aws_instance(name: str) -> dict:
    global _AWS
    if _AWS is None:
        _AWS = tomllib.loads((REPO / "providers/aws.toml").read_text())
    for it in _AWS["instance_type"]:
        if it["name"] == name:
            return it
    raise KeyError(name)


def gbps_to_bytes(g: float) -> float:  # spotlab/src/driver/build/mod.rs
    return g * 1e9 / 8.0


# Candidate hardware per stage, tried in order until the layout fits the KV target.
HARDWARE = [("g6e.4xlarge", 1), ("g6e.12xlarge", 4), ("g6e.48xlarge", 8)]
STREAMS = 16


def raw_link_gbps(inst: dict, tp: int) -> float:
    """Hop rate at transport_efficiency = 1, in Gbps (pp_stage_setup + pp_stage.rs)."""
    nic = inst["nic_total_gbps"]
    if "burst" in inst:
        raise ValueError(f"{inst['name']}: burstable NIC; the gate needs a sustained rate")
    caps = inst.get("nic_protocol_cap_gbps") or {}
    if caps:
        raise ValueError(f"{inst['name']}: protocol caps not handled by the gate driver")
    sf = inst.get("single_flow_gbps", {})
    per_stream = sf.get("ip_placement_group", sf.get("ip"))
    return min(nic, per_stream * STREAMS * tp)


# ---- gate models ---------------------------------------------------------------------------------
LLAMA70B = tomllib.loads((REPO / "catalog/models/llama-3-70b.toml").read_text())
VOCAB = 128_256


def model_toml(max_seq_len: int, fixture: bool) -> str:
    """Llama-70B-class model for the gate. `fixture`: hidden_dim 1 and 8e9 resident params,
    so the wire term vanishes (x≈λ) and small shapes fit any stage count. The analytic traversal
    replaces the pricer, so only layout, KV and wire bytes read the model."""
    d = copy.deepcopy(LLAMA70B)
    d["name"] = "gate-llama70b-fixture" if fixture else "gate-llama70b"
    d["max_seq_len"] = int(max_seq_len)
    if fixture:
        d["hidden_dim"] = 1
        for w in d["weights"]:
            w["active_params"] = w["resident_params"] = 8_000_000_000
    lines = [f'name = "{d["name"]}"', f'hidden_dim = {d["hidden_dim"]}',
             f'max_seq_len = {d["max_seq_len"]}', f'attention_precision = "{d["attention_precision"]}"']
    for w in d["weights"]:
        lines += ["", "[[weights]]"] + [f"{k} = {json.dumps(v)}" for k, v in w.items()]
    for layer in d["layers"]:
        lines += ["", "[[layers]]"] + [f"{k} = {json.dumps(v)}" for k, v in layer.items()]
    return "\n".join(lines) + "\n"


def solve_layout(model_path: Path, P: int, tp: int, hbm_bytes: float, blocks: int, gmu=0.95):
    """workspace_bytes so the tightest stage holds exactly `blocks` (planner arithmetic)."""
    sys.path.insert(0, str(REPO))
    from tools.planner.catalog import load_il_model
    from tools.planner.pp import PPInputs, resolve_layout
    m = load_il_model(model_path)
    inp = PPInputs(VOCAB, False, "bf16")
    kw = dict(tp=tp, ep=1, pp=P, hbm_bytes=hbm_bytes, gpu_memory_utilization=gmu, block_size=BS)
    lay, why = resolve_layout(m, inp, workspace_bytes=0, **kw)
    if lay is None or why:
        return None, why
    need = max(s.weight_bytes_per_rank + s.kv_bytes_per_block_per_rank * (blocks + 0.5)
               for s in lay.stages)
    ws = math.floor(hbm_bytes * gmu - need)
    if ws < 0:
        return None, [f"kv target {blocks} does not fit"]
    lay, why = resolve_layout(m, inp, workspace_bytes=int(ws), **kw)
    if lay is None or why or lay.kv_blocks != blocks:
        return None, why or [f"solved {lay.kv_blocks if lay else None} != {blocks}"]
    return lay.table(), []


# ---- shared spec ---------------------------------------------------------------------------------
def capture_sizes(spec: dict) -> list[int]:
    b = spec["budgets"]
    cg = spec.get("network", {}).get("cudagraph", {})
    mx = min(2 * b.get("max_num_seqs", 256), 512, b["max_num_batched_tokens"])
    sizes = cg.get("capture_sizes") or W.CAPTURE_SIZES
    return sorted({s for s in sizes if s <= mx}) or [1]


STAGE_TIMINGS = ("per_stage", "equal")
WORKLOAD_EXTRAS = (0.02, 0.15)  # per_stage workload cases: (e_0, e_last) as fractions of T_min


def stage_extras(spec: dict, P: int, T) -> list[float]:
    """Per-stage extras e_s of a case under per-stage timing (see the module docstring)."""
    if spec.get("stage_extras_s") is not None:
        ex = [float(e) for e in spec["stage_extras_s"]]
        if len(ex) != P:
            raise ValueError(f"stage_extras_s has {len(ex)} values for P = {P}")
        return ex
    if spec.get("stage_time", {}).get("kind", "constant") == "constant":
        return [0.0] * P
    t_min = min(t for _, t in T) if isinstance(T, list) else float(T)
    ex = [0.0] * P
    ex[0] += WORKLOAD_EXTRAS[0] * t_min
    ex[-1] += WORKLOAD_EXTRAS[1] * t_min
    return ex


def with_runner(spec: dict, runner: str) -> dict:
    """The spec under the gate's runner unless it pins its own (``pipeline.runner``)."""
    if runner not in RUNNERS:
        raise ValueError(f"runner {runner!r}: one of {RUNNERS}")
    pipe = spec["pipeline"]
    if "runner" in pipe or runner == "sync_v1":
        return spec
    s = copy.deepcopy(spec)
    s["pipeline"]["runner"] = runner
    s["pipeline"]["Q"] = s["pipeline"]["P"] + 1
    return s


def shared_inputs(spec: dict, stage_timing: str = "per_stage") -> tuple[dict, dict]:
    """(reference spec, Rust parameters) from one reference-style spec."""
    if stage_timing not in STAGE_TIMINGS:
        raise ValueError(f"stage timing {stage_timing!r}: one of {STAGE_TIMINGS}")
    s = copy.deepcopy(spec)
    case_extras = s.pop("stage_extras_s", None)
    # workload.request.v2 must be sorted by arrival; ties keep list order (stable) on both sides
    if s.get("arrivals"):
        s["arrivals"] = sorted(s["arrivals"], key=lambda a: a["t"])
    P = s["pipeline"]["P"]
    runner = s["pipeline"].get("runner", "sync_v1")
    Q = s["pipeline"].get("Q", P + 1 if runner == "async_v2" else P)
    stop = s["pipeline"].get("async_stop", "eos") if runner == "async_v2" else None
    if runner == "async_v2" and Q != P + 1:
        raise ValueError("async_v2 runs with Q = P + 1")
    if runner == "async_v2":
        s["pipeline"].update(Q=Q, async_stop=stop)
    b = s["budgets"]
    b.setdefault("max_num_seqs", 256)
    b.setdefault("max_num_scheduled_tokens", None)
    b.setdefault("long_prefill_token_threshold", 0)
    cap = b["max_num_batched_tokens"]
    kv = s.setdefault("kv", {})
    kv["block_size"] = BS
    kv.setdefault("num_blocks", 10_000)
    kv["prefix_caching"] = True
    net = s.setdefault("network", {})
    infinite = net.get("link_rate_Bps") is None
    fixture = infinite
    if net.get("rate_schedule"):
        raise ValueError("rate schedules have no run.v2 equivalent in the gate")
    # stage time
    st = s.get("stage_time", {"kind": "constant", "tau": 0.0})
    note = None
    if st["kind"] == "constant":
        T = st["tau"] * P
        rust_T: object = T
        s["stage_time"] = {"kind": "constant", "tau": T / P}
    elif st["kind"] == "affine":
        if st.get("per_seq", 0.0):
            raise ValueError("affine per_seq has no Rust form")
        pts = [[0, st["base"]], [cap, st["base"] + st["per_token"] * cap]]
        rust_T = pts
        s["stage_time"] = {"kind": "table", "points": pts}
        if st.get("per_context_token", 0.0):
            note = (f"affine per_context_token={st['per_context_token']} dropped on both sides "
                    "(Rust's analytic table is in scheduled tokens only)")
    else:  # table
        pts = [list(p) for p in st["points"]]
        if pts[-1][0] < cap:  # Rust clamps above; the reference extends: pin the cap point
            (x0, y0), (x1, y1) = pts[-2], pts[-1]
            pts.append([cap, y1 + (y1 - y0) * (cap - x1) / (x1 - x0)])
        rust_T = pts
        s["stage_time"] = {"kind": "table", "points": pts}
    # model / hardware / KV. The serving limit is the model's max_seq_len, which production
    # passes as max_model_len; a spec may set it below the KV capacity (default: equal).
    max_len = int(b.get("max_model_len") or kv["num_blocks"] * BS)
    longest = max([a["prompt"] + a["output"] for a in s.get("arrivals", [])]
                  + ([s["clients"]["prompt"] + s["clients"]["output"]] if "clients" in s else [0]))
    # Rust serves at the model max_seq_len (= max_len): the same limit on both sides (A8 cap,
    # clip, length stop)
    b["max_model_len"] = max_len
    layout, hw = None, None
    for name, tp in HARDWARE:
        inst = aws_instance(name)
        if inst["gpus"] != tp:
            continue
        hbm = int(round(inst["hbm_gib_per_gpu"] * 2 ** 30))
        mt = model_toml(max_len, fixture)
        tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"ppgate_model_{os.getpid()}.toml"
        tmp.write_text(mt)
        layout, why = solve_layout(tmp, P, tp, hbm, kv["num_blocks"])
        tmp.unlink()
        if layout:
            hw = (name, tp, inst)
            break
    if layout is None:
        raise ValueError(f"no gate hardware fits P={P}, blocks={kv['num_blocks']}")
    name, tp, inst = hw
    raw = raw_link_gbps(inst, tp)
    eff = 1.0 if infinite else net["link_rate_Bps"] / gbps_to_bytes(raw)
    if not 0 < eff <= 1:
        raise ValueError(f"link {net.get('link_rate_Bps')} B/s above {name} TP{tp}")
    # the rate Rust computes: NIC caps and flow cap each scaled by eff
    rate = min(gbps_to_bytes(inst["nic_total_gbps"]) * eff,
               gbps_to_bytes(inst["single_flow_gbps"]["ip_placement_group"] * STREAMS * tp) * eff)
    lam_us = net.get("hop_latency_s", 0.0) * 1e6
    hidden = 1 if fixture else LLAMA70B["hidden_dim"]
    mode = net.get("cudagraph", {}).get("mode", "full_and_piecewise")
    sizes = capture_sizes(s)
    s["network"] = {"hop_latency_s": lam_us * 1e-6, "link_rate_Bps": rate, "tensors": 2,
                    "hidden": hidden, "dtype_bytes": 2,
                    "cudagraph": {"mode": mode, "capture_sizes": sizes,
                                  "max_capture_size": max(sizes)}}
    s.setdefault("engine", {"loop": "vllm"})
    extras = None
    if stage_timing == "per_stage":
        extras = stage_extras(dict(spec, stage_extras_s=case_extras), P, rust_T)
        s["stage_split"] = {"layers": list(layout["stage_layers"]), "extras_s": extras}
    timeouts = {a.get("timeout_s") for a in s.get("arrivals", [])}
    if len(timeouts) > 1:
        raise ValueError("per-request timeouts differ; Rust has one t_abandon_s")
    rust = {"P": P, "tp": tp, "instance": name, "eff": eff, "rate_Bps": rate,
            "lam_us": lam_us, "T": rust_T, "layout": layout, "max_seq_len": max_len,
            "fixture_model": fixture, "mode": {"eager": "none"}.get(mode, mode),
            "capture_sizes": sizes, "timeout_s": timeouts.pop() if timeouts else None,
            "longest_request": longest, "note": note, "stage_timing": stage_timing,
            "stage_extras_s": extras, "runner": runner, "async_stop": stop,
            "queue_depth": Q if runner == "sync_v1" and Q != P else None}
    return s, rust


# ---- Rust inputs -----------------------------------------------------------------------------
def _blocks_for(i: int, prompt: int, prefix: dict | None, prefix_ids: dict) -> list[int]:
    n = math.ceil(prompt / BS)
    out = []
    shared = 0
    if prefix:
        shared = min(prefix["len"], prompt) // BS  # full prefix blocks only
        base = prefix_ids.setdefault(prefix["id"], 10_000_000 * (len(prefix_ids) + 1))
        out = [base + j for j in range(shared)]
    uniq = 1_000_000_000 + i * 100_000
    return out + [uniq + j for j in range(shared, n)]


def write_rust_inputs(d: Path, spec: dict, rust: dict) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.toml").write_text(model_toml(rust["max_seq_len"], rust["fixture_model"]))
    prefix_ids: dict = {}
    arrivals = spec.get("arrivals", [])
    last_t = 0.0
    if "clients" in spec:
        c = spec["clients"]
        form = "session"
        lines = []
        for k in range(c["count"]):
            reqs, parents, ids = [], [], []
            for j in range(c["requests_per_client"]):
                n = math.ceil(c["prompt"] / BS)
                root = len(parents)
                for m in range(n):
                    parents.append(-1 if m == 0 else root + m - 1)
                    ids.append(len(ids))
                rid = f"c{k}_{j}"  # the reference names client requests c<k>_<j>
                reqs.append({"id": rid, "thread": "main", "group": None, "model": "gate",
                             "streaming": True, "input_tokens": c["prompt"],
                             "output_tokens": c["output"], "leaf_block": root + n - 1,
                             "ext_leaf_block": None, "rec_arrival_s": 0.0, "rec_service_s": 0.0,
                             "rec_ttft_s": None,
                             "preds": [] if j == 0 else [{"id": f"c{k}_{j - 1}", "gap_s": c.get("think_s", 0.0)}],
                             "anchor": None})
            start = c.get("start_t", 0.0) + k * c.get("stagger_s", 0.0)
            last_t = max(last_t, start)
            lines.append(json.dumps({"session": f"c{k}", "hash_ns_key": f"c{k}",
                                     "rec_start_offset_s": start, "block_parents": parents,
                                     "block_ids": ids, "requests": reqs}))
        meta = {"schema": "workload.session.v2", "source": "ppgate", "block_size": BS,
                "hash_scope": "session", "max_context": rust["max_seq_len"],
                "context_policy": "none", "duration_s": last_t}
    else:
        form = "request"
        lines = []
        for i, a in enumerate(arrivals):
            lines.append(json.dumps({"id": a["id"], "arrival_s": a["t"], "input_tokens": a["prompt"],
                                     "output_tokens": a["output"],
                                     "blocks": _blocks_for(i, a["prompt"], a.get("prefix"), prefix_ids)}))
            last_t = max(last_t, a["t"])
        meta = {"schema": "workload.request.v2", "source": "ppgate", "block_size": BS,
                "hash_scope": "global", "max_context": rust["max_seq_len"],
                "context_policy": "filter_requests", "duration_s": last_t}
    (d / "workload.jsonl").write_text("\n".join(lines) + "\n")
    (d / "workload.meta.json").write_text(json.dumps(meta))
    b = spec["budgets"]
    lay = rust["layout"]
    T = rust["T"]
    T_toml = repr(float(T)) if not isinstance(T, list) else \
        "[" + ", ".join(f"[{int(n)}, {float(t)!r}]" for n, t in T) + "]"
    sched_cap = b.get("max_num_scheduled_tokens")
    pipe = [f"cudagraph_mode = \"{rust['mode']}\"",
            f"cudagraph_capture_sizes = {rust['capture_sizes']}",
            f"analytic_traversal_s = {T_toml}",
            f"stage_timing = \"{rust['stage_timing']}\""]
    if rust.get("stage_extras_s") is not None:
        pipe.append("analytic_stage_extras_s = [" + ", ".join(repr(float(e)) for e in rust["stage_extras_s"]) + "]")
    if sched_cap is not None:
        pipe.insert(0, f"max_num_scheduled_tokens = {sched_cap}")
    pp_runner = ""
    if rust.get("runner", "sync_v1") != "sync_v1":
        pipe += [f"runner = \"{rust['runner']}\"", f"async_stop = \"{rust['async_stop']}\""]
        pp_runner = f"runner = \"{rust['runner']}\"\nasync_stop = \"{rust['async_stop']}\"\n"
    elif rust.get("queue_depth") is not None:
        pipe.append(f"queue_depth = {rust['queue_depth']}")
    e = lay["expect"]
    t_end = last_t + 1.0
    t_abandon = rust["timeout_s"] if rust["timeout_s"] is not None else 1e9
    toml = f'''schema = "run.v2"
experiment = "ppgate"
mode = "failure_free"
rep = 0
seed_base = 1
provider = "{REPO / 'providers/aws.toml'}"
zone = "us-east-1a"

[engine]
model = "{d / 'model.toml'}"
hardware = "auto"
kv_blocks = {e['kv_blocks']}
[engine.scheduler]
max_num_batched_tokens = {b['max_num_batched_tokens']}
max_num_seqs = {b['max_num_seqs']}
enable_chunked_prefill = true
long_prefill_token_threshold = {b['long_prefill_token_threshold']}
block_size = {BS}
policy = "fcfs"
admission = "full_sequence"
enable_prefix_caching = true
[engine.scheduler.pipeline]
{chr(10).join(pipe)}

[workload]
file = "{d / 'workload.jsonl'}"
form = "{form}"
composition = {{ op = "replay" }}

[windows]
t_warm_s = 0
t_end_s = {t_end!r}

[[slo]]
name = "interactive"
ttft = {{ a_s = 1e9, b_s_per_input_token = 0.0 }}
tpot_max_s = 1e9

[timeouts]
t_abandon_s = {t_abandon!r}

[candidate]
policy = "vllm_restart"
[candidate.aggregated]
instance_type = "{rust['instance']}"
tp = {rust['tp']}
pp = {rust['P']}
multi_instance = "pp"
replicas = 1
spot_fraction = 0.0
standby = 0

[lifecycle]
boot_s = 10
init_s = 5
promotion_latency_s = 3

[network]
transport_efficiency = {rust['eff']!r}
pp_hop_latency_us = {rust['lam_us']!r}
pp_hop_streams = {STREAMS}

[runs]
artifacts = {{ requests = "full" }}

[environment]
process = {{ name = "none" }}
victim = "fraction"
discount = 0.6

[roles.aggregated.pp]
stage_layers = {lay['stage_layers']}
vocab_size = {lay['vocab_size']}
tie_word_embeddings = false
embedding_precision = "bf16"
gpu_memory_utilization = {lay['gpu_memory_utilization']!r}
hbm_bytes = {lay['hbm_bytes']}
workspace_bytes = {lay['workspace_bytes']}
stage_timing = "{rust['stage_timing']}"
{pp_runner}[roles.aggregated.pp.expect]
kv_heads_per_rank = {e['kv_heads_per_rank']}
kv_head_copies = {e['kv_head_copies']}
weight_bytes_per_rank = {e['weight_bytes_per_rank']}
kv_bytes_per_block_per_rank = {e['kv_bytes_per_block_per_rank']}
kv_blocks = {e['kv_blocks']}
'''
    p = d / "run.toml"
    p.write_text(toml)
    return p


# ---- running ---------------------------------------------------------------------------------------
def run_reference(spec: dict, out: Path) -> float:
    t0 = time.time()
    sim = run_spec(load_spec_dict(spec))
    sim.write(out)
    return time.time() - t0


def load_spec_dict(d: dict):
    from .spec import parse
    return parse(d)


def run_rust(binary: Path, cfg: Path, outdir: Path, trace: Path, args: tuple = ()) -> tuple[float, str]:
    env = dict(os.environ, SPOTLAB_PP_TRACE=str(trace))
    t0 = time.time()
    p = subprocess.run([str(binary), *args, str(cfg), str(outdir)], env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"spotlab-run failed ({p.returncode}): {p.stderr[-4000:]}")
    return time.time() - t0, p.stderr[-2000:]


# ---- cases ------------------------------------------------------------------------------------------
def _fx(P=4, cap=4, sched_cap=None, thr=0, blocks=10_000, tau=1.0, arrivals=(), net=None, **kw):
    d = {"pipeline": {"P": P, "Q": P},
         "budgets": {"max_num_batched_tokens": cap, "max_num_scheduled_tokens": sched_cap,
                     "long_prefill_token_threshold": thr, "max_num_seqs": 256},
         "kv": {"num_blocks": blocks, "block_size": BS},
         "stage_time": {"kind": "constant", "tau": tau},
         "network": net or {"hop_latency_s": 0.0, "link_rate_Bps": None},
         "engine": {"loop": "vllm"}, "arrivals": list(arrivals)}
    d.update(kw)
    return d


def _a(id, t, prompt, output=1, **kw):
    return {"id": id, "t": t, "prompt": prompt, "output": output, **kw}


def fixtures() -> list[dict]:
    """pp.md §8.3 deterministic fixtures and §8.4 closed forms, with their expected values.
    `expect` holds closed-form checks (`retire` list in units of tau, `ttft`, `itl`), evaluated
    on both traces with the wire residue x = λ + bytes/r added where pp.md assumes x = 0."""
    F = []

    def add(name, spec, **expect):
        spec["case"] = name
        F.append({"name": name, "kind": "fixture", "spec": spec, "expect": expect})

    add("fx_four_chunks", _fx(P=4, cap=4, arrivals=[_a("a", 0.0, 16)]),
        retire=[4, 5, 6, 7], ttft={"a": 7})
    add("fx_eight_chunks", _fx(P=4, cap=4, arrivals=[_a("a", 0.0, 32)]),
        retire=list(range(4, 12)), ttft={"a": 11})
    add("fx_270k_33_chunks", _fx(P=16, cap=8192, blocks=20_000, arrivals=[_a("a", 0.0, 270_336)]),
        retire=list(range(16, 49)), ttft={"a": 48}, nbatches=33)
    add("fx_link_bound_p3", _fx(P=3, cap=4, tau=0.0, net={"hop_latency_s": 1.0, "link_rate_Bps": None},
                                arrivals=[_a("a", 0.0, 24)]),
        retire_x=[2, 4, 6], interval_x=2, middle_alternates=True)
    # 9 uniform decode rows on Llama-70B PP2: 9 one-block prompts, 2 output tokens each
    nine = [_a(f"d{i}", 0.0, 16, 2) for i in range(9)]
    for mode, wb in (("full_and_piecewise", 524_288), ("eager", 294_912)):
        net = {"hop_latency_s": 100e-6, "link_rate_Bps": 2.5e9,
               "cudagraph": {"mode": mode, "capture_sizes": W.CAPTURE_SIZES}}
        add(f"fx_wire_9rows_{mode}", _fx(P=2, cap=2048, tau=0.01, net=net, arrivals=nine),
            decode_wire_bytes=wb, decode_rows=9)
    add("fx_cap10_carry", _fx(P=2, cap=10, arrivals=[_a(n, 0.0, 6) for n in "ABC"]),
        entries_prefix=[[["A", 0, 6], ["B", 0, 4]], [["B", 4, 2], ["C", 0, 6]]], max_tokens=10)
    add("fx_20tok_alone", _fx(P=2, cap=16, sched_cap=10, thr=4, arrivals=[_a("a", 0.0, 20)]),
        entries_prefix=[[["a", 0, 10]], [["a", 10, 10]]], max_tokens=10)
    add("fx_20tok_threshold", _fx(P=2, cap=16, sched_cap=10, thr=4,
                                  arrivals=[_a("a", 0.0, 20), _a("b", 0.0, 20)]),
        entries_prefix=[[["a", 0, 4], ["b", 0, 4]], [["a", 4, 4], ["b", 4, 4]]], max_tokens=10,
        max_entry=4)
    add("fx_20tok_input_cap_only", _fx(P=2, cap=16, arrivals=[_a("a", 0.0, 20)]),
        entries_prefix=[[["a", 0, 16]], [["a", 16, 4]]])
    # KV pressure (tools/tests _kv_pressure_spec at block size 4, rescaled x4 to block size 16)
    add("fx_kv_pressure", _fx(P=3, cap=32, blocks=5,
                              arrivals=[_a("A", 0.0, 16, 4), _a("B", 0.0, 64, 2), _a("C", 0.5, 8, 1)]))
    # timeout while the final prompt chunk is in flight
    add("fx_timeout_final_chunk", _fx(P=4, cap=4, blocks=10,
                                      arrivals=[_a("A", 0.0, 16, 3, timeout_s=5.5)]),
        retire=[4, 5, 6, 7], no_tokens=["A"], nbatches=4)
    # same, with a follower arriving after the cancel: the cancelled request's in-flight
    # batches must keep occupying their stages (A5), so B's first batch waits behind them
    add("fx_timeout_with_follower", _fx(P=4, cap=4, blocks=10,
                                        arrivals=[_a("A", 0.0, 16, 3, timeout_s=5.5),
                                                  _a("B", 5.6, 4, 1, timeout_s=5.5)]),
        retire=[4, 5, 6, 7], no_tokens=["A"])
    # §3.3 A4: only FULL blocks up to computed + scheduled are published at schedule time.
    # A's first chunk is 10 positions (threshold), so B (same 64-token prefix) has no hit yet.
    pre = {"id": "sys", "len": 64}
    add("fx_prefix_partial_block", _fx(P=2, cap=64, thr=10,
                                       arrivals=[_a("A", 0.0, 64, 1, prefix=pre),
                                                 _a("B", 0.0, 64, 1, prefix=pre)]),
        entries_prefix=[[["A", 0, 10], ["B", 0, 10]]])
    # §6.2 order: a timeout due exactly when the final chunk's last hop lands. The hop result
    # completes first, the timeout settles, the last stage's compute is physical only (A5): the
    # request must commit no token. `tie_timeout` = (batch, boundary) whose hop end is the timeout.
    F.append({"name": "fx_timeout_at_hop_end", "kind": "fixture",
              "spec": dict(_fx(P=2, cap=4, blocks=10, net={"hop_latency_s": 0.5, "link_rate_Bps": None},
                               arrivals=[_a("A", 0.0, 8, 3)]), case="fx_timeout_at_hop_end"),
              "tie_timeout": (1, 0), "expect": {"no_tokens": ["A"]}})
    # Zero-duration variant: tau = 0, so the last stage's compute would complete at the hop
    # end itself. §6.2 settles the tied timeout before any compute starts: no token, and the
    # batch still retires at its physical time.
    F.append({"name": "fx_timeout_tie_zero_tau", "kind": "fixture",
              "spec": dict(_fx(P=2, cap=64, tau=0.0, blocks=10,
                               net={"hop_latency_s": 1.0, "link_rate_Bps": None},
                               arrivals=[_a("A", 0.0, 4, 1)]), case="fx_timeout_tie_zero_tau"),
              "tie_timeout": (0, 0), "expect": {"no_tokens": ["A"], "nbatches": 1,
                                                # A8: the placeholder decode is formed at t = 0
                                                "async": {"nbatches": 2}}})
    # §3.3 A4 / vLLM BlockPool: a finished request's FULL output blocks are hashed, so they
    # join the LRU tail when freed (only its partial last block goes to the head). 6 blocks:
    # V caches a 2-block prefix; F (1 prompt + 1 full output + 1 partial block) finishes; N
    # needs 3 fresh blocks; W re-sends V's prefix. Reference (A4): N evicts V's second block,
    # W hits 16 tokens. If output blocks are freed unhashed (head), N reuses them instead and
    # W hits 32.
    pv = {"id": "pv", "len": 32}
    add("fx_output_block_lru", _fx(P=2, cap=64, blocks=6, arrivals=[
        _a("V", 0.0, 32, 1, prefix=pv), _a("F", 100.0, 16, 18), _a("N", 200.0, 48, 1),
        _a("W", 300.0, 33, 1, prefix=pv)]))
    # Same, but F's output block fills exactly at its last scheduled position (17 outputs:
    # positions 16..31), so no later allocation follows. vLLM's allocate_slots caches that
    # block when position 31 is scheduled (computed + scheduled = 32); it is hashed when F
    # frees it and joins the LRU tail. Reference: W hits 16 tokens.
    add("fx_output_block_filled_last", _fx(P=2, cap=64, blocks=6, arrivals=[
        _a("V", 0.0, 32, 1, prefix=pv), _a("F", 100.0, 16, 17), _a("N", 200.0, 48, 1),
        _a("W", 300.0, 33, 1, prefix=pv)]))
    # §3.3 A4 / vLLM BlockPool: eviction takes ONE block at a time from the free-queue head.
    # 6 blocks. Z caches block 0 of prefix p64 (16 tokens); V extends the same prefix to 4
    # blocks (a prefix-tree path of two segments: [0] shared with Z, [1..3] V's own) and frees
    # them tail first; N needs 3 blocks: the 2 never-used ones and V's block 3. W re-sends
    # p64: reference hits 48 tokens. Evicting V's whole [1..3] segment would leave 16.
    p64 = {"id": "p64", "len": 64}
    add("fx_lru_single_block_eviction", _fx(P=2, cap=128, blocks=6, arrivals=[
        _a("Z", 0.0, 16, 1, prefix={"id": "p64", "len": 16}), _a("V", 100.0, 64, 1, prefix=p64),
        _a("N", 200.0, 48, 1), _a("W", 300.0, 65, 1, prefix=p64)]))
    # §3.3 A4 / vLLM BlockHashToBlockMap: duplicate copies. A and B compute the same 16-token
    # block in 10-token chunks (no hit at admission), so both copies are cached. A finishes
    # (its copy is free, the first inserted); U recycles that block; C (prefix + 1 token)
    # must still hit B's live copy (16 tokens), not miss because the hash was dropped.
    p16 = {"id": "p16", "len": 16}
    add("fx_duplicate_copy_survives", _fx(P=2, cap=64, thr=10, blocks=3, arrivals=[
        _a("A", 0.0, 16, 1, prefix=p16), _a("B", 0.0, 16, 20, prefix=p16),
        _a("U", 8.0, 10, 1), _a("C", 12.0, 17, 1, prefix=p16)]))
    # A and B start X independently. When A needs a decode slot, it preempts B,
    # whose blocks [X', Y] are released. A's slot evicts Y while A still holds X.
    px = {"id": "dup-order", "len": 16}
    pxy = {"id": "dup-order", "len": 32}
    add("fx_duplicate_mixed_release_order", _fx(P=3, cap=24, thr=11, blocks=3, arrivals=[
        _a("A", 0.0, 16, 2, prefix=px),
        _a("B", 0.0, 32, 1, prefix=pxy),
        _a("probe", 30.0, 33, 1, prefix=pxy)]),
        first_starts={"A": 0, "B": 0, "probe": 16})
    # Both copies of X are resident before A and Z finish. B later cancels.
    # Free order is X, Z, X'.
    # H hits the first X and needs one more slot. This evicts Z, which V probes.
    pz = {"id": "dup-order-z", "len": 16}
    add("fx_duplicate_hit_preserves_copy_age", _fx(P=4, cap=39, thr=15, blocks=3, arrivals=[
        _a("A", 0.0, 16, 1, prefix=px, timeout_s=6.1),
        _a("Z", 0.0, 16, 1, prefix=pz, timeout_s=6.1),
        _a("B", 0.1, 16, 1, prefix=px, timeout_s=6.1),
        _a("H", 20.0, 17, 1, prefix=px, timeout_s=6.1),
        _a("V", 30.0, 17, 1, prefix=pz, timeout_s=6.1)]),
        first_starts={"A": 0, "B": 0, "H": 16, "V": 0})
    # §8.4 closed form: single dependent decode, TPOT = P tau + (P-1) x
    for P, tau, x in ((2, 1.0, 0.25), (4, 0.5, 0.1), (3, 0.2, 0.7)):
        add(f"fx_closed_form_P{P}", _fx(P=P, cap=64, tau=tau,
                                        net={"hop_latency_s": x, "link_rate_Bps": None},
                                        arrivals=[_a("a", 0.0, 8, 5)]),
            closed_form={"P": P, "tau": tau, "lam": x})
    # Per-stage timing (pp.md §3.2): unequal stage times from explicit extras e_s (zero layers'
    # share differences at P = 4; 27/27/26 layers at P = 3). Under --stage-timing equal the
    # extras are ignored and the same expectations reduce to the equal split.
    # Lone request: TTFT and every ITL = sum tau_s + (P-1) x = T + (P-1) x, whatever the split.
    for P, tau, x, ex in ((4, 1.0, 0.25, [0.2, 0.0, 0.0, 1.0]), (3, 0.2, 0.7, [0.05, 0.0, 0.3])):
        add(f"fx_unequal_lone_P{P}", _fx(P=P, cap=64, tau=tau, net={"hop_latency_s": x, "link_rate_Bps": None},
                                         arrivals=[_a("a", 0.0, 8, 5)], stage_extras_s=ex),
            closed_form={"P": P, "tau": tau, "lam": x})
    # Saturated: a long chunked prompt keeps every stage busy; after the fill one batch retires
    # every max_s(tau_s + k_s x), k_s = the hops a stage holds the batch across (1 at the ends,
    # 2 in the middle): 1 / max tau_s at x = 0.
    add("fx_unequal_saturated_P4", _fx(P=4, cap=4, tau=1.0, arrivals=[_a("a", 0.0, 48)],
                                       stage_extras_s=[0.2, 0.0, 0.0, 1.0]),
        saturated={"after": 4}, nbatches=12)
    add("fx_unequal_saturated_P3_hops", _fx(P=3, cap=4, tau=1.0, net={"hop_latency_s": 0.1, "link_rate_Bps": None},
                                            arrivals=[_a("a", 0.0, 48)], stage_extras_s=[0.0, 0.0, 0.5]),
        saturated={"after": 3}, nbatches=12)
    # Async V2 (pp.md §3.3 A8, DECISIONS.md D32). Depth change in isolation: sync V1 at
    # Q = P + 1 keeps sync eligibility, so the fill and the lone decode are unchanged.
    add("fx_depth_only_q_p_plus_1", _fx(P=4, cap=4, arrivals=[_a("a", 0.0, 16, 2)],
                                        pipeline={"P": 4, "Q": 5, "runner": "sync_v1"}),
        retire=[4, 5, 6, 7, 11], ttft={"a": 7}, nbatches=5)
    # Lone decode under async V2: the next decode is formed P steps later, before the previous
    # token returns, and stage 0 waits for it (sampled-token ring): TPOT is unchanged.
    # EOS wastes exactly one decode after the last token; max_tokens wastes none.
    lone = dict(P=4, cap=64, tau=1.0, net={"hop_latency_s": 0.25, "link_rate_Bps": None},
                arrivals=[_a("a", 0.0, 64, 4)])
    add("fx_async_stop_eos", _fx(**lone, pipeline={"P": 4, "Q": 5, "runner": "async_v2",
                                                   "async_stop": "eos"}),
        closed_form={"P": 4, "tau": 1.0, "lam": 0.25}, nbatches=4, raw_nbatches=5,
        wasted={"a": 1}, chained=True, steps=[1, 5, 9, 13, 17])
    add("fx_async_stop_max_tokens", _fx(**lone, pipeline={"P": 4, "Q": 5, "runner": "async_v2",
                                                          "async_stop": "max_tokens"}),
        closed_form={"P": 4, "tau": 1.0, "lam": 0.25}, nbatches=4, raw_nbatches=4,
        wasted={"a": 0}, chained=True, steps=[1, 5, 9, 13])
    # Preemption with placeholders: 4 blocks; C is preempted while its prefill token is in
    # flight (one placeholder) and B later mid-decode; stale tokens still arrive and both
    # recompute from position 0 once the drain completes.
    add("fx_async_preempt_placeholders",
        _fx(P=2, cap=64, blocks=4, arrivals=[_a("A", 0.0, 16, 20), _a("B", 0.0, 16, 20),
                                             _a("C", 0.0, 16, 4)],
            pipeline={"P": 2, "Q": 3, "runner": "async_v2", "async_stop": "eos"}),
        recomputed=["B", "C"])
    # Review fixes (pp.md §3.3 A8 revised Dec 6); each fails under the pre-revision rules.
    def a2(stop="eos"):
        return {"P": 2, "Q": 3, "runner": "async_v2", "async_stop": stop}
    # EOS cap = max_model_len - prompt (32 - 31 = 1): the cap is reached by the prefill
    # token, so the skip fires and nothing is wasted (was: one wasted decode).
    add("fx_async_eos_cap_at_max_model_len",
        _fx(P=2, cap=64, blocks=2, arrivals=[_a("A", 0.0, 31, 1)], pipeline=a2()),
        raw_nbatches=1, wasted={"A": 0})
    # Need-sampled mask: A's final prefill row samples its capped last token (1 + 1 >= 1 + 1),
    # so its slot holds no needed row; B's last chunk does not wait for it (was: ring_dep 0).
    add("fx_async_ring_prefill_cap_mask",
        _fx(P=2, cap=1, blocks=100, arrivals=[_a("A", 0.0, 1, 1), _a("B", 0.0, 2, 1)],
            pipeline=a2("max_tokens")),
        ring_deps=[None, None, None])
    # Ring liveness: B's EOS decode (step 3) is dead once B's token arrives, so A's second
    # chunk (step 5) does not wait for it (a ring that ignores liveness gives ring_dep 1).
    add("fx_async_ring_skips_dead_sampler",
        _fx(P=2, cap=8, blocks=100, arrivals=[_a("B", 0.0, 3, 1, timeout_s=2.5),
                                              _a("A", 0.5, 10, 5, timeout_s=2.5)],
            pipeline=a2()),
        ring_deps=[None, 0, None, None])
    # Cleanup step: A's finish puts its id in the next (zero-row) step, which consumes a
    # step number; B arriving later starts after it (was: steps 6, 8, 10).
    add("fx_async_cleanup_step",
        _fx(P=2, cap=64, arrivals=[_a("A", 0.0, 16, 2), _a("B", 50.0, 16, 2)], pipeline=a2()),
        steps=[1, 3, 5, 7, 9, 11])
    # Same for an abort (timeout) id: one cleanup step after the cancellation (was: 4, 6).
    add("fx_async_abort_cleanup",
        _fx(P=2, cap=64, arrivals=[_a("A", 0.0, 16, 3, timeout_s=1.5),
                                   _a("B", 50.0, 16, 2, timeout_s=1.5)], pipeline=a2()),
        steps=[1, 3, 5, 7])
    # Serving limit below KV capacity (A8 length stop, vLLM check_stop): served at 32 tokens
    # with 100 blocks, a 31-token prompt with a 2-token trace stops at its first output (was:
    # stalled, the clip allowing no row for its second token).
    for stop in ("eos", "max_tokens"):
        fx = _fx(P=2, cap=64, blocks=100, arrivals=[_a("A", 0.0, 31, 2), _a("B", 0.0, 8, 3)],
                 pipeline=a2(stop))
        fx["budgets"]["max_model_len"] = 32
        add(f"fx_async_model_len_stop_{stop}", fx, raw_nbatches=4 if stop == "eos" else 3,
            outputs={"A": 1, "B": 3}, wasted={"A": 0})
    # Output-arrival caching: F's last output block fills at its final (capped) token, which
    # is never scheduled; vLLM caches it when the token arrives, so it is hashed when freed
    # and joins the LRU tail: N evicts V's second block, W hits 16 (was: 32).
    add("fx_async_output_arrival_publish", _fx(P=2, cap=64, blocks=6, arrivals=[
        _a("V", 0.0, 32, 1, prefix=pv), _a("F", 100.0, 16, 17), _a("N", 200.0, 48, 1),
        _a("W", 300.0, 33, 1, prefix=pv)], pipeline=a2("max_tokens")),
        first_starts={"W": 16})
    return F


def workload_cases(scale: float, seed: int) -> list[dict]:
    return [{"name": n, "kind": "workload", "spec": f(scale=scale, seed=seed), "expect": {}}
            for n, f in W.CASES.items()]


# ---- checks -----------------------------------------------------------------------------------------
def _x(tr: C.Trace, b: dict, i: int) -> float:
    h = next(h for h in b["hops"] if h["boundary"] == i)
    return h["end"] - h["start"]


def wasted_entries(tr: C.Trace) -> set:
    """ids of entries of a finished request that retired after its final token (async V2 EOS
    waste, pp.md §3.3 A8); none under sync V1."""
    out = set()
    for b in tr.batches:
        for e in b["entries"]:
            r = tr.requests.get(e["req"], {})
            tt = r.get("token_times") or []
            if (r.get("status") == "finished" and tt and b["retire_t"] is not None
                    and b["retire_t"] > tt[-1]):
                out.add(id(e))
    return out


def closed_form_checks(tr: C.Trace, spec: dict, exp: dict) -> list[str]:
    """pp.md closed forms on one trace; x is the trace's own hop duration (λ + residue)."""
    bad = []
    if spec["pipeline"].get("runner") == "async_v2":  # async-specific expectations
        exp = {**exp, **exp.get("async", {})}
    P = spec["pipeline"]["P"]
    tau = spec["stage_time"].get("tau", 0.0)
    raw = tr.batches
    wasted = wasted_entries(tr)
    # batches with useful work (async EOS waste excluded; every batch under sync)
    bs = [b for b in raw if not b["entries"] or not all(id(e) in wasted for e in b["entries"])]
    if "raw_nbatches" in exp and len(raw) != exp["raw_nbatches"]:
        bad.append(f"raw batches {len(raw)} != {exp['raw_nbatches']}")
    for rid, want in exp.get("wasted", {}).items():
        got = sum(1 for b in raw for e in b["entries"] if e["req"] == rid and id(e) in wasted)
        if got != want:
            bad.append(f"{rid} wasted entries {got} != {want}")
    if "steps" in exp and [b.get("step") for b in raw] != exp["steps"]:
        bad.append(f"steps {[b.get('step') for b in raw]} != {exp['steps']}")
    for rid, want in exp.get("outputs", {}).items():
        got = len(tr.requests.get(rid, {}).get("token_times") or [])
        if got != want:
            bad.append(f"{rid} outputs {got} != {want}")
    if "ring_deps" in exp and [b.get("ring_dep") for b in raw] != exp["ring_deps"]:
        bad.append(f"ring_deps {[b.get('ring_dep') for b in raw]} != {exp['ring_deps']}")
    if exp.get("chained"):
        for p, q in zip(raw, raw[1:]):
            if not (q["submit_t"] < p["retire_t"]) or q.get("ring_dep") != p["seq"]:
                bad.append(f"batch {q['seq']}: not formed before {p['seq']} retired / ring_dep "
                           f"{q.get('ring_dep')}")
            c0 = (q.get("compute") or [[None]])[0][0]
            if c0 is not None and abs(c0 - p["retire_t"]) > 1e-9 * max(1.0, p["retire_t"]):
                bad.append(f"batch {q['seq']}: stage 0 starts at {c0}, not at {p['seq']}'s retirement")
    for rid in exp.get("recomputed", []):
        # a re-admission rewinds below the frontier (to 0 or to a prefix hit)
        spans = [(e["start"], e["start"] + e["count"]) for b in raw for e in b["entries"] if e["req"] == rid]
        if not any(a < max(e for _, e in spans[:k]) for k, (a, _) in enumerate(spans) if k):
            bad.append(f"{rid} never recomputed (spans {spans[:6]})")
    xs = [h["end"] - h["start"] for b in bs for h in b["hops"] if h["end"] is not None] or [0.0]
    xmax = max(xs)

    def near(a, b, slack):
        return a is not None and abs(a - b) <= slack + 1e-9 * max(1.0, abs(b))

    if "nbatches" in exp and len(bs) != exp["nbatches"]:
        bad.append(f"batches {len(bs)} != {exp['nbatches']}")
    if "retire" in exp:
        got = [b["retire_t"] for b in bs]
        for k, want in enumerate(exp["retire"]):
            # each retirement carries at most (k+P-1) wire residues
            if k >= len(got) or not near(got[k], want * tau, (k + P) * P * xmax):
                bad.append(f"retire[{k}] {got[k] if k < len(got) else None} != {want}*tau (x<={xmax:.3g})")
    if "ttft" in exp:
        for rid, want in exp["ttft"].items():
            r = tr.requests.get(rid, {})
            if r.get("ttft") is None or not near(r["ttft"], want * tau, (want + P) * P * xmax):
                bad.append(f"ttft[{rid}] {r.get('ttft')} != {want}*tau")
    if "retire_x" in exp:
        got = [b["retire_t"] for b in bs]
        x = _x(tr, bs[0], 0)
        for k, want in enumerate(exp["retire_x"]):
            if not near(got[k], want * x, 0):
                bad.append(f"retire[{k}] {got[k]} != {want}x (x={x})")
        gaps = [q - p for p, q in zip(got, got[1:])]
        if any(not near(g, exp["interval_x"] * x, 0) for g in gaps):
            bad.append(f"retire intervals {sorted(set(round(g, 12) for g in gaps))} != {exp['interval_x']}x")
    if exp.get("middle_alternates"):
        seq = []
        for b in bs[:3]:
            h = {h["boundary"]: h for h in b["hops"]}
            seq += [(h[0]["start"], h[0]["end"]), (h[1]["start"], h[1]["end"])]
        if any(not near(seq[i][1], seq[i + 1][0], 0) for i in range(len(seq) - 1)):
            bad.append(f"middle stage does not alternate recv/send back to back: {seq}")
    if "decode_wire_bytes" in exp:
        dec = [b for b in bs if b["entries"] and all(e["count"] == 1 for e in b["entries"])
               and len(b["entries"]) == exp["decode_rows"]]
        if not dec:
            bad.append("no 9-row uniform decode batch")
        for b in dec:
            for h in b["hops"]:
                if h["wire_bytes"] != exp["decode_wire_bytes"]:
                    bad.append(f"decode wire_bytes {h['wire_bytes']} != {exp['decode_wire_bytes']}")
                want = spec["network"]["hop_latency_s"] + h["wire_bytes"] / spec["network"]["link_rate_Bps"]
                if not near(h["end"] - h["start"], want, 0):
                    bad.append(f"decode hop {h['end'] - h['start']} != {want}")
    if "entries_prefix" in exp:
        got = [[[e["req"], e["start"], e["count"]] for e in b["entries"]] for b in bs]
        if got[:len(exp["entries_prefix"])] != exp["entries_prefix"]:
            bad.append(f"entries {got[:len(exp['entries_prefix'])]} != {exp['entries_prefix']}")
    for rid, want in exp.get("first_starts", {}).items():
        got = next((e["start"] for b in bs for e in b["entries"] if e["req"] == rid), None)
        if got != want:
            bad.append(f"{rid} first start {got} != {want}")
    if "max_tokens" in exp and any(sum(e["count"] for e in b["entries"]) > exp["max_tokens"] for b in bs):
        bad.append(f"a batch exceeds {exp['max_tokens']} tokens")
    if "max_entry" in exp and any(e["count"] > exp["max_entry"] for b in bs for e in b["entries"]):
        bad.append(f"an entry exceeds the threshold {exp['max_entry']}")
    if "no_tokens" in exp:
        for rid in exp["no_tokens"]:
            if tr.requests.get(rid, {}).get("token_times"):
                bad.append(f"{rid} committed tokens after cancel")
    if "saturated" in exp:
        # the expected period from the shared spec: tau_s from its stage split (reference
        # formula; equal split without one) and this trace's own hop durations
        T = P * tau
        split = spec.get("stage_split")
        if split:
            from .spec import StageSplit
            taus = StageSplit(split["layers"], split["extras_s"]).taus(T)
        else:
            taus = [T / P] * P
        k = [(s > 0) + (s < P - 1) for s in range(P)]
        want = max(t + ks * xmax for t, ks in zip(taus, k))
        got = [b["retire_t"] for b in bs]
        gaps = [q - p for p, q in zip(got, got[1:])][exp["saturated"]["after"]:]
        if not gaps or any(not near(g, want, 0) for g in gaps):
            bad.append(f"saturated retire intervals {sorted(set(round(g, 9) for g in gaps))} != "
                       f"max_s(tau_s + k_s x) = {want}")
    if "closed_form" in exp:
        cf = exp["closed_form"]
        r = tr.requests["a"]
        # token k comes from the k-th batch: P tau + sum of that batch's (P-1) hop times
        want = [cf["P"] * cf["tau"] + sum(h["end"] - h["start"] for h in b["hops"]) for b in bs]
        got = [r["ttft"]] + list(r["itl"])
        if len(got) != len(want) or any(not near(g, w, 0) for g, w in zip(got, want)):
            bad.append(f"TTFT+ITL {got} != P tau + (P-1) x per batch {want}")
    return bad


# ---- main -----------------------------------------------------------------------------------------
def run_case(case: dict, root: Path, binary: Path, stage_timing: str = "per_stage",
             runner: str = "sync_v1") -> dict:
    d = root / case["name"]
    d.mkdir(parents=True, exist_ok=True)
    rep = {"case": case["name"], "kind": case["kind"], "stage_timing": stage_timing}
    try:
        ref_spec, rust = shared_inputs(with_runner(case["spec"], runner), stage_timing)
        rep["runner"] = rust["runner"]
    except ValueError as e:
        rep.update(status="blocked", reason=str(e))
        return rep
    if case.get("tie_timeout"):
        k, i = case["tie_timeout"]
        probe = run_spec(load_spec_dict(ref_spec))
        t_hop = next(h["end"] for h in probe.batches[k].hops if h["boundary"] == i)
        a0 = ref_spec["arrivals"][0]
        a0["timeout_s"] = t_hop - a0["t"]
        rust["timeout_s"] = a0["timeout_s"]
        rep["tie_time"] = t_hop
    (d / "ref_spec.json").write_text(json.dumps(ref_spec, indent=1))
    cfg = write_rust_inputs(d, ref_spec, rust)
    rep["shared"] = {k: v for k, v in rust.items() if k != "layout"}
    rep["shared"]["kv_blocks"] = rust["layout"]["expect"]["kv_blocks"]
    rep["shared"]["workspace_bytes"] = rust["layout"]["workspace_bytes"]
    rep["ref_wall_s"] = run_reference(ref_spec, d / "ref.jsonl")
    try:
        rep["rust_wall_s"], _ = run_rust(binary, cfg, d / "rust_out", d / "rust_raw.jsonl")
    except RuntimeError as e:
        rep.update(status="rust_error", reason=str(e))
        return rep
    raw = C.read_jsonl(d / "rust_raw.jsonl")
    sim_records = C.adapt_spotlab(raw, ref_spec)
    with (d / "rust.jsonl").open("w") as f:
        for r in sim_records:
            f.write(json.dumps(r) + "\n")
    ref, sim = C.load_trace(d / "ref.jsonl"), C.Trace(sim_records)
    g = C.gate(ref, sim)
    g["events"] = C.compare_events(ref, sim)
    g["link_rate_check"] = sim.meta.get("observed_link_rate_Bps")
    rep["gate"] = g
    if case["kind"] == "fixture":
        rep["closed_form"] = {"reference": closed_form_checks(ref, ref_spec, case["expect"]),
                              "rust": closed_form_checks(sim, ref_spec, case["expect"])}
        rep["passed"] = g["events"]["equal"] and g["passed"] and not any(rep["closed_form"].values())
    else:
        rep["passed"] = g["passed"]
    rep["status"] = "pass" if rep["passed"] else "fail"
    return rep


# ---- P/D hand-off fixtures (PP package 4, pp.md §6.7) ----------------------------------------------
PD_DECODE_BLOCKS = 4000  # decoder KV (fits a g6e.4xlarge with the fixture model); nothing is evicted
PD_TOL = 1e-6


def pd_fixtures() -> list[dict]:
    """P/D cases: a PP prefill (constant stage time, infinite hop link) hands off to one PP1
    decoder over the `ip` protocol. Checked against the independent model `pd.run_pd`: every
    request's prefill retirement (the reference sim with one output token), hand-off bytes
    (prefix skip), per-request landing (legs under shared-ingress max-min and the per-flow cap),
    and a first token strictly after landing (the decoder's recomputed row)."""
    F = []

    def add(name, spec):
        spec["case"] = name
        F.append({"name": name, "kind": "pd_fixture", "spec": spec})

    # One hand-off: two 40-layer legs, each at the per-flow cap (2 x cap < the decoder ingress).
    add("pd_lone_p2", _fx(P=2, cap=64, tau=0.25, arrivals=[_a("r0", 0.0, 256, output=4)]))
    # Overlapping hand-offs of 3 uneven legs each (27/27/26 layers): six legs share the decoder
    # ingress (ingress-bound, below the per-flow cap), then fewer as legs finish.
    add("pd_overlap_p3", _fx(P=3, cap=512, tau=0.02,
                             arrivals=[_a(f"r{i}", 0.005 * i, 4096, output=2) for i in range(4)]))
    # Prefix skip: x1 shares the first half of x0's blocks (resident after x0 landed); x2 shares
    # all of them but still sends its last block (vLLM's local hit stops at num_tokens − 1).
    add("pd_prefix_skip_p2", _fx(P=2, cap=128, tau=0.1, arrivals=[
        _a("x0", 0.0, 512, output=2, prefix={"id": "x", "len": 512}),
        _a("x1", 5.0, 512, output=2, prefix={"id": "x", "len": 256}),
        _a("x2", 10.0, 512, output=2, prefix={"id": "x", "len": 512})]))
    return F


def pd_rust_toml(text: str, rust: dict) -> str:
    """The aggregated gate run.v2 text → a P/D candidate: the PP role becomes the prefill role
    (its pipeline table under [engine.prefill.scheduler]), a PP1 decoder on the same instance
    type with its own KV, hand-offs over the instance NICs on `ip`, flows recorded."""
    subs = [
        ("[engine.scheduler.pipeline]", "[engine.prefill.scheduler.pipeline]"),
        ("[candidate.aggregated]", "[candidate.prefill]"),
        ("[lifecycle]", f'[candidate.decode]\ninstance_type = "{rust["instance"]}"\ntp = {rust["tp"]}\n'
                        "replicas = 1\nspot_fraction = 0.0\nstandby = 0\n\n[lifecycle]"),
        ("[roles.aggregated.pp]", "[roles.prefill.pp]"),
        ("[roles.aggregated.pp.expect]", "[roles.prefill.pp.expect]"),
        ("[network]\n", '[network]\nhandoff_protocol = "ip"\n'),
        ('artifacts = { requests = "full" }', 'artifacts = { requests = "full", flows = "full" }'),
        ("\n[workload]", f"\n[engine.decode]\nkv_blocks = {PD_DECODE_BLOCKS}\n\n[workload]"),
    ]
    for a, b in subs:
        if text.count(a) != 1:
            raise ValueError(f"P/D translation: {a!r} occurs {text.count(a)} times")
        text = text.replace(a, b)
    lines = text.split("\n")
    for k, line in enumerate(lines):
        if line.startswith("t_end_s = "):
            lines[k] = f"t_end_s = {float(line.split('=')[1]) + 120.0!r}"
    return "\n".join(lines)


def pd_block_bytes() -> int:
    att = [x for x in LLAMA70B["layers"] if x["kind"] == "attention"]
    assert len(att) == 1 and att[0]["kv_precision"] == "bf16"
    a = att[0]
    return a["count"] * BS * a["kv_heads"] * a["head_dim"] * 2 * 2


def run_pd_case(case: dict, root: Path, binary: Path, stage_timing: str = "per_stage") -> dict:
    from . import pd as PD
    import pandas as pd

    d = root / case["name"]
    d.mkdir(parents=True, exist_ok=True)
    rep = {"case": case["name"], "kind": case["kind"], "stage_timing": stage_timing}
    ref_spec, rust = shared_inputs(case["spec"], stage_timing)
    # Reference prefill: one output token (NIXL: the prefill's sample is internal) → retirement.
    pre_spec = copy.deepcopy(ref_spec)
    for a in pre_spec["arrivals"]:
        a["output"] = 1
    (d / "ref_spec.json").write_text(json.dumps(pre_spec, indent=1))
    sim = run_spec(load_spec_dict(pre_spec))
    retire = {r["id"]: r["token_times"][0] for r in sim.request_records()}
    cfg = write_rust_inputs(d, ref_spec, rust)
    cfg.write_text(pd_rust_toml(cfg.read_text(), rust))
    inst = aws_instance(rust["instance"])
    eff = rust["eff"]
    nic = gbps_to_bytes(inst["nic_total_gbps"]) * eff
    flow_cap = gbps_to_bytes(inst["single_flow_gbps"]["ip"] * rust["tp"]) * eff
    prefix_ids: dict = {}
    reqs = [{"id": a["id"], "prompt": a["prompt"], "blocks": _blocks_for(i, a["prompt"], a.get("prefix"), prefix_ids)}
            for i, a in enumerate(ref_spec["arrivals"])]
    P = rust["P"]
    src_layers = list(rust["layout"]["stage_layers"])
    hs = PD.run_pd(reqs, retire, pd_block_bytes(), src_layers, [sum(src_layers)], BS,
                   [f"s{k}" for k in range(P)], ["d0"], nic, nic, flow_cap)
    rep["reference"] = [{"id": h.id, "start": h.start, "bytes": h.bytes, "land": h.land,
                         "legs": [list(x) for x in h.legs]} for h in hs]
    try:
        rep["rust_wall_s"], _ = run_rust(binary, cfg, d / "rust_out", d / "rust_raw.jsonl", ("--outputs", "full"))
    except RuntimeError as e:
        rep.update(status="rust_error", reason=str(e), passed=False)
        return rep
    rq = pd.read_parquet(d / "rust_out" / "requests.parquet").set_index("req_id")
    fl = pd.read_parquet(d / "rust_out" / "flows.parquet")
    fl = fl[fl["class"] == "handoff"].set_index("req_id")
    man = json.loads((d / "rust_out" / "manifest.json").read_text())["components"]["handoff"]
    # Per-leg bytes from the trace's hand-off lines (review: not only the aggregate).
    rust_legs = {}
    for line in (d / "rust_raw.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if rec.get("kind") == "handoff":
            head, sep, tail = rec["request_id"].partition("/")
            rust_legs[tail if sep and head.isdigit() else rec["request_id"]] = rec
    bad = []
    if man.get("connector") != "nixl" or man.get("kv_layers") != [src_layers, None]:
        bad.append(f"manifest handoff {man.get('connector')} {man.get('kv_layers')}")

    def near(a, b):
        return abs(a - b) <= PD_TOL * max(1.0, abs(b))

    rows = []
    for h in hs:
        r = rq.loc[h.id]
        rel = float(r["release_s"])
        rl = rust_legs.get(h.id, {}).get("legs", [])
        got = {"retire": rel + float(r["prefill_done_s"]), "land": rel + float(r["handoff_done_s"]),
               "first_token": rel + float(r["ttft_s"]),
               "bytes": int(fl.loc[h.id, "bytes"]) if h.id in fl.index else 0,
               "legs": [[g["src_slot"], g["dst_slot"], g["layers"], g["bytes"]] for g in rl],
               "legs_moved": [g["moved"] for g in rl]}
        rows.append({"id": h.id, **got})
        want_legs = [list(x) for x in h.legs]
        if got["legs"] != want_legs:
            bad.append(f"{h.id}: legs {got['legs']} vs reference {want_legs}")
        if got["legs_moved"] != [x[3] for x in h.legs]:
            bad.append(f"{h.id}: legs moved {got['legs_moved']} vs sizes {[x[3] for x in h.legs]}")
        if r["status"] != "completed":
            bad.append(f"{h.id}: status {r['status']}")
        if not near(got["retire"], h.start):
            bad.append(f"{h.id}: retire {got['retire']!r} vs reference {h.start!r}")
        if got["bytes"] != h.bytes:
            bad.append(f"{h.id}: bytes {got['bytes']} vs reference {h.bytes}")
        if not near(got["land"], h.land):
            bad.append(f"{h.id}: landing {got['land']!r} vs reference {h.land!r}")
        if not got["first_token"] > got["land"]:
            bad.append(f"{h.id}: first token {got['first_token']!r} not after landing {got['land']!r}")
    rep["rust"] = rows
    rep["mismatches"] = bad
    rep["passed"] = not bad
    rep["status"] = "pass" if rep["passed"] else "fail"
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.pp_reference.gate_run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin", default=str(REPO / "bin/spotlab-run"))
    ap.add_argument("--cases", help="comma-separated case names (default: all)")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fixtures-only", action="store_true")
    ap.add_argument("--workloads-only", action="store_true")
    ap.add_argument("--stage-timing", choices=STAGE_TIMINGS, default="per_stage",
                    help="per-stage split with shared extras (default) or the equal-stage split")
    ap.add_argument("--runner", choices=RUNNERS, default="sync_v1",
                    help="runner for cases that do not pin pipeline.runner (pp.md §3.3 A8)")
    a = ap.parse_args(argv)
    cases = []
    if not a.workloads_only:
        cases += fixtures() + pd_fixtures()
    if not a.fixtures_only:
        cases += workload_cases(a.scale, a.seed)
    if a.cases:
        want = {x for x in a.cases.split(",") if x}
        unknown = sorted(want - {c["name"] for c in cases})
        if unknown:
            raise SystemExit(f"unknown or deselected cases: {', '.join(unknown)}")
        cases = [c for c in cases if c["name"] in want]
    if not cases:  # an empty run must not report success
        raise SystemExit("no cases selected")
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    reports = []
    for c in cases:
        t0 = time.time()
        try:
            if c["kind"] == "pd_fixture":
                r = run_pd_case(c, root, Path(a.bin), a.stage_timing)
            else:
                r = run_case(c, root, Path(a.bin), a.stage_timing, a.runner)
        except Exception as e:  # keep going; record the failure
            import traceback
            r = {"case": c["name"], "kind": c["kind"], "status": "driver_error",
                 "reason": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
        r["wall_s"] = time.time() - t0
        reports.append(r)
        (root / "report.json").write_text(json.dumps(reports, indent=1, default=str))
        line = f"[{r['case']}] {r['status'].upper()} ({r['wall_s']:.1f}s)"
        g = r.get("gate")
        if g:
            ev = g["events"]
            line += f" events={'equal' if ev['equal'] else str(ev['num_mismatches']) + ' mism'}"
            for k in ("ttft", "ttft_long", "itl"):
                st = g["strata"][k]
                if st.get("applicable"):
                    line += f" {k}:p50={st['err_p50']:.3g},p95={st['err_p95']:.3g}"
                if st.get("unmatched"):
                    line += f" {k}:unmatched={st['unmatched']}"
        if r.get("mismatches"):
            line += f" mismatches={r['mismatches'][:4]}"
        if r.get("closed_form") and any(r["closed_form"].values()):
            line += f" closed_form={r['closed_form']}"
        if r.get("reason"):
            line += f" reason={r['reason'][:300]}"
        print(line, flush=True)
    return 0 if all(r.get("passed") for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
