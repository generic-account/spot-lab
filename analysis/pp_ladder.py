"""PP validation ladder checks (docs/design/pp-exp1.md §7; specs experiments/pp_ladder/).

Closed forms (sync V1 runner, Q = P, stage times τ_s(b) summing to the AISim step time T(b);
pp.md §3.2, §8 item 4). They hold unchanged under the async V2 runner (pp.md §3.3 A8): a request's
next decode waits at stage 0 for its own previous step (the sampled-token ring), so lone TTFT/TPOT
are the same, and the saturated bound is per batch of the measured rows; the runner label comes
from the manifest (`analysis.pp_exp.manifest_runner`). The split is the one spotlab-run resolved and recorded in the run's
``manifest.json`` (`analysis.pp_exp.manifest_stage_split`). Per-stage: τ_s = (n_s/L)·(T − E) + e_s
with the manifest's stage layers n_s and extras e_s (AISim embedding on stage 0 and lm_head on the
last stage; injected or zero for analytic / roofline runs), E = Σ e_s, and τ_s = T·e_s/E when
T < E, as in the engine. Equal: τ_s = T/P. A run whose manifest has no PP timing entry
(historical output) ran the equal split.

* **Hop.** Every step prices a hop with the engine's rule (`run_hop`): `hop_model` + `hop_x`, as in
  the big-model path below, from the run's manifest PP timing entry. Only a historical run
  without that entry falls back to the legacy form: ``rows × n_tensors × hidden × dtype_bytes``
  bytes, ``x = λ_hop + bytes / r_link`` (`hop_s`), r_link = min(sustained NIC, single-flow ×
  streams × TP). The two agree at TP1 without CUDA-graph padding and transport efficiency 1.
* **Lone request.** TTFT = T_prefill(n) + (P − 1)·x_prefill(n) for a one-chunk prompt; TPOT =
  T_decode(1) + (P − 1)·x_decode(1). Both are exact under any stage split (Σ τ_s = T).
* **Saturated pipeline.** With P batches of b rows in flight under the sync V1 stage-hold rule, one
  batch retires every max_s(τ_s + k_s·x(b)), k_s = number of hops adjacent to stage s (1 at the ends,
  2 in the middle); the decode token rate is b / that (`saturated_rate`); x = 0 gives b / τ_max.
  Initial fleets are past the NIC burst window, so x uses the baseline rate (`_link_gbps`).
* **One kill.** A replica whose member is killed at t is down from t to
  t + d + pending + boot + W_s / r_load + pp_restart_s (`expected_downtime_s`), where W_s is the
  replacement's stage weight bytes and r_load = min(per-client, single-flow × streams, deser, NIC).

* **Big models / multi-GPU stages** (`big`, docs/design/pp-big-models.md). The same closed forms
  per run, with the AISim table picked by the run's engine spec (``--tables`` index) and the hop
  taken from the run's manifest and the catalog as spotlab-run prices it: x = λ + rows_tx ×
  wire_bytes_per_row / r, rows_tx = the padded CUDA-graph descriptor (`transmitted_rows`), r =
  min(NIC side cap: sustained NIC total ∧ the hop protocol's sub-cap (EFA RDMA where the catalog
  has one, else IP), flow cap = per-stream × streams × TP) × transport efficiency. At TP > 1 each
  rank sends its 1/TP slice on its own NCCL pair: the flow cap scales with TP and
  wire_bytes_per_row sums the slices (pp.md §3.2, §3.3 A6). The receive-side TP all-gather is
  zero-time (pp.md §3.2, labeled). MoE stages need nothing extra: T(b) is AISim's at the
  stage-local EP.

Each ``check_*`` returns a dict with ``pass`` (bool), the observed and predicted values, the
tolerance and ``timing_label``; the CLI exits 1 when any check fails. Inputs are the frames of
the existing readers (`analysis.outputs`), and the AISim step-time table written by
``experiments/pp_ladder/aisim_tb.py`` (``pp_ladder.tb.v1``).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .pp_exp import manifest_stage_split, read_manifest, timing_label

LONE_TOL = 0.02      # lone TTFT / TPOT vs closed form (relative)
SAT_TOL = 0.10       # saturated token rate vs the stage-time prediction (relative)
DOWN_TOL_S = 1.0     # step 4 downtime: max(1 s, 1 %)
DOWN_TOL_REL = 0.01
SAT_CTX = 384.0      # sat workloads: 128 in + 512 out, cohorts ramp 128 -> 640: time-mean context 384
N_TENSORS = 2        # vLLM PP intermediate tensors: hidden_states + residual (pp.md §8.3)
DTYPE_BYTES = 2      # BF16 activations


# ------------------------------------------------------------------------------ AISim table
def load_tb(path) -> dict:
    d = json.loads(Path(path).read_text())
    if d.get("schema") != "pp_ladder.tb.v1":
        raise ValueError(f"{path}: not a pp_ladder.tb.v1 table")
    return d


def t_decode_s(tb: dict, b: float, ctx: Optional[float] = None) -> float:
    """T_decode(b) in seconds, linear in b between the table's batch points, at the table context
    nearest ``ctx`` (AISim decode time is nearly flat in context at these lengths)."""
    tabs = tb["decode_ms"]
    c = min(tabs, key=lambda k: abs(float(k) - ctx)) if ctx is not None else sorted(tabs, key=float)[0]
    pts = sorted((float(k), float(v)) for k, v in tabs[c].items())
    xs, ys = zip(*pts)
    if b < xs[0] or b > xs[-1]:
        raise ValueError(f"batch {b} outside the table [{xs[0]}, {xs[-1]}]")
    return float(np.interp(b, xs, ys)) / 1e3


def t_prefill_s(tb: dict, n: int) -> float:
    return float(tb["prefill_ms"][str(int(n))]) / 1e3


# ------------------------------------------------------------------------------ closed forms
def hop_s(rows: float, hidden: int, link_gbps: float, latency_us: float = 100.0,
          n_tensors: int = N_TENSORS, dtype_bytes: int = DTYPE_BYTES) -> float:
    """One PP activation hop: λ + rows·n_tensors·hidden·dtype_bytes / r_link."""
    return latency_us * 1e-6 + rows * n_tensors * hidden * dtype_bytes * 8.0 / (link_gbps * 1e9)


def lone_closed_form(t_prefill: float, t_decode1: float, P: int, x_prefill: float, x_decode: float) -> Dict[str, float]:
    return {"ttft_s": t_prefill + (P - 1) * x_prefill, "tpot_s": t_decode1 + (P - 1) * x_decode}


def stage_fracs(P: int, fracs: Optional[Sequence[float]] = None) -> List[float]:
    """Per-stage share of T(b): equal 1/P unless a per-stage vector is given (sums to 1)."""
    if fracs is None:
        return [1.0 / P] * P
    if len(fracs) != P or abs(sum(fracs) - 1.0) > 1e-9:
        raise ValueError("stage fractions must have P entries summing to 1")
    return list(fracs)


def stage_times(T_b: float, layers: Sequence[int], extras: Sequence[float]) -> List[float]:
    """Per-stage split of a traversal T_b (pp.md §3.2): τ_s = (n_s/L)·(T_b − E) + e_s, Σ τ_s = T_b.
    When T_b < E the extras take T_b pro rata and the layers nothing (τ_s = T_b·e_s/E), as in
    the engine (`StageSplit::stage_times`)."""
    if len(layers) != len(extras):
        raise ValueError("stage layers and extras must have one entry per stage")
    E, L = float(sum(extras)), float(sum(layers))
    if T_b < E:
        return [e * (T_b / E) for e in extras]
    return [n / L * (T_b - E) + e for n, e in zip(layers, extras)]


def run_split(manifest: Optional[dict], role: str = "aggregated"):
    """(layers, extras_s) of the per-stage split spotlab-run resolved for ``role`` (its
    ``manifest.json``), or None for the equal split, including a manifest without a PP timing
    entry (historical outputs ran the equal split)."""
    ss = manifest_stage_split(manifest, role)
    if ss is None or ss["mode"] != "per_stage":
        return None
    return ss["layers"], ss["extras_s"]


def saturated_rate(b: float, T_b: float, P: int, fracs: Optional[Sequence[float]] = None, x: float = 0.0,
                   split=None) -> float:
    """Decode tokens/s of a pipeline with P in-flight batches of b rows, under the sync V1 runner's
    stage-hold rule (src/simulation/engine/pp_stage.rs): a stage holds a batch from the start of the
    hop into it until its own outgoing hop finishes (the last stage: until its compute finishes),
    so a stage's period per batch is τ_s + (number of adjacent hops)·x: τ + x at the ends,
    τ + 2x in the middle. One batch retires every max_s of that: b / max_s(τ_s + k_s·x). With x = 0
    this is the overlap-free bound b / τ_max. ``split`` = (layers, extras_s) uses the per-stage
    τ_s (`stage_times`) instead of ``fracs``."""
    taus = stage_times(T_b, *split) if split is not None else [fr * T_b for fr in stage_fracs(P, fracs)]
    if len(taus) != P:
        raise ValueError(f"{len(taus)} stage times for P = {P}")
    k = [(1 if s > 0 else 0) + (1 if s < P - 1 else 0) for s in range(P)]
    return b / max(t + ks * x for t, ks in zip(taus, k))


def load_rate_gbps(per_client_gbps: float, deser_gbps_per_gpu: float, tp: int, deser_gbps: float,
                   nic_gbps: float, single_flow_gbps: float = math.inf, streams: int = 1) -> float:
    """Streaming loader rate of one member: min(per-client, single-flow × streams, deser, NIC)
    with deser = min(deser_gbps, TP × deser_gbps_per_gpu) (docs/schemas run.v2 [network])."""
    deser = min(deser_gbps, tp * deser_gbps_per_gpu)
    return min(per_client_gbps, single_flow_gbps * streams, deser, nic_gbps)


def expected_downtime_s(detect_s: float, pending_s: float, boot_s: float, stage_bytes: float, load_gbps: float,
                        restart_s: float) -> Dict[str, float]:
    load = stage_bytes * 8.0 / (load_gbps * 1e9)
    return {"detect_s": detect_s, "pending_s": pending_s, "boot_s": boot_s, "load_s": load, "restart_s": restart_s,
            "down_s": detect_s + pending_s + boot_s + load + restart_s}


# ------------------------------------------------------------------------------ checks
def _rel(obs: float, pred: float) -> float:
    return (obs - pred) / pred if pred else math.nan


def check_lone(req: pd.DataFrame, pred: Dict[str, float], tol: float = LONE_TOL, label: str = "") -> dict:
    """Median TTFT / TPOT of completed single-attempt requests vs the closed form."""
    r = req[(req["status"] == "completed") & (req["attempts"].fillna(1) <= 1)]
    obs = {"ttft_s": float(r["ttft_s"].median()), "tpot_s": float(r["tpot_s"].median())}
    rel = {k: _rel(obs[k], pred[k]) for k in obs}
    return {"check": "lone", "n": int(len(r)), "observed": obs, "predicted": pred, "rel_err": rel, "tol": tol,
            "pass": bool(len(r) > 0 and all(abs(v) <= tol for v in rel.values())), "timing_label": label}


def steady_intervals(ts: pd.DataFrame, min_waiting: int = 1) -> pd.DataFrame:
    """ts_replica rows of a saturated steady state: serving, passes started, a non-empty waiting
    queue (backlog), dropping the first and last such interval (ramp / drain edges)."""
    s = ts[(ts["iters"] > 0) & (ts["waiting"].fillna(0) >= min_waiting) & ts["batch_mean"].notna()]
    s = s.sort_values("t_lo")
    return s.iloc[1:-1] if len(s) > 2 else s.iloc[0:0]


def check_saturated(ts: pd.DataFrame, tb: dict, P: int, *, ctx: float, fracs: Optional[Sequence[float]] = None,
                    split=None,
                    hop: Optional[callable] = None, tol: float = SAT_TOL, label: str = "") -> dict:
    """Σ output tokens / Σ interval seconds over the steady intervals vs Σ predicted rate × dt,
    predicted per interval at that interval's mean batch (``batch_mean`` = rows per pass). Passes
    when within ``tol`` and not above the bound by more than ``tol`` (the bound b / τ_max ignores
    prefill mixing and hop stalls, so the observation should sit at or just below it). The 70B
    ladder's interval bound; the big-model checks use the pass replay (analysis/pp_trace.py)."""
    s = steady_intervals(ts)
    if not len(s):
        return {"check": "saturated", "pass": False, "why": "no steady saturated intervals", "timing_label": label}
    dt = (s["t_hi"] - s["t_lo"]).astype(float)
    pred = np.array([saturated_rate(b, t_decode_s(tb, b, ctx), P, fracs, hop(b) if hop else 0.0, split)
                     for b in s["batch_mean"].astype(float)])
    obs_rate = float(s["output_tokens"].astype(float).sum() / dt.sum())
    pred_rate = float((pred * dt).sum() / dt.sum())
    rel = _rel(obs_rate, pred_rate)
    return {"check": "saturated", "n_intervals": int(len(s)), "batch_mean": float((s["batch_mean"] * dt).sum() / dt.sum()),
            "observed_tok_s": obs_rate, "predicted_tok_s": pred_rate, "rel_err": rel, "tol": tol,
            "pass": bool(abs(rel) <= tol), "timing_label": label}


def check_ratio(obs_pp: float, obs_single: float, pred_pp: float, pred_single: float, tol: float = SAT_TOL) -> dict:
    """Step 2b: the PP / single throughput ratio vs the predicted ratio."""
    o, p = obs_pp / obs_single, pred_pp / pred_single
    return {"check": "ratio", "observed": o, "predicted": p, "rel_err": _rel(o, p), "tol": tol,
            "pass": bool(abs(_rel(o, p)) <= tol)}


def check_kill(ev: pd.DataFrame, req: pd.DataFrame, *, t_kill: float, expected: Dict[str, float],
               expected_failed: Sequence[str], tol_s: float = DOWN_TOL_S, tol_rel: float = DOWN_TOL_REL,
               label: str = "") -> dict:
    """Step 4: exactly one provider-caused episode, starting at ``t_kill`` with one victim and
    rejoined after ``expected["down_s"]`` (± max(tol_s, tol_rel × down)); the requests carrying a
    ``failed`` recovery mark at t_kill are exactly ``expected_failed`` (the hand-computed set in
    flight at the kill) and each completes after the rejoin; no request completes while the
    replica is down; every counted request completes."""
    from .pp_exp import replica_episodes

    eps = replica_episodes(ev)
    prov = eps[eps["cause"] == "provider"]
    res = {"check": "kill", "timing_label": label, "expected": dict(expected, failed=sorted(expected_failed))}
    if len(prov) != 1:
        return dict(res, **{"pass": False, "why": f"{len(prov)} provider episodes (want 1)"})
    e = prov.iloc[0]
    down, t_up = float(e["down_s"]), float(e["t_up"])
    tol = max(tol_s, tol_rel * expected["down_s"])
    done_at = req["release_s"].astype(float) + req["e2e_s"].astype(float)
    marks = req["recovery"].apply(lambda m: any(x["kind"] == "failed" and abs(x["t_s"] - t_kill) <= 1e-6
                                                for x in (list(m) if m is not None else [])))
    failed = req[marks]
    counted = req[req["counted"].astype(bool)]
    n_while_down = int(((req["status"] == "completed") & (done_at > t_kill) & (done_at < t_up)).sum())
    checks = {
        "t_down": abs(float(e["t_down"]) - t_kill) <= 1e-6,
        "one_victim": int(e["n_victims"]) == 1,
        "down_s": (not bool(e["censored"])) and abs(down - expected["down_s"]) <= tol,
        "failed_set": set(failed["req_id"]) == set(expected_failed),
        "failed_completed_after_rejoin": bool(len(failed)) and bool(
            (failed["status"].eq("completed") & (done_at[marks] >= t_up)).all()),
        "none_completed_while_down": n_while_down == 0,
        "all_counted_completed": bool(len(counted)) and bool(counted["status"].eq("completed").all()),
    }
    return dict(res, observed={"t_down": float(e["t_down"]), "t_up": t_up, "down_s": down,
                               "n_victims": int(e["n_victims"]), "failed": sorted(failed["req_id"]),
                               "completed_while_down": n_while_down},
                tol_s=tol, checks=checks, **{"pass": bool(all(checks.values()))})


IDENTITY_COLS = ("req_id", "copy", "release_s", "status", "attempts", "ttft_s", "tpot_s", "e2e_s", "delivered_tokens")


def check_identity(req_legacy: pd.DataFrame, req_pp1: pd.DataFrame, cost_legacy: float, cost_pp1: float) -> dict:
    """Step 1b: a configured PP role at P = 1 reproduces the legacy run exactly: the same requests
    with bit-equal status, attempts, TTFT, TPOT, e2e and delivered tokens, and the same bill."""
    cols = [c for c in IDENTITY_COLS if c in req_legacy.columns and c in req_pp1.columns]
    a = req_legacy[cols].sort_values(["req_id", "copy"] if "copy" in cols else ["req_id"]).reset_index(drop=True)
    b = req_pp1[cols].sort_values(["req_id", "copy"] if "copy" in cols else ["req_id"]).reset_index(drop=True)
    same_rows = len(a) == len(b) and bool(a.equals(b))
    diff = [] if same_rows or len(a) != len(b) else [c for c in cols if not a[c].equals(b[c])]
    checks = {"requests_equal": same_rows, "cost_equal": cost_legacy == cost_pp1}
    return {"check": "identity", "n": int(len(a)), "n_pp1": int(len(b)), "differing_columns": diff,
            "cost": [cost_legacy, cost_pp1], "checks": checks, "pass": all(checks.values())}


def lone_in_flight(t_kill: float, gap_s: float, ttft_s: float, tpot_s: float, n_out: int, n_req: int) -> List[str]:
    """Hand calculation of the lone workload's request ids in flight at ``t_kill`` (requests
    released every ``gap_s``, each running TTFT + (n_out − 1)·TPOT when undisturbed)."""
    run_s = ttft_s + (n_out - 1) * tpot_s
    return [f"{i:08d}" for i in range(n_req) if i * gap_s <= t_kill < i * gap_s + run_s]


# ------------------------------------------------------------------------------ CLI (reads runs)
def _cfg(run_dir) -> dict:
    from tools.common.run_files import read_toml

    return read_toml(Path(run_dir) / "run.toml") or {}


def _provider_type(cfg: dict, it: str) -> dict:
    from tools.common.run_files import read_toml

    p = Path(cfg["provider"])
    if not p.is_file():  # plans embed absolute paths of the planning machine (burst workers)
        p = Path(__file__).resolve().parents[1] / "providers" / p.name
    prov = read_toml(p) or {}
    for t in prov.get("instance_type", []):
        if t.get("name") == it:
            return t
    raise KeyError(it)


def _model_hidden(cfg: dict) -> int:
    from tools.common.run_files import read_toml

    p = Path(cfg["engine"]["model"])
    if not p.is_file():
        root = Path(__file__).resolve().parents[1]
        p = next((q for q in (root / "spotlab/configs/models" / p.name, root / "catalog/models" / p.name) if q.is_file()), p)
    m = read_toml(p) or {}
    return int(m.get("hidden_dim") or m.get("hidden_size"))


def _link_gbps(t: dict, tp: int, streams: int) -> float:
    sf = (t.get("single_flow_gbps") or {}).get("ip_placement_group", (t.get("single_flow_gbps") or {}).get("ip", math.inf))
    # Initial fleets are launched 3601 s before t = 0 (instances.jsonl), past the burst window, so the
    # sim prices hops at the sustained (baseline) NIC rate. Hops of a replacement launched mid-run
    # would run at burst_gbps for burst_s (step 4 has none before its first post-rejoin request).
    b = t.get("burst") or {}
    nic = min(float(b["baseline_gbps"]), float(t.get("nic_total_gbps", math.inf))) if "baseline_gbps" in b \
        else t.get("nic_total_gbps", math.inf)
    return min(float(nic), float(sf) * streams * tp)


def find_plan(runs_dir) -> Path:
    """The plan dir a runs dir was run from: an index entry's ``plan_dir`` when it exists here, else
    ``<parent>/plans/<name without runs_>`` (burst_big.sh), ``<parent>/plan`` or ``<runs_dir>/plan``."""
    rd = Path(runs_dir).resolve()
    cands = []
    idx = rd / "index.jsonl"
    if idx.exists():
        cands += sorted({json.loads(l).get("plan_dir") for l in idx.read_text().splitlines() if l.strip()} - {None})
    name = rd.name[len("runs_"):] if rd.name.startswith("runs_") else rd.name
    cands += [rd.parent / "plans" / name, rd.parent / "plan", rd / "plan"]
    for c in cands:
        if (Path(c) / "plan.jsonl").is_file():
            return Path(c)
    raise FileNotFoundError(f"{runs_dir}: no plan dir found (tried {[str(c) for c in cands]}); the expected "
                            f"planner keys cannot be checked")


def check_planned_keys(runs_dir, plan_dir=None) -> dict:
    """Every planned key of the plan has an ok run in the runs dir, and nothing else ran."""
    plan_dir = Path(plan_dir) if plan_dir else find_plan(runs_dir)
    lines = [json.loads(l) for l in (plan_dir / "plan.jsonl").read_text().splitlines() if l.strip()]
    planned = {l["planner_key"] for l in lines if l.get("status") == "planned"}
    idx = Path(runs_dir) / "index.jsonl"
    entries = [json.loads(l) for l in idx.read_text().splitlines() if l.strip()] if idx.exists() else []
    ok = {e.get("planner_key") for e in entries if e.get("status") == "ok"}
    extra = {e.get("planner_key") for e in entries} - planned
    return {"plan_dir": str(plan_dir), "planned": len(planned), "ok": len(ok & planned),
            "missing": sorted(planned - ok), "unexpected": sorted(map(str, extra)),
            "pass": bool(planned) and planned <= ok and not extra}


def _runs(runs_dir, strict: bool = True) -> pd.DataFrame:
    """The ok runs of a runs dir. ``strict`` (default): a missing or empty dir, any run that is not
    ok, or a planned key without an ok run (or a run the plan does not list) is an error, so no
    check passes by dropping a shape (`check_planned_keys`)."""
    from . import outputs as O

    if strict and not (Path(runs_dir) / "index.jsonl").exists():
        raise FileNotFoundError(f"{runs_dir}: no runs index (the runs did not happen)")
    rt = O.runs_table(runs_dir)
    ok = rt["status"].astype(str).eq("ok") & rt["run_dir"].notna()
    if strict:
        if not len(rt):
            raise ValueError(f"{runs_dir}: no runs")
        if not ok.all():
            bad = rt.loc[~ok, [c for c in ("run_id", "status") if c in rt.columns]].to_dict("records")
            raise ValueError(f"{runs_dir}: runs not ok: {bad}")
        k = check_planned_keys(runs_dir)
        if not k["pass"]:
            raise ValueError(f"{runs_dir}: runs do not match the plan {k['plan_dir']}: {k['ok']} ok of "
                             f"{k['planned']} planned, missing {k['missing'][:5]}, unexpected {k['unexpected'][:5]}")
    rt = rt[ok].copy()
    rt["P"] = rt.get("aggregated_pp", pd.Series(1, index=rt.index)).fillna(1).astype(int)
    return rt


def _run_inputs(row) -> dict:
    cfg = _cfg(row.run_dir)
    cand = cfg["candidate"]["aggregated"]
    t = _provider_type(cfg, cand["instance_type"])
    nw = cfg.get("network") or {}
    streams = int(nw.get("pp_hop_streams", 16))
    manifest = read_manifest(row.run_dir)
    return {"cfg": cfg, "manifest": manifest, "hidden": _model_hidden(cfg), "tp": int(cand["tp"]),
            "P": int(cand.get("pp", 1)), "link_gbps": _link_gbps(t, int(cand["tp"]), streams),
            "lat_us": float(nw.get("pp_hop_latency_us", 100.0)), "type": t, "label": timing_label(cfg, manifest)}


def run_hop(I: dict):
    """``rows -> x`` for one activation hop of a run (`_run_inputs`), or None at P = 1. The engine's
    rule (`hop_model` + `hop_x`: manifest wire bytes per row, CUDA-graph padded rows, protocol
    sub-cap, flow cap × TP, transport efficiency) whenever the manifest has a PP timing entry; the
    legacy `hop_s` (rows × n_tensors × hidden × dtype_bytes at `_link_gbps`) only for historical
    runs without one."""
    if I["P"] <= 1:
        return None
    if manifest_hop(I["manifest"]) is not None:
        h = hop_model(I["cfg"], I["manifest"], I["type"])
        return lambda rows: hop_x(h, rows)
    return lambda rows: hop_s(rows, I["hidden"], I["link_gbps"], I["lat_us"])


def lone_prediction(I: dict, tb: dict, n_in: int = 1024, ctx: float = 1088.0) -> Dict[str, float]:
    """Lone closed form of a run (`lone_closed_form`) with its hop (`run_hop`), plus the hops."""
    hop = run_hop(I)
    xp, xd = (hop(n_in), hop(1)) if hop else (0.0, 0.0)
    return dict(lone_closed_form(t_prefill_s(tb, n_in), t_decode_s(tb, 1, ctx), I["P"], xp, xd),
                x_prefill_s=xp, x_decode_s=xd)


def _lone(row, tb, n_in: int, ctx: float) -> dict:
    from . import outputs as O

    I = _run_inputs(row)
    P = I["P"]
    lp = lone_prediction(I, tb, n_in, ctx)
    xp, xd = lp.pop("x_prefill_s"), lp.pop("x_decode_s")
    pred = lp
    req = O.load_requests(row.run_dir)
    return dict(check_lone(req, pred, label=I["label"]), run_id=row.run_id, P=P, x_prefill_s=xp, x_decode_s=xd)


def _sat(row, tb, ctx: float) -> dict:
    from . import outputs as O

    I = _run_inputs(row)
    P = I["P"]
    ts = O.replica_rows(O.load_timeseries(row.run_dir, "replica"))  # one row per replica and interval
    hop = run_hop(I)
    split = run_split(I["manifest"]) if P > 1 else None
    return dict(check_saturated(ts, tb, P, ctx=ctx, hop=hop, split=split, label=I["label"]), run_id=row.run_id, P=P,
                stage_split="per_stage" if split else "equal")


def step2(lone_runs, sat_runs, tb) -> List[dict]:
    """8B TP1 vs PP2: lone closed forms on both; saturated rates vs prediction on both, and the
    PP2/TP1 rate ratio vs the predicted ratio."""
    out = [_lone(r, tb, 1024, 1088.0) for r in _runs(lone_runs).itertuples()]
    sats = {r.P: _sat(r, tb, SAT_CTX) for r in _runs(sat_runs).itertuples()}
    out += list(sats.values())
    if 1 in sats and 2 in sats and all("observed_tok_s" in s for s in sats.values()):
        out.append(check_ratio(sats[2]["observed_tok_s"], sats[1]["observed_tok_s"],
                               sats[2]["predicted_tok_s"], sats[1]["predicted_tok_s"]))
    return out


def step3(lone_runs, sat_runs, tb) -> List[dict]:
    return [_lone(r, tb, 1024, 1088.0) for r in _runs(lone_runs).itertuples()] + \
           [_sat(r, tb, SAT_CTX) for r in _runs(sat_runs).itertuples()]


def step4(kill_runs, t_kill: float = 610.0, tb: Optional[dict] = None) -> List[dict]:
    from . import outputs as O

    rt = _runs(kill_runs)
    rows = rt[rt["mode"] == "long_horizon"]
    out = []
    for row in rows.itertuples():
        I = _run_inputs(row)
        cfg, t = I["cfg"], I["type"]
        ev = O.load_replica_events(row.run_dir)
        req = O.load_requests(row.run_dir)
        pol, lc, nw = cfg.get("policy") or {}, cfg.get("lifecycle") or {}, cfg.get("network") or {}
        pp = cfg["roles"]["aggregated"]["pp"]
        wb = pp["expect"]["weight_bytes_per_rank"]
        inv = ev[(ev["transition"] == "invalidated")]
        stage = 0
        if len(inv):
            r0 = inv.iloc[0]
            members = list(r0["member_ids"])
            victims = list(r0["causal_instance_ids"])
            stage = members.index(victims[0]) if victims and victims[0] in members else 0
        deser = float(nw.get("deser_gbps", 34.4))
        per_gpu = nw.get("deser_gbps_per_gpu", "auto")
        per_gpu = deser * 1.1 / 4.3 if per_gpu == "auto" else float(per_gpu)
        per_client = float(t.get("weight_source_gbps", 48.0))
        streams = math.ceil(sum(wb) / 1e9 / 4)
        sf = float((t.get("single_flow_gbps") or {}).get("ip", math.inf))
        nic = float((t.get("burst") or {}).get("burst_gbps", t.get("nic_total_gbps", math.inf)))
        r = load_rate_gbps(per_client, per_gpu, I["tp"], deser, nic, sf, streams)
        exp = expected_downtime_s(float(pol.get("pp_detect_s", 0.0)), float(lc["pending_s"]), float(lc["boot_s"]),
                                  float(wb[stage]), r, float(pol.get("pp_restart_s", 60.0)))
        exp.update(stage=stage, load_gbps=r)
        # Hand calculation of the in-flight set: lone workload (60 s gap, 1,024 in / 128 out)
        # with the step-3 closed forms at P (AISim T, hop x).
        if tb is not None:
            cf = lone_prediction(I, tb, 1024, 1088.0)
        else:
            cf = {"ttft_s": 1.0, "tpot_s": 0.25}  # coarse: only the in-flight set depends on it
        want = lone_in_flight(t_kill, 60.0, cf["ttft_s"], cf["tpot_s"], 128, 30)
        out.append(dict(check_kill(ev, req, t_kill=t_kill, expected=exp, expected_failed=want, label=I["label"]),
                        run_id=row.run_id))
    return out


# ------------------------------------------------------------------------------ step 5: shrink (pp.md §6.5)
def member_load_rate(bytes_: float, wl: dict, sf_ip_gbps: float, launched_s: float, t_s: float) -> float:
    """Hand calculation of one PP member's streaming weight-load rate (bytes/s) for a stage of
    ``bytes_`` starting at ``t_s`` on an otherwise idle network: min(per-client, deser,
    single-flow × streams, NIC), streams = ceil(GB / 4) ("auto"), the NIC at its burst rate within
    ``burst_s`` of launch and the baseline after (initial fleets launch 3601 s before 0). Rates are
    the run's resolved inputs (manifest ``components.weight_load``: bytes/s, transport efficiency
    applied) and the provider's single-flow cap."""
    eff = 1.0  # [network].transport_efficiency default; the manifest rates already carry it
    streams = max(1, math.ceil(bytes_ / 1e9 / 4.0))
    nb = wl.get("nic_burst")
    if nb:
        nic = nb["burst_bytes_per_s"] if t_s - launched_s < nb["burst_s"] else nb["baseline_bytes_per_s"]
    else:
        nic = wl["nic_bytes_per_s"]
    return min(wl["per_client_bytes_per_s"], wl["deser_bytes_per_s"], sf_ip_gbps * streams * 1e9 / 8.0 * eff, nic)


def shrink_timeline(*, t_kill: float, victim_slot: int, members: Sequence[int], launched: Dict[int, float],
                    standby: int, w_full: Sequence[float], w_shrink: Sequence[float], wl: dict, sf_ip_gbps: float,
                    detect_s: float, pending_s: float, boot_s: float, restart_s: float,
                    t_drain: Optional[float] = None) -> Dict[str, float]:
    """Closed form of option (c) under remote_all (pp.md §6.5): survivors (home-slot order) load the
    P' = P − 1 re-split stages from ``t_kill + detect`` and init: shrink join = t0 + max_i
    W'_i / r_i + restart; the replacement standby launches at t0 and boots at t0 + pending + boot;
    the shrunk replica drains at ``t_drain`` (≥ the boot; the end of in-flight work, observed) and
    every member loads its planned stage again: restore join = t_drain + max_s W_s / r_s + restart.
    Option (a) on the same loss: down = detect + pending + boot + W_victim / r_replacement + restart."""
    t0 = t_kill + detect_s
    surv = [m for i, m in enumerate(members) if i != victim_slot]
    load1 = max(w_shrink[i] / member_load_rate(w_shrink[i], wl, sf_ip_gbps, launched[m], t0) for i, m in enumerate(surv))
    boot = t0 + pending_s + boot_s
    out = {"t_shrink_join": t0 + load1 + restart_s, "shrink_load_s": load1, "t_standby_ready": boot}
    r_rep = member_load_rate(w_full[victim_slot], wl, sf_ip_gbps, t0, boot)
    out["a_load_s"] = w_full[victim_slot] / r_rep
    out["a_down_s"] = detect_s + pending_s + boot_s + out["a_load_s"] + restart_s
    if t_drain is not None:
        full = list(members)
        full[victim_slot] = standby
        launched = {**launched, standby: t0}
        load2 = max(w_full[s] / member_load_rate(w_full[s], wl, sf_ip_gbps, launched[m], t_drain)
                    for s, m in enumerate(full))
        out.update(t_drain=t_drain, restore_load_s=load2, t_restore_join=t_drain + load2 + restart_s)
    return out


def _instances(run_dir) -> List[dict]:
    return [json.loads(l) for l in (Path(run_dir) / "instances.jsonl").read_text().splitlines() if l.strip()]


def check_shrink(ev: pd.DataFrame, req: pd.DataFrame, summary: dict, insts: List[dict], *, cfg: dict, wl: dict,
                 pp_info: dict, sf_ip_gbps: float, t_kill: float, expected_failed: Sequence[str],
                 t_end: float, tol_s: float = 1e-3) -> dict:
    """Step 5, option (c) run: the event sequence invalidated (1 victim) → planned P' → joined P'
    → drained → planned P → joined P at the closed-form times (`shrink_timeline`); the drain is at
    the standby's boot or, if work is in flight then, at the last in-flight completion; the
    failed set at t_kill is the hand-computed in-flight set, replayed after the shrink join; no
    request completes while the replica is down; ``summary.pp`` serving time by P and
    reconfiguring time equal the timeline's."""
    pol, lc = cfg.get("policy") or {}, cfg.get("lifecycle") or {}
    ev = ev.sort_values(["t_s", "seq"]).reset_index(drop=True)
    seq = list(ev["transition"])
    want_seq = ["attached", "joined", "invalidated", "planned", "attached", "joined", "drained", "planned",
                "attached", "joined"]
    res = {"check": "shrink", "observed_transitions": seq}
    if seq != want_seq:
        return dict(res, **{"pass": False, "why": "transition sequence"})
    inv, plan1, join1, drn, join2 = (ev.iloc[i] for i in (2, 3, 5, 6, 9))
    members = [int(x) for x in inv["member_ids"]]
    victim = [int(x) for x in inv["causal_instance_ids"]]
    P = len(members)
    shrink = (pp_info.get("shrink") or [None])[0]
    w_full = [float(x) for x in pp_info["weight_bytes_per_rank"]]
    w_shrink = [float(x) for x in shrink["weight_bytes_per_rank"]]
    vslot = members.index(victim[0])
    launched = {int(i["id"]): float(i["launched_s"]) for i in insts}
    new = [int(i["id"]) for i in insts if float(i["launched_s"]) > 0]
    standby = new[0] if len(new) == 1 else -1
    done_at = req["release_s"].astype(float) + req["e2e_s"].astype(float)
    ok_done = req["status"].eq("completed")
    base = dict(t_kill=t_kill, victim_slot=vslot, members=members, launched=launched, standby=standby,
                w_full=w_full, w_shrink=w_shrink, wl=wl, sf_ip_gbps=sf_ip_gbps,
                detect_s=float(pol.get("pp_detect_s", 0.0)), pending_s=float(lc["pending_s"]),
                boot_s=float(lc["boot_s"]), restart_s=float(pol.get("pp_restart_s", 60.0)))
    pre = shrink_timeline(**base)
    # The drain: at the standby's boot, or the last completion of work in flight then.
    boot = pre["t_standby_ready"]
    # The drain starts at the standby's boot (routing to the P' engine closes) and ends when the
    # work routed to it has finished; requests already queued there still run (graceful drain).
    # Requests served by the P' engine are those whose final attempt ran on its IL worker
    # (`worker` of its joined row). Their routing time is the final attempt's engine submission,
    # release + buffer_s + lost_s (first submission, plus the time lost to earlier attempts), not
    # its first prefill (`sched_s`), which a queued request reaches after the drain began. None
    # may be routed there after the drain started.
    w1 = join1["worker"]
    if w1 is not None and not pd.isna(w1):
        on_p1 = ok_done & (req["worker"].astype("Int64") == int(w1)).fillna(False)
    else:
        on_p1 = pd.Series(False, index=req.index)
    routed = req["release_s"].astype(float) + req["buffer_s"].astype(float).fillna(0.0) \
        + req["lost_s"].astype(float).fillna(0.0)
    late = on_p1 & (routed > boot + 1e-6)
    t_drain = max(boot, float(done_at[on_p1].max())) if on_p1.any() else boot
    exp = shrink_timeline(**base, t_drain=t_drain)
    marks = req["recovery"].apply(lambda m: any(x["kind"] == "failed" and abs(x["t_s"] - t_kill) <= 1e-6
                                                for x in (list(m) if m is not None else [])))
    failed = req[marks]
    t1, td, t2 = float(join1["t_s"]), float(drn["t_s"]), float(join2["t_s"])
    # Open intervals: the drain is the last in-flight completion (pp.md §6.5 restore = drain).
    down = ((done_at > t_kill + 1e-6) & (done_at < t1)) | ((done_at > td + 1e-6) & (done_at < t2))
    from tools.common.outputs_schema import role_replica_summaries

    replicas = role_replica_summaries(summary)["aggregated"]
    by_p = {int(k): float(v) for k, v in (replicas["serving_replica_s_by_p"] or {}).items() if float(v) > 0}
    want_by_p = {P - 1: exp["t_drain"] - exp["t_shrink_join"],
                 P: t_kill + (t_end - exp["t_restore_join"])}
    reconf = float(replicas["reconfiguring_replica_s"])
    want_reconf = (exp["t_shrink_join"] - t_kill) + (exp["t_restore_join"] - exp["t_drain"])
    checks = {
        "one_victim": len(victim) == 1 and abs(float(inv["t_s"]) - t_kill) <= 1e-6,
        "shrink_plan": int(plan1["p"]) == P - 1 and int(plan1["layout_id"]) == 100 * (P - 1)
        and [int(x) for x in plan1["member_ids"]] == [m for m in members if m not in victim],
        "shrink_join": abs(t1 - exp["t_shrink_join"]) <= tol_s,
        "drain": abs(td - exp["t_drain"]) <= tol_s and td >= boot - 1e-9,
        "no_routing_after_drain_start": not bool(late.any()),
        "served_by_p_prime": bool(on_p1.any()),
        "restore_members": [int(x) for x in join2["member_ids"]] == [standby if m in victim else m for m in members]
        and int(join2["layout_id"]) == 0 and int(join2["p"]) == P,
        "restore_join": abs(t2 - exp["t_restore_join"]) <= tol_s,
        "failed_set": set(failed["req_id"]) == set(expected_failed),
        "failed_replayed_after_shrink_join": bool(len(failed)) and bool(
            (failed["status"].eq("completed") & (done_at[marks] >= t1)).all()),
        "none_completed_while_down": int((ok_done & down).sum()) == 0,
        "all_counted_completed": bool(req[req["counted"].astype(bool)]["status"].eq("completed").all()),
        "serving_by_p": set(by_p) == set(want_by_p) and all(abs(by_p[k] - v) <= 2 * tol_s for k, v in want_by_p.items()),
        "reconfiguring": abs(reconf - want_reconf) <= 2 * tol_s,
    }
    return dict(res, expected=dict(exp, failed=sorted(expected_failed), serving_by_p=want_by_p, reconfiguring=want_reconf),
                observed={"t_shrink_join": t1, "t_drain": td, "t_restore_join": t2, "failed": sorted(failed["req_id"]),
                          "serving_by_p": by_p, "reconfiguring": reconf},
                checks=checks, **{"pass": bool(all(checks.values()))})


def step5(runs_dir, t_kill: float = 610.0, tb: Optional[dict] = None) -> List[dict]:
    """Step 5 (pp.md §6.5): the kill runs of l5_llama70b_pp6_shrink, (a) vllm_restart and (c)
    pp_shrink_restart, against the hand calculation; plus (a) and (c) bill the same instance-seconds
    (the replacement launches at the kill in both) and so the same total."""
    from . import outputs as O

    rt = _runs(runs_dir, strict=True)  # a failed or missing arm is an error, not dropped
    rows = rt[rt["mode"] == "long_horizon"]
    out, bills = [], {}
    for row in rows.itertuples():
        r, pol_name, bill = _step5_run(row, t_kill, tb)
        bills[pol_name] = bill
        out.append(r)
    arms = sorted(r["policy"] for r in out)
    if arms != ["pp_shrink_restart", "vllm_restart"]:
        out.append({"check": "arms", "pass": False, "observed": arms,
                    "why": "want exactly one kill run per policy (vllm_restart, pp_shrink_restart)"})
    if {"vllm_restart", "pp_shrink_restart"} <= set(bills):
        a, c = bills["vllm_restart"], bills["pp_shrink_restart"]
        out.append({"check": "bill", "pass": abs(a[0] - c[0]) <= 1e-9 * max(1.0, a[0]) and a[1] == c[1],
                    "observed": {"vllm_restart": a, "pp_shrink_restart": c},
                    "why": "the replacement launches at the kill under both options: same instance-seconds"})
    return out


def _step5_run(row, t_kill: float, tb: Optional[dict]):
    """One step-5 kill run: (check result, policy, (bill total, instance count))."""
    from . import outputs as O

    I = _run_inputs(row)
    cfg = I["cfg"]
    pol_name = cfg["candidate"]["policy"]
    comp = I["manifest"]["components"]
    wl = next(w for w in comp["weight_load"] if w["role"] == "aggregated")
    pp_info = comp["engine"][0]["pp"]
    sf_ip = float((I["type"].get("single_flow_gbps") or {}).get("ip", math.inf))
    ev = O.load_replica_events(row.run_dir)
    req = O.load_requests(row.run_dir)
    summary = json.loads((Path(row.run_dir) / "summary.json").read_text())
    insts = _instances(row.run_dir)
    bill = (float(summary["bill"]["total"]), len(insts))
    P = I["P"]
    if tb is not None:
        cf = lone_prediction(I, tb, 1024, 1088.0)
    else:
        cf = {"ttft_s": 1.0, "tpot_s": 0.25}  # coarse: only the in-flight set depends on it
    want = lone_in_flight(t_kill, 60.0, cf["ttft_s"], cf["tpot_s"], 128, 30)
    t_end = float((cfg.get("windows") or {}).get("t_end_s", 1800.0))
    if pol_name == "pp_shrink_restart":
        r = check_shrink(ev, req, summary, insts, cfg=cfg, wl=wl, pp_info=pp_info, sf_ip_gbps=sf_ip,
                         t_kill=t_kill, expected_failed=want, t_end=t_end)
    else:
        inv = ev[ev["transition"] == "invalidated"]
        members = [int(x) for x in inv.iloc[0]["member_ids"]] if len(inv) else []
        victims = [int(x) for x in inv.iloc[0]["causal_instance_ids"]] if len(inv) else []
        vslot = members.index(victims[0]) if victims else 0
        pol, lc = cfg.get("policy") or {}, cfg.get("lifecycle") or {}
        tl = shrink_timeline(t_kill=t_kill, victim_slot=vslot, members=members,
                             launched={int(i["id"]): float(i["launched_s"]) for i in insts}, standby=-1,
                             w_full=[float(x) for x in pp_info["weight_bytes_per_rank"]],
                             w_shrink=[float(x) for x in pp_info["weight_bytes_per_rank"]][:-1], wl=wl,
                             sf_ip_gbps=sf_ip, detect_s=float(pol.get("pp_detect_s", 0.0)),
                             pending_s=float(lc["pending_s"]), boot_s=float(lc["boot_s"]),
                             restart_s=float(pol.get("pp_restart_s", 60.0)))
        exp = {"down_s": tl["a_down_s"], "load_s": tl["a_load_s"], "stage": vslot}
        r = check_kill(ev, req, t_kill=t_kill, expected=exp, expected_failed=want, tol_s=1e-3, tol_rel=0.0,
                       label=I["label"])
        from tools.common.outputs_schema import role_replica_summaries

        by_p = {int(k): float(v) for k, v in
                role_replica_summaries(summary)["aggregated"]["serving_replica_s_by_p"].items() if float(v) > 0}
        ok = set(by_p) == {P} and abs(by_p[P] - (t_kill + t_end - t_kill - tl["a_down_s"])) <= 2e-3
        r["checks"]["serving_by_p"] = ok
        r["pass"] = bool(r["pass"] and ok)
    return dict(r, run_id=row.run_id, policy=pol_name), pol_name, bill


# ------------------------------------------------------------------------------ big models (TP > 1, MoE)
def transmitted_rows(mode: Optional[str], sizes: Sequence[int], rows: int) -> int:
    """Rows a stage sends for ``rows`` scheduled tokens (Rust `config::pipeline::transmitted_rows`):
    the smallest capture size >= rows on a CUDA-graph hit, the scheduled rows when eager (graphs
    off, or more rows than the largest capture size)."""
    if not mode or str(mode).lower() == "none":
        return int(rows)
    return int(next((int(s) for s in sizes if int(s) >= rows), int(rows)))


def nic_side_gbps(t: dict, protocol: Optional[str]) -> float:
    """One NIC side's capacity for a PP hop: the sustained NIC total (the burst baseline when the
    catalog has a burst schedule: initial fleets start past the burst window) and, when the hop
    runs on a protocol with a catalog sub-cap, that sub-cap."""
    total = float(t.get("nic_total_gbps", math.inf))
    b = t.get("burst") or {}
    if "baseline_gbps" in b:
        total = min(total, float(b["baseline_gbps"]))
    cap = (t.get("nic_protocol_cap_gbps") or {}).get(protocol) if protocol else None
    return min(total, float(cap)) if cap is not None else total


def manifest_hop(manifest: Optional[dict], role: str = "aggregated") -> Optional[dict]:
    """The PP timing spotlab-run resolved for ``role`` (manifest ``components.engine[].pp.timing``)."""
    for e in ((manifest or {}).get("components") or {}).get("engine") or []:
        if e.get("role") == role and (e.get("pp") or {}).get("timing"):
            return e["pp"]["timing"]
    return None


def hop_model(cfg: dict, manifest: Optional[dict], t: dict, role: str = "aggregated") -> dict:
    """Hop parameters of one PP role: latency, wire bytes per row and CUDA-graph padding from the
    manifest; rate = min(NIC side cap × transport efficiency, the manifest's flow cap, which
    already carries the efficiency)."""
    tm = manifest_hop(manifest, role)
    if tm is None:
        raise ValueError("run manifest has no PP timing for role " + role)
    eff = float((cfg.get("network") or {}).get("transport_efficiency", 1.0))
    nic = nic_side_gbps(t, tm.get("hop_protocol")) * 1e9 / 8.0 * eff
    flow = tm.get("hop_flow_cap_bytes_per_s")
    rate = min(nic, float(flow)) if flow is not None else nic
    return {"latency_s": float(tm["hop_latency_s"]), "rate_Bps": rate, "nic_Bps": nic, "flow_cap_Bps": flow,
            "wire_bytes_per_row": int(tm["wire_bytes_per_row"]), "graph_mode": tm.get("cudagraph_mode"),
            "capture_sizes": [int(x) for x in tm.get("cudagraph_capture_sizes") or []],
            "protocol": tm.get("hop_protocol"), "streams": tm.get("hop_streams")}


def hop_x(h: dict, rows: float) -> float:
    """One hop of ``rows`` scheduled tokens under `hop_model` ``h`` (rows rounded up, then padded)."""
    n = transmitted_rows(h["graph_mode"], h["capture_sizes"], int(math.ceil(rows - 1e-9)))
    return h["latency_s"] + n * h["wire_bytes_per_row"] / h["rate_Bps"]


def load_tables(index_path) -> Dict[str, dict]:
    """``{spec_sha16: pp_ladder.tb.v1 table}`` from an index JSON ``{"tables": {sha16: path}}``
    (paths relative to the index)."""
    ip = Path(index_path)
    idx = json.loads(ip.read_text())
    return {sha: load_tb(ip.parent / rel) for sha, rel in idx["tables"].items()}


def _spec_sha16(cfg: dict) -> str:
    return Path(str((cfg.get("engine") or {}).get("spec", ""))).stem[:16]


def feasibility(cfg: dict, role: str = "aggregated") -> dict:
    """Per-rank memory and KV capacity of a PP run config (``[roles.<role>.pp]``, which spotlab-run
    recomputes and must match at load). A PP1 (single-instance) run has no layout: its KV capacity
    is the engine's ``kv_blocks`` (planner: the coverage tuple's AISim memory model)."""
    if "pp" not in ((cfg.get("roles") or {}).get(role) or {}):
        eng = cfg.get("engine") or {}
        bs = int((eng.get("scheduler") or {}).get("block_size", 16))
        kvb = int(eng["kv_blocks"])
        return {"stage_layers": None, "kv_blocks": kvb, "kv_tokens": kvb * bs, "source": "engine.kv_blocks (PP1)"}
    pp = cfg["roles"][role]["pp"]
    ex = pp["expect"]
    bs = int(((cfg.get("engine") or {}).get("scheduler") or {}).get("block_size", 16))
    return {"stage_layers": list(pp["stage_layers"]), "hbm_bytes_per_gpu": int(pp["hbm_bytes"]),
            "gpu_memory_utilization": float(pp["gpu_memory_utilization"]),
            "weight_gb_per_rank": [round(w / 1e9, 3) for w in ex["weight_bytes_per_rank"]],
            "kv_heads_per_rank": int(ex["kv_heads_per_rank"]), "kv_head_copies": int(ex["kv_head_copies"]),
            "kv_blocks": int(ex["kv_blocks"]), "kv_tokens": int(ex["kv_blocks"]) * bs}


def _big_inputs(row, tables: Dict[str, dict]) -> dict:
    cfg = _cfg(row.run_dir)
    cand = cfg["candidate"]["aggregated"]
    t = _provider_type(cfg, cand["instance_type"])
    manifest = read_manifest(row.run_dir)
    sha = _spec_sha16(cfg)
    if sha not in tables:
        raise KeyError(f"run {row.run_id}: no T(b) table for engine spec {sha} (see the --tables index)")
    P = int(cand.get("pp", 1))
    variant = (cfg.get("candidate") or {}).get("variant")
    return {"cfg": cfg, "manifest": manifest, "tb": tables[sha], "spec": sha, "type": t, "P": P,
            "shape": f"{cand['instance_type']} TP{cand['tp']} EP{cand.get('ep', 1)} PP{P}" + (f" {variant}" if variant else ""),
            "hop": hop_model(cfg, manifest, t) if P > 1 else None, "label": timing_label(cfg, manifest)}


def big(lone_runs, sat_runs, tables: Dict[str, dict], n_in: int = 1024, lone_ctx: float = 1088.0,
        sat_ctx: float = SAT_CTX) -> List[dict]:
    """Lone and saturated checks of each big-model run (one replica, failure-free), labeled by shape,
    with the run's feasibility figures (`feasibility`). Saturated checks, any P: the pass replay
    (analysis/pp_trace.py; the run needs ``--passes`` tables and ``pp_passes.priced.json``). Every
    runs dir must hold an ok run for each planned key (`_runs`); a missing input is an error, not a
    skipped shape."""
    from . import outputs as O
    from . import pp_trace as PT

    def rows(dirs):
        dirs = [dirs] if isinstance(dirs, (str, Path)) else list(dirs or [])
        return [r for d in dirs for r in _runs(d).itertuples()]

    out = []
    for row in rows(lone_runs):
        I = _big_inputs(row, tables)
        P, h, tb = I["P"], I["hop"], I["tb"]
        xp = hop_x(h, n_in) if h else 0.0
        xd = hop_x(h, 1) if h else 0.0
        pred = lone_closed_form(t_prefill_s(tb, n_in), t_decode_s(tb, 1, lone_ctx), P, xp, xd)
        r = check_lone(O.load_requests(row.run_dir), pred, label=I["label"])
        out.append(dict(r, run_id=row.run_id, shape=I["shape"], spec=I["spec"], P=P, x_prefill_s=xp,
                        x_decode_s=xd, hop=h, feasibility=feasibility(I["cfg"])))
    for row in rows(sat_runs):
        I = _big_inputs(row, tables)
        P, h = I["P"], I["hop"]
        ts = O.replica_rows(O.load_timeseries(row.run_dir, "replica"))
        if P > 1:
            split = run_split(I["manifest"])
            if split is None:
                raise ValueError(f"run {row.run_id}: no per-stage split in the manifest")
            st = (lambda T, split=split: stage_times(T, *split))
        else:
            st = (lambda T: [T])
        run = PT.load_run(row.run_dir)
        r = PT.check(run, PT.load_priced(row.run_dir, len(run["passes"])), st, h, PT.steady_window(ts),
                     label=I["label"])
        cfg = I["cfg"]
        seqs = ((cfg.get("engine") or {}).get("scheduler") or {}).get("max_num_seqs")
        out.append(dict(r, run_id=row.run_id, shape=I["shape"], spec=I["spec"], P=P, max_num_seqs=seqs,
                        feasibility=feasibility(cfg)))
    return out


def main(argv: Optional[Iterable[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m analysis.pp_ladder")
    sub = ap.add_subparsers(dest="step", required=True)
    for s in ("step2", "step3"):
        p = sub.add_parser(s)
        p.add_argument("--lone", required=True, help="runs dir of the *_lone spec")
        p.add_argument("--sat", required=True, help="runs dir of the *_sat spec")
        p.add_argument("--tb", required=True, help="pp_ladder.tb.v1 JSON (aisim_tb.py)")
    p = sub.add_parser("step4")
    p.add_argument("--kill", required=True, help="runs dir of l4_llama70b_pp5_kill")
    p.add_argument("--t-kill", type=float, default=610.0)
    p.add_argument("--tb", default=None, help="pp_ladder.tb.v1 JSON for the 70B tuple (in-flight set)")
    p = sub.add_parser("step5")
    p.add_argument("--runs", required=True, help="runs dir of l5_llama70b_pp6_shrink")
    p.add_argument("--t-kill", type=float, default=610.0)
    p.add_argument("--tb", default=None, help="pp_ladder.tb.v1 JSON for the 70B tuple (in-flight set)")
    p = sub.add_parser("big", help="big-model / multi-GPU-stage PP shapes (docs/design/pp-big-models.md)")
    p.add_argument("--lone", nargs="*", default=[], help="runs dirs of the *_lone specs (any number of shapes)")
    p.add_argument("--sat", nargs="*", default=[], help="runs dirs of the *_sat specs")
    p.add_argument("--tables", required=True, help="index JSON {tables: {spec_sha16: tb.json}} (experiments/pp_big)")
    p = sub.add_parser("step1")
    p.add_argument("--legacy", required=True, help="spotlab-run output dir of the legacy TP1 run")
    p.add_argument("--pp1", required=True, help="output dir of the same config with multi_instance = \"pp\"")
    a = ap.parse_args(list(argv) if argv is not None else None)
    if a.step == "step1":
        from . import outputs as O

        cost = lambda d: float(json.loads((Path(d) / "summary.json").read_text())["bill"]["total"])  # noqa: E731
        res = [check_identity(O.load_requests(a.legacy), O.load_requests(a.pp1), cost(a.legacy), cost(a.pp1))]
    elif a.step == "step5":
        res = step5(a.runs, a.t_kill, load_tb(a.tb) if a.tb else None)
    elif a.step == "big":
        res = big(a.lone, a.sat, load_tables(a.tables))
    elif a.step == "step4":
        res = step4(a.kill, a.t_kill, load_tb(a.tb) if a.tb else None)
    else:
        res = (step2 if a.step == "step2" else step3)(a.lone, a.sat, load_tb(a.tb))
    print(json.dumps(res, indent=1, default=str))
    return 0 if res and all(r.get("pass") for r in res) else 1


if __name__ == "__main__":
    raise SystemExit(main())
