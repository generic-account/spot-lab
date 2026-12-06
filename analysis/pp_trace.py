"""Trace-driven saturated check of a PP run (docs/design/pp-big-models.md §3).

A saturated PP run cannot be checked from interval aggregates: ``batch_mean`` / ``batch_max`` of a
ts_replica interval do not identify the P batches that recur in flight, and a round bound of the
form max(busiest stage, slowest dependency cycle) misses waits where a sender and a receiver must
both be ready. Instead, the run's own sequence of passes is re-timed by an independent replay of
the sync V1 pipeline (src/simulation/engine/pp_stage.rs), and the replay's retirements are
compared with the observed ones over the run's steady window. Three steps:

1. ``compact``: the stage-event trace ``spotlab-run`` writes under ``SPOTLAB_PP_TRACE`` (JSONL,
   docs/schemas.md §6.1) becomes one row per submitted pass: its composition as the pricer encodes
   it (prefill requests / new tokens / prefix KV, decode rows / context sum), the rows that sample a
   token, and the observed submit, per-stage compute, hop and retirement times; plus a sidecar
   ``<out>.meta.json`` (P, Q, budgets, network). Run on the worker that ran the trace (the raw
   JSONL is ~100 MB per saturated run; the compact form is ~1 MB).
2. ``experiments/pp_ladder/aisim_price_passes.py`` (AISim venv): every pass priced through the
   pinned AISim model from the run's (model, system, TP, EP) tuple, encoded as
   ``AisimPricer::encode`` does: ``T_ms`` per pass.
3. ``check``: (a) pricing: the per-stage split of each independent ``T`` vs the trace's
   ``stage_tau``; (b) hops: ``λ + wire_bytes / r`` from the run manifest vs the traced hop
   durations; (c) replay: the passes in submission order through stage 0 FIFO, each stage held
   from the start of its inbound hop until its outbound hop ends (the last stage: until its
   compute ends), a hop starting when the sender has computed the pass and the receiver is free,
   retirement at last-stage completion. A pass is submitted when the retirement that released it
   happens in the replay (its trigger: the latest observed retirement at or before its observed
   submission), plus the observed slack after that retirement (non-zero only where an arrival,
   not a retirement, formed the batch). Retirement-rate error over the steady window and the
   largest cumulative retirement drift are reported; the stage and hop times are the replay's
   own, never the trace's.

Tolerances are pre-declared: pricing max |rel| ≤ 0.5% (the configured-model path vs the
simulator's compiled spec agree to ~0.03% on decode points), hop max |rel| ≤ 1e-6, replay rate
|rel| ≤ 1% and drift ≤ 1% of the window.
"""
from __future__ import annotations

import bisect
import json
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

PRICE_TOL = 0.005
HOP_TOL = 1e-6
RATE_TOL = 0.01
DRIFT_TOL = 0.01

PASSES = "pp_passes.parquet"
PRICED = "pp_passes.priced.json"


# ------------------------------------------------------------------------------ compact
def compact(trace_path, out_path) -> dict:
    """SPOTLAB_PP_TRACE JSONL -> one row per pass (``PASSES``) + ``<out>.meta.json``. Fails on a
    trace with more than one traced pool or worker, a dropped pass, or a request record missing."""
    metas, batches, prompts = [], [], {}
    with open(trace_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            k = r.get("kind")
            if k == "meta":
                metas.append(r)
            elif k == "batch":
                batches.append(r)
            elif k == "request":
                prompts[r["request_id"]] = int(r["prompt"])
    if len(metas) != 1:
        raise ValueError(f"{trace_path}: {len(metas)} traced pools; the check needs exactly one")
    meta = metas[0]
    workers = {b["worker_id"] for b in batches}
    if len(workers) != 1:
        raise ValueError(f"{trace_path}: passes on {len(workers)} workers; the check needs one replica")
    P = int(meta["P"])
    rows = []
    for b in sorted(batches, key=lambda b: b["seq"]):
        if b.get("retire") is None:
            raise ValueError(f"{trace_path}: pass {b['seq']} was dropped (failure-free runs only)")
        n_pre = pre_tok = pre_kv = n_dec = dec_ctx = out = 0
        for req, _attempt, start, positions in b["entries"]:
            if req not in prompts:
                raise ValueError(f"{trace_path}: pass {b['seq']}: no request record for {req}")
            prompt = prompts[req]
            # Request::is_prefill: computed < prefill_len; a decode schedules exactly one position.
            if positions > 1 or start < prompt:
                n_pre += 1
                pre_tok += positions
                pre_kv += start
                out += int(start + positions >= prompt)
            else:
                n_dec += 1
                dec_ctx += start + 1  # context including the current token (RankBatch::push)
                out += 1
        comp = b.get("compute") or []
        if len(comp) != P or any(c is None or c[1] is None for c in comp):
            raise ValueError(f"{trace_path}: pass {b['seq']}: incomplete per-stage compute record")
        hops = sorted(b.get("hops") or [], key=lambda h: h["boundary"])
        if len(hops) != P - 1 or any(h.get("end") is None for h in hops):
            raise ValueError(f"{trace_path}: pass {b['seq']}: incomplete hop record")
        if b.get("stage_tau") is None:
            raise ValueError(f"{trace_path}: pass {b['seq']}: no stage_tau (per-stage timing only)")
        rows.append({
            "seq": int(b["seq"]), "submit": float(b["submit"]), "retire": float(b["retire"]),
            "rows": int(sum(e[3] for e in b["entries"])), "n_entries": len(b["entries"]),
            "n_prefill": n_pre, "prefill_tokens": pre_tok, "prefill_kv": pre_kv,
            "n_decode": n_dec, "decode_ctx_sum": dec_ctx, "out_rows": out,
            "stage_tau": [float(t) for t in b["stage_tau"]],
            "c_start": [float(c[0]) for c in comp], "c_end": [float(c[1]) for c in comp],
            "h_start": [float(h["start"]) for h in hops], "h_end": [float(h["end"]) for h in hops],
            "wire_bytes": [int(h["wire_bytes"]) for h in hops],
        })
    out_path = Path(out_path)
    pd.DataFrame(rows).to_parquet(out_path, index=False)
    m = {"schema": "pp_passes.v1", "P": P, "Q": int(meta["Q"]), "budgets": meta.get("budgets"),
         "kv": meta.get("kv"), "network": meta.get("network"), "n_passes": len(rows)}
    Path(str(out_path) + ".meta.json").write_text(json.dumps(m, indent=1) + "\n")
    return m


def load_passes(run_dir) -> pd.DataFrame:
    p = Path(run_dir) / PASSES
    if not p.exists():
        raise FileNotFoundError(f"{run_dir}: no {PASSES} (rerun the config with SPOTLAB_PP_TRACE and "
                                f"`python -m analysis.pp_trace compact`; experiments/pp_big/burst_big.sh)")
    return pd.read_parquet(p).sort_values("seq").reset_index(drop=True)


def load_priced(run_dir) -> np.ndarray:
    p = Path(run_dir) / PRICED
    if not p.exists():
        raise FileNotFoundError(f"{run_dir}: no {PRICED} (experiments/pp_ladder/aisim_price_passes.py)")
    d = json.loads(p.read_text())
    return np.asarray(d["T_ms"], dtype=float) / 1e3


# ------------------------------------------------------------------------------ replay
def replay(passes: pd.DataFrame, taus: Sequence[Sequence[float]], x: Sequence[float]) -> Dict[str, np.ndarray]:
    """Re-time the passes through the sync V1 pipeline (module docstring, step 3c). ``taus[i]``:
    pass i's per-stage compute times; ``x[i]``: its hop time (every boundary). Returns predicted
    submit, per-stage compute end and retirement times, and the slack kept from the trace."""
    n = len(passes)
    P = len(taus[0]) if n else 0
    obs_sub = passes["submit"].to_numpy(float)
    obs_ret = passes["retire"].to_numpy(float)
    sub = np.empty(n)
    ret = np.empty(n)
    slack = np.zeros(n)
    trig = np.full(n, -1)
    c_end = np.empty((n, P))
    # release[s]: when the previous pass freed stage s (outbound hop end; compute end on the last).
    release = [-math.inf] * P
    for i in range(n):
        # Latest observed retirement at or before this submission, among earlier passes.
        k = bisect.bisect_right(obs_ret, obs_sub[i], 0, i) - 1
        if k >= 0:
            slack[i] = obs_sub[i] - obs_ret[k]
            sub[i] = ret[k] + slack[i]
            trig[i] = k
        else:
            sub[i] = obs_sub[i]
        t = max(sub[i], release[0])
        t += taus[i][0]
        c_end[i, 0] = t
        new_release = [0.0] * P
        for s in range(P - 1):
            h0 = max(c_end[i, s], release[s + 1])
            h1 = h0 + x[i]
            new_release[s] = h1
            c_end[i, s + 1] = h1 + taus[i][s + 1]
        new_release[P - 1] = c_end[i, P - 1]
        release = new_release
        ret[i] = c_end[i, P - 1]
    return {"submit": sub, "retire": ret, "c_end": c_end, "slack": slack, "trigger": trig}


def steady_window(ts: pd.DataFrame, min_waiting: int = 1) -> tuple:
    """[t_lo, t_hi] of the backlogged steady state (waiting >= 1, passes started), without the
    first and last such interval."""
    s = ts[(ts["iters"] > 0) & (ts["waiting"].fillna(0) >= min_waiting)].sort_values("t_lo")
    s = s.iloc[1:-1]
    if not len(s):
        raise ValueError("no steady saturated interval")
    return float(s["t_lo"].min()), float(s["t_hi"].max())


def check(passes: pd.DataFrame, T_s: np.ndarray, stage_times: Callable[[float], List[float]],
          hop: Callable[[int], float], window: tuple, label: str = "") -> dict:
    """Pricing, hop and replay checks of one run (module docstring)."""
    n = len(passes)
    if len(T_s) != n:
        raise ValueError(f"{len(T_s)} prices for {n} passes")
    taus = [stage_times(float(t)) for t in T_s]
    obs_tau = np.array(passes["stage_tau"].tolist(), dtype=float)
    pred_tau = np.array(taus, dtype=float)
    price_rel = np.abs(pred_tau / obs_tau - 1.0)
    x = np.array([hop(int(r)) for r in passes["rows"]])
    obs_x = np.array([np.subtract(e, s) for s, e in zip(passes["h_start"], passes["h_end"])], dtype=float)
    hop_rel = np.abs(obs_x / x[:, None] - 1.0) if obs_x.size else np.zeros((n, 0))
    r = replay(passes, taus, x)
    obs_ret = passes["retire"].to_numpy(float)
    t0, t1 = window
    sel = np.flatnonzero((passes["submit"].to_numpy(float) >= t0) & (obs_ret <= t1))
    if len(sel) < 3:
        return {"check": "saturated_replay", "pass": False, "why": f"{len(sel)} passes in the steady window",
                "timing_label": label}
    i0, i1 = int(sel[0]), int(sel[-1])
    toks = float(passes["out_rows"].to_numpy(float)[i0 + 1:i1 + 1].sum())
    obs_span, pred_span = obs_ret[i1] - obs_ret[i0], r["retire"][i1] - r["retire"][i0]
    obs_rate, pred_rate = toks / obs_span, toks / pred_span
    rate_rel = obs_rate / pred_rate - 1.0
    drift = np.abs((r["retire"][i0:i1 + 1] - r["retire"][i0]) - (obs_ret[i0:i1 + 1] - obs_ret[i0]))
    drift_frac = float(drift.max() / obs_span)
    win = passes.iloc[i0:i1 + 1]
    pure = (win["n_prefill"] == 0).to_numpy()
    out = {
        "check": "saturated_replay", "n_passes": n, "window": [t0, t1], "n_window": int(i1 - i0 + 1),
        "rows_window": {"mean": float(win["rows"].mean()), "p05": float(win["rows"].quantile(0.05)),
                        "p95": float(win["rows"].quantile(0.95)), "max": int(win["rows"].max())},
        "mixed_frac_window": float(1.0 - pure.mean()),
        "slack_nonzero_window": int((r["slack"][i0:i1 + 1] > 1e-12).sum()),
        "pricing": {"max_rel": float(price_rel.max()), "p99_rel": float(np.quantile(price_rel, 0.99)),
                    "tol": PRICE_TOL, "pass": bool(price_rel.max() <= PRICE_TOL)},
        "hops": {"max_rel": float(hop_rel.max()) if hop_rel.size else 0.0, "tol": HOP_TOL,
                 "pass": bool((hop_rel.max() if hop_rel.size else 0.0) <= HOP_TOL)},
        "observed_tok_s": obs_rate, "predicted_tok_s": pred_rate, "rel_err": rate_rel, "tol": RATE_TOL,
        "drift_frac": drift_frac, "drift_tol": DRIFT_TOL, "timing_label": label,
    }
    out["pass"] = bool(out["pricing"]["pass"] and out["hops"]["pass"] and abs(rate_rel) <= RATE_TOL
                       and drift_frac <= DRIFT_TOL)
    return out


def trace_run(run_dir, bin_path, cwd, outputs: str = "full") -> dict:
    """Rerun a finished run's config (``<run_dir>/run.toml``) with ``SPOTLAB_PP_TRACE`` into a
    scratch dir next to it, require the rerun's requests to equal the original's (the trace must
    not change results), compact the trace into ``<run_dir>/pp_passes.parquet`` and delete the raw
    trace and the scratch outputs. Raises on any failure."""
    import os
    import shutil
    import subprocess

    from . import outputs as O

    run_dir = Path(run_dir).resolve()
    work = run_dir.parent / f".{run_dir.name}.trace"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    raw = work / "trace.jsonl"
    try:
        env = dict(os.environ, SPOTLAB_PP_TRACE=str(raw))
        out_dir = work / "out"
        proc = subprocess.run([str(Path(bin_path).resolve()), "--outputs", outputs, str(run_dir / "run.toml"),
                               str(out_dir)], cwd=str(cwd), env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"{run_dir}: traced rerun exit {proc.returncode}: {proc.stderr[-2000:]}")
        a, b = O.load_requests(run_dir), O.load_requests(out_dir)
        if not a.reset_index(drop=True).equals(b.reset_index(drop=True)):
            raise RuntimeError(f"{run_dir}: the traced rerun's requests differ from the run's")
        m = compact(raw, run_dir / PASSES)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return m


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m analysis.pp_trace")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("compact", help="SPOTLAB_PP_TRACE JSONL -> pp_passes.parquet (+ .meta.json)")
    p.add_argument("trace")
    p.add_argument("out")
    p = sub.add_parser("trace", help="rerun finished PP runs with SPOTLAB_PP_TRACE and compact into each run dir")
    p.add_argument("--bin", required=True, help="the spotlab-run that ran them")
    p.add_argument("--cwd", default=".", help="the directory the planner ran them from (relative paths)")
    p.add_argument("--outputs", default="full")
    p.add_argument("run_dirs", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "compact":
        print(json.dumps(compact(a.trace, a.out)))
    else:
        import tomllib

        for d in a.run_dirs:
            cfg = tomllib.loads((Path(d) / "run.toml").read_text())
            if int(((cfg.get("candidate") or {}).get("aggregated") or {}).get("pp", 1)) <= 1:
                print(json.dumps({"run_dir": str(d), "skipped": "PP1 (no pipeline to trace)"}))
                continue
            m = trace_run(d, a.bin, a.cwd, a.outputs)
            print(json.dumps({"run_dir": str(d), "P": m["P"], "n_passes": m["n_passes"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
