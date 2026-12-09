"""Pass replay: an independent re-timing of a failure-free single-replica run from its per-pass
tables (docs/design/pp-big-models.md §3; schemas §6.7.9). Works for any P, including P = 1.

Inputs, all from one run dir written with ``spotlab-run --passes``:

* ``passes.parquet``: the passes in report order and each pass's entries (request, prefill flag,
  resident context, positions, outputs) - the **composition and order** of the passes;
* ``pp_stages.parquet`` (P > 1): the simulator's recorded stage computes, hops, wire bytes and
  retirements - **only compared against**, never used to drive the replay;
* ``requests.parquet``: request arrivals (release + driver buffering) and the recorded first-token
  and completion times;
* ``pp_passes.priced.json``: each pass priced independently through AISim
  (``experiments/pp_ladder/aisim_price_passes.py``, AISim venv), split per stage with the run's
  per-stage split (``analysis.pp_ladder.stage_times``).

The replay derives every time from rules, not from the trace:

* **Formation** follows vLLM's sync V1 ``step_with_batch_queue`` with queue depth Q = P (pp.md
  §3.3 A0/A1; P = 1 is the plain synchronous engine): the loop forms a batch when woken (an
  arrival while idle, a retirement, or right after a real formation while the queue has room and
  its oldest entry is in flight); an empty formation with batches in flight occupies a queue entry
  and blocks the loop until the oldest batch retires; with nothing in flight it idles until an
  arrival. A traced pass is formed at the first formation at which every one of its requests has
  arrived and is not in flight (its previous pass retired). A formation at which only some are
  available means the run diverged from the rule: the check fails there. There is no observed
  submit, trigger or slack anywhere in the replay: a scheduler stall, a different queue depth or
  a wait not explained by an empty queue shows up as a submit-time error.
* **Stages**: stage 0 is FIFO; a stage holds a batch from the start of its inbound hop until its
  outbound hop ends (the last stage: until its compute ends); a hop starts when the sender has
  computed and the receiver is free and takes ``λ + wire_bytes / rate``; retirement is the last
  stage's compute end. Compute times are the AISim split; wire bytes are recomputed from the
  model's published hidden size (vLLM's ``IntermediateTensors``: ``hidden_states`` and
  ``residual``, BF16, rows padded to vLLM's default CUDA-graph capture sizes), never read from the
  manifest; ``λ`` and ``rate`` come from the run's network (``analysis.pp_ladder.hop_model``).

Checks (pre-declared tolerances):

1. order: passes retire in submission order, every retirement equals its last stage's compute end,
   ``pp_stages`` seqs are contiguous and match ``passes`` one to one (P > 1); passes never overlap
   (P = 1);
2. absolute times: every pass's submit, every stage's compute start and end, every hop's start and
   end, and every retirement against the replay, with no offset removed (``TIME_TOL``);
3. wire bytes: recorded == recomputed, exactly;
4. per-request retirement: each request's first token (``release + ttft_s``) and completion
   (``release + e2e_s``) against the replayed retirement of the passes that produced them
   (``ttft_s`` / ``e2e_s`` are f32: tolerance ``max(TIME_TOL, 4 ulp)``), and outputs per request
   == the request's delivered tokens;
5. pricing (diagnostic, explains a failure of 2): the trace's planned ``tau_s`` against the AISim
   split, max |rel| ≤ ``PRICE_TOL``;
6. the steady-window output rate (replayed vs observed; a summary, implied by 2).
"""
from __future__ import annotations

import heapq
import json
import math
import tomllib
from collections import deque
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

TIME_TOL = 1e-6  # s, absolute, every replayed event
PRICE_TOL = 0.005
RATE_TOL = 0.01

PASSES = "passes.parquet"
ENTRIES = "pass_entries.parquet"
STAGES = "pass_stages.parquet"  # `pp_stages.parquet` in runs older than outputs.v3 (`_pass_tables`)
PRICED = "pp_passes.priced.json"

# Published hidden sizes (the models' Hugging Face configs), keyed by the engine model file stem.
HIDDEN = {
    "llama-3.1-70b": 8192, "llama-3.1-70b-fp8": 8192, "llama-3.1-70b-fp8dyn": 8192,
    "llama-3.1-405b": 16384, "llama-3.1-405b-fp8dyn": 16384,
    "qwen3-235b-a22b": 4096, "qwen3-235b-a22b-fp8": 4096, "qwen3-235b-a22b-instruct-2507-fp8": 4096,
}
INTERMEDIATE_TENSORS = 2  # hidden_states + residual
ACTIVATION_BYTES = 2  # BF16 between stages (FP8 checkpoints included)


# ------------------------------------------------------------------------------ inputs
def vllm_capture_sizes(max_num_seqs: int, max_num_batched_tokens: int) -> List[int]:
    """vLLM's default CUDA-graph capture sizes: 1, 2, 4, then steps of 8 below 256 and 16 from
    256, up to min(2·max_num_seqs, 512, max_num_batched_tokens)."""
    top = max(1, min(2 * max_num_seqs, 512, max_num_batched_tokens))
    sizes = [1, 2, 4] + list(range(8, 256, 8)) + list(range(256, top + 1, 16))
    return [s for s in sizes if s <= top]


def wire_model(cfg: dict) -> Callable[[int], int]:
    """Expected wire bytes of one hop for a batch of ``rows`` scheduled positions, from the model's
    published hidden size and vLLM's padding (independent of the run manifest)."""
    stem = Path(str((cfg.get("engine") or {}).get("model", ""))).stem
    if stem not in HIDDEN:
        raise KeyError(f"no published hidden size for engine model {stem!r} (analysis/pp_trace.py HIDDEN)")
    sch = (cfg.get("engine") or {}).get("scheduler") or {}
    pipe = sch.get("pipeline") or {}
    eager = str(pipe.get("cudagraph_mode", "full_and_piecewise")).lower() == "none"
    sizes = sorted(pipe.get("cudagraph_capture_sizes") or vllm_capture_sizes(int(sch.get("max_num_seqs", 256)),
                                                                              int(sch.get("max_num_batched_tokens", 8192))))
    per_row = INTERMEDIATE_TENSORS * HIDDEN[stem] * ACTIVATION_BYTES

    def f(rows: int) -> int:
        n = rows if eager else next((s for s in sizes if s >= rows), rows)
        return int(n) * per_row
    return f


def _pass_tables(run_dir: Path):
    """``(passes, pass_entries, read_stages)`` of a ``--passes`` run in the `outputs.v3` shape,
    whichever schema the run was written with: older runs name the stage table
    ``pp_stages.parquet`` and the pass columns ``pp_seq`` / ``pp_step``."""
    from tools.common import outputs_schema as S

    schema = S.V1_OUTPUTS_SCHEMA
    if (run_dir / "outputs.json").exists():
        schema = json.loads((run_dir / "outputs.json").read_text()).get("schema", schema)
    ps = pd.read_parquet(run_dir / S.table_file("passes", schema)[0])
    if schema != S.OUTPUTS_SCHEMA:
        ps = ps.rename(columns={old: new for new, old in S.LEGACY_RENAMES["passes"].items()})
    e = pd.read_parquet(run_dir / S.table_file("pass_entries", schema)[0])
    return ps, e, lambda: pd.read_parquet(run_dir / S.table_file("pass_stages", schema)[0])


def load_run(run_dir) -> dict:
    """Passes (one row per pass, report order), requests and, for P > 1, the recorded stages of a
    ``--passes`` run (schemas §6.7.9: ``passes``, ``pass_entries``, ``pass_stages``). Raises on
    anything the replay cannot take: no per-pass tables, more than one pool or worker, entries not
    matching their passes, an entry without a request row, stages not matching passes."""
    run_dir = Path(run_dir)
    if not (run_dir / PASSES).exists():
        raise FileNotFoundError(f"{run_dir}: no {PASSES} (run spotlab-run with --passes; planner "
                                f"`[outputs] passes = true` or `run --passes`)")
    cfg = tomllib.loads((run_dir / "run.toml").read_text())
    _check_replayable(run_dir, cfg)
    ps, e, read_stages = _pass_tables(run_dir)
    if ps[["pool", "worker"]].drop_duplicates().shape[0] > 1:
        raise ValueError(f"{run_dir}: passes on more than one pool/worker (several replicas, or a replica replaced or re-formed after a kill, e.g. pp_shrink_restart at another width); the replay checks one fixed-width execution only")
    n = len(ps)
    if not np.array_equal(ps["pass"].to_numpy(), np.arange(n)):
        raise ValueError(f"{run_dir}: {PASSES}: pass must be 0, 1, 2, ... in row order")
    ep = e["pass"].to_numpy()
    if not (np.diff(ep) >= 0).all():
        raise ValueError(f"{run_dir}: {ENTRIES} rows not in pass order")
    if not np.array_equal(np.bincount(ep, minlength=n)[:n], ps["entries"].to_numpy()) or (len(ep) and ep[-1] >= n):
        raise ValueError(f"{run_dir}: {ENTRIES} rows per pass != passes.entries")
    req = pd.read_parquet(run_dir / "requests.parquet")
    req["key"] = req["copy"].astype(str) + "/" + req["req_id"].astype(str)
    idx = {k: i for i, k in enumerate(req["key"])}
    e["key"] = e["copy"].astype(str) + "/" + e["req_id"].astype(str)
    miss = set(e["key"]) - set(idx)
    if miss:
        raise ValueError(f"{run_dir}: {len(miss)} pass entries without a request row (e.g. {sorted(miss)[:3]})")
    e["r"] = e["key"].map(idx).astype(int)
    pre = e["prefill"].to_numpy(bool)
    e["pt"] = np.where(pre, e["num_tokens"], 0)
    e["pk"] = np.where(pre, e["context_tokens"], 0)
    e["dc"] = np.where(pre, 0, e["context_tokens"] + 1)  # decode context incl. the current token
    g = e.groupby("pass", sort=True)
    full = lambda v, fill=0: v.reindex(range(n), fill_value=fill).to_numpy()  # noqa: E731
    passes = pd.DataFrame({
        "pass": np.arange(n), "submit": ps["start_s"].to_numpy(float), "retire": ps["end_s"].to_numpy(float),
        "rows": ps["rows"].to_numpy(np.int64), "n_entries": ps["entries"].to_numpy(np.int64),
        "n_prefill": full(g["prefill"].sum()), "prefill_tokens": full(g["pt"].sum()), "prefill_kv": full(g["pk"].sum()),
        "n_decode": full(g.size() - g["prefill"].sum()), "decode_ctx_sum": full(g["dc"].sum()),
        "out_rows": full(g["num_output"].sum()), "seq": ps["seq"],
    })
    if not np.array_equal(full(g["num_tokens"].sum()), passes["rows"].to_numpy()):
        raise ValueError(f"{run_dir}: passes.rows != the sum of its entries' num_tokens")
    lists = lambda c: list(full(g[c].apply(list), None))  # noqa: E731
    e["live"] = e["outcome"].astype(str).eq("live")
    g = e.groupby("pass", sort=True)
    passes["req"], passes["nout"], passes["pre"], passes["live"] = (
        [v if v is not None else [] for v in lists(c)] for c in ("r", "num_output", "prefill", "live"))
    P = int(((cfg.get("candidate") or {}).get("aggregated") or {}).get("pp", 1))
    if "step" in ps and ps["step"].notna().any():
        raise ValueError(f"{run_dir}: async runner (step recorded): the pass replay models the "
                         "sync V1 Q = P loop only; it does not check async_v2 runs")
    out = {"run_dir": run_dir, "cfg": cfg, "P": P, "passes": passes, "requests": req, "stages": None}
    if P > 1:
        out["stages"] = _stage_lists(read_stages(), passes, P, run_dir)
    return out


def _runners(node) -> List[str]:
    """Every `runner` value anywhere in a run config (global and role-scoped pipelines)."""
    if isinstance(node, dict):
        out = [str(v) for k, v in node.items() if k == "runner" and not isinstance(v, (dict, list))]
        return out + [r for v in node.values() for r in _runners(v)]
    if isinstance(node, list):
        return [r for v in node for r in _runners(v)]
    return []


def _async_scheduling(node) -> bool:
    """Whether any scheduler table in a run config sets ``async_scheduling = true``
    (single-stage async scheduling, docs/design/ttft-async-scheduling.md)."""
    if isinstance(node, dict):
        return node.get("async_scheduling") is True or any(_async_scheduling(v) for v in node.values())
    if isinstance(node, list):
        return any(_async_scheduling(v) for v in node)
    return False


def _manifest_async(run_dir: Path) -> bool:
    """Whether the run's manifest labels an engine ``scheduling.mode = "async"``."""
    path = run_dir / "manifest.json"
    if not path.exists():
        return False
    engines = (json.loads(path.read_text()).get("components") or {}).get("engine") or []
    return any(((e or {}).get("scheduling") or {}).get("mode") == "async" for e in engines)


def _check_replayable(run_dir: Path, cfg: dict) -> None:
    """The replay covers aggregated, sync V1 runs only: refuse P/D (disaggregated) runs, any
    async PP runner (global or role-scoped) and single-stage async scheduling (config or
    manifest), before reading a pass."""
    roles = None
    if (run_dir / "outputs.json").exists():
        roles = json.loads((run_dir / "outputs.json").read_text()).get("roles")
    disagg = [k for k in ("prefill", "decode")
              if k in (cfg.get("candidate") or {}) or k in (cfg.get("engine") or {})]
    if (roles is not None and roles != ["aggregated"]) or disagg:
        raise ValueError(f"{run_dir}: a P/D (disaggregated) run (roles {roles}, sections {disagg}): the pass "
                         "replay supports aggregated runs only")
    asyn = sorted(set(r for r in _runners(cfg) if r != "sync_v1"))
    if asyn:
        raise ValueError(f"{run_dir}: async PP runner ({', '.join(asyn)}): the pass replay models the sync V1 "
                         "Q = P loop only; it does not check async_v2 runs")
    if _async_scheduling(cfg) or _manifest_async(run_dir):
        raise ValueError(f"{run_dir}: async scheduling (async_scheduling = true, Q = 2): the pass replay models "
                         "the sync V1 Q = P loop only; it does not check async runs")


def _stage_lists(st: pd.DataFrame, passes: pd.DataFrame, P: int, run_dir) -> pd.DataFrame:
    """Per pass: the recorded per-stage compute and per-hop times (``pass_stages`` joined by pass)."""
    n = len(passes)
    if passes["seq"].isna().any():  # passes.v1 only: a pass that did not go through the pipeline
        raise ValueError(f"{run_dir}: a P = {P} run with a pass that is not a pipelined PP pass")
    if "stages" in st and (st["stages"] != P).any():
        w = sorted(set(int(v) for v in st["stages"]))
        raise ValueError(f"{run_dir}: pipeline width changed during the run (widths {w}, configured P = {P}; "
                         "e.g. pp_shrink_restart): the pass replay checks one fixed-width execution only")
    key = st["pass"].to_numpy() * P + st["stage"].to_numpy()
    if len(st) != n * P or not np.array_equal(key, np.arange(n * P)):
        raise ValueError(f"{run_dir}: {STAGES}: {P} stage rows per pass, in (pass, stage) order, expected")
    m = lambda c: st[c].to_numpy(float).reshape(n, P)  # noqa: E731
    out = pd.DataFrame({"seq": passes["seq"].to_numpy(np.int64), "tau": list(m("tau_s")),
                        "c_start": list(m("compute_start_s")), "c_end": list(m("compute_end_s"))})
    out["h_start"] = list(m("hop_start_s")[:, :-1])
    out["h_end"] = list(m("hop_end_s")[:, :-1])
    out["wire_bytes"] = list(st["wire_bytes"].to_numpy(float).reshape(n, P)[:, :-1])
    return out


def load_priced(run_dir, n: Optional[int] = None) -> np.ndarray:
    p = Path(run_dir) / PRICED
    if not p.exists():
        raise FileNotFoundError(f"{run_dir}: no {PRICED} (experiments/pp_ladder/aisim_price_passes.py)")
    d = json.loads(p.read_text())
    T = np.asarray(d["T_ms"], dtype=float) / 1e3
    if n is not None and len(T) != n:
        raise ValueError(f"{run_dir}: {len(T)} prices for {n} passes")
    return T


# ------------------------------------------------------------------------------ replay
def replay(req: Sequence[Sequence[int]], arrival: Sequence[float], taus: Sequence[Sequence[float]],
           x: Sequence[float], P: int, Q: Optional[int] = None,
           cont: Optional[Sequence[Sequence[bool]]] = None) -> dict:
    """Re-time passes of the given composition (``req[k]``: request indices of pass k, in report
    order) from the formation and stage rules (module docstring). ``arrival[r]``: request r's
    arrival; ``taus[k]``: pass k's per-stage compute times; ``x[k]``: its hop time;
    ``cont[k][i]``: entry i of pass k is a non-final prefill chunk (it samples no token), so its
    request's next chunk may be scheduled while the pass is in flight (vLLM V1 advances
    ``num_computed_tokens`` at scheduling); any other entry's request waits for the pass to retire.
    Returns predicted submit, per-stage compute start/end, hop start/end and retirement, and
    ``diverged`` (the first pass formed only partly available, or None)."""
    Q = P if Q is None else Q
    n = len(req)
    sub, ret = np.full(n, np.nan), np.full(n, np.nan)
    cs, ce = np.full((n, P), np.nan), np.full((n, P), np.nan)
    hs, he = np.full((n, max(P - 1, 0)), np.nan), np.full((n, max(P - 1, 0)), np.nan)
    avail = np.asarray(arrival, dtype=float).copy()
    latest = np.full(len(avail), -1)  # the request's latest submitted pass
    release = [-math.inf] * P  # when the previous batch freed each stage
    slots: deque = deque()  # the batch queue: pass index or None (an empty formation)
    flight: list = []  # (retire, k)
    blocked = False
    k = 0
    pending = float(max(avail[r] for r in req[0])) if n else None
    diverged = None
    while k < n:
        if flight and (pending is None or flight[0][0] <= pending):
            r_t, j = heapq.heappop(flight)  # engine events at t settle before formations at t
            slots.remove(j)
            blocked = False
            for q in req[j]:
                if latest[q] == j:
                    avail[q] = min(avail[q], r_t)
            if pending is None and len(slots) < Q:
                pending = r_t
            continue
        if pending is None:
            diverged = {"pass": k, "why": "the loop stalled with nothing in flight"}
            break
        t, pending = pending, None
        if blocked or len(slots) >= Q:
            continue
        ok = avail[list(req[k])] <= t
        if ok.all():
            sub[k] = t
            c = max(t, release[0])
            new = [0.0] * P
            for s in range(P):
                cs[k, s] = c
                ce[k, s] = c + taus[k][s]
                if s < P - 1:
                    h0 = max(ce[k, s], release[s + 1])
                    hs[k, s], he[k, s] = h0, h0 + x[k]
                    new[s] = he[k, s]
                    c = he[k, s]
            new[P - 1] = ce[k, P - 1]
            release = new
            ret[k] = ce[k, P - 1]
            for i, q in enumerate(req[k]):
                latest[q] = k
                avail[q] = t if (cont is not None and cont[k][i]) else math.inf
            heapq.heappush(flight, (ret[k], k))
            slots.append(k)
            k += 1
            submitted = True
        elif ok.any():
            diverged = {"pass": k, "t": t, "why": "formed with only part of its requests available"}
            break
        elif not flight:
            slots.clear()  # idle until an arrival
            pending = float(avail[list(req[k])].max())
            continue
        else:
            slots.append(None)
            submitted = False
        head = slots[0] is not None
        if submitted and len(slots) < Q and head:
            pending = t
        elif head:
            blocked = True
        else:
            slots.popleft()
            pending = t
    return {"submit": sub, "c_start": cs, "c_end": ce, "h_start": hs, "h_end": he, "retire": ret,
            "diverged": diverged}


def steady_window(ts: pd.DataFrame, min_waiting: int = 1) -> tuple:
    """[t_lo, t_hi] of the backlogged steady state (waiting >= 1, passes started), without the
    first and last such interval."""
    s = ts[(ts["iters"] > 0) & (ts["waiting"].fillna(0) >= min_waiting)].sort_values("t_lo")
    s = s.iloc[1:-1]
    if not len(s):
        raise ValueError("no steady saturated interval")
    return float(s["t_lo"].min()), float(s["t_hi"].max())


# ------------------------------------------------------------------------------ check
def _err(pred, obs) -> dict:
    d = np.abs(np.asarray(pred, float) - np.asarray(obs, float))
    if not d.size:
        return {"max_abs_s": 0.0, "first": None, "pass": True}
    bad = ~(d <= TIME_TOL)  # NaN counts as bad
    first = int(np.argwhere(bad)[0][0]) if bad.any() else None
    return {"max_abs_s": float(np.nanmax(d)) if np.isfinite(d).any() else math.inf, "first": first,
            "pass": not bad.any()}


def _order(run: dict) -> dict:
    p, st = run["passes"], run["stages"]
    out = {}
    if st is None:
        out["no_overlap"] = bool((p["submit"].to_numpy()[1:] >= p["retire"].to_numpy()[:-1]).all())
    else:
        # pass = report (retirement) order; pp_seq = submission order: every batch retired, in order
        out["retire_in_submission_order"] = bool(np.array_equal(st["seq"].to_numpy(), np.arange(len(p))))
        out["retire_times_non_decreasing"] = bool((np.diff(p["retire"].to_numpy()) >= 0).all())
        out["retire_is_last_compute_end"] = bool(all(c[-1] == r for c, r in zip(st["c_end"], p["retire"])))
        out["stage0_not_before_submit"] = bool(all(c[0] >= s_ for c, s_ in zip(st["c_start"], p["submit"])))
    out["pass"] = all(out.values())
    return out


def check(run: dict, T_s: np.ndarray, stage_times: Callable[[float], List[float]], hop: Optional[dict],
          window: tuple, label: str = "") -> dict:
    """Order, absolute-time, wire-byte, per-request and pricing checks of one run (module docstring).
    ``hop``: ``analysis.pp_ladder.hop_model`` (latency and rate; its wire bytes are not used)."""
    p, st, P, rq = run["passes"], run["stages"], run["P"], run["requests"]
    n = len(p)
    if len(T_s) != n:
        raise ValueError(f"{len(T_s)} prices for {n} passes")
    taus = [stage_times(float(t)) for t in T_s] if P > 1 else [[float(t)] for t in T_s]
    wire = wire_model(run["cfg"])
    exp_bytes = np.array([wire(int(r)) for r in p["rows"]], dtype=np.int64)
    x = (hop["latency_s"] + exp_bytes / hop["rate_Bps"]) if P > 1 else np.zeros(n)
    buf = rq["buffer_s"].astype(float)
    if buf.isna().any():
        raise ValueError("a request was never submitted (failure-free single-replica runs only)")
    arrival = rq["release_s"].to_numpy(float) + buf.to_numpy()
    # A non-final prefill chunk, or an entry whose request left in flight, does not hold its request.
    cont = [[(bool(pf) and o == 0) or bool(dr) for pf, o, dr in zip(pf_k, no_k, dr_k)]
            for pf_k, no_k, dr_k in zip(p["pre"], p["nout"], [[not v for v in k] for k in p["live"]])]
    r = replay(list(p["req"]), arrival, taus, list(x), P, cont=cont)
    out: Dict[str, object] = {"check": "pass_replay", "P": P, "Q": P, "n_passes": n, "timing_label": label,
                              "order": _order(run), "diverged": r["diverged"]}
    times = {"submit": _err(r["submit"], p["submit"]), "retire": _err(r["retire"], p["retire"])}
    if st is not None:
        times["compute_start"] = _err(r["c_start"], np.array(st["c_start"].tolist(), float))
        times["compute_end"] = _err(r["c_end"], np.array(st["c_end"].tolist(), float))
        times["hop_start"] = _err(r["h_start"], np.array(st["h_start"].tolist(), float))
        times["hop_end"] = _err(r["h_end"], np.array(st["h_end"].tolist(), float))
        obs_b = np.array(st["wire_bytes"].tolist(), dtype=np.int64)
        bad_b = obs_b != exp_bytes[:, None]
        out["wire_bytes"] = {"pass": not bad_b.any(), "n_bad": int(bad_b.any(axis=1).sum()),
                             "first": int(np.argwhere(bad_b)[0][0]) if bad_b.any() else None,
                             "bytes_per_row": int(wire(1))}
        pr = np.abs(np.array(taus, float) / np.array(st["tau"].tolist(), float) - 1.0)
        out["pricing"] = {"max_rel": float(pr.max()), "tol": PRICE_TOL, "pass": bool(pr.max() <= PRICE_TOL)}
    else:
        pr = np.abs(np.asarray(T_s, float) / (p["retire"] - p["submit"]).to_numpy(float) - 1.0)
        out["pricing"] = {"max_rel": float(pr.max()), "tol": PRICE_TOL, "pass": bool(pr.max() <= PRICE_TOL)}
    out["times"] = times
    out["requests"] = _per_request(p, rq, r["retire"])
    # slack: observed submit later than the rule's (never explained: idle waits are in the replay)
    out["submit_late_max_s"] = float(np.nanmax(p["submit"].to_numpy(float) - r["submit"])) if n else 0.0
    # steady-window rate (summary)
    t0, t1 = window
    sel = np.flatnonzero((p["submit"].to_numpy(float) >= t0) & (p["retire"].to_numpy(float) <= t1))
    if len(sel) >= 3:
        i0, i1 = int(sel[0]), int(sel[-1])
        toks = float(p["out_rows"].to_numpy(float)[i0 + 1:i1 + 1].sum())
        obs_rate = toks / (p["retire"].iloc[i1] - p["retire"].iloc[i0])
        pred_rate = toks / (r["retire"][i1] - r["retire"][i0])
        win = p.iloc[i0:i1 + 1]
        out.update(window=[t0, t1], n_window=int(i1 - i0 + 1), observed_tok_s=obs_rate, predicted_tok_s=pred_rate,
                   rel_err=obs_rate / pred_rate - 1.0, rate_tol=RATE_TOL,
                   rows_window={"mean": float(win["rows"].mean()), "p05": float(win["rows"].quantile(0.05)),
                                "p95": float(win["rows"].quantile(0.95))},
                   mixed_frac_window=float((win["n_prefill"] > 0).mean()))
        rate_ok = abs(out["rel_err"]) <= RATE_TOL
    else:
        out["why"] = f"{len(sel)} passes in the steady window"
        rate_ok = False
    out["pass"] = bool(out["order"]["pass"] and r["diverged"] is None and all(v["pass"] for v in times.values())
                       and out.get("wire_bytes", {"pass": True})["pass"] and out["requests"]["pass"]
                       and out["pricing"]["pass"] and rate_ok)
    return out


def _per_request(p: pd.DataFrame, rq: pd.DataFrame, pred_ret: np.ndarray) -> dict:
    """First-token and completion times per request against the replayed retirements, and outputs
    per request against delivered tokens."""
    n_r = len(rq)
    first = np.full(n_r, np.nan)
    last = np.full(n_r, np.nan)
    outs = np.zeros(n_r, dtype=np.int64)
    for k, (rs, no) in enumerate(zip(p["req"], p["nout"])):
        for r_i, o in zip(rs, no):
            if o > 0:
                if np.isnan(first[r_i]):
                    first[r_i] = pred_ret[k]
                last[r_i] = pred_ret[k]
                outs[r_i] += o
    rel = rq["release_s"].to_numpy(float)
    res = {}
    for name, col, pred, mask in (("first_token", "ttft_s", first, rq["ttft_s"].notna().to_numpy()),
                                  ("completion", "e2e_s", last, rq["e2e_s"].notna().to_numpy())):
        obs = rel[mask] + rq.loc[mask, col].to_numpy(np.float32).astype(float)
        tol = np.maximum(TIME_TOL, 4 * np.spacing(rq.loc[mask, col].to_numpy(np.float32)).astype(float))
        d = np.abs(pred[mask] - obs)
        bad = ~(d <= tol)
        res[name] = {"n": int(mask.sum()), "n_bad": int(bad.sum()),
                     "max_abs_s": float(np.nanmax(d)) if d.size else 0.0, "pass": not bad.any()}
    ob = outs != rq["delivered_tokens"].to_numpy(np.int64)
    res["outputs_equal_delivered"] = {"n_bad": int(ob.sum()), "pass": not ob.any()}
    res["pass"] = all(v["pass"] for v in res.values())
    return res


# ------------------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m analysis.pp_trace",
                                 description="summarize the per-pass tables of --passes runs")
    ap.add_argument("run_dirs", nargs="+")
    a = ap.parse_args(argv)
    for d in a.run_dirs:
        run = load_run(d)
        p = run["passes"]
        print(json.dumps({"run_dir": str(d), "P": run["P"], "n_passes": len(p), "rows_mean": float(p["rows"].mean())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
