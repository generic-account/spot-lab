"""PP experiment 1 analysis: pipeline-parallel replicas vs single-instance replicas
(docs/design/pp-exp1.md; spec experiments/pp_llama70b_v1.toml).

Every function takes the frames the existing readers return: the ledger (`analysis.ledger.build`,
one row per run: cost, ``n_slo__<L>``, ``n_counted``, candidate columns, ``meta_cell``, ``rep``,
``replicas_<role>_*`` from ``summary.replicas``), ``replica_events`` (`analysis.outputs.load_replica_events`)
and ``requests`` (`analysis.outputs.load_requests`). Nothing here re-reads run files except
`add_run_columns` (``run.toml`` policy parameters and the timing label, which the ledger lacks).

Conventions:

* **Arm.** ``pp`` = a configured PP role with width P > 1; ``single`` = a legacy single-instance
  replica (P = 1). Candidate key = `analysis.estimators.cand_col`.
* **Pairing.** Runs with the same ``meta_cell`` and ``rep`` replay the same eviction process and
  workload draw (same seeds, same pool universe), so arm contrasts are paired per rep
  (`analysis.stats.paired_log_ratio_ci`, `paired_diff_ci`). J = Σ cost / Σ n_slo, Q = Σ n_slo /
  Σ n_counted (estimators.py conventions).
* **Timing label.** Every timing-derived table carries ``timing_label``; PP rows read
  "vLLM 0.32-class, sync V1 Q=P, <split>", where the split is the mode spotlab-run resolved and
  recorded in ``manifest.json`` (`manifest_stage_split`: "per-stage split" by default, "equal-stage
  split" when set). Only historical outputs whose manifest lacks the PP timing entry fall back to
  the run config, defaulting to the equal split. Results produced under different timing modes
  must not be pooled (`check_single_timing_mode`).
* **Exposure.** A PP replica fails when any one of its P members is evicted. Under independent
  per-instance losses at rate h the replica loss rate is ≈ P·h (exactly 1 − (1 − p)^P per event
  for a ``fraction`` severity p); correlated events that hit several members of one replica count
  once, which pulls the observed amplification below P. That comparison is a measurement, not a
  presumption: the correlated-shock hypothesis is being tested (AGENTS.md).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from tools.common.run_files import read_toml

from .estimators import cand_col, ok_rows
from .pareto import nondominated
from .stats import paired_diff_ci, paired_log_ratio_ci

ENGINE_LABEL = "vLLM 0.32-class"
PP_RUNNER_DEFAULT = "sync V1 Q=P"
PP_RUNNER_ASYNC = "async V2 Q=P+1"  # pp.md §3.3 A8: stock Model Runner V2 + async scheduling
SPLIT_EQUAL = "equal-stage split"
SPLIT_PER_STAGE = "per-stage split"
ROLES = ("aggregated", "prefill", "decode")
# Keys a per-stage timing table may carry in [roles.<role>.pp] once the per-stage fix lands
# (docs/design/reviews/pp-stage-timing-research.md: stage extras e_s on top of n_s/L of T(b)).
# Any of them present means the run was not priced with the equal split.
PER_STAGE_KEYS = ("stage_extras", "stage_extras_ms", "stage_extra_s", "stage_time", "stage_timing",
                  "stage_time_mode", "stage_time_fracs")
POLICY_PARAMS = ("pp_detect_s", "pp_restart_s", "pp_reload", "pp_local_reload_gbps")


# ------------------------------------------------------------------------------ labels
def manifest_stage_split(manifest: Optional[dict], role: str) -> Optional[dict]:
    """The stage split spotlab-run resolved for ``role`` (``manifest.json``
    ``components.engine[].pp.timing``): ``{"mode": "per_stage", "layers", "extras_s"}`` when it
    recorded ``timing.stage_split``, ``{"mode": "equal"}`` when it recorded PP timing without one
    (the equal split's legacy form), None when the manifest has no PP timing for the role."""
    for e in ((manifest or {}).get("components") or {}).get("engine") or []:
        if e.get("role") != role:
            continue
        timing = (e.get("pp") or {}).get("timing")
        if not timing:
            continue
        ss = timing.get("stage_split")
        if ss is None:
            return {"mode": "equal"}
        return {"mode": ss.get("mode", "per_stage"), "layers": [int(n) for n in ss["stage_layers"]],
                "extras_s": [float(x) for x in ss["extras_s"]]}
    return None


def manifest_runner(manifest: Optional[dict], role: str) -> Optional[str]:
    """The runner label spotlab-run resolved for ``role`` (``components.engine[].pp.timing``,
    pp.md §3.3 A8): `PP_RUNNER_ASYNC` (plus ``, stop=<rule>``) when it recorded
    ``runner_mode = "async_v2"``, ``"sync V1 Q=<depth>"`` for the depth-only sync sensitivity,
    `PP_RUNNER_DEFAULT` for any other recorded PP timing, None without one."""
    for e in ((manifest or {}).get("components") or {}).get("engine") or []:
        if e.get("role") != role:
            continue
        timing = (e.get("pp") or {}).get("timing")
        if not timing:
            continue
        if timing.get("runner_mode") == "async_v2":
            stop = timing.get("async_stop")
            return PP_RUNNER_ASYNC + (f", stop={stop}" if stop else "")
        if "depth-only" in str(timing.get("runner", "")):
            return f"sync V1 Q={timing.get('queue_depth')}"
        return PP_RUNNER_DEFAULT
    return None


def _config_runner(pipe: dict) -> str:
    """The runner label from a run config's ``[engine.scheduler.pipeline]`` (no manifest)."""
    runner = pipe.get("runner", "sync_v1")
    if runner == "async_v2":
        return f"{PP_RUNNER_ASYNC}, stop={pipe.get('async_stop', 'eos')}"
    if runner in ("sync_v1", PP_RUNNER_DEFAULT):
        depth = pipe.get("queue_depth", pipe.get("depth"))
        return PP_RUNNER_DEFAULT if depth is None else f"sync V1 Q={depth}"
    return str(runner)


def timing_mode(cfg: dict, manifest: Optional[dict] = None) -> Dict[str, str]:
    """Runner and stage-split labels of a run's PP roles ({} for legacy-only runs).

    The split is the mode recorded in the run's ``manifest`` (`manifest_stage_split`). Without a
    manifest PP timing entry (historical outputs, or a config alone) it is inferred from the run
    config: an explicit ``[roles.<role>.pp]`` ``stage_timing`` / ``stage_time_mode`` value, any
    other per-stage key means "per-stage split", none means the equal split τ = T(b)/P (what
    historical outputs ran). The runner is the one the manifest recorded (`manifest_runner`:
    ``timing.runner_mode = "async_v2"`` is async V2 with Q = P + 1); without one, the run config's
    ``[engine.scheduler.pipeline].runner``; else the pinned default, sync V1 with Q = P."""
    out = {}
    for role, rt in (cfg.get("roles") or {}).items():
        pp = (rt or {}).get("pp")
        if not pp:
            continue
        pipe = (((cfg.get("engine") or {}).get("scheduler") or {}).get("pipeline") or {})
        resolved = manifest_stage_split(manifest, role)
        mode = (resolved["mode"] if resolved
                else pp.get("stage_timing", pp.get("stage_time_mode", pipe.get("stage_timing"))))
        if mode is None:
            mode = SPLIT_PER_STAGE if any(k in pp for k in PER_STAGE_KEYS) else SPLIT_EQUAL
        elif mode in ("equal", "equal_split"):
            mode = SPLIT_EQUAL
        elif mode in ("per_stage", "per-stage"):
            mode = SPLIT_PER_STAGE
        runner = manifest_runner(manifest, role) or _config_runner(pipe)
        out[role] = f"{runner}, {mode}"
    return out


def timing_label(cfg: dict, manifest: Optional[dict] = None) -> str:
    """"vLLM 0.32-class, sync V1 Q=P, per-stage split" for a PP run (the split as `timing_mode`
    resolves it), "vLLM 0.32-class" for a legacy run (no stage split)."""
    modes = sorted(set(timing_mode(cfg, manifest).values()))
    return ENGINE_LABEL if not modes else f"{ENGINE_LABEL}, {'; '.join(modes)}"


def add_run_columns(df: pd.DataFrame, run_dir_col: str = "run_dir") -> pd.DataFrame:
    """Adds ``timing_label`` and the vllm_restart parameters ``pp_detect_s``, ``pp_restart_s``,
    ``pp_reload``, ``pp_local_reload_gbps`` (NaN / None for legacy runs) from each row's
    ``run.toml``. Rows without a run dir (ff_rebill siblings, failed runs) get the label of the
    candidate's arm."""
    df = df.copy()
    labels, params = [], {k: [] for k in POLICY_PARAMS}
    cache: Dict[str, tuple] = {}
    for d in df.get(run_dir_col, pd.Series([None] * len(df), index=df.index)).tolist():
        cfg, manifest = {}, None
        if isinstance(d, str):
            if d not in cache:
                cache[d] = (read_toml(Path(d) / "run.toml") or {}, read_manifest(d))
            cfg, manifest = cache[d]
        labels.append(timing_label(cfg, manifest) if cfg else None)
        pol = cfg.get("policy") or {}
        for k in POLICY_PARAMS:
            params[k].append(pol.get(k))
    df["timing_label"] = labels
    for k, v in params.items():
        df[k] = v
    arm = arm_of(df)
    miss = df["timing_label"].isna()
    df.loc[miss & (arm == "single"), "timing_label"] = ENGINE_LABEL
    df.loc[miss & (arm == "pp"), "timing_label"] = f"{ENGINE_LABEL}, {PP_RUNNER_DEFAULT}, {SPLIT_EQUAL} (assumed)"
    return df


def read_manifest(run_dir) -> Optional[dict]:
    """``<run_dir>/manifest.json``, or None when absent or unreadable."""
    try:
        return json.loads((Path(run_dir) / "manifest.json").read_text())
    except (OSError, ValueError):
        return None


def check_single_timing_mode(df: pd.DataFrame) -> None:
    """Refuses to pool PP rows priced under different stage-timing modes (equal vs per-stage)."""
    pp = df[arm_of(df) == "pp"]
    if "timing_label" in pp and pp["timing_label"].dropna().nunique() > 1:
        raise ValueError("PP rows mix timing modes: " + ", ".join(sorted(pp["timing_label"].dropna().unique())))


# ------------------------------------------------------------------------------ arms
def pp_width(df: pd.DataFrame, role: str = "aggregated") -> pd.Series:
    """P per row: ``<role>_pp`` for configured PP roles, else 1."""
    col = f"{role}_pp"
    p = df[col] if col in df.columns else pd.Series(1, index=df.index)
    return p.fillna(1).astype(int)


def arm_of(df: pd.DataFrame, role: str = "aggregated") -> pd.Series:
    mi = df.get(f"{role}_multi_instance", pd.Series(None, index=df.index))
    return pd.Series(np.where((pp_width(df, role) > 1) | (mi == "pp"), "pp", "single"), index=df.index)


def shape_label(df: pd.DataFrame, role: str = "aggregated") -> pd.Series:
    """``g6e.2xlarge TP1 PP5`` / ``p5.48xlarge TP8``."""
    it = df[f"{role}_instance_type"].astype(str)
    tp = df[f"{role}_tp"].fillna(1).astype(int).astype(str)
    p = pp_width(df, role)
    return it + " TP" + tp + np.where(p > 1, " PP" + p.astype(str), "")


def gpus_per_replica(df: pd.DataFrame, role: str = "aggregated") -> pd.Series:
    return df[f"{role}_tp"].fillna(1).astype(int) * pp_width(df, role)


# ------------------------------------------------------------------------------ frontier
def _cell_keys(df: pd.DataFrame, by: Sequence[str]) -> List[str]:
    """``by`` with ``meta_cell`` replaced by the ledger's ``env_key`` when the runs carry no
    planner meta (unindexed run dirs); missing ``rep`` is filled with 0 by the callers."""
    out = []
    for k in by:
        if k == "meta_cell" and (k not in df.columns or df[k].isna().all()) and "env_key" in df.columns:
            k = "env_key"
        out.append(k)
    return out


def _prep(df: pd.DataFrame, mode: Optional[str], split: Optional[str] = None) -> pd.DataFrame:
    if mode is not None and "mode" in df.columns and not df["mode"].eq(mode).any():
        mode = None  # e.g. hand-run dirs without a planner mode
    rows = annotate(ok_rows(df, mode=mode, split=split))
    if "rep" not in rows.columns:
        rows["rep"] = 0
    rows["rep"] = rows["rep"].fillna(0)
    return rows


def _pooled(rows: pd.DataFrame, slo: str, cc: str, keys: Sequence[str]) -> pd.DataFrame:
    g = rows.groupby(list(keys) + [cc], dropna=False)
    out = g[["cost", f"n_slo__{slo}", "n_counted"]].sum()
    out["n_reps"] = g["rep"].nunique()
    out["J"] = out["cost"] / out[f"n_slo__{slo}"].where(out[f"n_slo__{slo}"] > 0)
    out["Q"] = out[f"n_slo__{slo}"] / out["n_counted"].where(out["n_counted"] > 0)
    first = g.first()
    for c in ("arm", "shape", "P", "gpus_per_replica", "policy", "replace_at", "timing_label", "pp_detect_s",
              "aggregated_replicas", "aggregated_spot_fraction", "measured_frac"):
        if c in first.columns:
            out[c] = first[c]
    return out.reset_index()


def annotate(df: pd.DataFrame) -> pd.DataFrame:
    """Adds ``arm``, ``shape``, ``P``, ``gpus_per_replica`` (idempotent)."""
    df = df.copy()
    df["arm"] = arm_of(df)
    df["shape"] = shape_label(df)
    df["P"] = pp_width(df)
    df["gpus_per_replica"] = gpus_per_replica(df)
    return df


def frontier(df: pd.DataFrame, slo: str, *, mode: str = "long_horizon", split: Optional[str] = None,
             by: Sequence[str] = ("meta_cell",)) -> pd.DataFrame:
    """Cost vs SLO-goodput frontier per cell: one row per candidate with pooled J ($ per SLO-met
    request) and Q (SLO attainment), flagged ``front_all`` (nondominated over both arms,
    min J / max Q) and ``front_arm`` (within its arm)."""
    rows = _prep(df, mode, split)
    by = _cell_keys(rows, by)
    if not len(rows):
        return pd.DataFrame()
    pooled = _pooled(rows, slo, cand_col(rows), by)
    pooled["front_all"] = False
    pooled["front_arm"] = False
    for _, g in pooled.groupby(list(by), dropna=False):
        ok = g["J"].notna() & g["Q"].notna()
        pts = g.loc[ok, ["J", "Q"]].to_numpy(float)
        if len(pts):
            pooled.loc[g.index[ok], "front_all"] = nondominated(pts, ("min", "max"))
        for _, ga in g[ok].groupby("arm"):
            pooled.loc[ga.index, "front_arm"] = nondominated(ga[["J", "Q"]].to_numpy(float), ("min", "max"))
    return pooled.sort_values(list(by) + ["arm", "J"]).reset_index(drop=True)


def _rep_matrix(rows: pd.DataFrame, slo: str, cc: str) -> pd.DataFrame:
    return rows.groupby([cc, "rep"])[["cost", f"n_slo__{slo}", "n_counted"]].sum()


def best_single(rows: pd.DataFrame, slo: str, q_min: float, cc: str) -> Optional[str]:
    """argmin J over single-instance candidates with pooled Q ≥ q_min (the comparator each PP
    candidate is paired against); ties by candidate key."""
    s = rows[rows["arm"] == "single"]
    best, best_j = None, math.inf
    for c, g in sorted(s.groupby(cc), key=lambda x: str(x[0])):
        n, m, cost = g[f"n_slo__{slo}"].sum(), g["n_counted"].sum(), g["cost"].sum()
        if m <= 0 or n <= 0 or n / m < q_min:
            continue
        if cost / n < best_j:
            best, best_j = c, cost / n
    return best


def paired_vs_single(df: pd.DataFrame, slo: str, q_min: float, *, mode: str = "long_horizon",
                     select_split: Optional[str] = "selection", eval_split: Optional[str] = "heldout",
                     by: Sequence[str] = ("meta_cell",), comparator: Optional[str] = None) -> pd.DataFrame:
    """Paired PP − single contrasts per cell, on the same eviction traces (common reps).

    The comparator is the best single-instance candidate chosen on ``select_split`` reps
    (`best_single`; or ``comparator`` = a fixed candidate key) and every contrast is evaluated on
    ``eval_split`` reps (selection ≠ evaluation, as for regret). With ``eval_split=None`` both
    use every rep. Columns: ``log_J_ratio`` (ln J_pp − ln J_single; < 0 = PP cheaper per
    SLO-met request) with its paired-delta-t CI, ``dQ`` (Q_pp − Q_single) with CI, ``n_reps``."""
    rows_all = _prep(df, mode)
    by = _cell_keys(rows_all, by)
    if not len(rows_all):
        return pd.DataFrame()
    cc = cand_col(rows_all)
    out = []
    for key, g in rows_all.groupby(list(by), dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        sel = g if select_split is None else g[g["split"] == select_split]
        ev = g if eval_split is None else g[g["split"] == eval_split]
        if not len(ev):
            ev, sel = g, g  # no held-out split planned: report on every rep (flagged)
        comp = comparator or best_single(sel, slo, q_min, cc)
        if comp is None:
            continue
        M = _rep_matrix(ev, slo, cc)
        if comp not in M.index.get_level_values(0):
            continue
        base = M.loc[comp]
        for c, gc in ev[ev["arm"] == "pp"].groupby(cc):
            a = M.loc[c]
            reps = sorted(set(a.index) & set(base.index))
            if not reps:
                continue
            A, B = a.loc[reps], base.loc[reps]
            lj = paired_log_ratio_ci(A["cost"], A[f"n_slo__{slo}"], B["cost"], B[f"n_slo__{slo}"])
            dq = paired_diff_ci(A[f"n_slo__{slo}"], A["n_counted"], B[f"n_slo__{slo}"], B["n_counted"])
            r = dict(zip(by, key))
            first = gc.iloc[0]
            r.update(pp_candidate=c, pp_shape=first["shape"], P=int(first["P"]),
                     pp_detect_s=first.get("pp_detect_s"), single_candidate=comp,
                     single_shape=g.loc[g[cc] == comp, "shape"].iloc[0], n_reps=len(reps),
                     log_J_ratio=lj.value, log_J_lo=lj.lo, log_J_hi=lj.hi,
                     J_ratio=math.exp(lj.value) if math.isfinite(lj.value) else math.nan,
                     dQ=dq.value, dQ_lo=dq.lo, dQ_hi=dq.hi,
                     eval_split=eval_split if (eval_split is None or (g["split"] == eval_split).any()) else "all",
                     timing_label=first.get("timing_label"))
            out.append(r)
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------ replica downtime
def replica_episodes(ev: pd.DataFrame, window: Optional[Dict[str, tuple]] = None) -> pd.DataFrame:
    """Down episodes per replica from ``replica_events``: each ``invalidated`` or
    ``drained`` transition opens an episode that the replica's next ``joined`` closes.

    Columns: ``run_id, role, replica_id, generation, t_down, t_up`` (NaN if not rejoined before the
    run end: ``censored``), ``down_s``, ``cause`` (``provider`` with causal victims, ``drain``,
    ``policy`` = invalidated without a physical victim), ``n_victims``, ``P``. ``window`` maps
    run_id → (t_lo, t_hi): ``down_in_window_s`` is the episode clipped to it."""
    cols = ["run_id", "role", "replica_id", "generation", "t_down", "t_up", "down_s", "censored", "cause",
            "n_victims", "P", "down_in_window_s"]
    if ev is None or not len(ev):
        return pd.DataFrame(columns=cols)
    ev = ev.sort_values(["run_id", "t_s", "seq"])
    out = []
    for (rid, role, rep_id), g in ev.groupby(["run_id", "role", "replica_id"], sort=True):
        open_ep = None
        for r in g.itertuples(index=False):
            if r.transition in ("invalidated", "drained") and open_ep is None:
                victims = list(r.causal_instance_ids) if r.causal_instance_ids is not None else []
                cause = "drain" if r.transition == "drained" else ("provider" if len(victims) else "policy")
                open_ep = dict(run_id=rid, role=role, replica_id=int(rep_id), generation=int(r.generation),
                               t_down=float(r.t_s), cause=cause, n_victims=len(victims), P=int(r.p))
            elif r.transition == "joined" and open_ep is not None:
                open_ep.update(t_up=float(r.t_s), censored=False)
                out.append(open_ep)
                open_ep = None
        if open_ep is not None:
            open_ep.update(t_up=math.nan, censored=True)
            out.append(open_ep)
    E = pd.DataFrame(out, columns=[c for c in cols if c not in ("down_s", "down_in_window_s")])
    E["down_s"] = E["t_up"] - E["t_down"]
    E["down_in_window_s"] = math.nan
    if window:
        for i, r in E.iterrows():
            w = window.get(r["run_id"])
            if w is None:
                continue
            hi = r["t_up"] if not r["censored"] else w[1]
            E.at[i, "down_in_window_s"] = max(0.0, min(hi, w[1]) - max(r["t_down"], w[0]))
    return E[cols]


def replica_downtime(episodes: pd.DataFrame, by: Sequence[str] = ("run_id", "role", "replica_id")) -> pd.DataFrame:
    """Per replica: ``restarts`` (provider-caused episodes), ``episodes`` (all), ``down_s`` (Σ,
    censored episodes excluded), ``down_in_window_s`` (Σ, censored clipped to the window),
    ``censored`` (count), ``down_s_p50`` / ``down_s_max`` over closed episodes."""
    if not len(episodes):
        return pd.DataFrame(columns=list(by) + ["restarts", "episodes", "down_s", "down_in_window_s", "censored",
                                                "down_s_p50", "down_s_max"])
    g = episodes.groupby(list(by), dropna=False)
    closed = episodes[~episodes["censored"].astype(bool)].groupby(list(by), dropna=False)["down_s"]
    out = pd.DataFrame({
        "restarts": g["cause"].apply(lambda s: int((s == "provider").sum())),
        "episodes": g.size(),
        "down_s": closed.sum(),
        "down_in_window_s": g["down_in_window_s"].sum(min_count=1),
        "censored": g["censored"].apply(lambda s: int(s.astype(bool).sum())),
        "down_s_p50": closed.median(),
        "down_s_max": closed.max(),
    })
    out["down_s"] = out["down_s"].fillna(0.0)
    return out.reset_index()


# ------------------------------------------------------------------------------ degraded time
def degraded_time(df: pd.DataFrame, role: str = "aggregated") -> pd.DataFrame:
    """Per run, from ``summary.replicas`` (ledger ``replicas_<role>_*`` columns, replica-seconds clipped to the
    costed window): ``orphaned_s``, ``reconfiguring_s``, ``serving_full_s`` (serving at the
    planned P), ``serving_degraded_s`` (serving at P′ < P: restart-smaller recovery, when
    enabled), and the shares of replica-time ``down_frac`` = (orphaned + reconfiguring) / total
    and ``degraded_frac`` = serving_degraded / total. Legacy rows (no PP summary) get NaN."""
    pfx = f"replicas_{role}_"
    P = pp_width(df, role)
    serving_cols = [c for c in df.columns if c.startswith(pfx + "serving_p") and c.endswith("_replica_s")]
    width = {c: int(c[len(pfx + "serving_p"):-len("_replica_s")]) for c in serving_cols}
    orph = df.get(pfx + "orphaned_replica_s", pd.Series(np.nan, index=df.index)).astype(float)
    reconf = df.get(pfx + "reconfiguring_replica_s", pd.Series(np.nan, index=df.index)).astype(float)
    full = pd.Series(0.0, index=df.index)
    degr = pd.Series(0.0, index=df.index)
    for c, w in width.items():
        v = df[c].astype(float).fillna(0.0)
        full += np.where(w >= P, v, 0.0)
        degr += np.where(w < P, v, 0.0)
    out = pd.DataFrame({"orphaned_s": orph, "reconfiguring_s": reconf, "serving_full_s": full,
                        "serving_degraded_s": degr}, index=df.index)
    has = orph.notna()
    total = (orph.fillna(0) + reconf.fillna(0) + full + degr).where(has)
    out.loc[~has, ["serving_full_s", "serving_degraded_s"]] = np.nan
    out["down_frac"] = (orph.fillna(0) + reconf.fillna(0)) / total
    out["degraded_frac"] = degr / total
    keep = [c for c in ("run_id", "planner_key", cand_col(df) if len(df.columns) else None, "meta_cell", "rep")
            if c and c in df.columns]
    out.insert(0, "P", P.to_numpy())
    return pd.concat([df[keep].reset_index(drop=True), out.reset_index(drop=True)], axis=1)


# ------------------------------------------------------------------------------ exposure
def eviction_exposure(df: pd.DataFrame, episodes: pd.DataFrame, *, mode: str = "long_horizon",
                      by: Sequence[str] = ("meta_cell",)) -> pd.DataFrame:
    """How P amplifies eviction exposure, per candidate and cell.

    ``inst_loss_rate`` = provider losses / spot exposure instance-days (the realized per-instance
    hazard). ``replica_loss_rate`` = provider-caused replica episodes / replica-days of the PP
    fleet (replicas × window). ``amplification`` = replica rate / instance rate; the independent
    prediction is ≈ P, lower values mean losses cluster on replicas (several members of one
    replica in one event). ``victims_per_loss`` = mean physical victims per replica loss.
    PP rows only (single-instance replicas have amplification 1 by construction)."""
    rows = _prep(df, mode)
    by = _cell_keys(rows, by)
    rows = rows[rows["arm"] == "pp"]
    if not len(rows):
        return pd.DataFrame()
    prov = episodes[episodes["cause"] == "provider"] if len(episodes) else episodes
    per_run = prov.groupby("run_id").agg(replica_losses=("cause", "size"), victims=("n_victims", "sum")) \
        if len(prov) else pd.DataFrame(columns=["replica_losses", "victims"])
    rows = rows.join(per_run, on="run_id") if "run_id" in rows.columns else rows.assign(replica_losses=np.nan, victims=np.nan)
    rows["replica_losses"] = rows["replica_losses"].fillna(0)
    rows["victims"] = rows["victims"].fillna(0)
    win_days = (rows["t_end_s"] - rows["t_warm_s"]) / 86400.0
    rows["replica_days"] = rows["aggregated_replicas"].astype(float) * win_days
    cc = cand_col(rows)
    g = rows.groupby(list(by) + [cc], dropna=False)
    out = g.agg(P=("P", "first"), shape=("shape", "first"), n_runs=("rep", "size"),
                provider_losses=("provider_losses", "sum"), spot_exposure_instance_days=("spot_exposure_instance_days", "sum"),
                replica_losses=("replica_losses", "sum"), victims=("victims", "sum"), replica_days=("replica_days", "sum"))
    out["inst_loss_rate"] = out["provider_losses"] / out["spot_exposure_instance_days"].where(out["spot_exposure_instance_days"] > 0)
    out["replica_loss_rate"] = out["replica_losses"] / out["replica_days"].where(out["replica_days"] > 0)
    out["amplification"] = out["replica_loss_rate"] / out["inst_loss_rate"]
    out["victims_per_loss"] = out["victims"] / out["replica_losses"].where(out["replica_losses"] > 0)
    return out.reset_index()


def independent_replica_survival(P: int, p: float) -> float:
    """Probability one PP replica survives one ``fraction``-severity event (each member hit iff
    U < p, independently): (1 − p)^P."""
    return (1.0 - p) ** P


# ------------------------------------------------------------------------------ latency
def latency_table(req: pd.DataFrame, by: Sequence[str], quantiles: Sequence[float] = (0.5, 0.99)) -> pd.DataFrame:
    """TTFT / TPOT quantiles of counted completed requests per group (seconds), with ``n``.
    Pass ``by`` columns joined from `runs_table` (e.g. ``candidate_key``, ``timing_label``)."""
    r = req[req["counted"].astype(bool) & (req["status"] == "completed")]
    g = r.groupby(list(by), dropna=False)
    out = g.size().rename("n").to_frame()
    for m in ("ttft_s", "tpot_s"):
        for q in quantiles:
            out[f"{m[:-2]}_p{int(round(q * 100))}_s"] = g[m].quantile(q)
    return out.reset_index()


# ------------------------------------------------------------------------------ report
def _md(df: pd.DataFrame, cols: Sequence[str], n: int = 40) -> str:
    if df is None or not len(df):
        return "_(none)_\n"
    d = df[[c for c in cols if c in df.columns]].head(n)
    head = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    fmt = lambda v: f"{v:.4g}" if isinstance(v, float) else str(v)  # noqa: E731
    return head + "".join("| " + " | ".join(fmt(v) for v in r) + " |\n" for r in d.itertuples(index=False))


def report(runs_dir, out, slo: str = "interactive", q_min: float = 0.95, plan_dir=None) -> Path:
    """Writes CSVs (frontier, paired, downtime, degraded, exposure, latency) and ``report.md``."""
    from . import ledger as L
    from . import outputs as O

    runs_dir, out = Path(runs_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rt = O.runs_table(runs_dir, plan_dir)
    led = L.build(runs_dir, plan_dir)
    if "run_dir" not in led.columns and "run_id" in led.columns:
        led = led.merge(rt[["run_id", "run_dir"]].dropna(), on="run_id", how="left")
    led = add_run_columns(led)
    check_single_timing_mode(led)
    fr = frontier(led, slo)
    pv = paired_vs_single(led, slo, q_min)
    try:
        ev = O.load_replica_events(runs_dir, plan_dir=plan_dir)
    except Exception:  # noqa: BLE001 (no run with a replica history)
        ev = pd.DataFrame()
    win = {r.run_id: (r.t_warm_s, r.t_end_s) for r in led.itertuples() if isinstance(getattr(r, "run_id", None), str)}
    eps = replica_episodes(ev, win)
    dt = replica_downtime(eps)
    dg = degraded_time(led)
    ex = eviction_exposure(led, eps)
    lat = pd.DataFrame()
    try:
        req = O.load_requests(runs_dir, join=["candidate_key", "mode"], plan_dir=plan_dir,
                              columns=["counted", "status", "ttft_s", "tpot_s"])
        # requests carry run_id = the run dir name; the ledger keys runs by manifest id and dir
        lab = {}
        for d, rid, l in zip(led.get("run_dir", []), led.get("run_id", []), led["timing_label"]):
            if isinstance(d, str):
                lab[Path(d).name] = l
            if isinstance(rid, str):
                lab.setdefault(rid, l)
        req["timing_label"] = req["run_id"].map(lab)
        lat = latency_table(req, ["candidate_key", "mode", "timing_label"])
    except Exception:  # noqa: BLE001 (minimal outputs: no requests table)
        pass
    tables = {"frontier": fr, "paired_vs_single": pv, "replica_episodes": eps, "replica_downtime": dt,
              "degraded": dg, "exposure": ex, "latency": lat}
    for k, v in tables.items():
        v.to_csv(out / f"{k}.csv", index=False)
    labels = sorted(set(led["timing_label"].dropna()))
    md = ["# PP experiment 1: PP vs single-instance replicas\n",
          "Timing: " + "; ".join(labels) + ". Absolute costs are vLLM 0.32-class; lead with the paired relative "
          "contrasts. BF16 only. Correlated-shock effects are a hypothesis under test, not a finding.\n",
          f"\n## Paired PP − best single-instance ({slo}, q_min {q_min}; held-out reps)\n",
          _md(pv, ["meta_cell", "pp_shape", "pp_detect_s", "single_shape", "n_reps", "J_ratio", "log_J_lo", "log_J_hi",
                   "dQ", "dQ_lo", "dQ_hi"]),
          "\n## Frontier (pooled J, Q)\n",
          _md(fr, ["meta_cell", "env_key", "arm", "shape", "pp_detect_s", "aggregated_replicas", "J", "Q", "front_all", "front_arm"]),
          "\n## Eviction exposure by P\n",
          _md(ex, ["meta_cell", "shape", "P", "inst_loss_rate", "replica_loss_rate", "amplification", "victims_per_loss"]),
          "\n## Degraded / down replica time\n",
          _md(dg.groupby("P", dropna=False)[["down_frac", "degraded_frac"]].mean().reset_index() if len(dg) else dg,
              ["P", "down_frac", "degraded_frac"]),
          "\n## Latency (counted completed)\n", _md(lat, list(lat.columns))]
    p = out / "report.md"
    p.write_text("".join(md))
    return p


def main(argv: Optional[Iterable[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m analysis.pp_exp")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("runs")
    r.add_argument("--out", required=True)
    r.add_argument("--slo", default="interactive")
    r.add_argument("--q-min", type=float, default=0.95)
    r.add_argument("--plan", default=None)
    a = ap.parse_args(list(argv) if argv is not None else None)
    print(report(a.runs, a.out, a.slo, a.q_min, a.plan))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
