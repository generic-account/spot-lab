"""Estimators and decision statistics on the ledger (arch §6.3, §6.4, §7.3, §7.4).

Conventions (ledger columns, see `analysis.ledger`):

* candidate key: ``meta_candidate_key`` (planner; present even for runs that failed before a
  manifest existed), falling back to the Rust ``candidate_id``.
* environment cell: ``meta_cell`` (planner key of the expanded environment ∪ lifecycle ∪
  network ∪ provider/discount cell). Failure-free runs carry their own cell key and failure
  runs carry ``meta_ff_cell``, the key of the failure-free cell they pair with (same discount,
  lifecycle, network and t_end).
* J(c) = $/SLO-unit = Σ cost / Σ n_slo (ratio of sums across replications, arch §7.1);
  Q = Σ n_slo / Σ n_counted.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from tools.paths import main_checkout, repo_root

from . import hist as H
from .oracle import is_oracle_policy, oracle_candidates, oracle_mask
from .stats import (
    Estimate,
    bootstrap,
    cvar,
    pareto_front,
    ratio_ci_bootstrap,
    ratio_ci_delta,
    ratio_of_sums,
)

LH_MIN_LOSSES = 30
LH_MIN_CYCLES = 20
LH_CI_HALFWIDTH = 0.05
MIN_REPS_PER_SPLIT = 10
# First-order k coverage (arch §6.4): every k carrying ≥ this share of the total shock-cluster
# rate must be covered by event-conditioned pairs; a larger uncovered share flags J as missing
# material event mass. No direction is implied: an omitted event can raise or lower J (a refund
# can make an event cheaper than its base; results audit).
K_COVERAGE_MIN_SHARE = 0.01


# ---------------------------------------------------------------------------- helpers
def cand_col(df: pd.DataFrame) -> str:
    return "meta_candidate_key" if "meta_candidate_key" in df.columns else "candidate_id"


def ok_rows(df: pd.DataFrame, mode: Optional[str] = None, split: Optional[str] = None) -> pd.DataFrame:
    m = df["status"].astype(str).eq("ok")
    if mode is not None:
        m &= df["mode"].eq(mode)
    if split is not None:
        m &= df["split"].eq(split)
    return df[m]


def spot_free_mask(df: pd.DataFrame) -> pd.Series:
    """Rows of spot-free candidates (no spot instances, no spot standby in any role): the
    environment cannot touch them, so the planner plans no failure-mode runs for them."""
    m = pd.Series(True, index=df.index)
    any_role = pd.Series(False, index=df.index)
    for role in ("aggregated", "prefill", "decode"):
        sf = f"{role}_spot_fraction"
        if sf not in df.columns:
            continue
        has = df[sf].notna()
        any_role |= has
        sb = df[f"{role}_standby"].fillna(0) if f"{role}_standby" in df.columns else 0
        mk = df[f"{role}_standby_market"].fillna("spot") if f"{role}_standby_market" in df.columns else "spot"
        hit = (df[sf].fillna(0) > 0) | ((sb > 0) & (mk != "on_demand"))
        m &= ~(has & hit)
    return m & any_role


def with_spot_free(df: pd.DataFrame) -> pd.DataFrame:
    """Adds, for every long-horizon cell, the failure-free rows of spot-free candidates from its
    paired failure-free cell as long-horizon rows (identical runs: same t_end and seeds, nothing
    to kill), so c_F, regret, Pareto and CVaR include the all-on-demand option. Marked
    ``spot_free_substitute``."""
    if ("mode" not in df.columns or "meta_ff_cell" not in df.columns or "meta_cell" not in df.columns
            or not (df["mode"] == "long_horizon").any()):
        return df
    lh = df[df["mode"] == "long_horizon"]
    ff = df[(df["mode"] == "failure_free") & spot_free_mask(df)]
    have = set(zip(lh["meta_cell"], lh[cand_col(df)]))
    extra = []
    for (cell, ff_cell), g in lh.groupby(["meta_cell", "meta_ff_cell"]):
        rows = ff[ff["meta_cell"] == ff_cell].copy()
        rows = rows[[(cell, c) not in have for c in rows[cand_col(df)]]]
        if not len(rows):
            continue
        rows["mode"] = "long_horizon"
        rows["meta_mode"] = "long_horizon"
        rows["meta_cell"] = cell
        rows["meta_ff_cell"] = ff_cell
        # The failure cell's own identity (axes incl. hazard, headline / robustness meta), so the
        # substituted rows enrich (analysis.figures.context) as rows of that cell.
        for col in [c for c in g.columns if c in ("meta_regime_cycles", "meta_expected_losses", "meta_axes", "meta_B",
                                                   "meta_headline_cell", "meta_robustness_alt", "meta_ec_cell",
                                                   "meta_first_order_only")
                    or c.startswith(("axis_environment.", "axis_frontier."))]:
            rows[col] = g[col].iloc[0]
        rows["provider_losses"] = 0.0
        rows["spot_free_substitute"] = True
        extra.append(rows)
    return pd.concat([df, *extra], ignore_index=True) if extra else df


def J_of(rows: pd.DataFrame, slo: str) -> float:
    return ratio_of_sums(rows["cost"], rows[f"n_slo__{slo}"])


def Q_of(rows: pd.DataFrame, slo: str) -> float:
    return ratio_of_sums(rows[f"n_slo__{slo}"], rows["n_counted"])


# ---------------------------------------------------------------------------- §6.3
def long_horizon_table(
    df: pd.DataFrame,
    slo: str,
    *,
    split: Optional[str] = "heldout",
    group: Sequence[str] = ("meta_cell",),
    min_losses: float = LH_MIN_LOSSES,
    min_cycles: float = LH_MIN_CYCLES,
    ci_halfwidth: float = LH_CI_HALFWIDTH,
    resamples: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Direct long-horizon estimates per (candidate, cell): ratio of sums over replications,
    delta-method t CI and bootstrap CI, plus the §6.3 usability flags."""
    rows = ok_rows(df, "long_horizon", split)
    cc = cand_col(df)
    out = []
    for key, g in rows.groupby([cc, *group], sort=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        d = ratio_ci_delta(g["cost"], g[f"n_slo__{slo}"])
        b = ratio_ci_bootstrap(g["cost"], g[f"n_slo__{slo}"], resamples=resamples, seed=seed)
        losses = float(g["provider_losses"].mean()) if "provider_losses" in g else math.nan
        cycles = float(g["meta_regime_cycles"].iloc[0]) if "meta_regime_cycles" in g else math.nan
        rec = dict(zip([cc, *group], key))
        rec.update(
            n_reps=len(g),
            J=d.value,
            J_lo_delta=d.lo,
            J_hi_delta=d.hi,
            J_lo_boot=b.lo,
            J_hi_boot=b.hi,
            halfwidth_rel=d.halfwidth_rel,
            Q=Q_of(g, slo),
            usd_per_completed_unit=ratio_of_sums(g["cost"], g["completed_units"]) if "completed_units" in g else math.nan,
            work_weighted_completion=ratio_of_sums(g["completed_tokens"], g["offered_tokens"]),
            refunded_share=ratio_of_sums(g["bill_refunded"], g["cost"] + g["bill_refunded"]) if "bill_refunded" in g else math.nan,
            mean_losses_per_rep=losses,
            regime_cycles=cycles,
            flag_losses_ok=bool(losses >= min_losses),
            flag_cycles_ok=bool(cycles >= min_cycles) if math.isfinite(cycles) else False,
            flag_ci_ok=bool(d.halfwidth_rel <= ci_halfwidth),
            flag_reps_ok=bool(len(g) >= MIN_REPS_PER_SPLIT),
        )
        rec["usable"] = rec["flag_losses_ok"] and rec["flag_cycles_ok"]
        out.append(rec)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------- §6.4
REFERENCE_STATS_CLI = """\
Rust CLI (spotlab/src/bin, built into <checkout>/bin/ by tools/cargo_shared.sh):

    spotlab-refstats <run.toml> --horizon-s <H> --replace-delay-s <D> --out <stats.json>

It builds the run's environment process, victim model and the candidate's slot fleet exactly as
spotlab-run does (same rep_seed, pool_universe, standby slots), calls
spotlab_core::env::reference_stats(process, victim, fleet, replace_delay_s, horizon_s, rep_seed)
and writes {"schema": "refstats.v1", "run_config_hash": "…", "horizon_s": H, "replace_delay_s": D,
"fleet": [{"pool", "key_ns", "slot"}], "r_k_per_s": {"<k>": rate}, "age_at_kill_s": [...],
"realized_h_per_instance_day": {"<pool>": h}}.
"""
REFSTATS_SCHEMA = "refstats.v1"
REFSTATS_BIN_NAME = "spotlab-refstats"


class RefStatsError(RuntimeError):
    pass


def default_refstats_bin() -> Path:
    """$SPOTLAB_REFSTATS, else <this checkout>/bin/spotlab-refstats if present, else the main
    checkout's bin/."""
    env = os.environ.get("SPOTLAB_REFSTATS")
    if env:
        return Path(env)
    root = repo_root()
    own = root / "bin" / REFSTATS_BIN_NAME
    if own.exists():
        return own
    return main_checkout(root) / "bin" / REFSTATS_BIN_NAME


def run_reference_stats(run_toml, horizon_s: float, replace_delay_s: float, out, *, bin=None,
                        timeout_s: Optional[float] = None) -> dict:
    """Environment-only reference statistics (r_k, stationary victim ages) for §6.4: runs
    ``spotlab-refstats`` on ``run_toml`` and returns the parsed, validated ``out`` JSON."""
    exe = Path(bin) if bin is not None else default_refstats_bin()
    if not exe.exists():
        raise RefStatsError(f"{exe}: not found.\n{REFERENCE_STATS_CLI}")
    cmd = [str(exe), str(run_toml), "--horizon-s", repr(float(horizon_s)), "--replace-delay-s",
           repr(float(replace_delay_s)), "--out", str(out)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired as e:
        raise RefStatsError(f"{' '.join(cmd)}: timed out") from e
    if p.returncode != 0:
        raise RefStatsError(f"{' '.join(cmd)}: exit {p.returncode}: {p.stderr.strip()[-2000:]}")
    d = load_reference_stats(out)
    for k, want in (("horizon_s", horizon_s), ("replace_delay_s", replace_delay_s)):
        if k in d and not math.isclose(float(d[k]), float(want), rel_tol=1e-9, abs_tol=1e-9):
            raise RefStatsError(f"{out}: {k} = {d[k]} != requested {want}")
    return d


def load_reference_stats(path) -> dict:
    """Reads a refstats.v1 JSON; ``r_k`` = {k (int): rate per s} (also accepts the legacy
    pre-v1 ``r_k`` key)."""
    with open(path) as f:
        d = json.load(f)
    if "r_k_per_s" in d:
        if d.get("schema") != REFSTATS_SCHEMA:
            raise RefStatsError(f"{path}: schema {d.get('schema')!r} != {REFSTATS_SCHEMA!r}")
        src = d["r_k_per_s"]
    elif "r_k" in d:
        src = d["r_k"]
    else:
        raise RefStatsError(f"{path}: no r_k_per_s")
    d["r_k"] = {int(k): float(v) for k, v in src.items()}
    ages = d.get("age_at_kill_s", [])
    if not isinstance(ages, list) or any(not (isinstance(a, (int, float)) and math.isfinite(a) and a >= 0) for a in ages):
        raise RefStatsError(f"{path}: age_at_kill_s must be a list of finite ages >= 0")
    return d


def analytic_r_k(fit_params: Mapping, h_per_day: float, n_ref: int) -> Dict[int, float]:
    """APPROXIMATION (labeled): single-pool, fully exposed fleet of n_ref, fraction victims,
    no replacement delay — r_k per second from the beta-binomial thinning of the fitted
    regime model (`tools.env.model.Model.cluster_rates_per_day`). Use only until the Rust
    reference_stats CLI exists."""
    from tools.env.model import Model, Shape

    m = Model(h_per_day, Shape.from_params(fit_params))
    per_day = m.cluster_rates_per_day(n_ref)
    return {k: per_day[k] / 86400.0 for k in range(1, n_ref + 1)}


def rk_lookup(plan_dir: Path, refstats, analytic_rk: bool):
    """r_k per (candidate, cell), in order of precedence:

    * ``refstats``: a JSON {cell: {candidate_key: <refstats.v1 path> | {"r_k": {k: rate}}}};
    * the plan's own reference statistics (``plan.json`` "refstats", written by the planner with
      ``--refstats-bin``: spotlab-refstats per candidate fleet and hazard cell);
    * ``analytic_rk``: labeled approximation, the analytic single-pool rates for the spot fleet.
    """
    def from_table(table: dict, base: Path):
        cache = {}

        def f(cand, cell):
            e = (table.get(cell["key"]) or {}).get(cand)
            if e is None:
                return None
            if isinstance(e, str):
                p = Path(e) if Path(e).is_absolute() else base / e
                if p not in cache:
                    cache[p] = load_reference_stats(p)["r_k"]
                return cache[p]
            return {int(k): float(v) for k, v in (e.get("r_k_per_s") or e["r_k"]).items()}

        return f

    if refstats is not None:
        return from_table(json.loads(Path(refstats).read_text()), Path(refstats).parent)
    plan_refstats = json.loads((plan_dir / "plan.json").read_text()).get("refstats") or {}
    if plan_refstats and not analytic_rk:
        return from_table(plan_refstats, plan_dir)
    if analytic_rk:
        cands = pd.read_parquet(plan_dir / "candidates.parquet").set_index("candidate_key")

        def g(cand, cell):
            if not cell.get("fit") or cell.get("h_per_instance_day") is None:
                return None
            params = dict(json.loads(Path(cell["fit"]).read_text())["params"])
            for a, b in (("pi_t", "pi_T"), ("kappa", "kappa"), ("tau_t_s", "tau_T_s")):
                if a in (cell.get("shape") or {}):
                    params[b] = float(cell["shape"][a])
            row = cands.loc[cand]
            cols = [f"{r}_spot_instances" for r in ("aggregated", "prefill", "decode")]
            n = int(sum(row[c] for c in cols if c in row.index and pd.notna(row[c])))
            return analytic_r_k(params, float(cell["h_per_instance_day"]), max(n, 1))

        return g

    def missing(cand, cell):
        raise RefStatsError("no r_k: plan without reference statistics (re-plan with --refstats-bin), "
                            "or pass --refstats / --analytic-rk\n" + REFERENCE_STATS_CLI)

    return missing


@dataclass
class FirstOrder:
    J: Estimate
    C: float
    N: float
    T: float
    tail_rate_uncovered: float
    # Uncovered share of the total cluster rate Σ_k r_k, and whether it exceeds the threshold
    # (then J omits material event mass, finding 6). The omitted terms have no known sign
    # (ΔC_k can be negative with refunds, ΔN_k can be ≈ 0), so J is *not* a bound in either
    # direction: it is reported with its uncovered share.
    tail_share_uncovered: float = 0.0
    uncovered: bool = False
    label: str = "first-order"


def first_order(
    ff: pd.DataFrame,
    pairs: pd.DataFrame,
    r_k: Mapping[int, float],
    slo: str,
    *,
    resamples: int = 2000,
    seed: int = 0,
    uncovered_threshold: float = K_COVERAGE_MIN_SHARE,
) -> FirstOrder:
    """Ĉ = C_ff + T Σ_k r_k ΔC_k and N̂ = N_ff + T Σ_k r_k ΔN_k, J = Ĉ/N̂ (arch §6.4).

    k values of ``r_k`` without pairs are uncovered: their rate is reported
    (``tail_rate_uncovered``, ``tail_share_uncovered``) and, when the share exceeds
    ``uncovered_threshold``, J is flagged ``uncovered``. No directional bound is claimed: an
    omitted event can lower J (a refund can make it cheaper than its base while it removes
    few SLO units), so J is neither a lower nor an upper bound.

    ``ff``: failure-free ok rows of one candidate in one cell (one split).
    ``pairs``: event-conditioned ok rows of the same candidate/cell/split, both arms, with
    columns pair_id, arm ("base" | "event"), k.
    C_ff, N_ff are per-replication means; ΔX_k are means over the pairs at k. The CI resamples
    failure-free replications and each k's pairs independently (stratified bootstrap).
    """
    n_col = f"n_slo__{slo}"
    T = float((ff["t_end_s"] - ff["t_warm_s"]).iloc[0])
    if not len(pairs):
        pairs = pd.DataFrame(columns=["pair_id", "arm", "k", "cost", n_col])
    base = pairs[pairs["arm"] == "base"].set_index("pair_id")
    ev = pairs[pairs["arm"] == "event"].set_index("pair_id")
    common = base.index.intersection(ev.index)
    d = pd.DataFrame(
        {
            "k": base.loc[common, "k"].astype(int),
            "dC": ev.loc[common, "cost"] - base.loc[common, "cost"],
            "dN": ev.loc[common, n_col] - base.loc[common, n_col],
        }
    )
    ks = sorted(d["k"].unique()) if len(d) else []
    covered = set(ks)
    tail = float(sum(v for k, v in r_k.items() if k not in covered))
    total_rate = float(sum(v for v in r_k.values() if v > 0))
    tail_share = tail / total_rate if total_rate > 0 else 0.0
    ffC = ff["cost"].to_numpy(float)
    ffN = ff[n_col].to_numpy(float)
    groups = {k: (d.loc[d["k"] == k, "dC"].to_numpy(float), d.loc[d["k"] == k, "dN"].to_numpy(float)) for k in ks}

    def combine(ci, gi):
        C = ffC[ci].mean()
        N = ffN[ci].mean()
        for k in ks:
            dc, dn = groups[k]
            C += T * r_k.get(k, 0.0) * dc[gi[k]].mean()
            N += T * r_k.get(k, 0.0) * dn[gi[k]].mean()
        return C, N

    full = {k: np.arange(len(groups[k][0])) for k in ks}
    C, N = combine(np.arange(len(ffC)), full)
    J = C / N if N > 0 else math.nan
    rng = np.random.default_rng(seed)
    boots = []
    if len(ffC) >= 2:
        for _ in range(resamples):
            ci = rng.integers(0, len(ffC), len(ffC))
            gi = {k: rng.integers(0, len(groups[k][0]), len(groups[k][0])) for k in ks}
            c, n = combine(ci, gi)
            boots.append(c / n if n > 0 else math.nan)
    b = np.asarray(boots, float)
    b = b[np.isfinite(b)]
    lo, hi = (float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))) if len(b) else (math.nan, math.nan)
    return FirstOrder(Estimate(J, lo, hi, len(ffC), "stratified-bootstrap"), C, N, T, tail,
                      tail_share, bool(tail_share > uncovered_threshold))


def ec_rows_of_cell(ec: pd.DataFrame, cell: Mapping) -> pd.DataFrame:
    """Event-conditioned rows of one plan cell: event arms carry the cell's ``ec_cell``; base
    arms carry ``ec_base_cell`` (hazard-free, shared across hazard cells; older plans: the same
    key) and are matched to the cell's event arms by pair_id."""
    ev = ec[(ec["meta_cell"] == cell["ec_cell"]) & (ec["arm"] == "event")]
    base_cell = cell.get("ec_base_cell") or cell["ec_cell"]
    base = ec[(ec["meta_cell"] == base_cell) & (ec["arm"] == "base") & ec["pair_id"].isin(ev["pair_id"])]
    return pd.concat([base, ev])


def first_order_table(df: pd.DataFrame, cells: Sequence[Mapping], r_k_of, slo: str, *, split: str = "heldout",
                      resamples: int = 2000, seed: int = 0,
                      uncovered_threshold: float = K_COVERAGE_MIN_SHARE) -> pd.DataFrame:
    """First-order estimates per (cell, candidate) for the plan's cells (``plan.json`` "cells":
    key, ff_cell, ec_cell). ``r_k_of(candidate_key, cell) -> {k: rate_per_s} | None``.
    Rows are labeled ``estimator = first-order`` (arch §6.4). ``flag_uncovered_tail`` is set
    when the uncovered share of the cluster rate exceeds ``uncovered_threshold``; J is then
    ``J_bound = "uncovered_mass"`` (no direction implied), else ``"estimate"``."""
    cc = cand_col(df)
    ff_all = ok_rows(df, "failure_free", split)
    ec_all = ok_rows(df, "event_conditioned", split)
    out = []
    for cell in cells:
        if cell.get("alt"):
            continue
        ff_c = ff_all[ff_all["meta_cell"] == cell["ff_cell"]]
        ec_c = ec_rows_of_cell(ec_all, cell)
        free = set(ff_c.loc[spot_free_mask(ff_c), cc])
        for cand, ff in ff_c.groupby(cc, sort=True):
            pairs = ec_c[ec_c[cc] == cand]
            rk = {} if cand in free else r_k_of(cand, cell)
            if (len(pairs) == 0 and cand not in free) or rk is None:
                continue
            fo = first_order(ff, pairs, rk, slo, resamples=resamples, seed=seed,
                             uncovered_threshold=uncovered_threshold)
            out.append({"cell": cell["key"], cc: cand, "J": fo.J.value, "J_lo": fo.J.lo, "J_hi": fo.J.hi,
                        "J_bound": "uncovered_mass" if fo.uncovered else "estimate",
                        "C": fo.C, "N": fo.N, "T": fo.T, "tail_rate_uncovered": fo.tail_rate_uncovered,
                        "tail_share_uncovered": fo.tail_share_uncovered,
                        "flag_uncovered_tail": fo.uncovered,
                        "n_pairs": int(pairs["pair_id"].nunique()), "estimator": fo.label,
                        "first_order_only": bool(cell.get("first_order_only"))})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------- §7.3
def _per_rep(rows: pd.DataFrame, slo: str, cc: str) -> pd.DataFrame:
    """(candidate, rep) → cost, n_slo, n_counted (summed if a rep has several rows)."""
    g = rows.groupby([cc, "rep"])[["cost", f"n_slo__{slo}", "n_counted"]].sum()
    return g


def incomplete_candidates(df: pd.DataFrame, mode: str, cells: Iterable[str],
                          split: Optional[str] = None) -> Dict[str, str]:
    """Candidates with any non-ok replication in ``cells`` (``mode``, optional ``split``), or
    missing a replication that another candidate of the same cells has → reason. Such a
    candidate's J would be a ratio over its surviving replications only (survivorship bias), so
    it is excluded from every argmin and flagged ``incomplete_reps`` (finding 5)."""
    cc = cand_col(df)
    if len(df) == 0 or "meta_cell" not in df:
        return {}
    m = df["mode"].eq(mode) & df["meta_cell"].isin(list(cells))
    if split is not None:
        m &= df["split"].eq(split)
    rows = df[m]
    out: Dict[str, str] = {}
    is_ok = rows["status"].astype(str).eq("ok")
    for c, g in rows[~is_ok].groupby(cc, sort=True):
        out[c] = "non-ok: " + ",".join(sorted(set(g["status"].astype(str))))
    all_reps = set(rows["rep"].dropna())
    for c, g in rows[is_ok].groupby(cc, sort=True):
        missing = all_reps - set(g["rep"].dropna())
        if missing and c not in out:
            out[c] = f"missing reps {sorted(missing)}"
    return out


def argmin_J(per_rep: pd.DataFrame, slo: str, q_min: float, reps: Optional[Sequence] = None,
             exclude: Iterable[str] = ()) -> Optional[str]:
    """argmin_c J(c) subject to Q(c) ≥ q_min; ties broken by candidate key order. Candidates in
    ``exclude`` (see `incomplete_candidates`) and candidates missing any of ``reps`` are never
    chosen."""
    exclude = set(exclude)
    best, best_j = None, math.inf
    for c, g in per_rep.groupby(level=0, sort=True):
        if c in exclude:
            continue
        g = g.droplevel(0)
        if reps is not None:
            g = g.reindex(reps)
            if g.isna().any().any():
                continue  # incomplete on these reps: excluded, not summed over survivors
        if len(g) == 0:
            continue
        n = g[f"n_slo__{slo}"].sum()
        q = n / g["n_counted"].sum() if g["n_counted"].sum() > 0 else 0.0
        j = g["cost"].sum() / n if n > 0 else math.inf
        if q >= q_min and j < best_j:
            best, best_j = c, j
    return best


@dataclass
class RegretResult:
    cell: str
    c_A: Optional[str]
    c_F: Optional[str]
    regret: Estimate
    p_differ: float
    q_heldout_cA: float
    cA_violates_qmin: bool
    n_heldout: int
    estimator: str = "direct"
    notes: List[str] = field(default_factory=list)
    # Candidates excluded from the argmins for a non-ok, missing, duplicate, non-finite or
    # seed-mismatched planned replication (finding 5; results audit blockers 1 and 4).
    incomplete_reps: Dict[str, str] = field(default_factory=dict)
    # "official" (plan join, complete selection universe and complete matched held-out reps of
    # c_A and c_F) or "exploratory" (reason in evidence_reason).
    evidence: str = "exploratory"
    evidence_reason: str = ""
    universe_n: int = 0
    complete_A: int = 0
    complete_F: int = 0
    ties_A: List[str] = field(default_factory=list)
    ties_F: List[str] = field(default_factory=list)
    heldout_seeds: List[str] = field(default_factory=list)
    # Owner decision (Dec 5): an exact tie for cheapest is reported as the whole tied set (c_A /
    # c_F above are internal keys only, never shown as "the" choice); values evaluated on
    # held-out reps are ranges over the tied pairs, each member on its own matched held-out reps.
    J_sel_A: float = math.nan
    J_sel_F: float = math.nan
    members_A: Dict[str, str] = field(default_factory=dict)
    members_F: Dict[str, str] = field(default_factory=dict)
    regret_min: float = math.nan
    regret_max: float = math.nan
    regret_min_pair: str = ""
    regret_max_pair: str = ""
    range_status: str = ""
    J_heldout_A: Dict[str, float] = field(default_factory=dict)
    J_heldout_F: Dict[str, float] = field(default_factory=dict)
    q_heldout_cA_min: float = math.nan
    q_heldout_cA_max: float = math.nan

    @property
    def set_A(self) -> List[str]:
        return list(self.ties_A) or ([self.c_A] if self.c_A else [])

    @property
    def set_F(self) -> List[str]:
        return list(self.ties_F) or ([self.c_F] if self.c_F else [])

    def regret_range(self) -> Tuple[float, float]:
        """(min, max) regret over the tied pairs; the point estimate when there is no range."""
        if np.isfinite(self.regret_min) and np.isfinite(self.regret_max):
            return self.regret_min, self.regret_max
        v = self.regret.value
        return (v, v) if v is not None and np.isfinite(v) else (math.nan, math.nan)

    def as_dict(self) -> dict:
        sa, sf = self.set_A, self.set_F
        lo, hi = self.regret_range()
        jA, jF = list(self.J_heldout_A.values()), list(self.J_heldout_F.values())
        d = {"cell": self.cell, "c_A": ";".join(sa) or None, "c_F": ";".join(sf) or None,
             "c_A_n": len(sa), "c_F_n": len(sf),
             "c_A_members": " | ".join(f"{c}: {self.members_A.get(c, '')}" for c in sa),
             "c_F_members": " | ".join(f"{c}: {self.members_F.get(c, '')}" for c in sf),
             "J_sel_cA": self.J_sel_A, "J_sel_cF": self.J_sel_F,
             "p_differ": self.p_differ, "q_heldout_cA": self.q_heldout_cA, "cA_violates_qmin": self.cA_violates_qmin,
             "q_heldout_cA_min": self.q_heldout_cA_min, "q_heldout_cA_max": self.q_heldout_cA_max,
             "n_heldout": self.n_heldout, "estimator": self.estimator}
        d.update({f"regret_{k}": v for k, v in self.regret.as_dict().items()})
        d.update(regret_min=lo, regret_max=hi, regret_min_pair=self.regret_min_pair, regret_max_pair=self.regret_max_pair,
                 regret_range_status=self.range_status or ("ok" if np.isfinite(lo) else "undefined"))
        d["notes"] = "; ".join(self.notes)
        d["incomplete_reps"] = "; ".join(f"{c}: {r}" for c, r in sorted(self.incomplete_reps.items()))
        d.update(evidence=self.evidence, evidence_reason=self.evidence_reason, universe_n=self.universe_n,
                 complete_A=self.complete_A, complete_F=self.complete_F, heldout_seeds=";".join(self.heldout_seeds),
                 J_heldout_cA_min=min(jA) if jA else math.nan, J_heldout_cA_max=max(jA) if jA else math.nan,
                 J_heldout_cF_min=min(jF) if jF else math.nan, J_heldout_cF_max=max(jF) if jF else math.nan)
        return d


def _observed_universe(df: pd.DataFrame, cell: str, ff_cells: Sequence[str], failure_mode: str) -> set:
    """Without a plan: the candidates seen at the failure cell plus spot-free candidates of the
    paired failure-free cell (labelled exploratory by the caller)."""
    cc = cand_col(df)
    fail = df[(df["mode"] == failure_mode) & (df["meta_cell"] == cell)]
    ff = df[(df["mode"] == "failure_free") & df["meta_cell"].isin(list(ff_cells))]
    return set(fail[cc].dropna()) | set(ff.loc[spot_free_mask(ff), cc].dropna()) if len(ff) else set(fail[cc].dropna())


def regret(
    df: pd.DataFrame,
    cell: str,
    slo: str,
    q_min: float,
    *,
    failure_mode: str = "long_horizon",
    resamples: int = 2000,
    seed: int = 0,
    ff_cells: Optional[Sequence[str]] = None,
    plan=None,
    universe: Optional[Iterable[str]] = None,
) -> RegretResult:
    """Regret of the failure-agnostic choice at one environment cell (arch §7.3).

    Both choices are frozen on selection replications and evaluated on held-out replications
    (results audit blocker 1):

    * the candidate universe is the cell's **planned** universe (``plan``: an
      `analysis.coverage.PlanIndex`, or an explicit ``universe``): candidates in scope at the cell,
      spot-free (all-on-demand) candidates included through their paired failure-free runs
      (blocker 3). Without a plan, the candidates observed for the cell (labelled exploratory);
    * c_A = argmin J s.t. Q ≥ q_min on the failure-free cell's selection reps (``ff_cells``:
      default the cell's ``meta_ff_cell``; robustness alternatives pass their baseline's);
      c_F = the same on this cell's selection reps. Only candidates whose every planned
      replication is present, ok, finite and seed-matched are eligible (`coverage.complete_per_rep`);
    * regret = J(c_A) − J(c_F) on this cell's held-out reps, which must be complete for both and
      matched by rep and saved seed; otherwise regret is undefined (never computed on survivors);
    * exact ties are reported as sets, with held-out ranges over all tied pairs.

    ``evidence`` is "official" only with a plan join, a fully covered selection universe on both
    sides and complete matched held-out reps; else "exploratory" with the reason."""
    from . import coverage as COV

    cc = cand_col(df)
    df = with_spot_free(df)
    notes: List[str] = []
    fail_all = df[(df["mode"] == failure_mode) & (df["meta_cell"] == cell)]
    if ff_cells is None:
        ffc = plan.ff_cell(cell) if plan is not None else None
        if ffc is not None:
            ff_cells = [ffc]
        else:
            ff_cells = fail_all["meta_ff_cell"].dropna().unique() if "meta_ff_cell" in fail_all else []
            if len(ff_cells) != 1:
                notes.append(f"expected one paired failure-free cell, got {list(ff_cells)}")
    ff_cells = list(ff_cells)
    ff0 = ff_cells[0] if ff_cells else None
    if universe is None:
        universe = plan.universe(cell, df=df) if plan is not None else _observed_universe(df, cell, ff_cells, failure_mode)
    universe = set(universe)
    orc = {c for c in oracle_candidates(df, cc) if c in universe}
    if orc:
        notes.append(f"{len(orc)} oracle_* candidate(s) excluded from selection (reference only)")
    U = sorted(universe - orc)
    nan_est = Estimate(math.nan, math.nan, math.nan, 0, "none")

    if ff0 is None:
        A_sel = COV.Coverage(pd.DataFrame(columns=["cost", f"n_slo__{slo}", "n_counted", "rep_seed"]),
                             {x: "no failure-free cell" for x in U}, {}, "none")
    elif len(ff_cells) == 1:
        A_sel = COV.complete_per_rep(df, "failure_free", ff0, U, "selection", slo, plan=plan)
    else:  # several failure-free cells: per-rep sums over all of them, complete in each
        parts = [COV.complete_per_rep(df, "failure_free", c, U, "selection", slo, plan=plan) for c in ff_cells]
        bad = {}
        for p_ in parts:
            bad.update(p_.incomplete)
        pr = pd.concat([p_.per_rep.drop(columns=["rep_seed"]) for p_ in parts])
        pr = pr[~pr.index.get_level_values(0).isin(list(bad))].groupby(level=[0, 1]).sum()
        A_sel = COV.Coverage(pr, bad, {}, parts[0].source)
    F_sel = COV.complete_per_rep(df, failure_mode, cell, U, "selection", slo, plan=plan, ff_cell=ff0)
    incomplete = {c: f"failure_free selection {r}" for c, r in A_sel.incomplete.items()}
    for c, r in F_sel.incomplete.items():
        incomplete[c] = "; ".join(x for x in (incomplete.get(c), f"{failure_mode} selection {r}") if x)
    if incomplete:
        notes.append(f"{len(incomplete)} candidate(s) excluded for incomplete replications")
    c_A, ties_A, j_A = COV.select(A_sel.per_rep, slo, q_min)
    c_F, ties_F, j_F = COV.select(F_sel.per_rep, slo, q_min)
    problems = []
    if len(A_sel.complete) < len(U):
        problems.append(f"failure-free selection covers {len(A_sel.complete)}/{len(U)} candidates")
    if len(F_sel.complete) < len(U):
        problems.append(f"{failure_mode} selection covers {len(F_sel.complete)}/{len(U)} candidates")
    if len(ties_A) > 1 or len(ties_F) > 1:
        notes.append("exact tie in " + ", ".join(f"{n} ({len(t)} candidates)" for n, t in (("c_A", ties_A), ("c_F", ties_F))
                                                 if len(t) > 1) + ": the whole tied set is reported; held-out values are ranges")
    desc = candidate_descriptions(df, set(ties_A) | set(ties_F), plan)
    res = dict(universe_n=len(U), complete_A=len(A_sel.complete), complete_F=len(F_sel.complete),
               ties_A=ties_A, ties_F=ties_F, J_sel_A=j_A, J_sel_F=j_F,
               members_A={c: desc.get(c, "") for c in ties_A}, members_F={c: desc.get(c, "") for c in ties_F})

    def done(est=nan_est, p_differ=math.nan, q_a=math.nan, viol=False, n=0, extra=(), **kw):
        ev, why = COV.label(plan is not None, problems + list(extra))
        return RegretResult(cell, c_A, c_F, est, p_differ, q_a, viol, n, estimator=failure_mode, notes=notes,
                            incomplete_reps=incomplete, evidence=ev, evidence_reason=why, **res, **kw)

    if c_A is None or c_F is None:
        notes.append("no candidate satisfies q_min" + (" failure-free" if c_A is None else " at this cell"))
        return done(extra=["no choice"], range_status="undefined: no choice")
    # Every member of both tied sets is evaluated on its own held-out reps; they must all be
    # complete and matched (same reps and saved seeds), else the range is undefined.
    members = sorted(set(ties_A) | set(ties_F))
    HO = COV.complete_per_rep(df, failure_mode, cell, members, "heldout", slo, plan=plan, ff_cell=ff0)
    miss = [c for c in members if c in HO.incomplete]
    if miss:
        for c in miss:
            incomplete[c] = "; ".join(x for x in (incomplete.get(c), f"{failure_mode} heldout {HO.incomplete[c]}") if x)
        which = [n for n, t in (("c_A", ties_A), ("c_F", ties_F)) if set(t) & set(miss)]
        why = f"held-out incomplete for {', '.join(which)} ({', '.join(miss)})"
        notes.append(why + ": regret undefined")
        return done(extra=[f"held-out incomplete for {', '.join(which)}"], range_status="undefined: " + why)
    keys = {c: list(zip(HO.per_rep.loc[c].index, HO.per_rep.loc[c]["rep_seed"].astype(str))) for c in members}
    k0 = keys[members[0]]
    if any(k != k0 for k in keys.values()):
        why = "held-out reps of the tied candidates differ: " + "; ".join(f"{c} {k}" for c, k in keys.items())
        notes.append(why + ": regret undefined")
        return done(extra=["held-out reps unmatched"], range_status="undefined: held-out reps unmatched")
    n_col = f"n_slo__{slo}"
    Jho = {c: ratio_of_sums(HO.per_rep.loc[c]["cost"], HO.per_rep.loc[c][n_col]) for c in members}
    Qho = {c: ratio_of_sums(HO.per_rep.loc[c][n_col], HO.per_rep.loc[c]["n_counted"]) for c in members}
    if not all(np.isfinite(j) for j in Jho.values()):
        missing = ", ".join(c for c, j in Jho.items() if not np.isfinite(j))
        why = f"undefined held-out J for {missing}"
        return done(extra=[why], range_status="undefined: " + why)
    pairs = sorted(((Jho[a] - Jho[f], a, f) for a in ties_A for f in ties_F), key=lambda t: (t[0], t[1], t[2]))
    lo, hi = pairs[0], pairs[-1]
    rng = dict(regret_min=lo[0], regret_max=hi[0], regret_min_pair=f"{lo[1]} vs {lo[2]}",
               regret_max_pair=f"{hi[1]} vs {hi[2]}", range_status="ok",
               J_heldout_A={c: Jho[c] for c in ties_A}, J_heldout_F={c: Jho[c] for c in ties_F})
    q_a = [Qho[c] for c in ties_A]
    est = nan_est
    if len(ties_A) == 1 and len(ties_F) == 1:
        a, f = HO.per_rep.loc[c_A], HO.per_rep.loc[c_F]
        aC, aN, fC, fN = (x.to_numpy(float) for x in (a["cost"], a[n_col], f["cost"], f[n_col]))

        def stat(i):
            return ratio_of_sums(aC[i], aN[i]) - ratio_of_sums(fC[i], fN[i])

        est = bootstrap(stat, len(k0), resamples=resamples, seed=seed)
    # P(the failure-agnostic and failure-aware tied sets are disjoint): bootstrap the selection
    # replications (paired seeds: same rep indices), over the complete candidates only.
    sel_reps = sorted(set(A_sel.per_rep.index.get_level_values(1)) | set(F_sel.per_rep.index.get_level_values(1)))
    ca_c, ca_m = _matrix(A_sel.per_rep, slo, sel_reps)
    cf_c, cf_m = _matrix(F_sel.per_rep, slo, sel_reps)
    rng_ = np.random.default_rng(seed + 1)
    differ = []
    for _ in range(min(resamples, 1000)):
        draw = rng_.integers(0, len(sel_reps), len(sel_reps))
        sa, sf = _argmin_set_matrix(ca_c, ca_m, draw, q_min), _argmin_set_matrix(cf_c, cf_m, draw, q_min)
        differ.append(not (sa & sf))
    p_differ = float(np.mean(differ)) if differ else math.nan
    if len(k0) < 2:
        notes.append(f"{len(k0)} held-out rep(s): no replication CI")
    return done(est, p_differ, q_a[0] if len(q_a) == 1 else math.nan, min(q_a) < q_min, len(k0),
                q_heldout_cA_min=min(q_a), q_heldout_cA_max=max(q_a), heldout_seeds=[f"{r}:{s}" for r, s in k0], **rng)


def _argmin_set_matrix(cands, M, idx, q_min) -> set:
    """The complete set of minimizers on a resampled set of selection replications."""

    if not cands:
        return set()
    C, N, K = (np.sum(M[j][:, idx], axis=1) for j in range(3))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(K > 0, N / K, 0.0)
        J = np.where(N > 0, C / N, np.inf)
    J = np.where((q >= q_min) & (K > 0) & np.isfinite(C + N + K), J, np.inf)
    m = float(np.min(J))
    if not np.isfinite(m):
        return set()
    return {cands[i] for i in np.flatnonzero(J == m)}


_ROLE_ATTRS = ("spot_fraction", "standby", "replicas", "instance_type", "tp", "ep")


def candidate_descriptions(df: pd.DataFrame, cands: Iterable[str], plan=None) -> Dict[str, str]:
    """cand -> "fleet; policy" text (per role: instance type, TP/EP, replicas, spot share,
    standby), for reporting tied sets."""
    cands = sorted(set(cands))
    if not cands:
        return {}
    t = _cand_attr_frame(df, plan, cands)
    out = {}
    for c in cands:
        r = t.loc[c]
        roles = []
        for role in ("aggregated", "prefill", "decode"):
            if pd.isna(r.get(f"{role}_replicas", math.nan)) and pd.isna(r.get(f"{role}_spot_fraction", math.nan)):
                continue
            it = r.get(f"{role}_instance_type")
            tp, ep = r.get(f"{role}_tp"), r.get(f"{role}_ep")
            rep, sf, sb = r.get(f"{role}_replicas"), r.get(f"{role}_spot_fraction"), r.get(f"{role}_standby")
            par = "".join(f"{n}{int(v)}" for n, v in (("TP", tp), ("EP", ep)) if pd.notna(v) and (n == "TP" or int(v) > 1))
            s = " ".join(x for x in (str(it) if pd.notna(it) else "", par,
                                     f"x{int(rep)} replicas" if pd.notna(rep) else "") if x)
            s += f", spot {float(sf):.0%}" if pd.notna(sf) else ""
            s += f", standby {int(sb)}" if pd.notna(sb) else ""
            roles.append(("" if role == "aggregated" else f"{role}: ") + s)
        pol = str(r.get("policy") or "")
        ra = str(r.get("replace_at") or "")
        out[c] = "; ".join(roles) + (f"; {pol}@{ra}" if ra else (f"; {pol}" if pol else ""))
    return out


def _range_text(lo: float, hi: float, fmt: str = "{:.6g}") -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return ""
    return fmt.format(lo) if lo == hi else f"{fmt.format(lo)} to {fmt.format(hi)}"


def _drop(per_rep: pd.DataFrame, exclude: Iterable[str]) -> pd.DataFrame:
    exclude = set(exclude)
    if not exclude or len(per_rep) == 0:
        return per_rep
    return per_rep[~per_rep.index.get_level_values(0).isin(exclude)]


def _fo_parts(ff: pd.DataFrame, pairs: pd.DataFrame, slo: str):
    """Additive parts of one candidate's first-order estimate, keyed for CRN pairing across
    candidates: failure-free {rep: (C, N, n_counted)} and per k {t0_index: (ΔC, ΔN)} (pair j of
    every candidate shares the rep seed and t0, arch §6.4)."""
    n_col = f"n_slo__{slo}"
    ffp = {int(r): (float(g["cost"].sum()), float(g[n_col].sum()), float(g["n_counted"].sum()))
           for r, g in ff.groupby("rep")}
    T = float((ff["t_end_s"] - ff["t_warm_s"]).iloc[0]) if len(ff) else math.nan
    dk: Dict[int, Dict[int, tuple]] = {}
    if len(pairs):
        b = pairs[pairs["arm"] == "base"].set_index("pair_id")
        e = pairs[pairs["arm"] == "event"].set_index("pair_id")
        for pid in b.index.intersection(e.index):
            k, j = int(b.at[pid, "k"]), int(b.at[pid, "t0_index"])
            dk.setdefault(k, {})[j] = (float(e.at[pid, "cost"] - b.at[pid, "cost"]),
                                       float(e.at[pid, n_col] - b.at[pid, n_col]))
    return ffp, dk, T


def _fo_value(parts, r_k: Mapping[int, float], reps: Sequence[int], js: Mapping[int, Sequence[int]]):
    """(Ĉ, N̂, K) on a (multi)set of failure-free reps and per-k pair indices."""
    ffp, dk, T = parts
    if not len(reps) or any(r not in ffp for r in reps):
        return math.nan, math.nan, math.nan
    C = float(np.mean([ffp[r][0] for r in reps]))
    N = float(np.mean([ffp[r][1] for r in reps]))
    K = float(np.mean([ffp[r][2] for r in reps]))
    for k, jj in js.items():
        d = dk.get(k) or {}
        vals = [d[j] for j in jj if j in d]
        if not vals:
            continue
        C += T * r_k.get(k, 0.0) * float(np.mean([v[0] for v in vals]))
        N += T * r_k.get(k, 0.0) * float(np.mean([v[1] for v in vals]))
    return C, N, K


def _fo_select(parts_by_cand, rk_by_cand, reps, js, q_min):
    values = {}
    for c, parts in parts_by_cand.items():
        C, N, K = _fo_value(parts, rk_by_cand[c], reps, js)
        if np.isfinite([C, N, K]).all() and N > 0 and K > 0 and N / K >= q_min:
            values[c] = C / N
    best = min(values.values(), default=math.nan)
    return sorted(c for c, j in values.items() if np.isfinite(j) and j == best), best


def first_order_regret(df: pd.DataFrame, cell: Mapping, r_k_of, slo: str, q_min: float, *,
                       resamples: int = 2000, seed: int = 0, plan=None) -> RegretResult:
    """Freeze both first-order decisions on selection and evaluate their sets on held-out
    failure-free replications and event pairs. Bootstrap singleton comparisons jointly."""
    from . import coverage as COV

    cc = cand_col(df)
    notes = ["first-order (arch §6.4): temporal clustering invisible; flag on the burstiness axis"]
    ff = df[(df["mode"] == "failure_free") & (df["meta_cell"] == cell["ff_cell"])]
    ec = df[df["mode"] == "event_conditioned"]
    if not ec.empty:
        ec = ec_rows_of_cell(ec, cell)
    planned_events = plan.event_keys(cell) if plan is not None else {}
    free = set(ff.loc[spot_free_mask(ff), cc])
    cands = set(ff[cc]) - set(oracle_candidates(df, cc))
    rks = {c: {} if c in free else r_k_of(c, cell) for c in sorted(cands & (free | set(ec[cc])))}
    n_col = f"n_slo__{slo}"
    parts, coverage = {}, {}
    for split in ("selection", "heldout"):
        cov = COV.complete_per_rep(df, "failure_free", cell["ff_cell"], cands, split, slo, plan=plan)
        coverage[split] = cov
        split_ec = ec[ec["split"] == split]
        ok_pairs = split_ec[split_ec["status"].eq("ok")]
        js = {int(k): set(g["t0_index"]) for k, g in split_ec.groupby("k")} if len(split_ec) else {}
        parts[split] = {}
        for c, g in df.iloc[cov.row_positions].groupby(cc):
            pairs = ok_pairs[ok_pairs[cc] == c]
            expected = split_ec[split_ec[cc] == c]
            if rks.get(c) is None or (c not in free and pairs.empty):
                continue
            if planned_events and c not in free:
                keys = planned_events.get((c, split), set())
                if not keys or "planner_key" not in pairs:
                    continue
                pairs = pairs[pairs["planner_key"].isin(keys)]
                if set(pairs["planner_key"]) != keys:
                    continue
                expected = expected[expected["planner_key"].isin(keys)]
            if len(pairs) != len(expected):
                continue
            if len(pairs) and (pairs.duplicated(["pair_id", "arm"]).any()
                               or not np.isfinite(pairs[["cost", n_col]].to_numpy(float)).all()):
                continue
            part = _fo_parts(g, pairs, slo)
            if not planned_events and any(set(by_j) != js[k] for k, by_j in part[1].items()):
                continue
            if len(pairs) != 2 * sum(len(by_j) for by_j in part[1].values()):
                continue
            parts[split][c] = part

    sel, heldout = parts["selection"], parts["heldout"]
    a_sel = coverage["selection"].per_rep
    _, ties_A, j_A = COV.select(a_sel, slo, q_min)
    s_reps = sorted(set(a_sel.index.get_level_values(1))) if len(a_sel) else []
    s_js = {k: sorted(by_j) for part in sel.values() for k, by_j in part[1].items()}
    ties_F, j_F = _fo_select(sel, rks, s_reps, s_js, q_min)
    members = sorted(set(ties_A) | set(ties_F))
    desc = candidate_descriptions(df, members, plan)
    nan_est = Estimate(math.nan, math.nan, math.nan, 0, "none")

    def result(status, est=nan_est, p_differ=math.nan, q_a=(), n=0, **kw):
        return RegretResult(
            cell["key"], ties_A[0] if len(ties_A) == 1 else None, ties_F[0] if len(ties_F) == 1 else None,
            est, p_differ, q_a[0] if len(q_a) == 1 else math.nan, bool(q_a and min(q_a) < q_min),
            n, "first-order", notes, q_heldout_cA_min=min(q_a, default=math.nan),
            q_heldout_cA_max=max(q_a, default=math.nan),
            ties_A=ties_A, ties_F=ties_F, J_sel_A=j_A, J_sel_F=j_F, range_status=status,
            members_A={c: desc[c] for c in ties_A}, members_F={c: desc[c] for c in ties_F}, **kw)

    if not ties_A or not ties_F:
        return result("undefined: no choice")
    missing = [c for c in members if c not in heldout or (
        c in sel and set(sel[c][1]) - set(heldout[c][1]))]
    if missing:
        return result("undefined: held-out incomplete for " + ", ".join(missing))

    ho = coverage["heldout"].per_rep
    keys = {c: list(zip(ho.loc[c].index, ho.loc[c]["rep_seed"])) for c in members}
    if any(k != keys[members[0]] for k in keys.values()):
        return result("undefined: held-out reps unmatched")
    h_reps = [r for r, _ in keys[members[0]]]
    h_js = {k: sorted(by_j) for c in members for k, by_j in heldout[c][1].items()}
    if any(sorted(by_j) != h_js[k] for c in members for k, by_j in heldout[c][1].items()):
        return result("undefined: held-out event draws unmatched")

    def evaluate(c, reps, js):
        C, N, K = _fo_value(heldout[c], rks[c], reps, js)
        if not np.isfinite([C, N, K]).all() or N <= 0 or K <= 0:
            return math.nan, math.nan
        return C / N, N / K

    values = {c: evaluate(c, h_reps, h_js) for c in members}
    if any(not np.isfinite(v).all() for v in values.values()):
        return result("undefined: non-finite held-out operand")
    deltas = sorted((values[a][0] - values[f][0], a, f) for a in ties_A for f in ties_F)
    lo, hi = deltas[0], deltas[-1]

    rng = np.random.default_rng(seed)

    def draw(indices):
        return [indices[i] for i in rng.integers(0, len(indices), len(indices))] if indices else []

    est = nan_est
    if len(ties_A) == len(ties_F) == 1:
        a, f = ties_A[0], ties_F[0]
        boots = []
        for _ in range(resamples):
            reps, js = draw(h_reps), {k: draw(v) for k, v in h_js.items()}
            boots.append(evaluate(a, reps, js)[0] - evaluate(f, reps, js)[0])
        finite = np.asarray(boots)[np.isfinite(boots)]
        ci = np.quantile(finite, [0.025, 0.975]) if len(finite) else (math.nan, math.nan)
        est = Estimate(lo[0], *ci, len(h_reps), "stratified-bootstrap")
    differ = []
    ac, am = _matrix(a_sel, slo, s_reps)
    for _ in range(min(resamples, 1000)):
        idx = draw(list(range(len(s_reps))))
        boot_A = _argmin_set_matrix(ac, am, idx, q_min)
        boot_F, _ = _fo_select(sel, rks, [s_reps[i] for i in idx], {k: draw(v) for k, v in s_js.items()}, q_min)
        differ.append(boot_A.isdisjoint(boot_F))
    return result("ok", est, float(np.mean(differ)) if differ else math.nan, [values[c][1] for c in ties_A],
                  len(h_reps), regret_min=lo[0], regret_max=hi[0], regret_min_pair=f"{lo[1]} vs {lo[2]}",
                  regret_max_pair=f"{hi[1]} vs {hi[2]}", J_heldout_A={c: values[c][0] for c in ties_A},
                  J_heldout_F={c: values[c][0] for c in ties_F})


def _matrix(per_rep: pd.DataFrame, slo: str, reps: Sequence):
    """(candidates, M[3, n_cand, n_rep]) of cost, n_slo, n_counted; NaN where a rep is missing."""
    cands = sorted(per_rep.index.get_level_values(0).unique()) if len(per_rep) else []
    M = np.full((3, len(cands), len(reps)), np.nan)
    for i, c in enumerate(cands):
        g = per_rep.loc[c].reindex(reps)
        M[0, i], M[1, i], M[2, i] = g["cost"], g[f"n_slo__{slo}"], g["n_counted"]
    return cands, M


def _argmin_matrix(cands, M, idx, q_min) -> Optional[str]:
    """`argmin_J` on a rep (multi)set given as column indices; same tie rule (sorted order).
    A candidate missing any drawn rep (NaN) is not eligible (no sum over survivors)."""
    if not cands:
        return None
    C, N, K = (np.sum(M[j][:, idx], axis=1) for j in range(3))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(K > 0, N / K, 0.0)
        J = np.where(N > 0, C / N, np.inf)
    J = np.where((q >= q_min) & (K > 0) & np.isfinite(C + N + K), J, np.inf)
    i = int(np.argmin(J))
    return cands[i] if np.isfinite(J[i]) else None


# ---------------------------------------------------------------------------- Pareto / CVaR
def pooled_table(df: pd.DataFrame, cell: str, slo: str, *, mode: str = "long_horizon", split: str = "heldout",
                 latency: Sequence[tuple] = (("ttft", 0.99), ("e2e", 0.99)), plan=None,
                 universe: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Pooled held-out estimates per candidate: J, Q and latency quantiles of merged histograms.

    Only candidates whose every planned replication of ``split`` is present, ok, finite and
    seed-matched get estimates (`coverage.complete_per_rep`; ``plan`` / ``universe`` give the
    planned set, else the replications observed at the cell); the others are listed with
    ``complete = False`` and ``excluded_reason`` and NaN estimates, so they are never ranked on
    their surviving replications (results audit blocker 4)."""
    from . import coverage as COV

    cc = cand_col(df)
    rows = ok_rows(df, mode, split)
    rows = rows[rows["meta_cell"] == cell]
    cands = set(universe) if universe is not None else set(rows[cc])
    cov = COV.complete_per_rep(df, mode, cell, cands, split, slo, plan=plan)
    out = []
    lat_cols = [f"{metric}_p{int(round(q * 100))}" for metric, q in latency]
    for c in sorted(cov.incomplete):
        out.append({cc: c, "J": math.nan, "Q": math.nan, "n_reps": int((rows[cc] == c).sum()), "complete": False,
                    "excluded_reason": cov.incomplete[c], **{k: math.nan for k in lat_cols}})
    rows = df.iloc[cov.row_positions]
    for c, g in rows.groupby(cc, sort=True):
        rec = {cc: c, "J": J_of(g, slo), "Q": Q_of(g, slo), "n_reps": len(g), "complete": True, "excluded_reason": ""}
        if "policy" in g.columns:
            rec["policy"] = g["policy"].iloc[0]
        for metric, q in latency:
            merged = H.merge(json.loads(s) for s in g[f"hist_{metric}"])
            rec[f"{metric}_p{int(round(q * 100))}"] = H.quantile(merged, q)
        out.append(rec)
    # A stable schema even when no candidate is complete (review: the CSV path must not crash).
    cols = [cc, "J", "Q", "n_reps", "complete", "excluded_reason", "policy", *lat_cols]
    t = pd.DataFrame(out)
    for c in cols:
        if c not in t.columns:
            t[c] = pd.Series(dtype=object if c in (cc, "excluded_reason", "policy") else float)
    return t[cols + [c for c in t.columns if c not in cols]]


def pareto(table: pd.DataFrame, latency_col: str) -> pd.DataFrame:
    """Adds `pareto` (bool) over (J min, latency min, Q max) and `oracle` (bool). Oracle policies
    are reference points only: never on the front and never dominating a candidate."""
    t = table.copy()
    orc = oracle_mask(t).to_numpy(bool) if len(t) else np.zeros(0, bool)
    t["oracle"] = orc
    # Only complete candidates are ranked (results audit blocker 4); incomplete rows stay listed.
    ok = t["complete"].fillna(False).astype(bool).to_numpy() if "complete" in t else np.ones(len(t), bool)
    rank = ~orc & ok
    on = np.zeros(len(t), bool)
    if rank.any():
        on[rank] = pareto_front(t.loc[rank, ["J", latency_col, "Q"]].to_numpy(float), ["min", "min", "max"])
    t["pareto"] = on
    return t


def daily_blocks(rows: pd.DataFrame, slo: str, include_partial: bool = False) -> List[tuple]:
    """(rep, $/SLO-unit) per daily block. A day with cost but **no** SLO-satisfying unit is kept
    as +inf (the worst possible day: it must not be dropped from the CVaR tail). Only a day with
    neither cost nor counted units carries no information and is skipped."""
    out = []
    for rep, s in zip(rows["rep"], rows["daily"]):
        for b in json.loads(s):
            if b.get("partial") and not include_partial:
                continue
            n = (b.get("n_slo") or {}).get(slo, 0)
            c = float(b.get("cost", 0.0) or 0.0)
            if n > 0:
                out.append((rep, c / n))
            elif c > 0 or (b.get("n_counted") or 0) > 0:
                out.append((rep, math.inf))
    return out


def cvar90(rows: pd.DataFrame, slo: str, *, alpha: float = 0.9, resamples: int = 2000, seed: int = 0,
           include_partial: bool = False) -> Estimate:
    """CVaR_α of per-day $/SLO-unit blocks pooled across held-out replications; CI resamples
    replications (arch §7.3)."""
    blocks = daily_blocks(rows, slo, include_partial)
    reps = sorted({r for r, _ in blocks})
    by = {r: [v for rr, v in blocks if rr == r] for r in reps}

    def stat(i):
        vals = [v for j in i for v in by[reps[j]]]
        return cvar(vals, alpha)

    if not reps:
        return Estimate(math.nan, math.nan, math.nan, 0, "none")
    return bootstrap(stat, len(reps), resamples=resamples, seed=seed, method="percentile")


# ---------------------------------------------------------------------------- §7.4
def _estimable(r: "RegretResult") -> bool:
    """Both tied sets exist and the regret (range) is finite (None == None is not an agreement)."""
    lo, hi = r.regret_range()
    return bool(r.set_A) and bool(r.set_F) and bool(np.isfinite(lo) and np.isfinite(hi))


def _range_sign(r: "RegretResult") -> str:
    """'+', '-', '0' or 'mixed' (a range over a tied set that spans zero)."""
    lo, hi = r.regret_range()
    if lo > 0:
        return "+"
    if hi < 0:
        return "-"
    return "0" if lo == 0 and hi == 0 else "mixed"


def _rob_rec(r: "RegretResult") -> dict:
    lo, hi = r.regret_range()
    return dict(c_A=";".join(r.set_A) or None, c_F=";".join(r.set_F) or None, regret=r.regret.value,
                regret_lo=r.regret.lo, regret_hi=r.regret.hi, regret_min=lo, regret_max=hi)


def _robustness_insufficient(base: "RegretResult", recs: List[dict]) -> str:
    """Why a headline cell's robustness verdict cannot be given ("" when it can)."""
    if not recs:
        return "no robustness alternatives with failure runs"
    if not _estimable(base):
        return "baseline regret not estimable"
    bad = [x["alternative"] for x in recs
           if x["c_A"] is None or x["c_F"] is None or not (np.isfinite(x["regret_min"]) and np.isfinite(x["regret_max"]))]
    if bad:
        return "regret not estimable for: " + ", ".join(map(str, bad))
    return ""


def robustness_table(df: pd.DataFrame, slo: str, q_min: float, *, failure_mode: str = "long_horizon",
                     resamples: int = 1000, seed: int = 0, plan=None, variant: Optional[str] = None) -> pd.DataFrame:
    """For each headline cell (``meta_headline_cell``), compare the baseline cell with every
    alternative cell (``meta_robustness_alt`` ≠ ""). Robust iff, for every alternative,
    whether the tied sets of c_A and c_F overlap agrees with the baseline and the regret sign
    agrees (the sign of a range over tied sets; a range spanning zero agrees with nothing); ``robust`` is None and
    ``status = "insufficient"`` (reason in ``note``) when there is no alternative or any regret
    (baseline or alternative) is not estimable. Alternatives have no
    failure-free runs of their own: c_A is chosen on the baseline's failure-free cell (it is
    failure-agnostic, finding 4)."""
    if "meta_headline_cell" not in df.columns:
        return pd.DataFrame()
    rows = []
    fail = ok_rows(df, failure_mode)
    if "spot_free_substitute" in fail.columns:  # substitutes carry the cell's meta: native rows decide the cells
        fail = fail[~fail["spot_free_substitute"].fillna(False).astype(bool)]
    uni = _universe_fn(df, plan, variant)
    for head, g in fail.groupby("meta_headline_cell", sort=True):
        if not isinstance(head, str) or not head:
            continue
        base = regret(df, head, slo, q_min, failure_mode=failure_mode, resamples=resamples, seed=seed,
                      plan=plan if uni(head) is not None else None, universe=uni(head))
        hrows = g[g["meta_cell"] == head]
        base_ff = list(hrows["meta_ff_cell"].dropna().unique()) if "meta_ff_cell" in hrows else []
        alts = sorted(c for c in g["meta_cell"].unique() if c != head)
        base_ok = _estimable(base)
        recs = []
        for c in alts:
            r = regret(df, c, slo, q_min, failure_mode=failure_mode, resamples=resamples, seed=seed,
                       ff_cells=base_ff, plan=plan if uni(c) is not None else None, universe=uni(c))
            label = g.loc[g["meta_cell"] == c, "meta_robustness_alt"].iloc[0]
            # Agreement is undefined (None) when either side is not estimable.
            if base_ok and _estimable(r):
                same_dec = bool(bool(set(r.set_A) & set(r.set_F)) == bool(set(base.set_A) & set(base.set_F)))
                sb, sr = _range_sign(base), _range_sign(r)
                same_sign = bool(sb == sr and sb != "mixed")
            else:
                same_dec = same_sign = None
            recs.append(dict(headline_cell=head, alternative=label, cell=c, **_rob_rec(r),
                             decision_agrees=same_dec, sign_agrees=same_sign))
        # Insufficient (robust = None) without alternatives or when any regret is not estimable:
        # "all agree" over an empty or undefined set is not evidence of robustness.
        why = _robustness_insufficient(base, recs)
        robust = None if why else all(x["decision_agrees"] and x["sign_agrees"] for x in recs)
        status = "insufficient" if why else "ok"
        rows.append(dict(headline_cell=head, alternative="(baseline)", cell=head, **_rob_rec(base),
                         decision_agrees=True if base_ok else None, sign_agrees=True if base_ok else None,
                         robust=robust, status=status, note=why))
        for x in recs:
            x.update(robust=robust, status=status, note=why)
        rows.extend(recs)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- search-v3 §3.12
FP8_EQUIVALENCE_LABEL = "assumes FP8 accuracy equivalence"
SENSITIVITY_VARIANTS = ("fp8",)  # registry role = "sensitivity" (tools/planner/registry.toml)


def variant_classes(df: pd.DataFrame) -> pd.Series:
    """Variant class per row: the [candidate] variant ("" = the model's default variant)."""
    if "variant" not in df.columns:
        return pd.Series("", index=df.index)
    return df["variant"].fillna("").astype(str)


def _universe_fn(df: pd.DataFrame, plan, variant: Optional[str]):
    """cell -> planned universe restricted to ``variant`` (None: any), or None without a plan
    or for a cell the plan does not know."""
    if plan is None:
        return lambda cell: None
    from .coverage import variant_mapper

    vm = variant_mapper(df, plan)
    return lambda cell: plan.universe(cell, variant_of=vm, variant=variant, df=df) if cell in plan.cells else None


def regret_by_variant(df: pd.DataFrame, cell: str, slo: str, q_min: float, *, failure_mode: str = "long_horizon",
                      resamples: int = 2000, seed: int = 0,
                      sensitivity: Sequence[str] = SENSITIVITY_VARIANTS, plan=None, variants=None) -> pd.DataFrame:
    """F2 per variant class (search-v3 §3.12): c_A, c_F, regret and P(c_A ≠ c_F) within each
    variant; a pooled cross-variant row over the headline variants (labeled "assumes FP8
    accuracy equivalence") when there is more than one; sensitivity variants (``fp8``) get their
    own rows with ``table = "sensitivity"`` and are never pooled."""
    cls = variant_classes(df)
    out = []
    names = sorted(set(cls) if variants is None else variants)
    for v in names:
        u = _universe_fn(df, plan, v)(cell)
        r = regret(df[cls == v], cell, slo, q_min, failure_mode=failure_mode, resamples=resamples, seed=seed,
                   plan=plan if u is not None else None, universe=u).as_dict()
        r.update(variant=v or "default", table="sensitivity" if v in sensitivity else "headline", label="")
        out.append(r)
    head = [v for v in names if v not in sensitivity]
    if len(head) > 1:
        us = [_universe_fn(df, plan, v)(cell) for v in head]
        u = set().union(*us) if all(x is not None for x in us) else None
        r = regret(df[cls.isin(head)], cell, slo, q_min, failure_mode=failure_mode, resamples=resamples,
                   seed=seed, plan=plan if u is not None else None, universe=u).as_dict()
        r.update(variant="+".join(v or "default" for v in head), table="pooled", label=FP8_EQUIVALENCE_LABEL)
        out.append(r)
    return pd.DataFrame(out)


def spot_class(df: pd.DataFrame) -> pd.Series:
    """'0' (all on-demand), '1' (all spot) or 'mixed', from the realized role spot fractions."""
    sf = [df[f"{r}_spot_fraction"] for r in ("aggregated", "prefill", "decode") if f"{r}_spot_fraction" in df.columns]
    if not sf:
        return pd.Series("", index=df.index)
    m = pd.concat(sf, axis=1).astype(float)
    lo, hi = m.min(axis=1, skipna=True), m.max(axis=1, skipna=True)
    return pd.Series(np.where(hi <= 0, "0", np.where(lo >= 1, "1", "mixed")), index=df.index)


def envelope_classes(df: pd.DataFrame) -> pd.DataFrame:
    """(spot class, standby, policy label) of each row: the F1 envelope families."""
    sb = pd.Series(0, index=df.index)
    for r in ("aggregated", "prefill", "decode"):
        if f"{r}_standby" in df.columns:
            sb = sb + df[f"{r}_standby"].fillna(0).astype(int)
    pol = df["policy"].astype(str)
    if "replace_at" in df.columns:
        ra = df["replace_at"].fillna("").astype(str)
        pol = pd.Series(np.where(ra != "", pol + "@" + ra, pol), index=df.index)
    return pd.DataFrame({"spot_class": spot_class(df), "standby_n": sb, "policy_label": pol}, index=df.index)


def _cand_attr_frame(df: pd.DataFrame, plan, cands: Iterable[str]) -> pd.DataFrame:
    """One row per candidate with the ledger's candidate columns (policy, replace_at, role spot
    fractions / standby), from its first ledger row, else from the plan's candidates.parquet."""
    cc = cand_col(df)
    cands = sorted(set(cands))
    have = df[df[cc].isin(cands)].drop_duplicates(cc).set_index(cc) if len(df) else pd.DataFrame()
    cols = [c for c in df.columns if c in ("policy", "replace_at", "variant") or
            (c.startswith(("aggregated_", "prefill_", "decode_")) and c.split("_", 1)[1] in _ROLE_ATTRS)]
    rows = []
    for c in cands:
        if c in have.index:
            r = {k: have.at[c, k] for k in cols}
        elif plan is not None and plan.attrs is not None and c in plan.attrs.index:
            a = plan.attrs.loc[c]
            r = {k: a[k] for k in a.index if k in ("policy", "replace_at") or
                 (k.startswith(("aggregated_", "prefill_", "decode_")) and k.split("_", 1)[1] in _ROLE_ATTRS)}
            if not r.get("replace_at") and r.get("policy") in ("drain", "replay", "vllm_restart", "pp_shrink_restart", "pp_spotserve"):
                r["replace_at"] = "kill"  # ledger.candidate_columns default
        else:
            r = {}
        r[cc] = c
        rows.append(r)
    out = pd.DataFrame(rows)
    for k in ("policy", "replace_at"):
        if k not in out.columns:
            out[k] = ""
    out["policy"] = out["policy"].fillna("").astype(str)
    out["replace_at"] = out["replace_at"].fillna("").astype(str)
    return out.set_index(cc, drop=False)


def f1_envelope(df: pd.DataFrame, slo: str, q_min: float, *, failure_mode: str = "long_horizon", plan=None,
                variant: Optional[str] = None) -> pd.DataFrame:
    """F1 envelopes (search-v3 §3.12): per (cell, spot class, standby, policy) the envelope point
    is **chosen on the selection reps** (argmin_J with Q ≥ q_min, the c_F rule) and **evaluated
    on the held-out reps** (a min over held-out estimates would be a winner's curse).

    The class members are the cell's planned candidates (``plan``: `coverage.PlanIndex`; else the
    candidates observed at the cell, labelled exploratory) of variant class ``variant``; only
    members complete on the selection reps are eligible, and the chosen member must be complete
    on the held-out reps (matched seeds), else J is undefined. Each point also carries the chosen
    candidate's failure-free J on the **same** held-out reps and seeds (``J_ff_matched``) and the
    premium J / J_ff_matched. All-on-demand (spot class "0") candidates are the separate
    ``all_on_demand`` line: per failure-free cell, the same rule on failure-free rows of the
    spot-free candidates planned in scope at every paired failure cell."""
    from . import coverage as COV

    cc = cand_col(df)
    df = with_spot_free(df)
    n_col = f"n_slo__{slo}"
    out = []
    vmap = COV.variant_mapper(df, plan)

    def keep(c):
        return variant is None or vmap(c) == variant

    def point(members, keys: dict, mode: str, cell: str, ff_cell: Optional[str], extra_problems=()):
        members = sorted(members)
        sel = COV.complete_per_rep(df, mode, cell, members, "selection", slo, plan=plan, ff_cell=ff_cell)
        c, ties, j_sel = COV.select(sel.per_rep, slo, q_min)
        problems = list(extra_problems)
        if len(sel.complete) < len(members):
            problems.append(f"selection covers {len(sel.complete)}/{len(members)} class members")
        desc = candidate_descriptions(df, ties, plan)
        # Owner decision (Dec 5): an exact tie is reported as the whole tied set; held-out values
        # are ranges over its members (each on its own matched held-out reps).
        rec = dict(keys, mode=mode, chosen=";".join(ties) or None, n_tied=len(ties),
                   chosen_members=" | ".join(f"{t}: {desc.get(t, '')}" for t in ties),
                   n_candidates=len(members), n_complete_selection=len(sel.complete),
                   oracle=is_oracle_policy(keys.get("policy_label", "").split("@", 1)[0]),
                   incomplete="; ".join(f"{k}: {v}" for k, v in sorted(sel.incomplete.items())))
        nan = dict(J_sel=math.nan, J=math.nan, J_lo=math.nan, J_hi=math.nan, Q=math.nan, n_heldout=0,
                   J_min=math.nan, J_max=math.nan, J_min_member="", J_max_member="", Q_min=math.nan, Q_max=math.nan,
                   J_ff_matched=math.nan, premium_vs_ff=math.nan, premium_min=math.nan, premium_max=math.nan,
                   heldout_seeds="", range_status="")
        if c is None:
            rec.update(nan, feasible=False, range_status="undefined: no eligible member")
            problems.append("no eligible member meets q_min on selection")
        else:
            rec.update(nan, feasible=True, J_sel=j_sel)
            ho = COV.complete_per_rep(df, mode, cell, ties, "heldout", slo, plan=plan, ff_cell=ff_cell)
            miss = [t for t in ties if t in ho.incomplete]
            keys_ = {t: list(zip(ho.per_rep.loc[t].index, ho.per_rep.loc[t]["rep_seed"].astype(str)))
                     for t in ties if t not in ho.incomplete}
            if miss:
                why = "chosen held-out incomplete (" + "; ".join(f"{t}: {ho.incomplete[t]}" for t in miss) + ")"
                problems.append(why)
                rec["range_status"] = "undefined: " + why
            elif any(k != keys_[ties[0]] for k in keys_.values()):
                problems.append("held-out reps of the tied members differ")
                rec["range_status"] = "undefined: held-out reps of the tied members differ"
            else:
                Js, Qs, prem = {}, {}, {}
                ffh = (COV.complete_per_rep(df, "failure_free", ff_cell, ties, "heldout", slo, plan=plan)
                       if mode != "failure_free" and ff_cell is not None else None)
                for t in ties:
                    h = ho.per_rep.loc[t]
                    Js[t] = ratio_of_sums(h["cost"], h[n_col])
                    Qs[t] = ratio_of_sums(h[n_col], h["n_counted"])
                    if ffh is not None and t not in ffh.incomplete:
                        g = ffh.per_rep.loc[t]
                        if list(zip(g.index, g["rep_seed"].astype(str))) == keys_[t]:
                            jf = ratio_of_sums(g["cost"], g[n_col])
                            prem[t] = (jf, Js[t] / jf if jf > 0 else math.nan)
                undefined = [t for t in ties if not np.isfinite(Js[t])]
                if undefined:
                    why = "undefined held-out J for " + ", ".join(undefined)
                    problems.append(why)
                    rec["range_status"] = "undefined: " + why
                    ev, why = COV.label(plan is not None, problems)
                    out.append(dict(rec, evidence=ev, evidence_reason=why))
                    return
                lo = min(ties, key=lambda t: (Js[t], t))
                hi = max(ties, key=lambda t: (Js[t], t))
                k0 = keys_[ties[0]]
                rec.update(J_min=Js[lo], J_max=Js[hi], J_min_member=lo, J_max_member=hi, Q_min=min(Qs.values()), Q_max=max(Qs.values()),
                           n_heldout=len(k0), heldout_seeds=";".join(f"{r}:{s}" for r, s in k0), range_status="ok")
                if len(prem) == len(ties) and prem:
                    pv = [p for _, p in prem.values()]
                    if all(np.isfinite(p) for p in pv):
                        rec.update(premium_min=min(pv), premium_max=max(pv))
                if len(ties) == 1:
                    h = ho.per_rep.loc[c]
                    est = ratio_ci_delta(h["cost"], h[n_col])
                    rec.update(J=est.value, J_lo=est.lo, J_hi=est.hi, Q=Qs[c])
                    if c in prem:
                        rec.update(J_ff_matched=prem[c][0], premium_vs_ff=prem[c][1])
        ev, why = COV.label(plan is not None, problems)
        rec.update(evidence=ev, evidence_reason=why)
        out.append(rec)

    if plan is not None:
        fcells = sorted(plan.cells)
        fcells = [c for c in fcells if not plan.cells[c].get("first_order_only")]
    else:
        fcells = sorted(df.loc[df["mode"] == failure_mode, "meta_cell"].dropna().unique()) if "mode" in df else []
    ff_of = {}
    universes = {}
    for cell in fcells:
        if plan is not None:
            ffc = plan.ff_cell(cell)
            U = {c for c in plan.universe(cell, df=df) if keep(c)}
        else:
            rows = df[(df["mode"] == failure_mode) & (df["meta_cell"] == cell)]
            ffs = rows["meta_ff_cell"].dropna().unique() if "meta_ff_cell" in rows else []
            ffc = ffs[0] if len(ffs) == 1 else None
            U = {c for c in _observed_universe(df, cell, [ffc] if ffc else [], failure_mode) if keep(c)}
        ff_of[cell] = ffc
        universes[cell] = U
        if not U:
            continue
        ec = envelope_classes(_cand_attr_frame(df, plan, U))
        for (sc, sb, pl), g in ec.groupby(["spot_class", "standby_n", "policy_label"], sort=True):
            if sc == "0":
                continue  # all on-demand: the failure-free all_on_demand line below
            point(g.index, {"cell": cell, "ref_cell": ffc, "spot_class": sc, "standby_n": int(sb), "policy_label": pl},
                  failure_mode, cell, ffc)
    # All-on-demand reference per failure-free cell.
    by_ff: Dict[str, List[str]] = {}
    for cell, ffc in ff_of.items():
        if ffc is not None:
            by_ff.setdefault(ffc, []).append(cell)
    ff_rows = ok_rows(df, "failure_free")
    if plan is None and len(ff_rows):
        for ffc in sorted(set(ff_rows["meta_cell"].dropna())):
            by_ff.setdefault(ffc, [])
    for ffc, cells in sorted(by_ff.items()):
        if plan is not None:
            common = set.intersection(*[universes[c] for c in cells]) if cells else set()
            M = {c for c in common if plan.is_spot_free(c, df)}
        else:
            g = ff_rows[ff_rows["meta_cell"] == ffc]
            M = set(g.loc[spot_free_mask(g), cc]) if len(g) else set()
            M = {c for c in M if keep(c)}
        M -= set(oracle_candidates(df, cc))  # an oracle row never stands in for the fleet
        if not M:
            continue
        point(M, {"cell": ffc, "ref_cell": ffc, "spot_class": "0", "standby_n": 0, "policy_label": "all_on_demand"},
              "failure_free", ffc, None)
    # Break-even ratio per point against the all-on-demand reference of its **own** failure-free
    # cell (review: never another cell's); a range when either side is a tied set; official only
    # when both operands are; undefined without a reference.
    refs = {r["cell"]: r for r in out if r.get("policy_label") == "all_on_demand"}
    for r in out:
        if r.get("policy_label") == "all_on_demand":
            r.update(vs_all_on_demand_min=math.nan, vs_all_on_demand_max=math.nan, vs_all_on_demand_evidence="",
                     vs_all_on_demand_reason="reference row")
            continue
        ref = refs.get(r.get("ref_cell"))
        lo, hi = r.get("J_min", math.nan), r.get("J_max", math.nan)
        if ref is None:
            r.update(vs_all_on_demand_min=math.nan, vs_all_on_demand_max=math.nan, vs_all_on_demand_evidence="exploratory",
                     vs_all_on_demand_reason=f"no all-on-demand reference for failure-free cell {r.get('ref_cell')}")
            continue
        rlo, rhi = ref.get("J_min", math.nan), ref.get("J_max", math.nan)
        ok = all(np.isfinite(x) and x > 0 for x in (rlo, rhi)) and np.isfinite(lo) and np.isfinite(hi)
        why = [w for w, bad in (("point undefined", not (np.isfinite(lo) and np.isfinite(hi))),
                                ("reference undefined", not all(np.isfinite(x) for x in (rlo, rhi)))) if bad]
        both = r.get("evidence") == "official" and ref.get("evidence") == "official"
        r.update(vs_all_on_demand_min=lo / rhi if ok else math.nan, vs_all_on_demand_max=hi / rlo if ok else math.nan,
                 vs_all_on_demand_evidence="official" if ok and both else "exploratory",
                 vs_all_on_demand_reason="; ".join(why + ([] if both else ["an operand is exploratory"])))
    cols = ["cell", "ref_cell", "spot_class", "standby_n", "policy_label", "mode", "chosen", "n_tied", "chosen_members",
            "n_candidates", "n_complete_selection", "oracle", "incomplete", "J_sel", "J", "J_lo", "J_hi", "Q",
            "J_min", "J_max", "J_min_member", "J_max_member", "Q_min", "Q_max", "n_heldout", "J_ff_matched", "premium_vs_ff",
            "premium_min", "premium_max", "vs_all_on_demand_min", "vs_all_on_demand_max", "vs_all_on_demand_evidence",
            "vs_all_on_demand_reason", "heldout_seeds", "range_status", "feasible", "evidence", "evidence_reason"]
    return pd.DataFrame(out, columns=cols)


def flag_headroom_boundary(regret_rows: List[dict], candidates: pd.DataFrame) -> List[dict]:
    """search-v3 §3.5: c_F at its shape's largest evaluated fleet size (headroom label) means
    the grid may have cut off a cheaper-under-evictions larger fleet: flagged "c_F at headroom
    boundary; regret is a lower bound" (the grid is never extended adaptively). Mutates and
    returns ``regret_rows``. No-op for plans without headroom sizing (no ``fleet_n`` column)."""
    if "fleet_n" not in candidates.columns or "unit_key" not in candidates.columns:
        return regret_rows
    c = candidates.set_index("candidate_key")
    top = candidates.groupby("unit_key")["fleet_n"].max()
    for r in regret_rows:
        cf = r.get("c_F")
        flag = bool(cf in c.index and c.loc[cf, "fleet_n"] == top.get(c.loc[cf, "unit_key"]))
        r["cF_at_headroom_boundary"] = flag
        if flag:
            r["notes"] = "; ".join(x for x in (r.get("notes"), "c_F at headroom boundary; regret is a lower bound") if x)
    return regret_rows
