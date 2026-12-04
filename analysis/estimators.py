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
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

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
# rate must be covered by event-conditioned pairs; a larger uncovered share marks J a lower bound.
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
    if "mode" not in df.columns or not (df["mode"] == "long_horizon").any():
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
        for col in ("meta_regime_cycles", "meta_expected_losses", "meta_axes"):
            if col in g.columns:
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
    # (then J omits material event mass: J is reported as a lower bound, finding 6).
    tail_share_uncovered: float = 0.0
    lower_bound: bool = False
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
    ``uncovered_threshold``, J is flagged ``lower_bound`` (each omitted event adds cost and
    removes SLO units, so the omitted terms would raise J).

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
    Rows are labeled ``estimator = first-order`` (arch §6.4). ``flag_uncovered_tail`` (bias
    column) is set when the uncovered share of the cluster rate exceeds ``uncovered_threshold``;
    J is then ``J_bound = "lower_bound"`` (else ``"estimate"``)."""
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
                        "J_bound": "lower_bound" if fo.lower_bound else "estimate",
                        "C": fo.C, "N": fo.N, "T": fo.T, "tail_rate_uncovered": fo.tail_rate_uncovered,
                        "tail_share_uncovered": fo.tail_share_uncovered,
                        "flag_uncovered_tail": fo.lower_bound,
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
    # Candidates excluded from the argmins for a non-ok or missing replication (finding 5).
    incomplete_reps: Dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = {k: getattr(self, k) for k in ("cell", "c_A", "c_F", "p_differ", "q_heldout_cA", "cA_violates_qmin", "n_heldout", "estimator")}
        d.update({f"regret_{k}": v for k, v in self.regret.as_dict().items()})
        d["notes"] = "; ".join(self.notes)
        d["incomplete_reps"] = "; ".join(f"{c}: {r}" for c, r in sorted(self.incomplete_reps.items()))
        return d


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
) -> RegretResult:
    """Regret of the failure-agnostic choice at one environment cell (arch §7.3).

    ``ff_cells``: the failure-free cell(s) c_A is chosen on; default the cell's
    ``meta_ff_cell``. Robustness alternatives pass their baseline's (finding 4).
    Candidates with a non-ok or missing replication in the failure-free cell (for c_A) or in
    this cell (for c_F) are excluded from the argmins and listed in ``incomplete_reps``."""
    cc = cand_col(df)
    fail = ok_rows(df, failure_mode)
    fail = fail[fail["meta_cell"] == cell]
    notes = []
    if ff_cells is None:
        ff_cells = fail["meta_ff_cell"].dropna().unique() if "meta_ff_cell" in fail else []
        if len(ff_cells) != 1:
            notes.append(f"expected one paired failure-free cell, got {list(ff_cells)}")
    ff_cells = list(ff_cells)
    ex_A = incomplete_candidates(df, "failure_free", ff_cells)
    ex_F = incomplete_candidates(df, failure_mode, [cell])
    incomplete = {c: f"failure_free {r}" for c, r in ex_A.items()}
    for c, r in ex_F.items():
        incomplete[c] = "; ".join(x for x in (incomplete.get(c), f"{failure_mode} {r}") if x)
    if incomplete:
        notes.append(f"{len(incomplete)} candidate(s) excluded for incomplete replications")
    # Oracle policies are a reference line, never a selectable candidate.
    orc = oracle_candidates(df, cc)
    if orc:
        notes.append(f"{len(orc)} oracle_* candidate(s) excluded from selection (reference only)")
    ex_A = {**ex_A, **{c: "oracle" for c in orc}}
    ex_F = {**ex_F, **{c: "oracle" for c in orc}}
    ff = ok_rows(df, "failure_free", "selection")
    ff = ff[ff["meta_cell"].isin(ff_cells)]
    ff_pr = _per_rep(ff, slo, cc)
    sel_pr = _per_rep(fail[fail["split"] == "selection"], slo, cc)
    ho_pr = _per_rep(fail[fail["split"] == "heldout"], slo, cc)
    c_A = argmin_J(ff_pr, slo, q_min, exclude=ex_A)
    c_F = argmin_J(sel_pr, slo, q_min, exclude=ex_F)
    nan_est = Estimate(math.nan, math.nan, math.nan, 0, "none")
    if c_A is None or c_F is None:
        notes.append("no candidate satisfies q_min" + (" failure-free" if c_A is None else " at this cell"))
        return RegretResult(cell, c_A, c_F, nan_est, math.nan, math.nan, False, 0, notes=notes,
                            incomplete_reps=incomplete)
    if c_A in ex_F:
        notes.append("c_A has incomplete replications at this cell: regret undefined")
        return RegretResult(cell, c_A, c_F, nan_est, math.nan, math.nan, False, 0, notes=notes,
                            incomplete_reps=incomplete)
    a = ho_pr.loc[c_A] if c_A in ho_pr.index.get_level_values(0) else None
    f = ho_pr.loc[c_F] if c_F in ho_pr.index.get_level_values(0) else None
    if a is None or f is None:
        notes.append("held-out replications missing for c_A or c_F")
        return RegretResult(cell, c_A, c_F, nan_est, math.nan, math.nan, False, 0, notes=notes,
                            incomplete_reps=incomplete)
    reps = sorted(set(a.index) & set(f.index))
    a, f = a.loc[reps], f.loc[reps]
    n_col = f"n_slo__{slo}"
    aC, aN, fC, fN = (x.to_numpy(float) for x in (a["cost"], a[n_col], f["cost"], f[n_col]))

    def stat(i):
        return ratio_of_sums(aC[i], aN[i]) - ratio_of_sums(fC[i], fN[i])

    est = bootstrap(stat, len(reps), resamples=resamples, seed=seed)
    q_a = ratio_of_sums(aN, a["n_counted"].to_numpy(float))
    # P(c_A ≠ c_F): bootstrap the selection replications (paired seeds: same rep indices).
    sel_reps = sorted(set(ff_pr.index.get_level_values(1)) | set(sel_pr.index.get_level_values(1)))
    ca_c, ca_m = _matrix(_drop(ff_pr, ex_A), slo, sel_reps)
    cf_c, cf_m = _matrix(_drop(sel_pr, ex_F), slo, sel_reps)
    rng = np.random.default_rng(seed + 1)
    differ = []
    for _ in range(min(resamples, 1000)):
        draw = rng.integers(0, len(sel_reps), len(sel_reps))
        differ.append(_argmin_matrix(ca_c, ca_m, draw, q_min) != _argmin_matrix(cf_c, cf_m, draw, q_min))
    p_differ = float(np.mean(differ)) if differ else math.nan
    return RegretResult(cell, c_A, c_F, est, p_differ, q_a, bool(q_a < q_min), len(reps), estimator=failure_mode,
                        notes=notes, incomplete_reps=incomplete)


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


def _fo_argmin(parts_by_cand: Mapping[str, tuple], rk_by_cand, reps, js, q_min) -> Optional[str]:
    best, best_j = None, math.inf
    for c in sorted(parts_by_cand):
        C, N, K = _fo_value(parts_by_cand[c], rk_by_cand[c], reps, js)
        if not (np.isfinite(N) and N > 0 and K > 0):
            continue
        if N / K >= q_min and C / N < best_j:
            best, best_j = c, C / N
    return best


def first_order_regret(df: pd.DataFrame, cell: Mapping, r_k_of, slo: str, q_min: float, *,
                       resamples: int = 2000, seed: int = 0) -> RegretResult:
    """Regret of the failure-agnostic choice from first-order estimates (arch §6.4 halves as the
    §7.3 replications; labeled first-order). c_A = argmin J on failure-free selection reps;
    c_F = argmin first-order J on selection reps + selection pairs; regret on the held-out halves.
    The CI resamples held-out failure-free reps and, per k, held-out pair indices jointly for c_A
    and c_F (common random numbers: same rep seeds and t0 draws)."""
    cc = cand_col(df)
    notes = ["first-order (arch §6.4): temporal clustering invisible; flag on the burstiness axis"]
    orc = oracle_candidates(df, cc)
    if orc:
        notes.append(f"{len(orc)} oracle_* candidate(s) excluded from selection (reference only)")
    nan_est = Estimate(math.nan, math.nan, math.nan, 0, "none")
    parts, rks = {"selection": {}, "heldout": {}}, {}
    for split in parts:
        ff = ok_rows(df, "failure_free", split)
        ff = ff[ff["meta_cell"] == cell["ff_cell"]]
        ec = ec_rows_of_cell(ok_rows(df, "event_conditioned", split), cell)
        free = set(ff.loc[spot_free_mask(ff), cc])
        for cand, g in ff.groupby(cc, sort=True):
            if cand in orc:
                continue  # oracle: reference only, never selected
            rk = {} if cand in free else r_k_of(cand, cell)
            if rk is None or (cand not in free and not (ec[cc] == cand).any()):
                continue
            rks[cand] = rk
            parts[split][cand] = _fo_parts(g, ec[ec[cc] == cand], slo)
    ff_sel = ok_rows(df, "failure_free", "selection")
    ff_sel = ff_sel[ff_sel["meta_cell"] == cell["ff_cell"]]
    c_A = argmin_J(_per_rep(ff_sel, slo, cc), slo, q_min, exclude=orc) if len(ff_sel) else None

    def all_idx(pp):
        reps = sorted(set.intersection(*[set(p[0]) for p in pp.values()])) if pp else []
        ks = sorted(set().union(*[set(p[1]) for p in pp.values()])) if pp else []
        # pair indices common to every candidate that has pairs at k (spot-free ones have none)
        js = {k: sorted(set.intersection(*[set(p[1][k]) for p in pp.values() if p[1].get(k)])) for k in ks}
        return reps, js

    s_reps, s_js = all_idx(parts["selection"])
    c_F = _fo_argmin(parts["selection"], rks, s_reps, s_js, q_min)
    if c_A is None or c_F is None:
        notes.append("no candidate satisfies q_min" + (" failure-free" if c_A is None else " at this cell"))
        return RegretResult(cell["key"], c_A, c_F, nan_est, math.nan, math.nan, False, 0, "first-order", notes)
    ho = {c: parts["heldout"][c] for c in {c_A, c_F} if c in parts["heldout"]}
    if len(ho) < len({c_A, c_F}):
        notes.append("held-out halves missing for c_A or c_F")
        return RegretResult(cell["key"], c_A, c_F, nan_est, math.nan, math.nan, False, 0, "first-order", notes)
    h_reps, h_js = all_idx(ho)

    def J(c, reps, js):
        C, N, _ = _fo_value(ho[c], rks[c], reps, js)
        return C / N if N > 0 else math.nan

    value = J(c_A, h_reps, h_js) - J(c_F, h_reps, h_js)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(resamples):
        reps = [h_reps[i] for i in rng.integers(0, len(h_reps), len(h_reps))]
        js = {k: [v[i] for i in rng.integers(0, len(v), len(v))] for k, v in h_js.items() if v}
        boots.append(J(c_A, reps, js) - J(c_F, reps, js))
    b = np.asarray(boots, float)
    b = b[np.isfinite(b)]
    lo, hi = (float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))) if len(b) else (math.nan, math.nan)
    est = Estimate(value, lo, hi, len(h_reps), "stratified-bootstrap")
    Ca, Na, Ka = _fo_value(ho[c_A], rks[c_A], h_reps, h_js)
    q_a = Na / Ka if Ka > 0 else math.nan
    differ = []
    for _ in range(min(resamples, 1000)):
        reps = [s_reps[i] for i in rng.integers(0, len(s_reps), len(s_reps))] if s_reps else []
        js = {k: [v[i] for i in rng.integers(0, len(v), len(v))] for k, v in s_js.items() if v}
        differ.append(c_A != _fo_argmin(parts["selection"], rks, reps, js, q_min))
    p_differ = float(np.mean(differ)) if differ else math.nan
    return RegretResult(cell["key"], c_A, c_F, est, p_differ, q_a, bool(q_a < q_min), len(h_reps), "first-order", notes)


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
                 latency: Sequence[tuple] = (("ttft", 0.99), ("e2e", 0.99))) -> pd.DataFrame:
    """Pooled held-out estimates per candidate: J, Q and latency quantiles of merged histograms."""
    cc = cand_col(df)
    rows = ok_rows(df, mode, split)
    rows = rows[rows["meta_cell"] == cell]
    out = []
    for c, g in rows.groupby(cc, sort=True):
        rec = {cc: c, "J": J_of(g, slo), "Q": Q_of(g, slo), "n_reps": len(g)}
        if "policy" in g.columns:
            rec["policy"] = g["policy"].iloc[0]
        for metric, q in latency:
            merged = H.merge(json.loads(s) for s in g[f"hist_{metric}"])
            rec[f"{metric}_p{int(round(q * 100))}"] = H.quantile(merged, q)
        out.append(rec)
    return pd.DataFrame(out)


def pareto(table: pd.DataFrame, latency_col: str) -> pd.DataFrame:
    """Adds `pareto` (bool) over (J min, latency min, Q max) and `oracle` (bool). Oracle policies
    are reference points only: never on the front and never dominating a candidate."""
    t = table.copy()
    orc = oracle_mask(t).to_numpy(bool)
    t["oracle"] = orc
    on = np.zeros(len(t), bool)
    if (~orc).any():
        on[~orc] = pareto_front(t.loc[~orc, ["J", latency_col, "Q"]].to_numpy(float), ["min", "min", "max"])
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
def _estimable(c_A, c_F, regret_value) -> bool:
    """Both choices exist and the regret is finite (None == None is not an agreement)."""
    return c_A is not None and c_F is not None and regret_value is not None and bool(np.isfinite(regret_value))


def _robustness_insufficient(base: "RegretResult", recs: List[dict]) -> str:
    """Why a headline cell's robustness verdict cannot be given ("" when it can)."""
    if not recs:
        return "no robustness alternatives with failure runs"
    if base.c_A is None or base.c_F is None or not np.isfinite(base.regret.value):
        return "baseline regret not estimable"
    bad = [x["alternative"] for x in recs
           if x["c_A"] is None or x["c_F"] is None or not np.isfinite(x["regret"])]
    if bad:
        return "regret not estimable for: " + ", ".join(map(str, bad))
    return ""


def robustness_table(df: pd.DataFrame, slo: str, q_min: float, *, failure_mode: str = "long_horizon",
                     resamples: int = 1000, seed: int = 0) -> pd.DataFrame:
    """For each headline cell (``meta_headline_cell``), compare the baseline cell with every
    alternative cell (``meta_robustness_alt`` ≠ ""). Robust iff, for every alternative,
    whether c_A = c_F agrees with the baseline and the regret sign agrees; ``robust`` is None and
    ``status = "insufficient"`` (reason in ``note``) when there is no alternative or any regret
    (baseline or alternative) is not estimable. Alternatives have no
    failure-free runs of their own: c_A is chosen on the baseline's failure-free cell (it is
    failure-agnostic, finding 4)."""
    if "meta_headline_cell" not in df.columns:
        return pd.DataFrame()
    rows = []
    fail = ok_rows(df, failure_mode)
    for head, g in fail.groupby("meta_headline_cell", sort=True):
        if not isinstance(head, str) or not head:
            continue
        base = regret(df, head, slo, q_min, failure_mode=failure_mode, resamples=resamples, seed=seed)
        hrows = g[g["meta_cell"] == head]
        base_ff = list(hrows["meta_ff_cell"].dropna().unique()) if "meta_ff_cell" in hrows else []
        alts = sorted(c for c in g["meta_cell"].unique() if c != head)
        base_ok = _estimable(base.c_A, base.c_F, base.regret.value)
        recs = []
        for c in alts:
            r = regret(df, c, slo, q_min, failure_mode=failure_mode, resamples=resamples, seed=seed,
                       ff_cells=base_ff)
            label = g.loc[g["meta_cell"] == c, "meta_robustness_alt"].iloc[0]
            # Agreement is undefined (None) when either side is not estimable.
            if base_ok and _estimable(r.c_A, r.c_F, r.regret.value):
                same_dec = bool((r.c_A == r.c_F) == (base.c_A == base.c_F))
                same_sign = bool(np.sign(r.regret.value) == np.sign(base.regret.value))
            else:
                same_dec = same_sign = None
            recs.append(dict(headline_cell=head, alternative=label, cell=c, c_A=r.c_A, c_F=r.c_F,
                             regret=r.regret.value, regret_lo=r.regret.lo, regret_hi=r.regret.hi,
                             decision_agrees=same_dec, sign_agrees=same_sign))
        # Insufficient (robust = None) without alternatives or when any regret is not estimable:
        # "all agree" over an empty or undefined set is not evidence of robustness.
        why = _robustness_insufficient(base, recs)
        robust = None if why else all(x["decision_agrees"] and x["sign_agrees"] for x in recs)
        status = "insufficient" if why else "ok"
        rows.append(dict(headline_cell=head, alternative="(baseline)", cell=head, c_A=base.c_A, c_F=base.c_F,
                         regret=base.regret.value, regret_lo=base.regret.lo, regret_hi=base.regret.hi,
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


def regret_by_variant(df: pd.DataFrame, cell: str, slo: str, q_min: float, *, failure_mode: str = "long_horizon",
                      resamples: int = 2000, seed: int = 0,
                      sensitivity: Sequence[str] = SENSITIVITY_VARIANTS) -> pd.DataFrame:
    """F2 per variant class (search-v3 §3.12): c_A, c_F, regret and P(c_A ≠ c_F) within each
    variant; a pooled cross-variant row over the headline variants (labeled "assumes FP8
    accuracy equivalence") when there is more than one; sensitivity variants (``fp8``) get their
    own rows with ``table = "sensitivity"`` and are never pooled."""
    cls = variant_classes(df)
    out = []
    names = sorted(set(cls))
    for v in names:
        r = regret(df[cls == v], cell, slo, q_min, failure_mode=failure_mode, resamples=resamples, seed=seed).as_dict()
        r.update(variant=v or "default", table="sensitivity" if v in sensitivity else "headline", label="")
        out.append(r)
    head = [v for v in names if v not in sensitivity]
    if len(head) > 1:
        r = regret(df[cls.isin(head)], cell, slo, q_min, failure_mode=failure_mode, resamples=resamples,
                   seed=seed).as_dict()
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


def f1_envelope(df: pd.DataFrame, slo: str, q_min: float, *, failure_mode: str = "long_horizon") -> pd.DataFrame:
    """F1 envelopes (search-v3 §3.12): per (cell, spot class, standby, policy) the envelope point
    is **chosen on the selection reps** (argmin_J with Q ≥ q_min, the c_F rule) and **evaluated
    on the held-out reps** (a min over held-out estimates would be a winner's curse). The
    all-on-demand line uses the same procedure on the failure-free rows of spot-free candidates
    (one row per failure-free cell, policy_label "all_on_demand")."""
    cc = cand_col(df)
    out = []

    def one(rows: pd.DataFrame, keys: dict, mode: str):
        ex = incomplete_candidates(df, mode, list(rows["meta_cell"].unique()))
        sel = _per_rep(rows[rows["split"] == "selection"], slo, cc)
        c = argmin_J(sel, slo, q_min, exclude=ex) if len(sel) else None
        rec = dict(keys, mode=mode, chosen=c, n_candidates=int(rows[cc].nunique()),
                   oracle=is_oracle_policy(keys.get("policy_label", "").split("@", 1)[0]))
        if c is None:
            rec.update(J_sel=math.nan, J=math.nan, J_lo=math.nan, J_hi=math.nan, Q=math.nan, n_heldout=0,
                       feasible=False)
        else:
            s = rows[(rows[cc] == c) & (rows["split"] == "selection")]
            h = rows[(rows[cc] == c) & (rows["split"] == "heldout")]
            est = ratio_ci_delta(h["cost"], h[f"n_slo__{slo}"]) if len(h) else None
            rec.update(J_sel=J_of(s, slo), J=est.value if est else math.nan, J_lo=est.lo if est else math.nan,
                       J_hi=est.hi if est else math.nan, Q=Q_of(h, slo) if len(h) else math.nan, n_heldout=len(h),
                       feasible=True)
        out.append(rec)

    fail = ok_rows(df, failure_mode)
    if len(fail):
        ec = envelope_classes(fail)
        f2 = fail.assign(spot_class=ec["spot_class"], standby_n=ec["standby_n"], policy_label=ec["policy_label"])
        for (cell, sc, sb, pl), g in f2.groupby(["meta_cell", "spot_class", "standby_n", "policy_label"], sort=True):
            one(g, {"cell": cell, "spot_class": sc, "standby_n": int(sb), "policy_label": pl}, failure_mode)
    ff = ok_rows(df, "failure_free")
    if len(ff):
        ff = ff[spot_free_mask(ff) & ~oracle_mask(ff)]  # an oracle row never stands in for the fleet
        for cell, g in ff.groupby("meta_cell", sort=True):
            one(g, {"cell": cell, "spot_class": "0", "standby_n": 0, "policy_label": "all_on_demand"}, "failure_free")
    return pd.DataFrame(out)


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
