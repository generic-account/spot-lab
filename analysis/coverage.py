"""Plan join for the decision statistics (results audit, Dec 5: blockers 1–4).

Every selection (c_A, c_F, F1 envelope points) and every ranking (Pareto fronts, best-policy
summaries) is made over the **planned** candidate universe of a cell and over **complete**
replications only:

* ``PlanIndex`` reads ``plan.jsonl`` / ``plan.json`` / ``candidates.parquet`` and knows, per
  failure cell, the planned candidate universe (candidates in scope at the cell, spot-free ones
  included: their failure-mode runs are the paired failure-free runs) and, per (mode, cell,
  candidate, split), the planned replications with their saved seeds.
* ``complete_per_rep`` keeps a candidate only if every planned replication has exactly one ok row
  with a finite summary (cost, n_slo, n_counted > 0), the planned seed and the cell's draw identity
  (``env_id`` / ``trace_file``); anything else is an explicit exclusion reason. A candidate is
  never ranked on its surviving replications.
* ``resolve_q_min`` takes the SLO attainment floor from the plan's spec (``[timeouts] q_min``),
  else the plan's ``sizing.json``; an explicit CLI value that differs is recorded as an override.

Without a plan dir the same checks run against the replications observed for the cell (the
union over candidates) and every result is labeled ``exploratory`` ("no plan join").
"""
from __future__ import annotations

import json
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

DEFAULT_Q_MIN = 0.99
OFFICIAL = "official"
EXPLORATORY = "exploratory"
# Two J values within this relative distance are a tie; ties go to the lowest candidate key and
# the tied set is reported (``ties``).
TIE_REL = 1e-9


# ------------------------------------------------------------------------------ q_min
def _spec_candidates(plan_dir: Path, spec: str) -> List[Path]:
    from tools.paths import main_checkout, repo_root

    p = Path(spec)
    if p.is_absolute():
        return [p]
    root = repo_root()
    return [Path.cwd() / p, root / p, main_checkout(root) / p, plan_dir / p, plan_dir.parent / p]


def plan_q_min(plan_dir: Optional[Path]) -> Tuple[Optional[float], str]:
    """(q_min, source) declared by the plan: the spec's ``[timeouts] q_min`` (spec file found and
    its hash equal to plan.json ``spec_hash``), else ``sizing.json`` ``q_min``; (None, why) else."""
    if plan_dir is None:
        return None, "no plan dir"
    plan_dir = Path(plan_dir)
    pj = plan_dir / "plan.json"
    if pj.is_file():
        try:
            doc = json.loads(pj.read_text())
        except (OSError, ValueError):
            doc = {}
        spec, want = doc.get("spec"), doc.get("spec_hash")
        if spec:
            from tools.common.files import sha256_file

            for p in _spec_candidates(plan_dir, spec):
                if p.is_file() and (want is None or sha256_file(p)[:16] == want):
                    t = tomllib.loads(p.read_text())
                    q = (t.get("timeouts") or {}).get("q_min")
                    if q is not None:
                        return float(q), f"spec {p} [timeouts] q_min"
    sz = plan_dir / "sizing.json"
    if sz.is_file():
        try:
            q = json.loads(sz.read_text()).get("q_min")
        except (OSError, ValueError):
            q = None
        if q is not None:
            return float(q), f"{sz} q_min"
    return None, f"no q_min in {plan_dir} (spec not found or hash mismatch, no sizing.json)"


@dataclass
class QMin:
    value: float
    source: str
    plan_value: Optional[float] = None
    override: bool = False

    def as_dict(self) -> dict:
        return {"q_min": self.value, "q_min_source": self.source, "q_min_plan": self.plan_value,
                "q_min_override": self.override}


def resolve_q_min(plan_dir: Optional[Path], explicit: Optional[float]) -> QMin:
    """The plan's q_min unless ``explicit`` is given; an explicit value that differs from the
    plan's (or that is used without a plan value) is recorded as an override."""
    pv, src = plan_q_min(plan_dir)
    if explicit is not None:
        ov = pv is None or not math.isclose(float(explicit), pv, rel_tol=0, abs_tol=1e-12)
        return QMin(float(explicit), "explicit --q-min" + (f" (plan: {pv:g})" if pv is not None else f" ({src})"),
                    pv, bool(ov and pv is not None))
    if pv is not None:
        return QMin(pv, src, pv, False)
    return QMin(DEFAULT_Q_MIN, f"default {DEFAULT_Q_MIN:g} ({src})", None, False)


# ------------------------------------------------------------------------------ plan index
def _spot_free_from_candidates(c: pd.DataFrame) -> pd.Series:
    free = pd.Series(True, index=c.index)
    seen = pd.Series(False, index=c.index)
    for r in ("aggregated", "prefill", "decode"):
        si, sf = f"{r}_spot_instances", f"{r}_spot_fraction"
        col = si if si in c.columns else (sf if sf in c.columns else None)
        if col is None:
            continue
        has = c[col].notna()
        seen |= has
        sb = c[f"{r}_standby"].fillna(0) if f"{r}_standby" in c.columns else 0
        mk = c[f"{r}_standby_market"].fillna("spot") if f"{r}_standby_market" in c.columns else "spot"
        hit = (c[col].fillna(0) > 0) | ((sb > 0) & (mk != "on_demand"))
        free &= ~(has & hit)
    return free & seen


@dataclass
class PlanIndex:
    plan_dir: Path
    planned: pd.DataFrame  # mode, cell, cand, split, rep, rep_seed, planner_key
    cells: Dict[str, dict]  # failure cell key -> {ff_cell, headline, alt, hazard, first_order_only}
    scope: Dict[str, str] = field(default_factory=dict)
    variant: Dict[str, str] = field(default_factory=dict)
    spot_free: Set[str] = field(default_factory=set)
    attrs: Optional[pd.DataFrame] = None  # candidates.parquet (indexed by candidate_key)

    @classmethod
    def load(cls, plan_dir) -> Optional["PlanIndex"]:
        if plan_dir is None:
            return None
        plan_dir = Path(plan_dir)
        if not (plan_dir / "plan.jsonl").is_file():
            return None
        rows = []
        lh_head: Dict[str, bool] = {}
        for line in (plan_dir / "plan.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            m = d.get("meta") or {}
            mode = m.get("mode") or d.get("mode")
            if m.get("stage") == "sizing" or mode not in ("failure_free", "long_horizon"):
                continue
            base = {"mode": mode, "cell": m.get("cell"), "split": m.get("split") or d.get("split"),
                    "rep": int(m.get("rep", d.get("rep"))), "rep_seed": str(m.get("rep_seed", "")),
                    "planner_key": d["planner_key"], "status": d.get("status", "planned")}
            rows.append(dict(base, cand=m.get("candidate_key")))
            if mode == "failure_free":
                for s in m.get("ff_siblings") or []:
                    rows.append(dict(base, cand=s["candidate_key"],
                                     planner_key=f"{d['planner_key']}+rebill:{s['candidate_key']}"))
            else:
                lh_head[m.get("cell")] = lh_head.get(m.get("cell"), False) or bool(m.get("headline_cell"))
        planned = pd.DataFrame(rows, columns=["mode", "cell", "split", "rep", "rep_seed", "planner_key", "status", "cand"])
        planned = planned[~planned["status"].astype(str).str.startswith("unsupported")]
        cells = {}
        pj = plan_dir / "plan.json"
        doc = json.loads(pj.read_text()) if pj.is_file() else {}
        for c in doc.get("cells") or []:
            cells[c["key"]] = {"ff_cell": c.get("ff_cell"), "alt": c.get("alt") or "",
                               "headline": bool(c.get("headline")) or lh_head.get(c["key"], False) or bool(c.get("alt")),
                               "hazard": c.get("h_per_instance_day"), "first_order_only": bool(c.get("first_order_only"))}
        out = cls(plan_dir, planned.reset_index(drop=True), cells)
        cp = plan_dir / "candidates.parquet"
        if cp.is_file():
            c = pd.read_parquet(cp)
            if "candidate_key" in c.columns:
                c = c.drop_duplicates("candidate_key").set_index("candidate_key", drop=False)
                out.attrs = c
                out.scope = (c["scope"].fillna("all").astype(str).to_dict() if "scope" in c.columns else {})
                out.variant = (c["variant"].fillna("").astype(str).to_dict() if "variant" in c.columns else {})
                out.spot_free = set(c.index[_spot_free_from_candidates(c)])
        return out

    # ---------------------------------------------------------------- queries
    def ff_cell(self, cell: str) -> Optional[str]:
        return (self.cells.get(cell) or {}).get("ff_cell")

    def failure_cells(self) -> List[str]:
        return sorted(k for k, v in self.cells.items() if not v.get("first_order_only"))

    def in_scope(self, cand: str, cell: str) -> bool:
        return self.scope.get(cand, "all") != "headline" or bool((self.cells.get(cell) or {}).get("headline"))

    def _planned_cands(self, mode: str, cell: Optional[str]) -> Set[str]:
        p = self.planned
        return set(p.loc[(p["mode"] == mode) & (p["cell"] == cell), "cand"].dropna())

    def is_spot_free(self, cand: str, df: Optional[pd.DataFrame] = None) -> bool:
        if self.attrs is not None:
            return cand in self.spot_free
        if df is not None:
            from .estimators import cand_col, spot_free_mask

            rows = df[df[cand_col(df)] == cand]
            return bool(len(rows)) and bool(spot_free_mask(rows.iloc[:1]).iloc[0])
        return False

    def universe(self, cell: str, variant_of=None, variant: Optional[str] = None,
                 df: Optional[pd.DataFrame] = None) -> Set[str]:
        """Planned candidates of failure cell ``cell``: in scope there (``scope = headline`` only at
        headline / robustness cells) and planned either as failure-mode runs at the cell or, if
        spot-free, as failure-free runs of the paired failure-free cell. ``variant_of(cand)``
        maps a candidate to its ledger variant class (only ``variant`` kept when given)."""
        ffc = self.ff_cell(cell)
        lh = self._planned_cands("long_horizon", cell)
        ff = {c for c in self._planned_cands("failure_free", ffc) if c not in lh and self.is_spot_free(c, df)}
        u = {c for c in lh | ff if self.in_scope(c, cell)}
        if variant is not None and variant_of is not None:
            u = {c for c in u if variant_of(c) == variant}
        return u

    def planned_reps(self, mode: str, cell: str, cand: str, split: str) -> Dict[int, str]:
        """{rep: saved seed} planned for (mode, cell, cand, split). A spot-free candidate's
        long-horizon replications are its paired failure-free cell's."""
        p = self.planned
        m = (p["mode"] == mode) & (p["cell"] == cell) & (p["cand"] == cand) & (p["split"] == split)
        if mode == "long_horizon" and not m.any():
            ffc = self.ff_cell(cell)
            m = (p["mode"] == "failure_free") & (p["cell"] == ffc) & (p["cand"] == cand) & (p["split"] == split)
        g = p[m]
        return {int(r): str(s) for r, s in zip(g["rep"], g["rep_seed"])}


def variant_mapper(df: pd.DataFrame, plan: Optional[PlanIndex]):
    """cand -> ledger variant class ("" = the model's default variant). The plan's candidate
    variants (e.g. 'bf16') are mapped to the ledger's spelling via candidates present in both."""
    from .estimators import cand_col, variant_classes

    led = {}
    if len(df):
        cc = cand_col(df)
        led = dict(zip(df[cc], variant_classes(df)))
    trans: Dict[str, str] = {}
    if plan is not None:
        for c, pv in plan.variant.items():
            if c in led:
                trans.setdefault(pv, led[c])

    def f(c: str) -> str:
        if c in led:
            return led[c]
        if plan is not None and c in plan.variant:
            pv = plan.variant[c]
            return trans.get(pv, pv)
        return ""

    return f


# ------------------------------------------------------------------------------ completeness
@dataclass
class Coverage:
    """Complete per-replication sums of a candidate set on one (mode, cell, split)."""
    per_rep: pd.DataFrame  # index (cand, rep): cost, n_slo__<slo>, n_counted, rep_seed
    incomplete: Dict[str, str]
    planned: Dict[str, Dict[int, str]]
    source: str  # "plan" | "observed (no plan join)"

    @property
    def complete(self) -> List[str]:
        return sorted(set(self.per_rep.index.get_level_values(0))) if len(self.per_rep) else []


def _finite(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _modal(s: pd.Series):
    s = s.dropna().astype(str)
    s = s[~s.isin(["", "nan", "None"])]
    return s.mode().iloc[0] if len(s) else None


def complete_per_rep(df: pd.DataFrame, mode: str, cell: str, cands: Iterable[str], split: str, slo: str,
                     plan: Optional[PlanIndex] = None, ff_cell: Optional[str] = None) -> Coverage:
    """Per-(candidate, rep) sums for the candidates of ``cands`` whose planned replications on
    (``mode``, ``cell``, ``split``) are all present exactly once, ok, finite, with the planned
    seed and the cell's draw identity; the others are in ``incomplete`` with the reason.

    ``mode = long_horizon``: a spot-free candidate's rows are the substituted failure-free rows
    (``estimators.with_spot_free``) or, if absent, its failure-free rows of ``ff_cell``.
    """
    from .estimators import cand_col, spot_free_mask

    cc = cand_col(df)
    n_col = f"n_slo__{slo}"
    cands = sorted(set(cands))
    if not len(df):
        return Coverage(pd.DataFrame(columns=["cost", n_col, "n_counted", "rep_seed"]),
                        {c: "no ledger rows" for c in cands}, {}, "plan" if plan else "observed (no plan join)")
    if ff_cell is None and plan is not None and mode == "long_horizon":
        ff_cell = plan.ff_cell(cell)
    base = df[(df["mode"] == mode) & (df["meta_cell"] == cell) & (df["split"] == split)]
    sub = pd.Series(False, index=df.index)
    if "spot_free_substitute" in df.columns:
        sub = df["spot_free_substitute"].fillna(False).astype(bool)
    native = base[~sub.reindex(base.index, fill_value=False)]
    # Draw identity of each rep in this (mode, cell, split): the modal env_id / trace_file of
    # native (non-substituted) rows.
    ident = {}
    for col in ("env_id", "trace_file"):
        if col in native.columns:
            ident[col] = native.groupby("rep")[col].agg(_modal).to_dict()
    obs_seed = native.groupby("rep")["rep_seed"].agg(_modal).to_dict() if "rep_seed" in native.columns else {}
    if plan is None:
        # Observed replications for the cell: the union over candidates (all statuses).
        reps = sorted(int(r) for r in base["rep"].dropna().unique())
        planned = {c: {r: obs_seed.get(r) for r in reps} for c in cands}
    else:
        planned = {c: plan.planned_reps(mode, cell, c, split) for c in cands}
    out, bad = [], {}
    for c in cands:
        want = planned.get(c) or {}
        if not want:
            bad[c] = "not planned on this cell/split"
            continue
        g = base[base[cc] == c]
        if not len(g) and mode == "long_horizon" and ff_cell is not None:
            # Only a spot-free candidate's failure-free runs stand in for its failure-mode runs;
            # a spot candidate without failure-mode rows is simply missing them.
            alt = df[(df["mode"] == "failure_free") & (df["meta_cell"] == ff_cell) & (df["split"] == split) & (df[cc] == c)]
            if len(alt) and (plan.is_spot_free(c, df) if plan is not None and plan.attrs is not None
                             else bool(spot_free_mask(alt).all())):
                g = alt.assign(spot_free_substitute=True)
        reasons, recs = [], []
        for r, seed in sorted(want.items()):
            rr = g[g["rep"] == r]
            okr = rr[rr["status"].astype(str) == "ok"]
            if not len(rr):
                reasons.append(f"rep {r}: missing")
                continue
            if len(okr) != len(rr):
                reasons.append(f"rep {r}: {','.join(sorted(set(rr['status'].astype(str)) - {'ok'}))}")
                continue
            if len(okr) > 1:
                reasons.append(f"rep {r}: {len(okr)} rows")
                continue
            x = okr.iloc[0]
            if not (_finite(x["cost"]) and _finite(x[n_col]) and _finite(x["n_counted"]) and float(x["n_counted"]) > 0):
                reasons.append(f"rep {r}: non-finite summary")
                continue
            got = str(x.get("rep_seed")) if "rep_seed" in x.index and pd.notna(x.get("rep_seed")) else None
            if seed not in (None, "", "None") and got not in (None, "", "None") and got != str(seed):
                reasons.append(f"rep {r}: seed {got} != planned {seed}")
                continue
            is_sub = bool(x.get("spot_free_substitute")) if "spot_free_substitute" in x.index else False
            mism = [col for col, by in ident.items()
                    if not (is_sub and col == "env_id") and by.get(r) is not None and col in x.index
                    and pd.notna(x[col]) and str(x[col]) not in ("", "nan", "None") and str(x[col]) != by[r]]
            if mism:
                reasons.append(f"rep {r}: draw identity mismatch ({','.join(mism)})")
                continue
            recs.append({cc: c, "rep": int(r), "cost": float(x["cost"]), n_col: float(x[n_col]),
                         "n_counted": float(x["n_counted"]), "rep_seed": got if got is not None else seed})
        if reasons:
            bad[c] = "; ".join(reasons)
        else:
            out.extend(recs)
    pr = pd.DataFrame(out, columns=[cc, "rep", "cost", n_col, "n_counted", "rep_seed"]).set_index([cc, "rep"]).sort_index()
    return Coverage(pr, bad, planned, "plan" if plan is not None else "observed (no plan join)")


def select(per_rep: pd.DataFrame, slo: str, q_min: float, exclude: Iterable[str] = ()) -> Tuple[Optional[str], List[str], float]:
    """(argmin_c J(c) s.t. Q(c) ≥ q_min, tied candidates, J). J = Σ cost / Σ n_slo over the
    candidate's (complete) replications. Ties (|J − J*| ≤ 1e-9·J*) go to the lowest key."""
    exclude = set(exclude)
    n_col = f"n_slo__{slo}"
    vals = []
    if len(per_rep):
        for c, g in per_rep.groupby(level=0, sort=True):
            if c in exclude:
                continue
            n, k = float(g[n_col].sum()), float(g["n_counted"].sum())
            if k <= 0 or n <= 0:
                continue
            if n / k >= q_min:
                vals.append((float(g["cost"].sum()) / n, c))
    if not vals:
        return None, [], math.nan
    jmin = min(v for v, _ in vals)
    ties = sorted(c for v, c in vals if v <= jmin + TIE_REL * abs(jmin))
    return ties[0], ties, jmin


def ratio(per_rep: pd.DataFrame, cand: str, num: str, den: str, reps: Optional[Sequence[int]] = None) -> float:
    g = per_rep.loc[cand]
    if reps is not None:
        g = g.loc[list(reps)]
    d = float(g[den].sum())
    return float(g[num].sum()) / d if d > 0 else math.nan


def label(plan_present: bool, problems: Sequence[str]) -> Tuple[str, str]:
    """(evidence, reason): ``official`` only with a plan join and no coverage problem."""
    why = ([] if plan_present else ["no plan join"]) + [p for p in problems if p]
    return (OFFICIAL, "") if not why else (EXPLORATORY, "; ".join(why))
