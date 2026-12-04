"""Decision rules of the availability pilot (docs/design/availability.md §6.3–6.4, rev. 7).

Input: the planned grid of `analysis.avail_grid` (one row per planned unit with run state and
ledger values). Output: a JSON-serializable result (`analyze`) that `analysis.avail_report`
renders. Everything is pre-declared:

* **Selector outcomes** (selection reps): ``incomplete`` / ``none`` / ``chosen(c)``; eligibility
  per §6.3 (unsupported removed; a ``completed_infeasible`` selection run makes the candidate
  ineligible; only an eligible candidate's ``missing`` run makes the selector incomplete).
  Selection feasibility is the point estimate Q ≥ 0.95 with ΣN > 0 (as `estimators.argmin_J`);
  ties break by candidate key order.
* **Arm outcomes** (held-out reps), in precedence order: ``missing`` → ``heldout_infeasible``
  (rule 2, completed-infeasible) → ``zero_units`` → ``heldout_infeasible`` (rule 4) →
  ``feasible`` → ``feasibility_unresolved``. ``unsupported`` is reported for an arm whose units
  are all unsupported (it cannot fire anything).
* **P1, P2** (paired log-cost contrasts, 90% delta-t), **F-Q**, **F-B**, two-tier materiality,
  the v4 trigger OR, the decision-change claim, the extension rule, the event-stream identity
  check, the early/late sub-window diagnostic, spot-degraded marks and sub-window residuals.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .stats import Estimate, contrast_log_ratio_ci, paired_diff_ci, ratio_ci_delta

Q_MIN = 0.95
LEVEL = 0.90
M_TIER = math.log(1.05)
ARM_CLASSES = ("missing", "heldout_infeasible", "zero_units", "feasible", "feasibility_unresolved", "unsupported")
FB_CLASSES = ("cheaper", "costlier", "infeasible", "unresolved")
FB_RESOLVED = ("cheaper", "costlier", "infeasible")
FB_ORDER = {"cheaper": 0, "costlier": 1, "infeasible": 2}
TIER_MATERIAL = "material"
TIER_NONZERO = "nonzero, estimated ≥ 5%"
TIER_NONE = "not material"
FINITE_HORIZON_LABEL = "finite-horizon pilot"
HORIZON_SENSITIVE = "horizon-sensitive"


class EventStreamMismatch(RuntimeError):
    """Two runs that share the eviction process and cutoff consumed different pool events."""


class SelectionMismatch(RuntimeError):
    """A frozen selection (extension) differs from the selection the data now give."""


class RepMismatch(ValueError):
    """Arms of a paired contrast have different held-out rep sets (the rule is incomplete)."""


@dataclass
class Config:
    gate_h: float = 10.0
    base: str = "V0"
    alt: str = "V1"
    secondary: Tuple[str, ...] = ("V0.5", "V2")
    fb_hs: Tuple[float, ...] = (3.0, 10.0, 30.0)
    fleet_classes: Tuple[str, ...] = ("full_spot", "on_demand_base", "spot_fraction_0.5")
    od_class: str = "on_demand"
    q_min: float = Q_MIN
    level: float = LEVEL
    m: float = M_TIER
    degraded_frac: float = 0.9
    slo: str = "interactive"
    # Off by default: an ok long-horizon run without an event-stream digest raises. On: such runs
    # are listed as unchecked (legacy runs without `[outputs] event_digest`).
    allow_unchecked_digests: bool = False


# ------------------------------------------------------------------------------ helpers
def est_dict(e: Optional[Estimate]) -> Optional[dict]:
    if e is None:
        return None
    return {"value": e.value, "lo": e.lo, "hi": e.hi, "n": e.n}


def tier(e: Optional[Estimate], m: float = M_TIER) -> str:
    """§6.3 two-tier wording: "material" when the 90% CI lies beyond ±m; "nonzero, estimated
    ≥ 5%" when |point| ≥ m and the CI excludes 0; otherwise "not material"; an undefined
    interval is "undefined (n = k)" and never fires."""
    if e is None or not math.isfinite(e.value) or not (math.isfinite(e.lo) and math.isfinite(e.hi)):
        return f"undefined (n = {e.n if e is not None else 0})"
    if e.lo > m or e.hi < -m:
        return TIER_MATERIAL
    if abs(e.value) >= m and (e.lo > 0 or e.hi < 0):
        return TIER_NONZERO
    return TIER_NONE


def tier_fires(t: str) -> bool:
    return t in (TIER_MATERIAL, TIER_NONZERO)


def halfwidth(e: Optional[Estimate]) -> float:
    if e is None or not (math.isfinite(e.lo) and math.isfinite(e.hi)):
        return math.nan
    return 0.5 * (e.hi - e.lo)


def _h_eq(a, b) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)
    except (TypeError, ValueError):
        return a == b


# ------------------------------------------------------------------------------ arms
@dataclass
class Arm:
    candidate: str
    variant: str
    h: object
    cls: str
    reason: str = ""
    reps: List[int] = field(default_factory=list)
    data: Dict[int, dict] = field(default_factory=dict)  # rep -> unit row (ok units)
    Q: Optional[Estimate] = None
    J: float = math.nan
    slo: str = "interactive"

    def arrays(self, reps: Sequence[int], half: Optional[int] = None):
        C, N, M = [], [], []
        for r in reps:
            u = self.data[r]
            if half is None:
                C.append(u["C"]), N.append(u["N"]), M.append(u["M"])
            else:
                it = u["subwindows"][half]
                C.append(float(it["cost"])), N.append(float(it["n_slo"][self.slo])), M.append(float(it["n_counted"]))
        return np.asarray(C, float), np.asarray(N, float), np.asarray(M, float)

    def as_dict(self) -> dict:
        return {"candidate": self.candidate, "variant": self.variant, "h": self.h, "class": self.cls,
                "reason": self.reason, "reps": list(self.reps), "Q": est_dict(self.Q), "J": self.J}


def _check_finite(what: str, *arrays) -> None:
    """ok units must carry finite C, N, M: a NaN (stale or partial ledger row) raises rather than
    being dropped from a sum."""
    for a in arrays:
        if not np.all(np.isfinite(np.asarray(a, float))):
            raise ValueError(f"{what}: non-finite C/N/M in an ok unit (stale or partial ledger row)")


def classify_values(N: np.ndarray, M: np.ndarray, C: Optional[np.ndarray], q_min: float, level: float):
    """Arm rules 3–6 on pooled values: (class, reason, Q estimate, J)."""
    sM, sN = float(np.sum(M)), float(np.sum(N))
    if sM == 0:
        return "zero_units", "ΣM = 0 (Q undefined)", None, math.nan
    q = ratio_ci_delta(N, M, level=level)
    J = (float(np.sum(C)) / sN if sN > 0 else math.inf) if C is not None else math.nan
    if sN == 0:
        return "heldout_infeasible", "ΣN = 0 (J = ∞)", q, math.inf
    if math.isfinite(q.hi) and q.hi < q_min:
        return "heldout_infeasible", f"Q 90% upper {q.hi:.4f} < {q_min}", q, J
    if math.isfinite(q.lo) and q.lo >= q_min and (C is None or math.isfinite(J)):
        return "feasible", "", q, J
    return "feasibility_unresolved", ("undefined interval (n = %d)" % q.n) if not math.isfinite(q.lo) \
        else f"Q 90% CI [{q.lo:.4f}, {q.hi:.4f}] spans {q_min}", q, J


def classify_arm(units: pd.DataFrame, gating: pd.DataFrame, candidate: str, variant: str, h,
                 q_min: float = Q_MIN, level: float = LEVEL, reps: Optional[Sequence[int]] = None,
                 slo: str = "interactive") -> Arm:
    """§6.3 arm outcome of the planned held-out units of one (candidate, variant[, h]).
    ``gating``: the failure-free units that gate it (rule 2). ``reps`` restricts to a rep subset
    (the F-B comparator on the arm's reps); a requested rep that is not planned makes the arm
    ``missing`` (fail closed). An arm with any unsupported held-out unit is ``unsupported`` as a
    whole (its other reps are never pooled alone)."""
    u = units[units["split"] == "heldout"]
    arm = Arm(candidate, variant, h, "missing", slo=slo)
    if reps is not None:
        want = {int(r) for r in reps}
        absent = sorted(want - {int(r) for r in u["rep"]})
        if absent:
            arm.reps = sorted(want)
            arm.reason = f"requested held-out reps not planned: {absent}"
            return arm
        u = u[u["rep"].isin(list(want))]
    sup = u[u["state"] != "unsupported"]
    if len(sup) < len(u):
        arm.cls = "unsupported"
        arm.reason = ("every planned held-out run is unsupported" if not len(sup) else
                      "unsupported held-out runs: " + ", ".join(sorted(u.loc[u["state"] == "unsupported", "key"])))
        return arm
    if not len(sup):
        arm.reason = "no planned held-out run"
        return arm
    if sup["rep"].duplicated().any():
        raise ValueError(f"arm ({candidate}, {variant}, h={h}): several held-out units per rep "
                         f"({sorted(sup['key'])})")
    arm.reps = sorted(int(r) for r in sup["rep"])
    if (sup["state"] == "missing").any():  # rule 1
        arm.reason = "missing: " + ", ".join(sorted(sup.loc[sup["state"] == "missing", "key"]))
        return arm
    g_bad = gating[gating["state"] == "completed_infeasible"] if gating is not None and len(gating) else gating
    if (sup["state"] == "completed_infeasible").any() or (g_bad is not None and len(g_bad)):  # rule 2
        arm.cls = "heldout_infeasible"
        keys = sorted(sup.loc[sup["state"] == "completed_infeasible", "key"])
        if g_bad is not None and len(g_bad):
            keys += [f"gate {k}" for k in sorted(g_bad["key"])]
        arm.reason = "completed_infeasible: " + ", ".join(keys)
        return arm
    arm.data = {int(r["rep"]): r for _, r in sup.iterrows()}
    C, N, M = arm.arrays(arm.reps)
    _check_finite(f"arm ({candidate}, {variant}, h={h})", C, N, M)
    arm.cls, arm.reason, arm.Q, arm.J = classify_values(N, M, C, q_min, level)
    return arm


# ------------------------------------------------------------------------------ selectors
@dataclass
class Selector:
    name: str
    status: str  # incomplete | none | chosen
    chosen: Optional[str] = None
    universe: List[str] = field(default_factory=list)
    eligible: List[str] = field(default_factory=list)
    ineligible: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    removed: List[str] = field(default_factory=list)
    table: Dict[str, dict] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"name": self.name, "status": self.status, "chosen": self.chosen, "universe": self.universe,
                "eligible": self.eligible, "ineligible": self.ineligible, "missing": self.missing,
                "removed": self.removed, "table": self.table}

    def outcome(self) -> Tuple[str, Optional[str]]:
        return self.status, self.chosen


def select(name: str, scope: pd.DataFrame, removed: Sequence[str], universe: Optional[Sequence[str]],
           q_min: float = Q_MIN) -> Selector:
    """§6.3 selector over ``scope`` (planned units of one mode / variant / cell, all splits).
    ``removed``: candidates with an unsupported unit in the scope's (cell, mode), the same for
    every variant. ``universe``: the candidates the selector ranges over (None: all in scope). A
    universe candidate with no selection unit in scope (plan or variant absent) is ``missing``,
    so the selector is incomplete; an empty universe is incomplete too (fail closed)."""
    cands = sorted(set(scope["candidate"]) if universe is None else set(universe))
    sel = Selector(name, "incomplete", universe=cands, removed=sorted(set(cands) & set(removed)))
    if not cands:
        sel.missing = ["<empty universe>"]
        return sel
    for c in cands:
        if c in removed:
            continue
        u = scope[(scope["candidate"] == c) & (scope["split"] == "selection")]
        if (u["state"] == "completed_infeasible").any():
            sel.ineligible.append(c)
            continue
        sel.eligible.append(c)
        if not len(u) or (u["state"] != "ok").any():
            sel.missing.append(c)
            continue
        _check_finite(f"selector {name}, candidate {c}", u["C"], u["N"], u["M"])
        C, N, M = (float(u[x].sum(skipna=False)) for x in ("C", "N", "M"))
        J = C / N if N > 0 else math.inf
        Q = N / M if M > 0 else math.nan
        sel.table[c] = {"J": J, "Q": Q, "n": int(len(u)),
                        "feasible": bool(M > 0 and N > 0 and Q >= q_min and math.isfinite(J))}
    if sel.missing:
        sel.table = {}
        return sel
    feas = sorted((t["J"], c) for c, t in sel.table.items() if t["feasible"])
    if not feas:
        sel.status = "none"
        return sel
    best = min(j for j, _ in feas)
    sel.status, sel.chosen = "chosen", sorted(c for j, c in feas if j == best)[0]
    return sel


# ------------------------------------------------------------------------------ the analysis
class _Ctx:
    def __init__(self, grid: pd.DataFrame, cfg: Config):
        self.g = grid
        self.cfg = cfg
        self.lh = grid[grid["mode"] == "long_horizon"]
        self.ff = grid[grid["mode"] == "failure_free"]
        self.arms: Dict[tuple, Arm] = {}
        self.selectors: Dict[str, Selector] = {}

    def lh_at(self, h) -> pd.DataFrame:
        return self.lh[[_h_eq(x, h) for x in self.lh["h"]]]

    def ff_cell(self, h) -> Optional[str]:
        cells = sorted(set(self.lh_at(h)["ff_cell"].dropna()))
        if len(cells) > 1:
            raise ValueError(f"hazard cell h={h}: long-horizon units reference several failure-free cells {cells}")
        return cells[0] if cells else None

    def ff_at(self, h) -> pd.DataFrame:
        fc = self.ff_cell(h)
        return self.ff[self.ff["cell"] == fc] if fc is not None else self.ff.iloc[0:0]

    def removed(self, scope: pd.DataFrame) -> List[str]:
        return sorted(set(scope.loc[scope["state"] == "unsupported", "candidate"]))

    def gate_candidates(self, h) -> List[str]:
        """Candidates planned under the base or the alt variant at h (the union: a candidate
        planned under one only is missing under the other, never dropped)."""
        lh = self.lh_at(h)
        return sorted(set(lh.loc[lh["variant"].isin([self.cfg.base, self.cfg.alt]), "candidate"]))

    def removed_at(self, h, extra: Sequence[str] = ()) -> List[str]:
        """Candidates removed at h: an unsupported failure-free unit of the gating cell or an
        unsupported long-horizon unit of a primary variant (base, alt) at h. The same removal
        applies to every primary selector (c_A, c_F,V0, c_F,V1, c_σ,k), so c_A never picks a
        candidate whose primary held-out arms cannot be run. Secondary variants (V½, V2, 1-S,
        1-Br) are reported, never triggering (§6.3): they never remove a candidate from a primary
        selector. A secondary selector (``extra`` = its own variant) removes the primary set plus
        its own variant's unsupported candidates only."""
        at = self.lh_at(h)
        variants = {self.cfg.base, self.cfg.alt} | set(extra)
        return sorted(set(self.removed(self.ff_at(h))) | set(self.removed(at[at["variant"].isin(variants)])))

    def selector(self, name: str, mode: str, variant: Optional[str], h, universe, *, ff_only_removal=False) -> Selector:
        if name in self.selectors:
            return self.selectors[name]
        if mode == "failure_free":
            scope = self.ff_at(h)
            rm = self.removed(scope) if ff_only_removal else self.removed_at(h)
        else:
            primary = variant in (self.cfg.base, self.cfg.alt)
            rm = self.removed_at(h, () if primary else (variant,))
            at = self.lh_at(h)
            scope = at[at["variant"] == variant]
        s = select(name, scope, rm, universe, self.cfg.q_min)
        self.selectors[name] = s
        return s

    def arm(self, c: str, variant: str, h, reps: Optional[Sequence[int]] = None) -> Arm:
        key = (c, variant, float(h) if isinstance(h, (int, float)) else h, tuple(reps) if reps is not None else None)
        if key in self.arms:
            return self.arms[key]
        if variant == "ff":
            units = self.ff_at(h)
            units = units[units["candidate"] == c]
            gating = units.iloc[0:0]
        else:
            lh = self.lh_at(h)
            units = lh[(lh["candidate"] == c) & (lh["variant"] == variant)]
            ffu = self.ff_at(h)
            gating = ffu[ffu["candidate"] == c]
        a = classify_arm(units, gating, c, variant, h, self.cfg.q_min, self.cfg.level, reps, self.cfg.slo)
        self.arms[key] = a
        return a


def sel_name(kind: str, h, variant: Optional[str] = None, cls: Optional[str] = None) -> str:
    parts = [kind] + ([cls] if cls else []) + ([variant] if variant else [])
    return f"{'/'.join(parts)}@h={float(h):g}" if isinstance(h, (int, float)) else f"{'/'.join(parts)}@h={h}"


def contrast(signed: Sequence[Tuple[int, Arm]], level: float, half: Optional[int] = None) -> Tuple[Estimate, List[int], str]:
    """Paired contrast Σ s ln J over the arms' held-out reps. Every arm must have the same rep
    set (true on a complete planned grid); a difference raises `RepMismatch` and the caller marks
    the rule incomplete (no silent intersection)."""
    sets = [set(a.reps) for _, a in signed]
    if any(s != sets[0] for s in sets):
        raise RepMismatch("arms' held-out reps differ: " + "; ".join(
            f"({a.candidate}, {a.variant}) {sorted(a.reps)}" for _, a in signed))
    reps = sorted(sets[0])
    note = ""
    arms = []
    for s, a in signed:
        C, N, _ = a.arrays(reps, half)
        arms.append((s, C, N))
    return contrast_log_ratio_ci(arms, level), reps, note


def _rule(status: str, **kw) -> dict:
    d = {"status": status, "fired": False}
    d.update(kw)
    return d


def _incomplete(sels: Sequence[Selector], arms: Sequence[Arm]) -> bool:
    return any(s.status == "incomplete" for s in sels) or any(a.cls == "missing" for a in arms)


def evaluate_p1(x: _Ctx, alt: str, secondary: bool = False) -> dict:
    cfg = x.cfg
    h = cfg.gate_h
    s0 = x.selector(sel_name("c_F", h, cfg.base), "long_horizon", cfg.base, h, x.gate_candidates(h))
    s1 = x.selector(sel_name("c_F", h, alt), "long_horizon", alt, h, x.gate_candidates(h))
    base = {"selectors": {cfg.base: s0.outcome(), alt: s1.outcome()}, "secondary": secondary}
    if s0.status != "chosen" or s1.status != "chosen":
        st = "incomplete" if _incomplete([s0, s1], []) else "not_evaluated"
        return _rule(st, reason=f"selectors {cfg.base}: {s0.status}, {alt}: {s1.status}", **base)
    a, b = x.arm(s0.chosen, cfg.base, h), x.arm(s1.chosen, alt, h)
    base.update(a=a.candidate, b=b.candidate, arms={cfg.base: a.cls, alt: b.cls})
    if a.cls != "feasible" or b.cls != "feasible":
        st = "incomplete" if _incomplete([], [a, b]) else "not_evaluated"
        return _rule(st, reason=f"arm ({a.candidate}, {cfg.base}) {a.cls}; ({b.candidate}, {alt}) {b.cls}", **base)
    try:
        e, reps, note = contrast([(+1, b), (-1, a)], cfg.level)
    except RepMismatch as err:
        return _rule("incomplete", reason=str(err), **base)
    t = tier(e, cfg.m)
    return _rule("evaluated", estimate=est_dict(e), reps=reps, note=note, tier=t, halfwidth=halfwidth(e),
                 fired=tier_fires(t) and not secondary, **base)


def evaluate_p2(x: _Ctx) -> dict:
    cfg = x.cfg
    h, v0, v1 = cfg.gate_h, cfg.base, cfg.alt
    G = x.gate_candidates(h)
    sA = x.selector(sel_name("c_A", h), "failure_free", None, h, G)
    s0 = x.selector(sel_name("c_F", h, v0), "long_horizon", v0, h, G)
    s1 = x.selector(sel_name("c_F", h, v1), "long_horizon", v1, h, G)
    base = {"selectors": {"c_A": sA.outcome(), f"c_F,{v0}": s0.outcome(), f"c_F,{v1}": s1.outcome()}}
    if not all(s.status == "chosen" for s in (sA, s0, s1)):
        st = "incomplete" if _incomplete([sA, s0, s1], []) else "not_evaluated"
        return _rule(st, reason="selectors not all chosen", **base)
    arms = [x.arm(sA.chosen, v1, h), x.arm(s1.chosen, v1, h), x.arm(sA.chosen, v0, h), x.arm(s0.chosen, v0, h)]
    base["arms"] = [(a.candidate, a.variant, a.cls) for a in arms]
    if any(a.cls != "feasible" for a in arms):
        st = "incomplete" if _incomplete([], arms) else "not_evaluated"
        return _rule(st, reason="not all four arms feasible", **base)
    try:
        e, reps, note = contrast([(+1, arms[0]), (-1, arms[1]), (-1, arms[2]), (+1, arms[3])], cfg.level)
    except RepMismatch as err:
        return _rule("incomplete", reason=str(err), **base)
    t = tier(e, cfg.m)
    return _rule("evaluated", estimate=est_dict(e), reps=reps, note=note, tier=t, halfwidth=halfwidth(e),
                 fired=tier_fires(t), **base)


def evaluate_fq(x: _Ctx) -> dict:
    """F-Q fires iff some chosen candidate's arm is ``feasible`` in its home variant and
    ``heldout_infeasible`` in the other (home: V0 for c_F,V0 and c_A; V1 for c_F,V1)."""
    cfg = x.cfg
    h, v0, v1 = cfg.gate_h, cfg.base, cfg.alt
    G = x.gate_candidates(h)
    sels = [(x.selector(sel_name("c_A", h), "failure_free", None, h, G), v0, v1),
            (x.selector(sel_name("c_F", h, v0), "long_horizon", v0, h, G), v0, v1),
            (x.selector(sel_name("c_F", h, v1), "long_horizon", v1, h, G), v1, v0)]
    comps, fired, incomplete = [], False, False
    for s, home, other in sels:
        if s.status == "incomplete":
            incomplete = True
        if s.status != "chosen":
            comps.append({"selector": s.name, "status": s.status})
            continue
        ah, ao = x.arm(s.chosen, home, h), x.arm(s.chosen, other, h)
        f = ah.cls == "feasible" and ao.cls == "heldout_infeasible"
        fired |= f
        incomplete |= "missing" in (ah.cls, ao.cls)
        comps.append({"selector": s.name, "candidate": s.chosen, "home": home, "home_class": ah.cls,
                      "other": other, "other_class": ao.cls, "fires": f})
    # Candidate-level counts over every gate candidate (secondary).
    lost = gained = 0
    for c in G:
        a0, a1 = x.arm(c, v0, h), x.arm(c, v1, h)
        lost += a0.cls == "feasible" and a1.cls == "heldout_infeasible"
        gained += a0.cls == "heldout_infeasible" and a1.cls == "feasible"
    st = "fired" if fired else ("incomplete" if incomplete else "not_fired")
    none = [s.name for s, _, _ in sels if s.status == "none"]
    return {"status": st, "fired": fired, "comparisons": comps, "selector_none": none,
            "candidate_counts": {"feasible_to_infeasible": int(lost), "infeasible_to_feasible": int(gained),
                                 "n_candidates": len(G)}}


def evaluate_decision_change(x: _Ctx) -> dict:
    """F2 decision-change claim. One-sided: switching cost S = ln J_V1(c_F,V0) − ln J_V1(c_F,V1)
    must be positive at a tier (CI lower > 0); a tier-level negative S (keeping c_F,V0 is cheaper
    under V1) is reported as ``reversal``, never claimed. The heldout_infeasible alternative also
    needs (c_F,V1, V1) ``feasible`` (a confirmed switch target)."""
    cfg = x.cfg
    h, v0, v1 = cfg.gate_h, cfg.base, cfg.alt
    G = x.gate_candidates(h)
    s0 = x.selector(sel_name("c_F", h, v0), "long_horizon", v0, h, G)
    s1 = x.selector(sel_name("c_F", h, v1), "long_horizon", v1, h, G)
    if s0.status != "chosen" or s1.status != "chosen":
        return {"claimed": False, "incomplete": "incomplete" in (s0.status, s1.status),
                "reason": f"selectors {s0.status}/{s1.status}"}
    if s0.chosen == s1.chosen:
        return {"claimed": False, "incomplete": False, "reason": "c_F unchanged", "c_F": s0.chosen}
    a, b = x.arm(s0.chosen, v1, h), x.arm(s1.chosen, v1, h)
    out = {"c_F,V0": s0.chosen, "c_F,V1": s1.chosen, "arms": {s0.chosen: a.cls, s1.chosen: b.cls},
           "incomplete": "missing" in (a.cls, b.cls), "reversal": False}
    if a.cls == "heldout_infeasible" and b.cls == "feasible":
        return dict(out, claimed=True, reason=f"arm ({s0.chosen}, {v1}) heldout_infeasible; "
                                              f"({s1.chosen}, {v1}) feasible")
    if a.cls == "feasible" and b.cls == "feasible":
        try:
            e, reps, note = contrast([(+1, a), (-1, b)], cfg.level)
        except RepMismatch as err:
            return dict(out, claimed=False, incomplete=True, reason=str(err))
        t = tier(e, cfg.m)
        pos = tier_fires(t) and math.isfinite(e.lo) and e.lo > 0
        neg = tier_fires(t) and math.isfinite(e.hi) and e.hi < 0
        return dict(out, claimed=bool(pos), reversal=bool(neg), switching_cost=est_dict(e), tier=t, reps=reps,
                    note=note, reason="switching cost S = ln J_V1(c_F,V0) − ln J_V1(c_F,V1)"
                    + ("; negative S (reversal), not claimed" if neg else ""))
    return dict(out, claimed=False, reason="switching-cost arms not both feasible")


def _fb_class(x: _Ctx, h, k: str, sigma: str, comparator: Selector) -> dict:
    cfg = x.cfg
    # Universe from both gate variants at h (a candidate absent under k is missing, not dropped).
    lh = x.lh_at(h)
    lk = lh[lh["variant"].isin([cfg.base, cfg.alt])]
    fcs = lk["fleet_class"]
    if sigma == "envelope":
        U = sorted(set(lk.loc[fcs.notna() & (fcs != cfg.od_class), "candidate"]))
    else:
        U = sorted(set(lk.loc[fcs == sigma, "candidate"]))
    s = x.selector(sel_name("c_sigma", h, k, sigma), "long_horizon", k, h, U)
    out = {"selector": s.outcome(), "class": "unresolved", "incomplete": False}
    if s.status == "incomplete":
        return dict(out, reason="selector incomplete", incomplete=True)
    if s.status == "none":
        if not s.eligible:
            return dict(out, reason="no eligible candidate")
        arms = [x.arm(c, k, h) for c in s.eligible]
        if all(a.cls == "heldout_infeasible" for a in arms):
            sets = {tuple(sorted(a.reps)) for a in arms}
            return dict(out, **{"class": "infeasible"}, n=len(next(iter(sets))) if len(sets) == 1 else None,
                        reason="selector none; every eligible candidate heldout_infeasible"
                        + ("" if len(sets) == 1 else "; eligible arms' held-out reps differ"))
        return dict(out, reason="selector none without held-out confirmation",
                    incomplete=any(a.cls == "missing" for a in arms))
    a = x.arm(s.chosen, k, h)
    out["arm"] = a.cls
    if a.cls == "heldout_infeasible":
        return dict(out, **{"class": "infeasible"}, n=len(a.reps), reason=a.reason)
    if a.cls != "feasible":
        return dict(out, reason=f"arm {a.cls}", incomplete=a.cls == "missing")
    if comparator.status != "chosen":
        return dict(out, reason=f"comparator selector {comparator.status}", incomplete=comparator.status == "incomplete")
    od = x.arm(comparator.chosen, "ff", h, reps=a.reps)
    out["comparator"] = {"candidate": comparator.chosen, "class": od.cls}
    if od.cls != "feasible":
        return dict(out, reason=f"comparator {od.cls}", incomplete=od.cls == "missing")
    try:
        e, reps, note = contrast([(+1, a), (-1, od)], cfg.level)
    except RepMismatch as err:
        return dict(out, reason=str(err), incomplete=True)
    out.update(B=est_dict(e), reps=reps, n=e.n, note=note)
    if math.isfinite(e.hi) and e.hi < 0:
        return dict(out, **{"class": "cheaper"}, reason="")
    if math.isfinite(e.lo) and e.lo > 0:
        return dict(out, **{"class": "costlier"}, reason="")
    return dict(out, reason="CI spans 0" if math.isfinite(e.lo) else f"CI undefined (n = {e.n})")


def evaluate_fb(x: _Ctx) -> dict:
    cfg = x.cfg
    sigmas = list(cfg.fleet_classes) + ["envelope"]
    table: Dict[str, Dict[str, Dict[str, dict]]] = {}
    comps = {}
    for h in cfg.fb_hs:
        hk = f"{float(h):g}"
        if not len(x.lh_at(h)):  # a pre-declared F-B cell with no plan: unresolved, incomplete
            comps[hk] = ("incomplete", None)
            for sigma in sigmas:
                for k in (cfg.base, cfg.alt):
                    table.setdefault(sigma, {}).setdefault(hk, {})[k] = {
                        "selector": ("incomplete", None), "class": "unresolved", "incomplete": True,
                        "reason": f"no planned long-horizon unit at h = {hk}"}
            continue
        ffu = x.ff_at(h)
        U_od = sorted(set(ffu.loc[ffu["fleet_class"] == cfg.od_class, "candidate"]))
        comp = x.selector(sel_name("c_OD", h), "failure_free", None, h, U_od, ff_only_removal=True)
        comps[hk] = comp.outcome()
        for sigma in sigmas:
            for k in (cfg.base, cfg.alt):
                table.setdefault(sigma, {}).setdefault(hk, {})[k] = _fb_class(x, h, k, sigma, comp)
    fired, incomplete, diffs, crossings, non_monotone = False, False, [], [], []
    for sigma, by_h in table.items():
        for hk, d in by_h.items():
            c0, c1 = d[cfg.base]["class"], d[cfg.alt]["class"]
            incomplete |= d[cfg.base]["incomplete"] or d[cfg.alt]["incomplete"]
            if c0 in FB_RESOLVED and c1 in FB_RESOLVED and c0 != c1:
                fired = True
                diffs.append({"sigma": sigma, "h": hk, cfg.base: c0, cfg.alt: c1})
        for k in (cfg.base, cfg.alt):
            seq = [(float(hk), by_h[hk][k]["class"]) for hk in sorted(by_h, key=float)
                   if by_h[hk][k]["class"] in FB_RESOLVED]
            for (ha, ca), (hb, cb) in zip(seq, seq[1:]):
                if ca != cb:
                    crossings.append({"sigma": sigma, "variant": k, "between_h": [ha, hb], "from": ca, "to": cb})
            ords = [FB_ORDER[c] for _, c in seq]
            if any(b < a for a, b in zip(ords, ords[1:])):
                non_monotone.append({"sigma": sigma, "variant": k, "sequence": seq})
    st = "fired" if fired else ("incomplete" if incomplete else "not_fired")
    # n per h (the paired held-out rep count of each evaluated cell); after the extension h = 10
    # rests on reps 3–12 while h = 3 and 30 stay at 3–8 (§6.3), which the report states.
    n_by_h: Dict[str, List[int]] = {}
    for by_h in table.values():
        for hk, d in by_h.items():
            for k in (cfg.base, cfg.alt):
                if d[k].get("n") is not None:
                    n_by_h.setdefault(hk, []).append(int(d[k]["n"]))
    n_by_h = {hk: sorted(set(v)) for hk, v in n_by_h.items()}
    n_differs = len({n for v in n_by_h.values() for n in v}) > 1
    return {"status": st, "fired": fired, "table": table, "comparators": comps, "differences": diffs,
            "crossings": crossings, "non_monotone": non_monotone, "n_by_h": n_by_h, "n_differs_across_h": n_differs}


def extension_rule(p1: dict, p2: dict, m: float = M_TIER) -> dict:
    """§6.3: extend once if P1 or P2 was evaluated and its CI half-width > m, or its CI is
    undefined although all its arms are feasible (evaluated implies feasible arms)."""
    why = []
    for name, r in (("P1", p1), ("P2", p2)):
        if r.get("status") != "evaluated":
            continue
        hw = r.get("halfwidth", math.nan)
        if not math.isfinite(hw):
            why.append(f"{name} CI undefined with all arms feasible")
        elif hw > m:
            why.append(f"{name} CI half-width {hw:.4f} > ln 1.05 = {m:.4f}")
    return {"extend": bool(why), "reasons": why,
            "runs": "reps 9–12: every gate-core arm (12 candidates × 4 variants × 4 reps = 192) plus the paired "
                    "all-on-demand failure-free comparator (2 shapes × 4 reps = 8); selection frozen from reps 0–2"
            if why else ""}


def event_stream_check(grid: pd.DataFrame, by: Sequence[str] = ("rep", "h"), *, allow_unchecked: bool = False) -> dict:
    """§3.8/§5: runs sharing the eviction process (rep, hazard cell) must carry the same
    `summary.event_stream` cutoff, digest and count; failure-free runs are excluded. Raises
    `EventStreamMismatch` on any difference, including different cutoffs within one (rep, h)
    (never split into separate groups). An ok long-horizon run without a digest (or cutoff) raises
    too, unless ``allow_unchecked`` (then it is listed as unchecked)."""
    lh = grid[(grid["mode"] == "long_horizon") & (grid["state"] == "ok")]
    absent = lh["event_stream_sha256"].isna() | lh["event_stream_cutoff_s"].isna() | lh["event_stream_n_events"].isna()
    unchecked = sorted(lh.loc[absent, "key"])
    if unchecked and not allow_unchecked:
        raise EventStreamMismatch(f"{len(unchecked)} ok long-horizon run(s) without an event-stream digest "
                                  f"(e.g. {unchecked[:3]}); enable [outputs] event_digest or allow unchecked digests")
    has = lh[~absent]
    groups = 0
    for keys, g in has.groupby(list(by), sort=True, dropna=False):
        groups += 1
        vals = set(zip(g["event_stream_cutoff_s"].astype(float), g["event_stream_sha256"], g["event_stream_n_events"]))
        if len(vals) > 1:
            detail = sorted({(k, float(c), s, n) for k, c, s, n in zip(
                g["key"], g["event_stream_cutoff_s"], g["event_stream_sha256"], g["event_stream_n_events"])})
            raise EventStreamMismatch(f"event stream differs within {dict(zip(by, keys))}: {detail}")
    return {"groups": groups, "checked": int(len(has)), "unchecked": unchecked}


def horizon_split(x: _Ctx, p1: dict) -> dict:
    """§6.4 early/late diagnostic on P1's arms from `summary.subwindows` (w₀ early, w₁ late)."""
    cfg = x.cfg
    out = {"label": FINITE_HORIZON_LABEL}
    if p1.get("status") != "evaluated":
        return dict(out, computed=False, reason="P1 not evaluated")
    h = cfg.gate_h
    a, b = x.arm(p1["a"], cfg.base, h), x.arm(p1["b"], cfg.alt, h)
    for arm in (a, b):
        for r in arm.reps:
            sw = arm.data[r]["subwindows"]
            if not isinstance(sw, list) or len(sw) != 2:
                return dict(out, computed=False,
                            reason=f"{arm.data[r]['key']}: summary.subwindows must have exactly 2 items (Δ = 21,600 s)")
    halves = {}
    ok = True
    for name, arm in ((cfg.base, a), (cfg.alt, b)):
        for i, half in ((0, "early"), (1, "late")):
            C, N, M = arm.arrays(arm.reps, i)
            _check_finite(f"arm ({arm.candidate}, {arm.variant}) sub-window {i}", C, N, M)
            cls, why, q, J = classify_values(N, M, C, cfg.q_min, cfg.level)
            halves.setdefault(name, {})[half] = {"class": cls, "reason": why, "Q": est_dict(q), "J": J,
                                                 "spot_share": _half_share(arm, i)}
            ok &= cls == "feasible"
    out["per_half"] = halves
    if not ok:
        return dict(out, computed=False, reason="a per-half arm class is not feasible")
    try:
        early, _, _ = contrast([(+1, b), (-1, a)], cfg.level, half=0)
        late, _, _ = contrast([(+1, b), (-1, a)], cfg.level, half=1)
    except RepMismatch as err:
        return dict(out, computed=False, reason=str(err))
    d, reps, note = _four_arm_halves(a, b, cfg.level)
    sens = math.isfinite(d.value) and abs(d.value) >= cfg.m and math.isfinite(d.lo) and (d.lo > 0 or d.hi < 0)
    return dict(out, computed=True, L1_early=est_dict(early), L1_late=est_dict(late), delta=est_dict(d), reps=reps,
                horizon_sensitive=bool(sens), flag=HORIZON_SENSITIVE if sens else "")


def _four_arm_halves(a: Arm, b: Arm, level: float):
    """δ = L₁,late − L₁,early with the four signed half-arm influence terms."""
    if set(a.reps) != set(b.reps):
        raise RepMismatch(f"P1 arms' held-out reps differ: {sorted(a.reps)} vs {sorted(b.reps)}")
    reps = sorted(a.reps)
    terms = []
    for s, arm, half in ((+1, b, 1), (-1, a, 1), (-1, b, 0), (+1, a, 0)):
        C, N, _ = arm.arrays(reps, half)
        terms.append((s, C, N))
    return contrast_log_ratio_ci(terms, level), reps, ""


def _half_share(arm: Arm, i: int) -> Optional[dict]:
    """Mean realized spot share per role in sub-window i over the arm's reps (fleet_mix)."""
    acc: Dict[str, list] = {}
    for r in arm.reps:
        fm = arm.data[r].get("fleet_mix") if hasattr(arm.data[r], "get") else None
        if not isinstance(fm, dict):
            continue
        for role, m in fm.items():
            subs = m.get("subwindows") or []
            if i < len(subs) and subs[i].get("realized_spot_share") is not None:
                acc.setdefault(role, []).append(float(subs[i]["realized_spot_share"]))
    return {role: float(np.mean(v)) for role, v in acc.items()} or None


def all_lh_arms(x: _Ctx) -> List[Arm]:
    """Every long-horizon (candidate, variant, h) of the grid, gate and secondary variants (V½,
    V2, V1-od, V1-cd900, V1-nofb, V0-kill) at every hazard cell."""
    keys = sorted({(c, v, float(h) if isinstance(h, (int, float)) else h)
                   for c, v, h in zip(x.lh["candidate"], x.lh["variant"], x.lh["h"])}, key=lambda t: (str(t[2]), t[1], t[0]))
    return [x.arm(c, v, h) for c, v, h in keys]


def spot_degraded(x: _Ctx, arms: Sequence[Arm]) -> List[dict]:
    """"Spot-degraded" (§3.5.3): realized share < 0.9 × configured, per role, on the mean of the
    arm's held-out runs' `fleet_mix` realized shares (runs with a null share are skipped). One
    mark per (candidate, variant, h, role)."""
    out = []
    for a in arms:
        if not a.data:
            continue
        conf = None
        real: Dict[str, list] = {}
        for r in a.reps:
            u = a.data[r]
            conf = u.get("spot_by_role") if conf is None else conf
            for role, v in (u.get("realized_spot_share") or {}).items():
                real.setdefault(role, []).append(v)
        if not conf or not real:
            continue
        for role, c in sorted(conf.items()):
            if c <= 0 or role not in real:
                continue
            mean = float(np.mean(real[role]))
            out.append({"candidate": a.candidate, "variant": a.variant, "h": a.h, "role": role, "configured": c,
                        "realized_mean": mean, "degraded": mean < x.cfg.degraded_frac * c})
    return out


def residuals(grid: pd.DataFrame) -> dict:
    lh = grid[(grid["mode"] == "long_horizon") & (grid["state"] == "ok")]
    r = [(k, float(v)) for k, v in zip(lh["key"], lh["residual_cost"]) if v is not None]
    return {"n_runs": len(r), "max_abs": max((abs(v) for _, v in r), default=0.0),
            "per_run": dict(r), "missing": sorted(set(lh["key"]) - {k for k, _ in r})}


def completeness(grid: pd.DataFrame) -> dict:
    g = grid.groupby(["mode", "variant", "state"], dropna=False).size()
    counts = {f"{m}/{v}/{s}": int(n) for (m, v, s), n in g.items()}
    return {"counts": counts, "missing": sorted(grid.loc[grid["state"] == "missing", "key"]),
            "unsupported": sorted(grid.loc[grid["state"] == "unsupported", "key"]),
            "completed_infeasible": sorted(grid.loc[grid["state"] == "completed_infeasible", "key"])}


def per_candidate(x: _Ctx) -> List[dict]:
    """Secondary: per gate candidate and variant k ≠ V0, the paired ΔJ (log ratio) and ΔQ vs V0."""
    cfg = x.cfg
    h = cfg.gate_h
    out = []
    for c in x.gate_candidates(h):
        a0 = x.arm(c, cfg.base, h)
        for k in (cfg.alt,) + tuple(cfg.secondary):
            if not len(x.lh_at(h).query("variant == @k")):
                continue
            ak = x.arm(c, k, h)
            rec = {"candidate": c, "variant": k, "class_base": a0.cls, "class": ak.cls}
            if a0.data and ak.data and set(a0.reps) != set(ak.reps):
                rec["note"] = f"held-out reps differ ({sorted(a0.reps)} vs {sorted(ak.reps)}): not computed"
            elif a0.data and ak.data:  # both passed arm rules 1–2 (data is attached only then)
                reps = sorted(a0.reps)
                Ca, Na, Ma = ak.arrays(reps)
                Cb, Nb, Mb = a0.arrays(reps)
                rec["dJ"] = est_dict(contrast_log_ratio_ci([(+1, Ca, Na), (-1, Cb, Nb)], cfg.level))
                rec["dQ"] = est_dict(paired_diff_ci(Na, Ma, Nb, Mb, cfg.level))
            out.append(rec)
    return out


def _frozen_check(x: _Ctx, frozen: Optional[dict]) -> None:
    if not frozen:
        return
    bad = []
    only_frozen = sorted(set(frozen) - set(x.selectors))
    only_data = sorted(set(x.selectors) - set(frozen))
    if only_frozen:
        bad.append(f"selectors frozen but absent from this analysis: {only_frozen}")
    if only_data:
        bad.append(f"selectors in this analysis but not frozen: {only_data}")
    for name, (status, chosen) in frozen.items():
        s = x.selectors.get(name)
        if s is None:
            continue
        if (s.status, s.chosen) != (status, chosen):
            bad.append(f"{name}: frozen {status}({chosen}) vs data {s.status}({s.chosen})")
    if bad:
        raise SelectionMismatch("extension: selection is frozen from reps 0–2 but the data now select differently: "
                                + "; ".join(bad))


def analyze(grid: pd.DataFrame, cfg: Optional[Config] = None, *, frozen: Optional[dict] = None) -> dict:
    """Runs every §6.3–6.4 rule on a planned grid. ``frozen``: the base analysis's
    ``selection`` (extension recompute; any difference raises `SelectionMismatch`)."""
    cfg = cfg or Config()
    stream = event_stream_check(grid, allow_unchecked=cfg.allow_unchecked_digests)
    x = _Ctx(grid, cfg)
    p1 = evaluate_p1(x, cfg.alt)
    p2 = evaluate_p2(x)
    fq = evaluate_fq(x)
    fb = evaluate_fb(x)
    dc = evaluate_decision_change(x)
    sec = {k: evaluate_p1(x, k, secondary=True) for k in cfg.secondary if len(x.lh_at(cfg.gate_h).query("variant == @k"))}
    _frozen_check(x, frozen)
    fired = {"P1": p1["fired"], "P2": p2["fired"], "F-Q": fq["fired"], "F-B": fb["fired"]}
    pc = per_candidate(x)
    marks = spot_degraded(x, all_lh_arms(x))
    return {
        "label": FINITE_HORIZON_LABEL,
        "config": {"gate_h": cfg.gate_h, "base": cfg.base, "alt": cfg.alt, "q_min": cfg.q_min, "level": cfg.level,
                   "m": cfg.m, "fb_hs": list(cfg.fb_hs)},
        "extension_analysis": bool(frozen),
        "event_stream": stream,
        "completeness": completeness(grid),
        "selection": {n: list(s.outcome()) for n, s in sorted(x.selectors.items())},
        "selectors": {n: s.as_dict() for n, s in sorted(x.selectors.items())},
        "arms": [a.as_dict() for a in sorted(x.arms.values(), key=lambda a: (a.variant, str(a.h), a.candidate, a.reps))],
        "P1": p1, "P2": p2, "F-Q": fq, "F-B": fb,
        "trigger": {"v4": any(fired.values()), "fired": [k for k, v in fired.items() if v],
                    "statuses": {"P1": p1["status"], "P2": p2["status"], "F-Q": fq["status"], "F-B": fb["status"]},
                    "note": "OR of four pre-declared screens; no joint error rate or joint interpretation is claimed"},
        "decision_change": dc,
        "extension": extension_rule(p1, p2, cfg.m) if not frozen else {"extend": False, "reasons": [],
                                                                         "runs": "already extended (once)"},
        "horizon": horizon_split(x, p1),
        "secondary": {"P1_by_variant": sec, "per_candidate": pc},
        "spot_degraded": marks,
        "residuals": residuals(grid),
    }
