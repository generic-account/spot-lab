"""Synthetic availability experiments for the P3 tests: plan.jsonl + index.jsonl + ledger rows.

`Exp` collects planned units; `write()` produces a base (and optional extension) plan dir and a
runs dir with index.jsonl, and returns the ledger DataFrame. `grid()` builds the analysis grid
through the real completeness path (`avail_grid.load_plan_lines`, the runner's index reader,
`build_units`, `attach_values`) with a describe() that reads the synthetic meta.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

from analysis import avail_grid as AG

SEL = (0, 1, 2)
HO = (3, 4, 5, 6, 7, 8)
EXT = (9, 10, 11, 12)
CUTOFF = 46800.0


def describe(line: dict, meta: dict) -> dict:
    sf = meta["t_sf"]
    return {"variant": meta["t_variant"], "h": meta["t_h"], "spot_fraction": sf, "spot_by_role": {"aggregated": sf}}


def fleet_class_by_sf(cand: str, sf) -> str:
    """Test-only classification of the synthetic candidates (A 1.0, B 0.2, C 0.5, OD 0.0). The
    analysis itself never classifies by share (avail_grid.fleet_classes_from_candidates)."""
    if sf is None:
        raise AG.FleetClassError(f"{cand}: no spot fraction")
    return {0.0: "on_demand", 1.0: "full_spot", 0.5: "spot_fraction_0.5"}.get(float(sf), "on_demand_base")


def split_of(rep: int) -> str:
    return "selection" if rep < 3 else "heldout"


def vals(kind: str, rep: int, cost: float = 100.0) -> dict:
    """Per-rep values of an arm recipe. Kinds: feasible, infeasible (rule 4, Q upper < 0.95),
    nslo0 (ΣN = 0), zero (ΣM = 0), unresolved (Q CI spans 0.95), exact (Q ≡ 0.95)."""
    j = rep % 6
    if kind == "feasible":
        return {"C": cost * (1 + 0.002 * j), "N": 990 + (j % 3), "M": 1000}
    if kind == "infeasible":
        return {"C": cost, "N": 800 + j, "M": 1000}
    if kind == "nslo0":
        return {"C": cost, "N": 0, "M": 1000}
    if kind == "zero":
        return {"C": cost, "N": 0, "M": 0}
    if kind == "unresolved":
        return {"C": cost, "N": [900, 1000, 920, 990, 940, 1000][j], "M": 1000}
    if kind == "exact":
        return {"C": cost, "N": 95, "M": 100}
    raise ValueError(kind)


class Exp:
    def __init__(self):
        self.units: List[dict] = []

    def add(self, cand: str, variant: str, h: float, rep: int, *, state: str = "ok", kind: str = "feasible",
            cost: float = 100.0, sf: float = 1.0, mode: str = "long_horizon", ext: bool = False,
            siblings: Optional[Sequence[dict]] = None, digest: Optional[str] = None, sub=None,
            share: Optional[float] = None, index: Optional[List[str]] = None, values: Optional[dict] = None):
        v = dict(values) if values is not None else vals(kind, rep, cost)
        key = f"{mode}:{cand}:{variant}:{h:g}:{rep}"
        self.units.append(dict(key=key, cand=cand, variant=variant, h=h, rep=rep, state=state, mode=mode, ext=ext,
                               sf=sf, siblings=siblings, digest=digest, sub=sub, share=share, index=index, **v))
        return key

    def arm(self, cand, variant, h, kind="feasible", reps=SEL + HO, **kw):
        for r in reps:
            self.add(cand, variant, h, r, kind=kind, **kw)

    def ff(self, cand, reps=SEL + HO, kind="feasible", cost=80.0, sf=1.0, **kw):
        for r in reps:
            self.add(cand, "ff", 0.0, r, kind=kind, cost=cost, sf=sf, mode="failure_free", **kw)

    # -------------------------------------------------------------------- files
    def _line(self, u: dict) -> dict:
        ff = u["mode"] == "failure_free"
        meta = {"mode": u["mode"], "rep": u["rep"], "split": split_of(u["rep"]), "candidate_key": u["cand"],
                "cell": "ffcell" if ff else f"cell-{u['variant']}-{u['h']:g}", "t_variant": u["variant"],
                "t_h": u["h"], "t_sf": u["sf"]}
        if not ff:
            meta["ff_cell"] = "ffcell"
        if u["siblings"]:
            meta["ff_siblings"] = list(u["siblings"])
        return {"planner_key": u["key"], "status": "unsupported" if u["state"] == "unsupported" else "planned",
                "reason": "test unsupported" if u["state"] == "unsupported" else "", "toml": f"runs/{u['key']}.toml",
                "mode": u["mode"], "rep": u["rep"], "split": meta["split"], "horizon_s": CUTOFF, "meta": meta}

    def write(self, root: Path, ext_dir: bool = False) -> tuple:
        base, ext, runs = root / "plan", root / "plan_ext", root / "runs"
        for d in (base, ext, runs):
            d.mkdir(parents=True, exist_ok=True)
        b = [self._line(u) for u in self.units if not u["ext"]]
        e = [self._line(u) for u in self.units if u["ext"]]
        if ext_dir:  # the stage planner re-emits the base reps in the extension plan
            e = b + e
        (base / "plan.jsonl").write_text("".join(json.dumps(x) + "\n" for x in b))
        dirs = [base]
        if e:
            (ext / "plan.jsonl").write_text("".join(json.dumps(x) + "\n" for x in e))
            dirs.append(ext)
        idx, rows = [], []
        for u in self.units:
            for st in (u["index"] or []):  # earlier index entries (superseded)
                idx.append({"planner_key": u["key"], "status": st, "meta": {}})
            st = {"ok": "ok", "completed_infeasible": "infeasible(oom)", "error": "error"}.get(u["state"])
            if st is not None:
                idx.append({"planner_key": u["key"], "status": st, "meta": {}})
            if u["state"] == "ok":
                rows.append(self._ledger_row(u, u["key"]))
                for s in u["siblings"] or []:
                    rows.append(self._ledger_row(dict(u, C=u["C"] * s.get("price", 1.0)),
                                                 f"{u['key']}+rebill:{s['candidate_key']}"))
        (runs / "index.jsonl").write_text("".join(json.dumps(x) + "\n" for x in idx))
        return dirs, runs, pd.DataFrame(rows)

    def _ledger_row(self, u: dict, key: str) -> dict:
        C, N, M = float(u["C"]), int(u["N"]), int(u["M"])
        sub = u["sub"]
        if sub is None:
            n0, m0 = N // 2, M // 2
            sub = [{"k": 0, "t0_s": 3600.0, "t1_s": 25200.0, "cost": C / 2, "n_counted": m0, "n_slo": {"interactive": n0}},
                   {"k": 1, "t0_s": 25200.0, "t1_s": 46800.0, "cost": C / 2, "n_counted": M - m0,
                    "n_slo": {"interactive": N - n0}}]
        row = {"planner_key": key, "status": "ok", "cost": C, "n_counted": M, "n_slo__interactive": N,
               "subwindows": json.dumps(sub), "subwindow_residual_cost": 0.0}
        if u["mode"] == "long_horizon":
            row.update(event_stream_sha256=u["digest"] or f"stream-h{u['h']:g}-r{u['rep']}",
                       event_stream_cutoff_s=CUTOFF, event_stream_n_events=10)
            share = u["share"] if u["share"] is not None else u["sf"]
            row["realized_spot_share_aggregated"] = share
            row["fleet_mix"] = json.dumps({"aggregated": {"realized_spot_share": share, "subwindows": [
                {"k": 0, "realized_spot_share": share}, {"k": 1, "realized_spot_share": share}]}})
        return row

    def grid(self, root: Path, ext_dir: bool = False, fleet_class=None) -> pd.DataFrame:
        dirs, runs, led = self.write(root, ext_dir)
        plan = AG.load_plan_lines(dirs)
        units = AG.build_units(plan, AG.read_latest_index(runs), describe=describe,
                               fleet_class=fleet_class or fleet_class_by_sf)
        return AG.attach_values(units, led)


def standard(e: Optional[Exp] = None, hs=(10.0,), v1_cost: float = 110.0) -> Exp:
    """Three gate candidates (one per fleet class) under V0 / V1 plus an all-on-demand comparator.
    A is the cheapest everywhere; V1 costs v1_cost/100 × V0."""
    e = e or Exp()
    for h in hs:
        for c, sf, k in (("A", 1.0, 1.0), ("B", 0.2, 1.2), ("C", 0.5, 1.4)):
            e.arm(c, "V0", h, cost=100.0 * k, sf=sf)
            e.arm(c, "V1", h, cost=v1_cost * k, sf=sf)
    for c, sf, k in (("A", 1.0, 0.8), ("B", 0.2, 0.9), ("C", 0.5, 1.0)):
        e.ff(c, cost=100.0 * k, sf=sf)
    e.ff("OD", cost=150.0, sf=0.0)
    return e


def is_nan(x) -> bool:
    return isinstance(x, float) and math.isnan(x)
