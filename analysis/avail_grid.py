"""Planned-grid completeness for the availability analysis (docs/design/availability.md §6.3).

Expected runs are the lines of ``plan.jsonl`` from the base plan and, if run, the extension plan,
deduplicated by ``planner_key``. Each line is joined by ``planner_key`` to the **latest**
``index.jsonl`` entry for that key (the runner's ``read_index``). A failure-free line with
``meta.ff_siblings`` (ff_rebill) also stands for each sibling candidate, which inherits the line's
run state; the sibling's values come from the re-billed ledger row
``"<planner_key>+rebill:<sibling>"`` (analysis.ff_rebill).

Run states (per planned unit):

* ``unsupported``: plan line ``status = "unsupported"``: removed from the candidate set, never
  missing;
* ``ok``: latest index status ``ok``;
* ``completed_infeasible``: latest index status ``infeasible(...)`` (failure-free packing / OOM /
  unstable, or a failure run the runner skipped because its failure-free run was infeasible);
* ``missing``: no index entry, or a latest entry that is neither ok nor infeasible (``error``).

One inference beyond the index (stated, P3): a failure-mode unit that would be ``missing`` while a
failure-free run of the same (candidate, ``ff_cell``) is ``completed_infeasible`` is
``completed_infeasible`` (reason ``gated``). The runner skips exactly those runs as infeasible
(seed-independent, arch §10.1), so they can never complete; counting them as missing would make
§6.3 arm rule 1 mask rule 2.

The grid is a DataFrame with one row per unit (columns below), joined to the ledger values the
rules need. Variant, hazard cell and configured spot fractions come from ``describe`` (default:
the planned run.v2 TOML, `describe_from_config`).
"""
from __future__ import annotations

import json
import math
import tomllib
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import pandas as pd

STATES = ("unsupported", "ok", "completed_infeasible", "missing")
GRID_COLUMNS = ("key", "plan_key", "candidate", "mode", "rep", "split", "cell", "ff_cell", "variant", "h",
                "fleet_class", "spot_fraction", "spot_by_role", "state", "reason")
IDENTITY = ("mode", "rep", "split", "candidate_key", "cell")


class PlanConflict(ValueError):
    """Two plan lines with one planner_key disagree on the run's identity."""


# ------------------------------------------------------------------------------ plan / index
def load_plan_lines(plan_dirs: Sequence[Path]) -> Dict[str, dict]:
    """planner_key -> plan line (with ``_plan_dir``), deduplicated across base and extension plans
    (the stage planner emits reps 0 … n_sel + n_ho − 1 in both). A key repeated with a different
    identity (mode, rep, split, candidate, cell) or status raises `PlanConflict`."""
    out: Dict[str, dict] = {}
    for d in plan_dirs:
        d = Path(d)
        for raw in (d / "plan.jsonl").read_text().splitlines():
            if not raw.strip():
                continue
            line = json.loads(raw)
            line["_plan_dir"] = str(d)
            k = line["planner_key"]
            if k in out:
                a, b = out[k], line
                ida = [a["meta"].get(x) for x in IDENTITY] + [a.get("status")]
                idb = [b["meta"].get(x) for x in IDENTITY] + [b.get("status")]
                if ida != idb:
                    raise PlanConflict(f"planner_key {k}: plan lines differ ({ida} vs {idb})")
                continue
            out[k] = line
    return out


def read_latest_index(runs_dir: Path) -> Dict[str, dict]:
    """Latest index entry per planner_key: the runner's own reader (tools.planner.runner)."""
    from tools.planner.runner import read_index

    return read_index(Path(runs_dir), log=lambda s: None)


def state_of(line: dict, entry: Optional[dict]) -> tuple:
    if line.get("status") == "unsupported":
        return "unsupported", line.get("reason") or ""
    if entry is None:
        return "missing", "no index entry"
    st = str(entry.get("status", ""))
    if st == "ok":
        return "ok", ""
    if st.startswith("infeasible"):
        return "completed_infeasible", st + (f" ({entry['reason']})" if entry.get("reason") else "")
    return "missing", f"latest index status {st or '?'}"


# ------------------------------------------------------------------------------ describe
def _variant_of(cfg: dict, mode: str) -> str:
    if mode == "failure_free":
        return "ff"
    env = cfg.get("environment") or {}
    un = env.get("unavailable") if isinstance(env.get("unavailable"), dict) else {}
    av = env.get("availability", "always")
    if av in (None, "always") and not un:
        v = "V0"
    elif un.get("params"):
        v = f"V{float(un.get('scale', 1.0)):g}"
    else:
        v = f"legacy-{av}"
    if ((env.get("launch") or {}).get("on_demand") or {}).get("in_spot_window") is not None:
        v += "-od"
    pol = cfg.get("policy") or {}
    cd = pol.get("rebalance_cooldown_s")
    if cd not in (None, 0, 0.0):
        v += f"-cd{float(cd):g}"
    if pol.get("od_fallback") is False:
        v += "-nofb"
    return v


def spot_by_role(cand: dict) -> Dict[str, float]:
    """Configured spot fraction per active role of a run.v2 ``[candidate]`` table."""
    return {r: float((cand.get(r) or {}).get("spot_fraction", 1.0)) for r in ("aggregated", "prefill", "decode")
            if cand.get(r)}


def _spot_fraction(cfg: dict) -> Optional[float]:
    """Configured spot share of active instances over all roles (None without a candidate)."""
    cand = cfg.get("candidate") or {}
    tot = spot = 0.0
    for r in ("aggregated", "prefill", "decode"):
        rc = cand.get(r)
        if not rc:
            continue
        n = float(rc.get("replicas", 1)) / float(rc.get("replicas_per_instance") or 1)
        tot += n
        spot += n * float(rc.get("spot_fraction", 1.0))
    return spot / tot if tot > 0 else None


def describe_from_config(cfg: dict, meta: dict) -> dict:
    """Default description of a planned run from its run.v2 TOML.

    * ``variant``: ``ff`` (failure-free); ``V0`` (`availability = "always"`); ``V<scale>`` with
      ``unavailable.params`` (``V0.5``, ``V1``, ``V2``); suffixes ``-od`` (on-demand refused in spot
      windows), ``-cd<s>`` (nonzero rebalance cooldown), ``-nofb`` (``od_fallback = false``);
    * ``h``: ``environment.h_per_instance_day`` (falls back to the cell key);
    * ``spot_fraction``: the configured spot share of active instances.
    """
    env = cfg.get("environment") or {}
    h = env.get("h_per_instance_day")
    return {"variant": _variant_of(cfg, meta.get("mode", "")),
            "h": float(h) if h is not None else meta.get("cell"),
            "spot_fraction": _spot_fraction(cfg),
            "spot_by_role": spot_by_role(cfg.get("candidate") or {})}


def default_fleet_class(spot_fraction: Optional[float]) -> Optional[str]:
    """§6.2 fleet classes from the configured spot share (override with ``fleet_class``):
    0 → ``on_demand`` (comparator), 1 → ``full_spot``, 0.5 → ``spot_fraction_0.5``, anything else
    → ``on_demand_base`` (N − N_min spot). An on_demand_base fleet whose share is exactly 0.5 is
    misread; pass an explicit mapping when that can happen."""
    if spot_fraction is None or (isinstance(spot_fraction, float) and math.isnan(spot_fraction)):
        return None
    if spot_fraction <= 0:
        return "on_demand"
    if spot_fraction >= 1:
        return "full_spot"
    if abs(spot_fraction - 0.5) < 1e-9:
        return "spot_fraction_0.5"
    return "on_demand_base"


def _load_cfg(line: dict) -> dict:
    p = Path(line["_plan_dir"]) / line["toml"] if line.get("toml") else None
    if p is None or not p.is_file():
        raise FileNotFoundError(f"planner_key {line['planner_key']}: run config {p} not found "
                                "(pass describe= to build the grid without plan TOMLs)")
    return tomllib.loads(p.read_text())


# ------------------------------------------------------------------------------ grid
def build_units(plan: Dict[str, dict], index: Dict[str, dict], *,
                describe: Optional[Callable[[dict, dict], dict]] = None,
                fleet_class: Optional[Callable[[str, Optional[float]], Optional[str]]] = None,
                modes: Iterable[str] = ("failure_free", "long_horizon")) -> pd.DataFrame:
    """One row per planned unit of the given modes (ff_rebill siblings expanded), with its run
    state. ``describe(line, meta) -> {variant, h, spot_fraction}`` (default: the plan TOML);
    ``fleet_class(candidate, spot_fraction)`` (default `default_fleet_class`)."""
    modes = set(modes)
    rows: List[dict] = []
    for k in sorted(plan):
        line = plan[k]
        meta = line.get("meta") or {}
        mode = meta.get("mode") or line.get("mode")
        if mode not in modes:
            continue
        d = describe(line, meta) if describe else describe_from_config(_load_cfg(line), meta)
        state, reason = state_of(line, index.get(k))
        base = {"key": k, "plan_key": k, "candidate": meta["candidate_key"], "mode": mode,
                "rep": int(meta.get("rep", line.get("rep"))), "split": meta.get("split") or line.get("split"),
                "cell": meta.get("cell"), "ff_cell": meta.get("ff_cell") if mode != "failure_free" else meta.get("cell"),
                "variant": d["variant"], "h": d["h"], "spot_fraction": d.get("spot_fraction"),
                "spot_by_role": d.get("spot_by_role"), "state": state, "reason": reason}
        rows.append(base)
        if mode == "failure_free":
            for s in meta.get("ff_siblings") or []:
                sib = s["candidate_key"]
                table = s.get("table") if isinstance(s.get("table"), dict) else None
                rows.append(dict(base, key=f"{k}+rebill:{sib}", candidate=sib,
                                 spot_fraction=_spot_fraction({"candidate": table}) if table else None,
                                 spot_by_role=spot_by_role(table) if table else None))
    df = pd.DataFrame(rows, columns=[c for c in GRID_COLUMNS if c != "fleet_class"])
    fc = fleet_class or (lambda c, sf: default_fleet_class(sf))
    df["fleet_class"] = [fc(c, sf) for c, sf in zip(df["candidate"], df["spot_fraction"])]
    df = _gate(df)
    return df[list(GRID_COLUMNS)].reset_index(drop=True)


def _gate(df: pd.DataFrame) -> pd.DataFrame:
    """Failure-mode units that would be missing are completed_infeasible when a failure-free run
    of the same (candidate, ff_cell) is completed_infeasible (the runner skips them)."""
    if not len(df):
        return df
    ff = df[(df["mode"] == "failure_free") & (df["state"] == "completed_infeasible")]
    bad = set(zip(ff["candidate"], ff["cell"]))
    gated = pd.Series([(c, f) in bad for c, f in zip(df["candidate"], df["ff_cell"])], index=df.index)
    m = (df["mode"] != "failure_free") & (df["state"] == "missing") & gated
    df = df.copy()
    df.loc[m, "reason"] = "gated: failure-free run infeasible (runner skip)"
    df.loc[m, "state"] = "completed_infeasible"
    return df


# ------------------------------------------------------------------------------ values
VALUE_COLUMNS = ("C", "N", "M", "subwindows", "event_stream_sha256", "event_stream_cutoff_s",
                 "event_stream_n_events", "residual_cost", "realized_spot_share", "fleet_mix")


def attach_values(units: pd.DataFrame, ledger: pd.DataFrame, slo: str = "interactive") -> pd.DataFrame:
    """Joins the ledger values of ``ok`` units by key: C = cost, N = n_slo(slo), M = n_counted,
    plus the sub-window items, event-stream digest, sub-window residual and realized spot shares.
    Non-ok units carry NaN / None (they are never pooled). An ``ok`` unit without a ledger row
    raises (the ledger is stale)."""
    led = ledger.drop_duplicates("planner_key", keep="last").set_index("planner_key") if len(ledger) else ledger
    out = units.copy()
    vals = {c: [] for c in VALUE_COLUMNS}
    for key, st in zip(units["key"], units["state"]):
        r = led.loc[key] if (st == "ok" and len(led) and key in led.index) else None
        if st == "ok" and r is None:
            raise KeyError(f"ok unit {key} has no ledger row (rebuild the ledger)")
        g = (lambda c, d=None: (r.get(c, d) if r is not None else d))  # noqa: E731
        vals["C"].append(float(g("cost", math.nan)))
        vals["N"].append(float(g(f"n_slo__{slo}", math.nan)))
        vals["M"].append(float(g("n_counted", math.nan)))
        sw = g("subwindows")
        vals["subwindows"].append(json.loads(sw) if isinstance(sw, str) else (sw if isinstance(sw, list) else None))
        vals["event_stream_sha256"].append(_none(g("event_stream_sha256")))
        vals["event_stream_cutoff_s"].append(_none(g("event_stream_cutoff_s")))
        vals["event_stream_n_events"].append(_none(g("event_stream_n_events")))
        vals["residual_cost"].append(_none(g("subwindow_residual_cost")))
        shares = {}
        if r is not None:
            for role in ("aggregated", "prefill", "decode"):
                v = r.get(f"realized_spot_share_{role}") if f"realized_spot_share_{role}" in r.index else None
                if v is not None and not (isinstance(v, float) and math.isnan(v)):
                    shares[role] = float(v)
        vals["realized_spot_share"].append(shares or None)
        fm = g("fleet_mix")
        vals["fleet_mix"].append(json.loads(fm) if isinstance(fm, str) else (fm if isinstance(fm, dict) else None))
    for c, v in vals.items():
        out[c] = v
    return out


def _none(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return x


def build_grid(plan_dirs: Sequence[Path], runs_dir: Path, ledger: Optional[pd.DataFrame] = None, *,
               slo: str = "interactive", describe=None, fleet_class=None) -> pd.DataFrame:
    """Planned grid (base + extension plans) with run states and ledger values."""
    plan = load_plan_lines(plan_dirs)
    index = read_latest_index(runs_dir)
    units = build_units(plan, index, describe=describe, fleet_class=fleet_class)
    if ledger is None:
        from .ledger import build

        ledger = build(Path(runs_dir), Path(plan_dirs[0]))
    return attach_values(units, ledger, slo)
