"""Inputs, derived columns and provenance shared by every figure and the Markdown report.

``load(paths)`` accepts ledger Parquet files, ``runs/<experiment>`` directories (with or without
the runner's ``index.jsonl``) and experiment directories holding ``runs/`` and ``plan/``. Every
figure records a sidecar JSON with the ledger hash, git SHA, filters, SLO, q_min and the
per-panel status (``ok`` / ``partial`` / ``insufficient``) with notes.

Derived columns (``enrich``):

* ``cand``: planner candidate key, else Rust ``candidate_id``.
* ``cell``: planner ``meta_cell``, else ``env:<env_key>`` (hash of the run config without the
  candidate and bookkeeping; runs without planner meta).
* ``slice``: planner axes other than hazard / burstiness, else ``slice_key`` (config without the
  environment section). F1 draws one panel per slice.
* ``hazard``: ``axis_environment.h_per_instance_day``, else the manifest's declared hazard
  (failure-free = 0).
* ``eff_mode``: ``mode``, except a long-horizon run with process ``none`` is ``failure_free``,
  one replaying a trace is ``trace``, and an event-conditioned process without a pair block is
  ``event_unpaired``.
* ``spot_frac``, ``standby_n``, ``family`` (policy, replace_at, spot fraction, standby: one F1
  curve), ``policy_variant`` (policy × replace_at: F4), ``net_variant`` (weight source, loader,
  standby weights: F3).
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from tools.paths import data_root

from .. import estimators as E
from .. import ledger as L
from .. import sensitivity as S_

POLICY_SHORT = {"drain": "Drain", "replay": "Replay", "overprovision_fallback": "OPF", "migrate": "Migrate"}


def policy_short(p: str) -> str:
    """Display label of policy ``p``; an ``oracle_*`` policy is marked as a reference."""
    from ..oracle import label

    return label(POLICY_SHORT.get(p, p), p)
HAZARD_AXES = ("axis_environment.h_per_instance_day",)
BURST_AXES = ("axis_environment.B", "axis_environment.burstiness", "meta_B", "meta_burstiness_B", "burstiness_B")


# ------------------------------------------------------------------------------ loading
def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def resolve_runs_dir(p: Path) -> Path:
    """An experiment dir with ``runs/index.jsonl`` resolves to its ``runs/``."""
    if (p / "runs" / "index.jsonl").exists() and not (p / "index.jsonl").exists():
        return p / "runs"
    return p


def find_plan_dir(p: Path) -> Optional[Path]:
    for c in (p / "plan", p.parent / "plan", p):
        if (c / "plan.json").exists():
            return c
    return None


def jsonl_plan_dir(p) -> Optional[Path]:
    """``p`` when it holds plan.jsonl (usable to scope a ledger or runs table), else None."""
    return Path(p) if p is not None and (Path(p) / "plan.jsonl").is_file() else None


def load(paths: Sequence[Path], plan_dir: Optional[Path] = None) -> tuple:
    """(ledger DataFrame, sources [{path, kind, sha256|n_rows, plan_dir}], plan_dir or None).

    An explicit ``plan_dir`` binds every input. Otherwise each input's own plan is found; inputs
    that resolve to different plans are refused (one report joins one plan; review of the audit
    fixes), rather than silently joining all of them to the first plan found."""
    frames, sources, found = [], [], []
    for p in map(Path, paths):
        if p.is_file() and p.suffix == ".parquet":
            df = pd.read_parquet(p)
            local_plan = plan_dir or find_plan_dir(p.parent)
            sources.append({"path": str(p), "kind": "ledger", "sha256": _sha256(p), "n_rows": len(df),
                            "plan_dir": str(local_plan) if local_plan else None})
        elif p.is_dir():
            rd = resolve_runs_dir(p)
            # The rows are scoped to the plan they are reported against: the named one (its
            # plan.jsonl must exist), else the one the index records (several raise
            # MultiplePlansError), else a sibling plan dir that may hold plan.json only.
            local_plan = Path(plan_dir) if plan_dir is not None else L.find_plan_dir(rd, L.read_index(rd))
            build_plan = local_plan
            if local_plan is None:
                local_plan = find_plan_dir(p)
                build_plan = jsonl_plan_dir(local_plan)
            df = L.build(rd, plan_dir=build_plan)
            sources.append({"path": str(rd), "kind": "runs_dir", "n_rows": len(df),
                            "plan_dir": str(local_plan) if local_plan else None})
        else:
            raise FileNotFoundError(f"{p}: not a ledger .parquet or runs directory")
        if local_plan is not None:
            found.append(Path(local_plan).resolve())
        df["source"] = str(p)
        frames.append(df)
    distinct = sorted(set(found))
    if plan_dir is None and len(distinct) > 1:
        raise ValueError("inputs belong to different plans (" + ", ".join(map(str, distinct)) + "): pass --plan for "
                         "a common plan or analyze each plan's runs separately")
    plan = Path(plan_dir) if plan_dir is not None else (distinct[0] if distinct else None)
    df = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    L.check_timing_model(df)
    return df, sources, plan


def ledger_hash(df: pd.DataFrame) -> str:
    """Content hash of the (combined) ledger: stable over row order and column order."""
    if not len(df):
        return hashlib.sha256(b"").hexdigest()
    cols = sorted(c for c in df.columns if c not in ("source", "wall_s", "sec_per_sim_hour", "sec_per_horizon_hour",
                                                     "peak_rss_kib", "run_dir"))
    t = df[cols].map(str)
    rows = sorted("\x1f".join(r) for r in t.itertuples(index=False, name=None))
    h = hashlib.sha256("\x1e".join(cols).encode())
    for r in rows:
        h.update(r.encode())
        h.update(b"\x1e")
    return h.hexdigest()


def git_info(start: Path) -> dict:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=start, capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=start, capture_output=True,
                               text=True, timeout=10).stdout.strip()
        return {"git_sha": sha or None, "git_dirty": bool(dirty)}
    except (OSError, subprocess.SubprocessError):
        return {"git_sha": None, "git_dirty": None}


def find_data_root(paths: Sequence[Path]) -> Optional[Path]:
    """Nearest ancestor ``data/`` (holding ``validation`` or ``env``) of the inputs, else the
    repository's (for a worktree: the main checkout's)."""
    cands = []
    for p in map(lambda x: Path(x).resolve(), paths):
        for a in [p, *p.parents]:
            if a.name == "data" and ((a / "validation").exists() or (a / "env").exists()):
                cands.append(a)
                break
    cands.append(data_root() / "data")
    for c in cands:
        if (c / "validation").exists() or (c / "env").exists():
            return c
    return None


# ------------------------------------------------------------------------------ enrichment
def _num(s) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _col(df, name, default=np.nan) -> pd.Series:
    return df[name] if name in df.columns else pd.Series(default, index=df.index)


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if not len(df):
        for c in ("cand", "cell", "slice", "hazard", "eff_mode", "family", "policy_variant", "net_variant", "label"):
            df[c] = pd.Series(dtype=object)
        return df
    cand = _col(df, "meta_candidate_key", None)
    cid = _col(df, "candidate_id", None)
    df["cand"] = [str(a) if a is not None and str(a) not in ("nan", "None", "") else str(b) for a, b in zip(cand, cid)]
    meta_cell = _col(df, "meta_cell", None)
    env_cell = "env:" + _col(df, "env_key", "").map(str)
    df["cell"] = meta_cell.where(meta_cell.notna() & (meta_cell.map(str) != ""), env_cell).map(str)
    axes = [c for c in df.columns if c.startswith("axis_") and c not in HAZARD_AXES and c not in BURST_AXES
            and not c.startswith("axis_environment.")]
    if axes and meta_cell.notna().any():
        sl = df[axes].map(str).agg("|".join, axis=1)
        df["slice"] = sl.where(meta_cell.notna(), "slice:" + _col(df, "slice_key", "").map(str))
    else:
        df["slice"] = "slice:" + _col(df, "slice_key", "").map(str)
    h = pd.Series(np.nan, index=df.index)
    for a in HAZARD_AXES:
        if a in df:
            h = h.fillna(_num(df[a]))
    df["hazard"] = h.fillna(_num(_col(df, "h_declared")))
    df["burstiness"] = np.nan
    for a in BURST_AXES:
        if a in df:
            df["burstiness"] = df["burstiness"].fillna(_num(df[a]))
    mode = _col(df, "mode", "").map(str)
    proc = _col(df, "process_name", "").map(str)
    eff = mode.copy()
    # A spot-free candidate's substituted failure-free row (estimators.with_spot_free) stands for
    # its failure-mode run of the failure cell: it stays long-horizon there.
    sub = _col(df, "spot_free_substitute", False).fillna(False).astype(bool)
    eff[(mode == "long_horizon") & (proc == "none") & ~sub] = "failure_free"
    eff[(mode == "long_horizon") & (proc == "trace")] = "trace"
    eff[(mode == "long_horizon") & (proc == "event_conditioned")] = "event_unpaired"
    df["eff_mode"] = eff
    df.loc[df["eff_mode"] == "failure_free", "hazard"] = 0.0
    num = pd.Series(0.0, index=df.index)
    den = pd.Series(0.0, index=df.index)
    sb = pd.Series(0.0, index=df.index)
    for role in ("aggregated", "prefill", "decode"):
        if f"{role}_spot_fraction" in df:
            r = _num(_col(df, f"{role}_replicas")).fillna(1.0)
            f = _num(df[f"{role}_spot_fraction"])
            num = num + (f * r).fillna(0.0)
            den = den + r.where(f.notna(), 0.0)
        if f"{role}_standby" in df:
            sb = sb + _num(df[f"{role}_standby"]).fillna(0.0)
    df["spot_frac"] = (num / den.replace(0, np.nan)).round(3)
    df["standby_n"] = sb.astype(int)
    pol = _col(df, "policy", "").map(str).map(policy_short)
    ra = _col(df, "replace_at", "").fillna("").map(str)
    df["policy_variant"] = pol + ra.map(lambda r: f" @{r}" if r else "")
    df["family"] = [
        f"{pv}, spot {s:.0%}, standby {int(b)}" if math.isfinite(s) else f"{pv}, standby {int(b)}"
        for pv, s, b in zip(df["policy_variant"], df["spot_frac"].astype(float), df["standby_n"])
    ]
    ws = _col(df, "weight_source_gbps", None)
    ld = _col(df, "loader", None)
    swr = _col(df, "standby_weights_resident", None)
    df["net_variant"] = [
        (f"{w} Gb/s" if w is not None and str(w) not in ("nan", "None") else "fixed load time")
        + (f", {l}" if l is not None and str(l) not in ("nan", "None") else "")
        + (", standby weights not resident" if str(r) == "False" else "")
        for w, l, r in zip(ws, ld, swr)
    ]
    rd = _col(df, "run_dir", "").map(str)
    df["label"] = [Path(x).name if x else c[:8] for x, c in zip(rd, df["cand"])]
    return df


def apply_filters(df: pd.DataFrame, filters: Sequence[str]) -> pd.DataFrame:
    """``col=value`` (string compare), ``col!=value``, ``col~substring``."""
    for f in filters or []:
        for op in ("!=", "~", "="):
            if op in f:
                col, val = f.split(op, 1)
                if col not in df.columns:
                    raise KeyError(f"filter {f!r}: no column {col!r}")
                s = df[col].map(str)
                m = s.ne(val) if op == "!=" else (s.str.contains(val, regex=False) if op == "~" else s.eq(val))
                df = df[m]
                break
        else:
            raise ValueError(f"filter {f!r}: expected col=value, col!=value or col~substr")
    return df


def default_slo(df: pd.DataFrame) -> Optional[str]:
    names = sorted(c[len("n_slo__"):] for c in df.columns if c.startswith("n_slo__"))
    if not names:
        return None
    return "interactive" if "interactive" in names else names[0]


# ------------------------------------------------------------------------------ context
@dataclass
class Context:
    df: pd.DataFrame  # enriched, filtered, all statuses
    slo: Optional[str]
    q_min: float
    sources: List[dict]
    plan_dir: Optional[Path] = None
    data_root: Optional[Path] = None
    filters: List[str] = field(default_factory=list)
    resamples: int = 2000
    pareto_hazards: Optional[List[float]] = None
    refstats: Optional[Path] = None
    ttft_overheads: List[float] = field(default_factory=lambda: [0.0, 0.3])
    analytic_rk: bool = False
    git: dict = field(default_factory=lambda: {"git_sha": None, "git_dirty": None})
    ledger_sha256: str = ""
    ledger_path: Optional[str] = None
    # q_min provenance (analysis.coverage.resolve_q_min) and the variant class this context is
    # restricted to (None: not partitioned).
    q_min_info: dict = field(default_factory=dict)
    variant: Optional[str] = None
    _cache: Dict[str, object] = field(default_factory=dict)

    @property
    def plan_index(self):
        """The plan join (analysis.coverage.PlanIndex), None without a plan dir."""
        if "plan_index" not in self._cache:
            from ..coverage import PlanIndex

            self._cache["plan_index"] = PlanIndex.load(self.plan_dir) if self.plan_dir else None
        return self._cache["plan_index"]

    def restrict_variant(self, v: str) -> "Context":
        """The same context on variant class ``v`` only (precision partition, results audit)."""
        cache = {k: x for k, x in self._cache.items() if k == "plan_index"}
        return replace(self, df=self.df[E.variant_classes(self.df) == v], variant=v, _cache=cache)

    def with_data(self, data: Optional[pd.DataFrame]) -> Context:
        """Use a prepared ledger frame with fresh computations and the same figure options."""
        if data is None:
            return self
        cache = {k: x for k, x in self._cache.items() if k == "plan_index"}
        return replace(self, df=enrich(data), _cache=cache)

    @property
    def ok(self) -> pd.DataFrame:
        return self.df[self.df["status"].map(str).eq("ok")] if len(self.df) else self.df

    def rows(self, eff_mode, prefer_split: Optional[str] = "heldout") -> tuple:
        """(ok rows of ``eff_mode`` (str or tuple), split label). Uses ``prefer_split`` when such
        rows exist, else every split (labelled as a fallback: there is no held-out set)."""
        modes = (eff_mode,) if isinstance(eff_mode, str) else tuple(eff_mode)
        r = self.ok[self.ok["eff_mode"].isin(modes)] if len(self.ok) else self.ok
        if prefer_split and len(r) and (r["split"] == prefer_split).any():
            return r[r["split"] == prefer_split], prefer_split
        return r, ("all splits (no held-out replications)" if prefer_split else "all splits")

    def slo_definitions(self) -> list:
        from ..outputs import slo_params

        if "slo_definitions" not in self._cache:
            definitions = set()
            for directory in self.ok.get("run_dir", pd.Series(dtype=str)).dropna().unique():
                if self.slo:
                    try:
                        definitions.add(slo_params(directory, self.slo))
                    except KeyError:
                        continue
            self._cache["slo_definitions"] = sorted(definitions)
        return self._cache["slo_definitions"]

    def provenance(self, figure: str, title: str, panels: Dict[str, dict], extra: dict = None) -> dict:
        st = [p.get("status") for p in panels.values()]
        status = "ok" if st and all(s == "ok" for s in st) else ("insufficient" if all(s == "insufficient" for s in st) else "partial")
        d = {
            "schema": "figure_provenance.v1",
            "figure": figure,
            "title": title,
            "status": status,
            "panels": panels,
            "ledger_sha256": self.ledger_sha256,
            "ledger_path": self.ledger_path,
            "sources": self.sources,
            "plan_dir": str(self.plan_dir) if self.plan_dir else None,
            "data_root": str(self.data_root) if self.data_root else None,
            "filters": list(self.filters),
            "slo": self.slo,
            "slo_definitions": [dict(zip(("ttft_base_s", "ttft_per_input_token_s", "tpot_max_s", "max_gap_s"),
                                         (v if math.isfinite(v) else "unbounded" for v in definition)))
                                for definition in self.slo_definitions()],
            "q_min": self.q_min,
            **{k: v for k, v in self.q_min_info.items() if k != "q_min"},
            "variant_partition": self.variant,
            "resamples": self.resamples,
            "ttft_overheads_s": list(self.ttft_overheads),
            "n_rows": int(len(self.df)),
            "n_ok": int(len(self.ok)),
            "runs": self.ok.reindex(columns=["run_id", "planner_key", "run_dir"]).astype(object)
                .where(lambda f: f.notna(), None).drop_duplicates().to_dict("records"),
            "cost_model": "vLLM 0.32-class",
            "generated_by": "python -m analysis figures",
            **self.git,
        }
        if extra:
            d.update(extra)
        return d


def build_context(paths: Sequence[Path], *, slo: Optional[str] = None, q_min: Optional[float] = None, filters=(),
                  resamples: int = 2000, plan_dir: Optional[Path] = None, data_root: Optional[Path] = None,
                  pareto_hazards=None, refstats=None, analytic_rk: bool = False, ledger_out: Optional[Path] = None,
                  ttft_overheads=(0.0, 0.3)) -> Context:
    raw, sources, plan = load(paths, plan_dir)
    ledger_path = None
    if ledger_out is not None and len(raw):
        L.write(raw, ledger_out)
        ledger_path = str(ledger_out)
    overheads = sorted({0.0, *map(float, ttft_overheads or ())})
    frame = S_.add_columns(raw, overheads) if any(o > 0 for o in overheads) else raw
    # Spot-free (all-on-demand) candidates have no failure runs: their failure-free rows stand in
    # at every paired failure cell, in every report path (results audit blocker 3).
    frame = E.with_spot_free(frame)
    df = apply_filters(enrich(frame), filters)
    from ..coverage import resolve_q_min

    # q_min from the plan's spec unless given explicitly; an override is recorded (blocker 2).
    qm = resolve_q_min(plan_dir or plan, q_min)
    ctx = Context(df=df, slo=slo or default_slo(df), q_min=qm.value, sources=sources, plan_dir=plan_dir or plan,
                  data_root=data_root or find_data_root(paths), filters=list(filters), resamples=resamples,
                  pareto_hazards=list(pareto_hazards) if pareto_hazards else None, refstats=refstats,
                  analytic_rk=analytic_rk, ttft_overheads=overheads, q_min_info=qm.as_dict())
    ctx.git = git_info(Path(__file__).resolve().parent)
    ctx.ledger_sha256 = ledger_hash(raw)
    ctx.ledger_path = ledger_path
    return ctx


def write_sidecar(out_dir: Path, name: str, prov: dict) -> Path:
    p = out_dir / f"{name}.json"
    p.write_text(json.dumps(_finite_json(prov), indent=1, sort_keys=True, default=_jsonable, allow_nan=False) + "\n")
    return p


def _finite_json(value):
    if isinstance(value, dict):
        return {k: _finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(v) for v in value]
    if value is pd.NA or (isinstance(value, (float, np.floating)) and not np.isfinite(value)):
        return None
    return value


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, Path):
        return str(x)
    return str(x)
