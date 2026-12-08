"""Run outputs loaders (docs/design/outputs.md §7; contract docs/schemas.md §6.7).

Every frame has the `outputs.v3` shape, whichever binary wrote the run. Directories of the older
schemas are presented in it: `outputs.v2` PP history (`pp_replica_events.parquet`) loads as
``replica_events``, `pp_stages.parquet` as ``pass_stages``, `passes.v1` columns ``pp_seq`` /
``pp_step`` as ``seq`` / ``step``, and a `ts_replica.v1` row (one per replica, attributed to its
leader's instance) as member slot 0 with a null ``replica_id``. `outputs.v1` runs have no replica
history. `load_pp_replica_events` remains as an alias of `load_replica_events`.

Read-only, lazy pyarrow loaders over the run dirs of a runs directory, in place, in the spirit of
`analysis.ledger.load_ledger`. Every frame carries ``run_id`` (the run dir holding the data);
``join=`` attaches columns of `runs_table` (index meta, candidate, summary scalars).

* **The level** of a run is taken from its ``outputs.json`` (missing = ``legacy``), never from
  ``index.jsonl`` ``outputs_level`` (stale after ``backfill-outputs``).
* **Runs with ``outputs.json``** are read as one `pyarrow.dataset` per table, with the column
  types of `tools.common.outputs_schema` (dictionary columns as strings, every column nullable,
  ``slo_fail_{L}`` / ``released_slo_{L}`` for the union of the runs' SLO names; a run without
  an SLO has nulls there).
* **Legacy runs** (no ``outputs.json``; ``level = "legacy"``) are converted: ``requests``,
  ``sessions`` and ``flows`` from ``*.jsonl.zst`` when present (else skipped with a warning),
  with nulls where the old binary never recorded a field (`legacy_requests`); they have no time
  series or actions. ``instance_events`` gets the ``used_pools.v2`` filter, like v1 files.
* **ff_rebill siblings** (search-v3 §3.10) have no run dir: `runs_table` lists them under
  ``planner_key = "<rep>+rebill:<sib>"`` with ``source_run_id`` = the representative. Selecting
  one (by planner key, or by passing `runs_table` rows) returns the representative's data with a
  ``planner_key`` column; its ``ts_role`` cost columns are rescaled per role and bill category
  (`analysis.ff_rebill.rebill_factors`). Requests, replica series and transfer are shared.

``runs`` (every loader) is None (every run dir), a run id or planner key, a list of them, or a
`runs_table` frame (its ``planner_key`` rows). When any selection is by planner key the result
also has ``planner_key``. ``filter`` is a ``pyarrow.dataset`` expression (``ds.field("x") > 1``).

``python -m analysis outputs index RUNS`` writes ``RUNS/outputs_index.parquet`` (files, rows,
footer statistics, for consumers that plan scans; the loaders never read it, so it cannot go
stale under them); ``outputs compact RUNS --out DIR`` writes a hive-partitioned copy
(``DIR/<table>/run_id=<id>/``) for heavy scans, read back with `compact_dataset`.

Table loaders also accept an individual run directory with a manifest.

Selection rules: sizing probes outside the main plan are excluded (as in the ledger); a
`runs_table` frame selects its rows by ``planner_key`` (unindexed dirs by ``run_id``), and rows
without data (skipped, never launched, siblings of non-ok runs) contribute nothing.

Example (each analysis is one line)::

    from analysis import outputs as O
    import pyarrow.dataset as ds
    R = "data/runs/f3"
    runs = O.runs_table(R)                                   # one row per planner key
    req = O.load_requests(R, filter=ds.field("counted"), join=["candidate_key", "mode"])
    # SLO attainment by input-length bucket (summary hist_by labels) per candidate:
    O.slo_attainment(req, "interactive", by=["candidate_key", O.length_bucket(req)])
    # why requests missed:
    req.groupby(["candidate_key", O.miss_reason(req, "interactive")]).size()
    # fleet series around every provider kill (t_rel = t_lo - kill time):
    O.event_aligned(O.load_timeseries(R, "fleet"), O.load_events(R), kind="kill", window=(-300, 900))
    # in-window cost by role and bill category:
    O.cost_by(O.load_timeseries(R, "role"))
    # latency-vs-throughput frontier (per-user tok/s vs committed tok/s per GPU), per candidate:
    O.frontier_points(O.load_requests(R, join=["candidate_key", "gpus"]), O.load_timeseries(R, "fleet"),
                      gpus="gpus", by=["candidate_key"])
"""
from __future__ import annotations

import io
import json
import math
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from tools.common import outputs_schema as S
from tools.common.run_files import read_json as _read_json, read_toml as _read_toml

from .ff_rebill import check_rebill_metadata, require_rebill_eligible

INDEX_FILE = "outputs_index.parquet"
COST_COLS = ("cost_serving_usd", "cost_idle_usd", "cost_standby_usd", "cost_startup_usd", "cost_noticed_usd",
             "cost_refunded_usd")
ACTIVE_COST_COLS = ("cost_serving_usd", "cost_idle_usd", "cost_startup_usd", "cost_noticed_usd", "cost_refunded_usd")
SCOPES = {"fleet": "ts_fleet", "role": "ts_role", "replica": "ts_replica"}
LEGACY_FILES = {"requests": "requests.jsonl.zst", "sessions": "sessions.jsonl.zst", "flows": "flows.jsonl.zst"}
_DEFAULT_JOIN = ("planner_key", "candidate_key", "experiment", "mode", "rep", "split")

RunsArg = Union[None, str, Iterable[str], pd.DataFrame]


class LegacyConversionWarning(UserWarning):
    pass


# ------------------------------------------------------------------------------ catalog
def _entries(runs_dir: Path, plan_dir=None) -> List[dict]:
    """Index entries (latest per planner key, meta rejoined from the main plan as in the ledger),
    plus run dirs without an entry (no planner key)."""
    from . import ledger as L

    if (runs_dir / "manifest.json").is_file():
        manifest = _read_json(runs_dir / "manifest.json") or {}
        return [{"planner_key": None, "run_id": manifest.get("run_id") or runs_dir.name,
                 "dir": ".", "status": manifest.get("status"), "meta": {}, "_unindexed": True}]

    out = []
    for entry, d in L._discover_runs(runs_dir, plan_dir, require_summary=True):
        if entry is not None:
            out.append(entry)
        else:
            out.append({"planner_key": None, "run_id": d.name, "dir": d.name, "status": None,
                        "meta": {}, "_unindexed": True})
    return out


class _Run:
    """One selectable unit: a run dir, or an ff_rebill sibling pointing at its representative's."""

    __slots__ = ("key", "run_id", "dir", "outputs", "sib_table", "_factors", "_window")

    def __init__(self, key, run_id, d, outputs, sib_table=None):
        self.key, self.run_id, self.dir, self.outputs, self.sib_table = key, run_id, d, outputs, sib_table
        self._factors = None
        self._window = None

    @property
    def level(self) -> str:
        return self.outputs["level"] if self.outputs else "legacy"

    @property
    def schema(self) -> Optional[str]:
        """The run's outputs schema (None for a legacy run without ``outputs.json``)."""
        return self.outputs.get("schema", S.V1_OUTPUTS_SCHEMA) if self.outputs else None

    def file(self, table: str) -> str:
        """The file name of ``table`` under this run's outputs schema."""
        return S.table_file(table, self.schema)[0]

    @property
    def slo_names(self) -> List[str]:
        if self.outputs:
            return list(self.outputs["slo_names"])
        return [s["name"] for s in _run_slos(self.dir)]

    def has(self, table: str) -> bool:
        if self.outputs:
            return self.file(table) in self.outputs["files"]
        return table in LEGACY_FILES and (self.dir / LEGACY_FILES[table]).is_file()

    def window(self) -> Tuple[float, float]:
        if self._window is None:
            s = _read_json(self.dir / "summary.json") or {}
            w = s.get("window")
            if not w:
                cfg = _read_toml(self.dir / "run.toml") or {}
                ww = cfg.get("windows") or {}
                w = [ww.get("t_warm_s", math.nan), ww.get("t_end_s", math.nan)]
            self._window = (float(w[0]), float(w[1]))
        return self._window

    def factors(self) -> Optional[Dict[str, tuple]]:
        """ff_rebill per-role (active, standby) cost factors; None for a real run."""
        if self.sib_table is None:
            return None
        if self._factors is None:
            from .ff_rebill import rebill_factors

            self._factors = rebill_factors(_rebill_cfg(self.dir), self.sib_table)
        return self._factors


def _rebill_cfg(run_dir: Path) -> dict:
    cfg = _read_toml(run_dir / "run.toml")
    if cfg is None:
        raise FileNotFoundError(f"{run_dir}/run.toml: needed to re-bill an ff_rebill sibling")
    if (run_dir / "provider.toml").is_file():
        cfg["provider"] = str(run_dir / "provider.toml")
    return cfg


def _run_slos(run_dir: Path) -> List[dict]:
    return list((_read_toml(Path(run_dir) / "run.toml") or {}).get("slo") or [])


def _sibling_key(planner_key: str, sib_candidate: str) -> str:
    return f"{planner_key}+rebill:{sib_candidate}"


_CATALOG_CACHE: Optional[dict] = None


@contextmanager
def cached_catalog():
    """Within the block, each (runs dir, plan dir) is catalogued once and reused by every loader
    call (`runs_table`, `load_requests`, `load_timeseries`, ...). For batch readers of a stable
    runs dir; outside the block every call re-reads the run dirs, as before."""
    global _CATALOG_CACHE
    prev = _CATALOG_CACHE
    if prev is None:
        _CATALOG_CACHE = {}
    try:
        yield
    finally:
        _CATALOG_CACHE = prev


def _catalog(runs_dir, plan_dir=None) -> Tuple[List[_Run], set, Dict[str, List[_Run]]]:
    """(real runs, every planner key of the index incl. siblings, planner_key -> units with data).
    The level is always read from each run's outputs.json (never from the index or a persistent
    cache: backfill-outputs rewrites outputs.json and leaves index.jsonl alone); `cached_catalog`
    memoises it for the duration of one batch read only."""
    runs_dir = Path(runs_dir).resolve()
    if _CATALOG_CACHE is not None:
        pk = [plan_dir] if isinstance(plan_dir, (str, Path)) else list(plan_dir or [])
        ck = (str(runs_dir), tuple(str(Path(x).resolve()) for x in pk))
        if ck not in _CATALOG_CACHE:
            _CATALOG_CACHE[ck] = _catalog_uncached(runs_dir, plan_dir)
        return _CATALOG_CACHE[ck]
    return _catalog_uncached(runs_dir, plan_dir)


def _catalog_uncached(runs_dir: Path, plan_dir=None) -> Tuple[List[_Run], set, Dict[str, List[_Run]]]:
    real: Dict[str, _Run] = {}
    known: set = set()
    by_key: Dict[str, List[_Run]] = {}
    for e in _entries(runs_dir, plan_dir):
        k = e.get("planner_key")
        fs = (e.get("meta") or {}).get("ff_siblings")
        if isinstance(fs, str):
            fs = json.loads(fs)
        if fs:
            check_rebill_metadata(e.get("meta") or {})
        if k is not None:
            known.add(k)
            known.update(_sibling_key(k, s["candidate_key"]) for s in fs or [])
        if not e.get("dir"):
            continue
        d = (runs_dir / e["dir"]).resolve()
        if not d.is_dir():
            continue
        rid = e.get("run_id") or d.name
        if rid not in real:
            real[rid] = _Run(None, rid, d, _read_json(d / "outputs.json"))
        r = real[rid]
        if k is not None:
            if r.key is None:
                r.key = k
            by_key.setdefault(k, []).append(r)
            if e.get("status") == "ok":  # a sibling of a non-ok run has no data (ff_rebill.expand)
                for s in fs or []:
                    require_rebill_eligible(_rebill_cfg(d), s["table"])
                    sk = _sibling_key(k, s["candidate_key"])
                    by_key[sk] = [_Run(sk, rid, d, r.outputs, s["table"])]
    return list(real.values()), known, by_key


def _resolve(runs_dir, runs: RunsArg, plan_dir=None) -> Tuple[List[_Run], bool]:
    """Selected units and whether the result is keyed by planner key.

    A `runs_table` frame selects its rows: by ``planner_key`` where set, else (unindexed run
    dirs) by ``run_id``; rows without data (skipped, never launched, siblings of non-ok runs)
    contribute nothing. A planner key of the index without data likewise selects nothing; an
    unknown id or key raises KeyError."""
    real, known, by_key = _catalog(runs_dir, plan_dir)
    if runs is None:
        return real, False
    if isinstance(runs, pd.DataFrame):
        pk = runs["planner_key"] if "planner_key" in runs.columns else pd.Series(None, index=runs.index, dtype=object)
        ri = runs["run_id"] if "run_id" in runs.columns else pd.Series(None, index=runs.index, dtype=object)
        sel = []
        for k, r in zip(pk.tolist(), ri.tolist()):
            if isinstance(k, str):
                sel.append(k)
            elif isinstance(r, str):
                sel.append(r)
        runs = sel
    if isinstance(runs, str):
        runs = [runs]
    by_id = {r.run_id: r for r in real}
    out, keyed, seen = [], False, set()
    for x in runs:
        if x in known and x not in by_key:
            keyed = True  # in the index, but no run dir (skipped / infeasible / non-ok sibling)
            continue
        if x in by_key:
            for r in by_key[x]:
                unit = r if r.sib_table is not None else _Run(x, r.run_id, r.dir, r.outputs)
                if (x, r.run_id) not in seen:
                    out.append(unit)
                    seen.add((x, r.run_id))
            keyed = True
        elif x in by_id:
            if (by_id[x].key, x) not in seen:
                out.append(by_id[x])
                seen.add((by_id[x].key, x))
        else:
            raise KeyError(f"{runs_dir}: no run id or planner key {x!r}")
    return out, keyed


# ------------------------------------------------------------------------------ runs_table
def runs_table(runs_dir, plan_dir=None, *, summary: bool = True) -> pd.DataFrame:
    """One row per planner key (plus run dirs without an index entry, planner_key null):
    ``planner_key, run_id, source_run_id, run_dir, status, reason, experiment, candidate_key,
    mode, rep, split, meta_*, axis_*``; the outputs columns ``level`` (``legacy`` without
    outputs.json), ``workload_form, roles, slo_names, dt_fleet_s, dt_role_s, dt_replica_s,
    files, spotlab, backfilled_from``; the candidate columns of ``run.toml``; with ``summary``,
    the ledger's scalar summary columns (``t_warm_s, t_end_s, bill_*, cost, n_counted, q__<L>``…)
    and ``gpus`` (billed GPUs incl. standby instances, `_gpus_of`). ff_rebill siblings are expanded (``run_id`` null,
    ``source_run_id`` = the representative, bills re-priced as in the ledger,
    ``rebill_factors`` = JSON {role: [active, standby]})."""
    from . import ledger as L
    from .ff_rebill import rebill_row

    runs_dir = Path(runs_dir).resolve()
    rows = []
    for e in _entries(runs_dir, plan_dir):
        d = (runs_dir / e["dir"]).resolve() if e.get("dir") else None
        meta = e.get("meta") or {}
        row = {"planner_key": e.get("planner_key"), "run_id": e.get("run_id"), "source_run_id": None,
               "run_dir": str(d) if d is not None else None, "status": e.get("status"), "reason": e.get("reason") or ""}
        row.update(L._meta_columns(meta))
        for k in ("experiment", "mode", "rep", "split", "candidate_key"):
            row[k] = meta.get(k)
        if d is not None and d.is_dir():
            m = _read_json(d / "manifest.json") or {}
            row["run_id"] = row["run_id"] or m.get("run_id") or d.name
            row["source_run_id"] = row["run_id"]
            for k in ("experiment", "mode", "rep", "split"):
                if row.get(k) is None:
                    row[k] = m.get(k)
            if row["candidate_key"] is None:
                row["candidate_key"] = m.get("candidate_id")
            if row["status"] is None:
                row["status"] = m.get("status")
            row.update(_outputs_columns(_read_json(d / "outputs.json"), d))
            cfg = _read_toml(d / "run.toml") or {}
            if cfg.get("candidate"):
                row.update(L.candidate_columns(cfg["candidate"], cfg.get("roles") or {}))
                row["gpus"] = _gpus_of(cfg["candidate"], _instance_gpus(d))
            if summary:
                s = _read_json(d / "summary.json")
                if s:
                    sc = L.summary_columns(s)
                    for k in ("hist_ttft", "hist_tpot", "hist_max_gap", "hist_e2e", "daily", "event"):
                        sc.pop(k, None)
                    row.update(sc)
        rows.append(row)
    sib_rows = []
    for row in rows:
        fs = row.get("meta_ff_siblings")
        if not fs or row.get("run_dir") is None:
            continue
        check_rebill_metadata({"ff_rebill_eligible": row.get("meta_ff_rebill_eligible")})
        sibs = json.loads(fs) if isinstance(fs, str) else fs
        for s in sibs or []:
            sk = _sibling_key(row["planner_key"], s["candidate_key"])
            if row.get("status") == "ok" and summary and "bill_total" in row:
                r = rebill_row(pd.Series(row), _rebill_cfg(Path(row["run_dir"])), s["candidate_key"], s["table"])
            else:
                # the representative's *_spec stay (serving identity), as in ff_rebill.rebill_row
                r = {k: v for k, v in row.items() if not k.startswith(_CAND_PREFIXES) or k.endswith("_spec")}
                r.update(meta_candidate_key=s["candidate_key"], candidate_id=s["candidate_key"],
                         rebilled_from=row.get("planner_key"), planner_key=sk, meta_ff_siblings=None, run_id=None)
                r.update(L.candidate_columns(s["table"]))
            r["run_id"] = None
            r["source_run_id"] = row["source_run_id"] if row.get("status") == "ok" else None
            r["candidate_key"] = s["candidate_key"]
            r["gpus"] = _gpus_of(s["table"], _instance_gpus(Path(row["run_dir"])))
            if row.get("status") == "ok":
                from .ff_rebill import rebill_factors

                f = rebill_factors(_rebill_cfg(Path(row["run_dir"])), s["table"])
                r["rebill_factors"] = json.dumps({k: list(v) for k, v in f.items()}, sort_keys=True)
            sib_rows.append(r)
    df = pd.DataFrame(rows + sib_rows)
    if len(df):
        df = df.sort_values(["planner_key", "run_id"], na_position="last", kind="stable").reset_index(drop=True)
    return df


_CAND_PREFIXES = ("aggregated_", "prefill_", "decode_", "policy", "pd_ratio", "replace_at", "variant",
                  "scheduler_profile")


def _gpus_of(cand: dict, instance_gpus: Optional[Dict[str, int]] = None) -> Optional[int]:
    """Billed GPUs: Σ over roles of the active and standby instances × GPUs per instance.

    Active instances are ⌈replicas / (GPUs per instance // TP)⌉ for single-instance replicas and
    replicas × PP for PP groups; standby counts are physical instances (``standby``, or the
    ``standby`` slots of ``market_mix``). ``instance_gpus`` maps instance type → GPUs per instance
    (the run's provider, `_instance_gpus`); for a type it does not know, a role counts
    replicas × TP × PP and its standby instances as TP × PP GPUs each (one replica's GPUs)."""
    from tools.planner.layout import MarketCounts

    n = 0
    for r in S.ROLES:
        rc = cand.get(r)
        if not rc or "replicas" not in rc:
            continue
        reps, tp, pp = int(rc["replicas"]), int(rc.get("tp", 1) or 1), int(rc.get("pp", 1) or 1)
        standby = MarketCounts.from_mix(rc["market_mix"]).total("standby") if rc.get("market_mix") \
            else int(rc.get("standby", 0) or 0)
        g = (instance_gpus or {}).get(rc.get("instance_type"))
        if g:
            active = reps * pp if pp > 1 else math.ceil(reps / max(g // tp, 1))
            n += (active + standby) * g
        else:
            n += (reps + standby) * tp * pp
    return n or None


def _instance_gpus(run_dir: Path) -> Dict[str, int]:
    """Instance type → GPUs per instance from the run's ``provider.toml`` (else the provider file
    ``run.toml`` names); empty when neither is readable."""
    d = Path(run_dir)
    prov = _read_toml(d / "provider.toml")
    if prov is None:
        cfg = _read_toml(d / "run.toml") or {}
        prov = _read_toml(Path(cfg["provider"])) if isinstance(cfg.get("provider"), str) else None
    return {it["name"]: int(it["gpus"]) for it in (prov or {}).get("instance_type") or []
            if "name" in it and "gpus" in it}


def _outputs_columns(o: Optional[dict], d: Path) -> dict:
    if o is None:
        return {"level": "legacy", "workload_form": "session" if (d / "sessions.jsonl.zst").is_file() else None,
                "roles": None, "slo_names": [s["name"] for s in _run_slos(d)], "dt_fleet_s": None, "dt_role_s": None,
                "dt_replica_s": None, "files": sorted(f for f in LEGACY_FILES.values() if (d / f).is_file()),
                "spotlab": None, "backfilled_from": None}
    dt = o.get("dt_s") or {}
    return {"level": o["level"], "workload_form": o.get("workload_form"), "roles": list(o.get("roles") or []),
            "slo_names": list(o.get("slo_names") or []), "dt_fleet_s": dt.get("fleet"), "dt_role_s": dt.get("role"),
            "dt_replica_s": dt.get("replica"), "files": sorted(o.get("files") or {}), "spotlab": o.get("spotlab"),
            "backfilled_from": json.dumps(o["backfilled_from"], sort_keys=True) if o.get("backfilled_from") else None}


# ------------------------------------------------------------------------------ schemas
def view_schema(table: str, slo_names: Sequence[str]) -> pa.Schema:
    """The loader schema of a table: the frozen schema with every field nullable (legacy runs
    and runs without an SLO have nulls), dictionary columns as strings."""
    return pa.schema([pa.field(f.name, f.type, nullable=True) for f in S.arrow_schema(table, slo_names)])


def _union_slos(units: Sequence[_Run]) -> List[str]:
    out: List[str] = []
    for u in units:
        for n in u.slo_names:
            if n not in out:
                out.append(n)
    return out


# ------------------------------------------------------------------------------ legacy conversion
def _read_jsonl_zst(p: Path) -> List[dict]:
    import zstandard

    with open(p, "rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as r:
        return [json.loads(l) for l in io.TextIOWrapper(r, encoding="utf-8") if l.strip()]


def _split_id(s: Optional[str]) -> Tuple[Optional[int], Optional[str]]:
    if s is None:
        return None, None
    c, _, rest = str(s).partition("/")
    return int(c), rest


def legacy_slo_mask(r: dict, slo: dict) -> Optional[int]:
    """slo_fail bitmask of one legacy request line, recomputed in f64 from its metrics and the
    run's ``[[slo]]`` entry; None when the recomputation disagrees with the recorded
    ``slo_ok_by_L`` (e.g. ``max_gap_s`` null because patch 11 was absent)."""
    ok = (r.get("slo_ok_by_L") or {}).get(slo["name"])
    if r.get("status") != "completed":
        m = S.SLO_NOT_COMPLETED
    else:
        m = _mask_one(r.get("ttft_s"), r.get("tpot_s"), r.get("max_gap_s"), r.get("input_tokens") or 0, slo)
    if ok is None or (m == 0) == bool(ok):
        return m
    return None


def _slo_terms(slo: dict) -> Tuple[float, float, float, float]:
    t = slo.get("ttft") or {}
    return (float(t.get("a_s", math.inf)), float(t.get("b_s_per_input_token", 0.0)),
            float(slo.get("tpot_max_s", math.inf)), float(slo.get("max_gap_g_s", math.inf)))


def _mask_one(ttft, tpot, gap, n_in, slo) -> int:
    a, b, tmax, g = _slo_terms(slo)
    m = 0
    if ttft is None or ttft > a + b * n_in:
        m |= S.SLO_TTFT
    if tpot is not None and tpot > tmax:
        m |= S.SLO_TPOT
    if gap is not None and gap > g:
        m |= S.SLO_GAP
    return m


def legacy_requests(run_dir, slo_names: Optional[Sequence[str]] = None) -> Optional[pa.Table]:
    """``requests.jsonl.zst`` of a legacy run as a `view_schema("requests")` table (None if the
    run has no such file). Recorded fields map 1:1 (latencies cast to f32 like the v1 writer);
    fields the old binary never wrote are null: ``class, final_s, output_tokens`` (target),
    ``decode_cached_tokens, num_preemptions``, the timing split (``buffer_s`` … ``handoff_done_s``),
    the serving location (``instance, worker, prefill_*``) and ``migration_bytes``.
    ``slo_fail_{L}`` is recomputed (`legacy_slo_mask`; null where it cannot be).
    ``unreleased`` lines (old closed-loop files) are dropped: requests.v3 holds released
    requests only. Rows are sorted as requests.v3."""
    p = Path(run_dir) / LEGACY_FILES["requests"]
    if not p.is_file():
        return None
    slos = {s["name"]: s for s in _run_slos(Path(run_dir))}
    names = list(slo_names) if slo_names is not None else list(slos)
    lines = [r for r in _read_jsonl_zst(p) if r.get("status") != "unreleased"]
    rows = []
    bad = 0
    for r in lines:
        copy, rid = _split_id(r["id"])
        unit = r.get("unit")
        o = {"copy": copy, "req_id": rid, "unit": None if unit in (None, r["id"]) else _split_id(unit)[1],
             "thread": r.get("thread"), "model": r.get("model"), "streaming": r.get("streaming"), "class": None,
             "release_s": r.get("release_s"), "counted": r.get("counted"), "status": r.get("status"),
             "attempts": r.get("attempts"), "input_tokens": r.get("input_tokens"),
             "delivered_tokens": r.get("output_tokens_delivered"),
             "cached_tokens": list(r.get("cached_tokens_per_attempt") or []),
             "ttft_s": r.get("ttft_s"), "tpot_s": r.get("tpot_s"), "max_gap_s": r.get("max_gap_s"), "e2e_s": r.get("e2e_s"),
             "stall_count": r.get("stall_count"),
             "recovery": [{"t_s": x["t_s"], "kind": x["kind"], "instance": x.get("instance")} for x in r.get("recovery") or []],
             "recovery_path": r.get("recovery_path"), "migration_queue_s": r.get("migration_queue_s"),
             "migration_pause_s": r.get("migration_pause_s")}
        for L in names:
            m = legacy_slo_mask(r, slos[L]) if L in slos else None
            bad += m is None and L in slos
            o[f"slo_fail_{L}"] = m
        rows.append(o)
    if bad:
        warnings.warn(f"{run_dir}: {bad} legacy slo_fail values could not be recomputed (null)", LegacyConversionWarning)
    rows.sort(key=lambda o: (o["copy"], o["req_id"].encode()))
    return pa.Table.from_pylist(rows, schema=view_schema("requests", names))


def legacy_sessions(run_dir, slo_names: Optional[Sequence[str]] = None) -> Optional[pa.Table]:
    """``sessions.jsonl.zst`` as a `view_schema("sessions")` table. ``slo_fail_{L}`` is 0 for a
    session that met the SLO and null otherwise (the old file has no failure bits)."""
    p = Path(run_dir) / LEGACY_FILES["sessions"]
    if not p.is_file():
        return None
    names = list(slo_names) if slo_names is not None else [s["name"] for s in _run_slos(Path(run_dir))]
    rows = []
    for r in _read_jsonl_zst(p):
        copy, unit = _split_id(r["id"])
        o = {"copy": copy, "unit": unit, **{k: r.get(k) for k in ("start_s", "turns_total", "turns_released",
                                                                   "turns_completed", "status", "makespan_s",
                                                                   "rec_makespan_s", "counted")}}
        for L in names:
            ok = (r.get("slo_ok_by_L") or {}).get(L)
            o[f"slo_fail_{L}"] = 0 if ok else None
        rows.append(o)
    rows.sort(key=lambda o: (o["copy"], o["unit"].encode()))
    return pa.Table.from_pylist(rows, schema=view_schema("sessions", names))


def legacy_flows(run_dir) -> Optional[pa.Table]:
    """``flows.jsonl.zst`` as a `view_schema("flows")` table (hand-off ``request`` split into
    ``copy``/``req_id``). Old files may carry a DP rank, not the leader, in ``worker``."""
    p = Path(run_dir) / LEGACY_FILES["flows"]
    if not p.is_file():
        return None
    sch = view_schema("flows", [])
    rows = []
    for r in _read_jsonl_zst(p):
        o = {k: r.get(k) for k in sch.names}
        o["copy"], o["req_id"] = _split_id(r.get("request"))
        rows.append(o)
    rows.sort(key=lambda o: (o["start_s"], o["id"]))
    return pa.Table.from_pylist(rows, schema=sch)


_LEGACY = {"requests": legacy_requests, "sessions": legacy_sessions, "flows": lambda d, _n=None: legacy_flows(d)}


# ------------------------------------------------------------------------------ datasets
def _with_run_id(sch: pa.Schema) -> pa.Schema:
    return sch.append(pa.field("run_id", pa.string()))


def table_dataset(runs_dir, table: str, runs: RunsArg = None, *, legacy: bool = True, plan_dir=None,
                  _units=None, _slos=None) -> ds.Dataset:
    """A lazy dataset of one outputs-v1 table over the selected runs, in place, with ``run_id``
    from the path (`view_schema` plus ``run_id``). Legacy runs are converted in memory
    (``requests``/``sessions``/``flows`` only). Units selected twice (ff_rebill siblings) appear
    once: the dataset is keyed by run_id."""
    table = S.table_name(table)
    runs_dir = Path(runs_dir).resolve()  # unit dirs are resolved too (relative / absolute / symlinked)
    units = _units if _units is not None else _resolve(runs_dir, runs, plan_dir)[0]
    uniq = list({u.run_id: u for u in units}.values())
    slos = (_slos if _slos is not None else _union_slos(uniq)) if any(c.per_slo for c in S.COLUMNS[table]) else []
    sch = _with_run_id(view_schema(table, slos))
    direct, other, mem = [], [], []
    for u in uniq:
        if u.outputs is not None:
            if not u.has(table):
                continue
            p = u.dir / u.file(table)
            # Files whose columns were renamed since (passes.v1) cannot be scanned under the v3
            # schema: they are read eagerly and renamed. Columns only added since read as null.
            lazy = (u.dir.parent == runs_dir and u.dir.name == u.run_id
                    and (u.schema == S.OUTPUTS_SCHEMA or table not in S.LEGACY_RENAMES))
            (direct if lazy else other).append((u, p))
        elif legacy and table in _LEGACY:
            if not u.has(table):
                if table == "requests":
                    warnings.warn(f"{u.dir}: legacy run without {LEGACY_FILES[table]}: skipped", LegacyConversionWarning)
                continue
            t = _LEGACY[table](u.dir, slos)
            mem.append(_append_run_id(t, u.run_id).select(sch.names).cast(sch))
    parts = []
    if direct:
        parts.append(ds.dataset([str(p) for _, p in direct], schema=sch, format="parquet",
                                partitioning=ds.DirectoryPartitioning(pa.schema([("run_id", pa.string())])),
                                partition_base_dir=str(runs_dir)))
    for u, p in other:  # hand-made layouts (dir not named by its run id), renamed columns: read eagerly
        if u.schema != S.OUTPUTS_SCHEMA and table in S.LEGACY_RENAMES:
            old = {v: k for k, v in S.LEGACY_RENAMES[table].items()}
            t = _conform(pq.read_table(p).rename_columns([old.get(n, n) for n in pq.read_schema(p).names]),
                         view_schema(table, slos))
        else:
            t = ds.dataset(str(p), schema=view_schema(table, slos), format="parquet").to_table()
        mem.append(_append_run_id(t, u.run_id))
    if mem:
        parts.append(ds.dataset(pa.concat_tables(mem)))
    if not parts:
        return ds.dataset(sch.empty_table())
    return parts[0] if len(parts) == 1 else ds.dataset(parts)


def _append_run_id(t: pa.Table, run_id: str) -> pa.Table:
    return t.append_column("run_id", pa.array([run_id] * t.num_rows, pa.string()))


def requests_dataset(runs_dir, run_ids: RunsArg = None, **kw) -> ds.Dataset:
    """`table_dataset` of ``requests`` (design §7)."""
    return table_dataset(runs_dir, "requests", run_ids, **kw)


def compact_dataset(compact_dir, table: str) -> ds.Dataset:
    """A table of an ``outputs compact`` copy (hive-partitioned by run_id)."""
    return ds.dataset(str(Path(compact_dir) / table), format="parquet",
                      partitioning=ds.partitioning(pa.schema([("run_id", pa.string())]), flavor="hive"))


# ------------------------------------------------------------------------------ loaders
def _load(runs_dir, table, runs, columns, filter, join, legacy, plan_dir) -> pd.DataFrame:
    units, keyed = _resolve(Path(runs_dir), runs, plan_dir)
    d = table_dataset(runs_dir, table, legacy=legacy, _units=units)
    cols = None
    if columns is not None:
        cols = list(dict.fromkeys(["run_id"] + [c for c in columns if c != "run_id"]))
    df = d.to_table(columns=cols, filter=filter).to_pandas()
    df = _key(df, units, keyed)
    return _join(df, runs_dir, join, plan_dir)


def _key(df: pd.DataFrame, units: Sequence[_Run], keyed: bool) -> pd.DataFrame:
    """Expands rows to planner keys when the selection was keyed (siblings share data)."""
    if not keyed:
        if "run_id" in df.columns:
            df = df[["run_id"] + [c for c in df.columns if c != "run_id"]]
        return df.reset_index(drop=True)
    m = pd.DataFrame({"planner_key": pd.Series([u.key for u in units], dtype=object),
                      "run_id": pd.Series([u.run_id for u in units], dtype=df["run_id"].dtype if "run_id" in df else object)})
    out = m.merge(df, on="run_id", how="inner", sort=False)
    return out[["run_id", "planner_key"] + [c for c in out.columns if c not in ("run_id", "planner_key")]]


def _join(df: pd.DataFrame, runs_dir, join, plan_dir) -> pd.DataFrame:
    if not join:
        return df
    cols = list(_DEFAULT_JOIN) if join is True else list(join)
    rt = runs_table(runs_dir, plan_dir, summary=not all(c in _NO_SUMMARY for c in cols))
    missing = [c for c in cols if c not in rt.columns]
    if missing:
        raise KeyError(f"join: no runs_table columns {missing}")
    add = [c for c in cols if c not in df.columns]
    if not add:
        return df
    # by run_id: the first (sorted) planner key of each run dir, unindexed dirs included
    by_run = rt[rt["run_id"].notna()].drop_duplicates("run_id")[["run_id"] + [c for c in add if c != "run_id"]]
    if "planner_key" not in df.columns:
        return df.merge(by_run, on="run_id", how="left", sort=False)
    # keyed rows join on planner_key; rows of unindexed dirs (planner_key null) on run_id, never
    # on a null key (pandas matches None == None)
    df = df.assign(_i=np.arange(len(df)))
    has = df["planner_key"].notna()
    right = rt[rt["planner_key"].notna()][["planner_key"] + [c for c in add if c != "planner_key"]]
    out = pd.concat([df[has].merge(right, on="planner_key", how="left", sort=False),
                     df[~has].merge(by_run, on="run_id", how="left", sort=False)], ignore_index=True, sort=False)
    return out.sort_values("_i", kind="stable").drop(columns="_i").reset_index(drop=True)


_NO_SUMMARY = {"planner_key", "run_id", "source_run_id", "run_dir", "status", "reason", "experiment",
               "candidate_key", "mode", "rep", "split", "level", "workload_form", "roles", "slo_names", "gpus"}


def load_requests(runs_dir, run_ids: RunsArg = None, columns: Optional[Sequence[str]] = None, filter=None, *,
                  join=None, legacy: bool = True, plan_dir=None) -> pd.DataFrame:
    """``requests`` of the selected runs as one frame (``run_id`` first). ``columns`` / ``filter``
    are pushed down to Parquet. Legacy runs convert ``requests.jsonl.zst`` (`legacy_requests`)
    and are skipped with a warning without it; ``legacy=False`` skips them silently."""
    return _load(runs_dir, "requests", run_ids, columns, filter, join, legacy, plan_dir)


def load_sessions(runs_dir, run_ids: RunsArg = None, columns=None, filter=None, *, join=None, legacy=True,
                  plan_dir=None) -> pd.DataFrame:
    """``sessions`` (closed-loop runs only)."""
    return _load(runs_dir, "sessions", run_ids, columns, filter, join, legacy, plan_dir)


def load_flows(runs_dir, run_ids: RunsArg = None, columns=None, filter=None, *, join=None, legacy=True,
               plan_dir=None) -> pd.DataFrame:
    """``flows`` (``full`` level, or legacy ``flows.jsonl.zst``)."""
    return _load(runs_dir, "flows", run_ids, columns, filter, join, legacy, plan_dir)


def load_replica_events(runs_dir, run_ids: RunsArg = None, columns=None, filter=None, *,
                        join=None, plan_dir=None) -> pd.DataFrame:
    """Replica execution history (``replica_events``; every role of an `outputs.v3` run, the PP
    roles of an `outputs.v2` run, nothing for older runs). Join worker attribution within each
    run on ``(run_id, worker)``. ``failure_json`` is as written: `outputs_schema.failure_record`
    parses a cell of either schema into the v3 shape."""
    return _load(runs_dir, "replica_events", run_ids, columns, filter, join, False, plan_dir)


load_pp_replica_events = load_replica_events  # pre-convergence name


def load_timeseries(runs_dir, scope: str = "fleet", run_ids: RunsArg = None, columns=None, filter=None, *,
                    join=None, window_only: bool = False, plan_dir=None) -> pd.DataFrame:
    """``ts_fleet`` / ``ts_role`` / ``ts_replica`` (``scope`` fleet / role / replica) of the
    selected runs (legacy runs have none). ``ts_replica`` has one row per member of a replica
    (``member_slot``); the execution's gauges and counters repeat on each member row, so take
    ``member_slot == 0`` for per-replica or fleet totals (`replica_rows`). Runs older than
    `outputs.v3` have one row per replica: they read as ``member_slot`` 0, ``replica_id`` null. ``ts_role`` and ``ts_replica`` gain the derived
    ``dt_s`` and ``in_window`` of ``ts_fleet`` (from the run's window); ``window_only`` keeps
    in-window rows. Keyed ff_rebill siblings get their ``ts_role`` cost columns rescaled
    (``cost_total_usd`` recomputed); everything else is the representative's."""
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {sorted(SCOPES)}")
    table = SCOPES[scope]
    units, keyed = _resolve(Path(runs_dir), run_ids, plan_dir)
    d = table_dataset(runs_dir, table, legacy=False, _units=units)
    derived = () if table == "ts_fleet" else _DERIVED
    rescale = keyed and table == "ts_role" and any(u.sib_table is not None for u in units)
    cols = None
    if columns is not None:
        need = ["run_id", "t_lo", "t_hi"] + (["in_window"] if table == "ts_fleet" else []) + \
            (["role"] + list(COST_COLS) + ["cost_total_usd"] if rescale else [])
        cols = list(dict.fromkeys(need + [c for c in columns if c not in derived]))
    # The filter is evaluated on the values returned: after the sibling cost rescale, and on the
    # derived columns. It is pushed down to Parquet only when neither applies.
    post = None
    if filter is not None and rescale:
        post, df = filter, d.to_table().to_pandas()
    else:
        try:
            df = d.to_table(columns=cols, filter=filter).to_pandas()
        except (pa.ArrowInvalid, pa.ArrowTypeError):  # a filter on a derived column
            if filter is None:
                raise
            post, df = filter, d.to_table().to_pandas()
    if table != "ts_fleet" and len(df):
        w = pd.DataFrame([(u.run_id,) + u.window() for u in {u.run_id: u for u in units}.values()],
                         columns=["run_id", "_w0", "_w1"])
        df = df.merge(w, on="run_id", how="left", sort=False)
        df["dt_s"] = (df["t_hi"] - df["t_lo"]).astype("float32")
        df["in_window"] = (df["_w0"] <= df["t_lo"]) & (df["t_hi"] <= df["_w1"])
        df = df.drop(columns=["_w0", "_w1"])
    elif table != "ts_fleet":
        df["dt_s"] = pd.Series(dtype="float32")
        df["in_window"] = pd.Series(dtype=bool)
    if "member_slot" in df.columns:  # ts_replica.v1 rows: the replica's one row
        df["member_slot"] = df["member_slot"].fillna(0).astype("uint16")
    df = _key(df, units, keyed)
    if rescale and len(df):
        df = _rescale_costs(df, units)
    if post is not None:
        df = _apply_filter(df, post)
    if window_only:
        df = df[df["in_window"].astype(bool)].reset_index(drop=True)
    if columns is not None:
        keep = ["run_id"] + (["planner_key"] if "planner_key" in df.columns else []) + list(columns)
        df = df[list(dict.fromkeys(keep))]
    return _join(df, runs_dir, join, plan_dir)


_DERIVED = ("dt_s", "in_window")


def replica_rows(ts_replica: pd.DataFrame) -> pd.DataFrame:
    """One row per (interval, replica) of a ``ts_replica`` frame: the member-slot-0 rows, which
    carry the execution's gauges and counters once."""
    return ts_replica[ts_replica["member_slot"] == 0].reset_index(drop=True)


def _apply_filter(df: pd.DataFrame, expr) -> pd.DataFrame:
    """A pyarrow.dataset expression evaluated on a pandas frame."""
    if not len(df):
        return df
    t = pa.Table.from_pandas(df, preserve_index=False)
    return ds.dataset(t).to_table(filter=expr).to_pandas().reset_index(drop=True)


def _rescale_costs(df: pd.DataFrame, units: Sequence[_Run]) -> pd.DataFrame:
    df = df.copy()
    for u in units:
        f = u.factors()
        if f is None:
            continue
        sel = df["planner_key"] == u.key
        for role, (fa, fs) in f.items():
            m = sel & (df["role"] == role)
            for c in ACTIVE_COST_COLS:
                df.loc[m, c] = df.loc[m, c] * fa
            df.loc[m, "cost_standby_usd"] = df.loc[m, "cost_standby_usd"] * fs
        df.loc[sel, "cost_total_usd"] = (df.loc[sel, list(COST_COLS[:5])].sum(axis=1)
                                         - df.loc[sel, "cost_refunded_usd"])
    return df


def load_events(runs_dir, run_ids: RunsArg = None, kinds: Optional[Sequence[str]] = None, *, join=None,
                plan_dir=None) -> pd.DataFrame:
    """``instance_events.jsonl`` ∪ ``actions.parquet``, one row per event, sorted by
    (run_id, t_s), instance events first at equal times. Columns: ``run_id, t_s, source``
    (``instance_event`` / ``action``), ``kind, instance, event_id``, the actions columns
    (``dst_instance, worker, copy, req_id, mig_id, bytes, n, reason, policy, action``) and
    ``details`` (JSON string, instance events). Legacy instance events are filtered
    (``used_pools.v2``) like v1 files. ``kinds`` filters on ``kind`` (either source)."""
    if isinstance(kinds, str):
        kinds = [kinds]
    units, keyed = _resolve(Path(runs_dir), run_ids, plan_dir)
    uniq = list({u.run_id: u for u in units}.values())
    act_cols = [f.name for f in view_schema("actions", [])]
    order = ["run_id", "t_s", "source", "kind", "instance", "event_id"] + \
        [c for c in act_cols if c not in ("t_s", "kind", "instance", "event_id")] + ["details"]
    frames = []
    for u in uniq:
        rows = S.read_jsonl(u.dir / "instance_events.jsonl") if (u.dir / "instance_events.jsonl").is_file() else []
        if u.outputs is None and rows:
            rows = S.filter_instance_events(rows, S.read_jsonl(u.dir / "instances.jsonl"))
        if rows:
            f = pd.DataFrame({"t_s": [r.get("t_s") for r in rows], "kind": [r.get("kind") for r in rows],
                              "instance": pd.array([r.get("instance") for r in rows], dtype="UInt64"),
                              "event_id": pd.array([r.get("event_id") for r in rows], dtype="UInt64"),
                              "details": [json.dumps(r.get("details"), sort_keys=True) if r.get("details") is not None
                                          else None for r in rows]})
            f["source"], f["run_id"], f["_o"] = "instance_event", u.run_id, 0
            frames.append(f)
    if any(u.outputs is not None and u.has("actions") for u in uniq):
        a = table_dataset(runs_dir, "actions", legacy=False, _units=uniq).to_table().to_pandas(types_mapper=_nullable)
        if len(a):
            a["source"], a["_o"] = "action", 1
            frames.append(a)
    if not frames:
        df = pd.DataFrame(columns=order)
    else:
        df = pd.concat(frames, ignore_index=True, sort=False)
        df["_i"] = np.arange(len(df))
        df = df.sort_values(["run_id", "t_s", "_o", "_i"], kind="stable").drop(columns=["_o", "_i"])
    if kinds is not None:
        df = df[df["kind"].isin(list(kinds))]
    for c in order:
        if c not in df.columns:
            df[c] = None
    df = _key(df[order].reset_index(drop=True), units, keyed)
    return _join(df, runs_dir, join, plan_dir)


def _nullable(t: pa.DataType):
    if pa.types.is_integer(t):
        return {pa.uint8(): pd.UInt8Dtype(), pa.uint16(): pd.UInt16Dtype(), pa.uint32(): pd.UInt32Dtype(),
                pa.uint64(): pd.UInt64Dtype()}.get(t, pd.Int64Dtype())
    return None


def load_instances(runs_dir, run_ids: RunsArg = None, *, join=None, plan_dir=None) -> pd.DataFrame:
    """``instances.jsonl`` of the selected runs, one row per instance, ``bill`` flattened to
    ``bill_<category>`` columns."""
    units, keyed = _resolve(Path(runs_dir), run_ids, plan_dir)
    rows = []
    for u in {u.run_id: u for u in units}.values():
        p = u.dir / "instances.jsonl"
        for r in S.read_jsonl(p) if p.is_file() else []:
            r = dict(r)
            for k, v in (r.pop("bill", None) or {}).items():
                r[f"bill_{k}"] = v
            r["run_id"] = u.run_id
            rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        df = df[["run_id"] + [c for c in df.columns if c != "run_id"]]
    else:
        df = pd.DataFrame(columns=["run_id"])
    return _join(_key(df, units, keyed), runs_dir, join, plan_dir)


# ------------------------------------------------------------------------------ derived analyses
def slo_params(run_dir, name: str) -> Tuple[float, float, float, float]:
    """(a_s, b_s_per_tok, tpot_max_s, g_s) of SLO ``name`` in a run's ``run.toml``."""
    for s in _run_slos(Path(run_dir)):
        if s["name"] == name:
            return _slo_terms(s)
    raise KeyError(f"{run_dir}: no [[slo]] {name!r}")


def recompute_slo(req: pd.DataFrame, a_s: float, b_s_per_tok: float, tpot_max_s: float, g_s: float) -> pd.DataFrame:
    """The ``slo_fail`` bitmask for an arbitrary SLO (TTFT ≤ a + b·input, TPOT ≤ tpot_max,
    max gap ≤ g), as the simulator computes it: 8 alone when not completed; a null TPOT / gap
    value passes (as in record.rs). Returns ``slo_fail`` (uint8) and the booleans ``ttft_fail,
    tpot_fail, gap_fail, not_completed``, on ``req``'s index. Raises KeyError when a column a
    finite threshold needs is absent (``status``, ``ttft_s``, ``input_tokens``; ``tpot_s`` if
    tpot_max is finite; ``max_gap_s`` if g is finite). Latencies are f32 in requests.v3, so
    results at an SLO boundary can differ from the f64 ``slo_fail_{L}`` columns (~1e-7 rel.)."""
    need = ["status", "ttft_s", "input_tokens"] + (["tpot_s"] if math.isfinite(tpot_max_s) else []) + \
        (["max_gap_s"] if math.isfinite(g_s) else [])
    missing = [c for c in need if c not in req.columns]
    if missing:
        raise KeyError(f"recompute_slo: columns {missing} needed (load them with columns=...)")
    nc = (req["status"] != "completed").to_numpy()
    ttft = req["ttft_s"].astype("float64").to_numpy()
    tpot = req["tpot_s"].astype("float64").to_numpy() if "tpot_s" in req else np.full(len(req), np.nan)
    gap = req["max_gap_s"].astype("float64").to_numpy() if "max_gap_s" in req else np.full(len(req), np.nan)
    n_in = req["input_tokens"].astype("float64").to_numpy()
    with np.errstate(invalid="ignore"):
        f1 = ~nc & (np.isnan(ttft) | (ttft > a_s + b_s_per_tok * n_in))
        f2 = ~nc & (tpot > tpot_max_s)
        f4 = ~nc & (gap > g_s)
    mask = np.where(nc, S.SLO_NOT_COMPLETED, f1 * S.SLO_TTFT + f2 * S.SLO_TPOT + f4 * S.SLO_GAP).astype("uint8")
    return pd.DataFrame({"slo_fail": mask, "ttft_fail": f1, "tpot_fail": f2, "gap_fail": f4, "not_completed": nc},
                        index=req.index)


TTFT_PARTS = ("buffer", "lost", "queue", "prefill", "handoff")
_TTFT_REQUIRED = ("buffer", "lost", "queue", "prefill")


def ttft_parts(req: pd.DataFrame) -> pd.DataFrame:
    """TTFT components (s): ``buffer`` = buffer_s, ``lost`` = lost_s, ``queue`` = sched_s −
    lost_s − buffer_s, ``prefill`` = prefill_done_s − sched_s, ``handoff`` = handoff_done_s −
    prefill_done_s; NaN where a field is null or absent. ``prefill_done_s`` is reliable only with
    ``attempts == 1`` (schemas §6.7.2), so prefill/hand-off are NaN for retried requests."""
    g = lambda c: req[c].astype("float64") if c in req else pd.Series(np.nan, index=req.index)
    one = (req["attempts"] == 1) if "attempts" in req else pd.Series(False, index=req.index)
    out = pd.DataFrame({"buffer": g("buffer_s"), "lost": g("lost_s"),
                        "queue": g("sched_s") - g("lost_s") - g("buffer_s"),
                        "prefill": (g("prefill_done_s") - g("sched_s")).where(one),
                        "handoff": (g("handoff_done_s") - g("prefill_done_s")).where(one)}, index=req.index)
    return out


def miss_reason(req: pd.DataFrame, L: str) -> pd.Series:
    """Why each request missed SLO ``L`` (``met`` if it did not), by precedence: the status of a
    non-completed request (``timed_out`` / ``dropped`` / ``censored`` / ``rejected``) >
    ``recovered:<recovery_path>`` > the failing terms of ``slo_fail_<L>`` (``ttft``, ``tpot``,
    ``gap``, ``ttft+tpot``…, ``all3``). Reasons with a TTFT term get the largest `ttft_parts`
    component appended (``ttft:queue``, ``ttft+tpot:buffer``) only when the decomposition is
    complete (buffer, lost, queue and prefill known: single-attempt requests with the timing
    columns loaded); otherwise no suffix. ``unknown`` where the mask is null (legacy)."""
    m = req[f"slo_fail_{L}"]
    st = req["status"].astype(object)
    rp = req["recovery_path"].astype(object) if "recovery_path" in req else pd.Series(None, index=req.index, dtype=object)
    parts = ttft_parts(req)
    valid = parts[list(_TTFT_REQUIRED)].notna().all(axis=1)
    big = pd.Series(None, index=req.index, dtype=object)
    if valid.any():
        big[valid] = parts[valid].fillna(-np.inf).idxmax(axis=1)
    out = []
    for mask, s, p, b in zip(m.tolist(), st.tolist(), rp.tolist(), big.tolist()):
        if pd.isna(mask):
            out.append("unknown")
            continue
        mask = int(mask)
        if mask == 0:
            out.append("met")
        elif s != "completed":
            out.append(str(s))
        elif isinstance(p, str):
            out.append(f"recovered:{p}")
        else:
            c = S.slo_category(mask)
            out.append(f"{c}:{b}" if (mask & S.SLO_TTFT and isinstance(b, str)) else c)
    return pd.Series(out, index=req.index, name=f"miss_{L}", dtype=object)


def length_bucket(req: pd.DataFrame, col: str = "input_tokens", edges: Sequence = tuple(S.INPUT_EDGES)) -> pd.Series:
    """Input-length bucket labels as in ``summary.hist_by.input_tokens`` (``"0-1024"`` …
    ``"262144-inf"``), an ordered categorical."""
    lo = list(edges[:-1])
    hi = [math.inf if e is None else e for e in edges[1:]]
    labels = [S.bucket_label(a, b) for a, b in zip(edges[:-1], edges[1:])]
    cut = pd.cut(req[col].astype("float64"), bins=lo + [hi[-1]], right=False, labels=labels)
    return cut.rename(f"{col}_bucket")


def _unit_cols(df: pd.DataFrame) -> List[str]:
    """The run-level key of a loader frame: (``planner_key``, ``run_id``) when keyed (ff_rebill
    siblings share a run_id; unindexed run dirs share a null planner_key), else ``run_id``."""
    return ["planner_key", "run_id"] if "planner_key" in df.columns else ["run_id"]


def _groupby(df: pd.DataFrame, keys):
    return df.groupby(keys, observed=True, dropna=False, sort=True)


def slo_attainment(req: pd.DataFrame, L: str, by=None, counted_only: bool = True) -> pd.DataFrame:
    """Per group: ``n`` requests, ``n_met`` (``slo_fail_<L> == 0``), ``q`` = n_met / n, and
    the joint failure categories of ``summary.slo_fail`` as counts. ``by`` takes column names
    and/or Series (e.g. `length_bucket`); default the run key (``planner_key`` when present,
    so ff_rebill siblings are not merged, else ``run_id``)."""
    by = _unit_cols(req) if by is None else list(by)
    r = req[req["counted"].astype(bool)] if counted_only else req
    keys = [r[k] if isinstance(k, str) else k.loc[r.index] for k in by]
    m = r[f"slo_fail_{L}"]
    lut = {v: S.slo_category(int(v)) for v in pd.unique(m.dropna())}  # few codes, many rows
    cat = m.map(lut).fillna("unknown").rename("cat")
    g = cat.groupby(keys, observed=True, dropna=False)
    out = g.value_counts().unstack(fill_value=0)
    for c in S.SLO_FAIL_CATEGORIES:
        if c not in out.columns:
            out[c] = 0
    out = out[list(S.SLO_FAIL_CATEGORIES) + (["unknown"] if "unknown" in out.columns else [])]
    out.insert(0, "n", g.size())
    out.insert(1, "n_met", out["met"])
    out.insert(2, "q", out["n_met"] / out["n"].where(out["n"] > 0))
    out.columns.name = None
    return out.reset_index()


def event_aligned(ts: pd.DataFrame, events: pd.DataFrame, kind="kill", window=(-300, 900),
                  time_col: Optional[str] = None) -> pd.DataFrame:
    """Rows of ``ts`` (a series, requests, or any frame with a time column) within ``window``
    seconds of each event of ``kind`` (a kind, a list of kinds, or None for every row of
    ``events``) in the same run. Adds ``event_t``, ``event_idx`` (per run, in time order),
    ``event_instance`` and ``t_rel`` = time − event_t. ``time_col`` defaults to ``t_lo``, else
    ``release_s``, else ``t_s``. Runs are matched on (``planner_key``, ``run_id``) when both
    frames have ``planner_key``, else on ``run_id`` (events repeated per ff_rebill sibling are
    then counted once); a row near two events appears once per event."""
    tc = time_col or next(c for c in ("t_lo", "release_s", "t_s") if c in ts.columns)
    ev = events
    if kind is not None:
        ev = ev[ev["kind"].isin([kind] if isinstance(kind, str) else list(kind))]
    on = ["planner_key", "run_id"] if "planner_key" in ts.columns and "planner_key" in ev.columns else ["run_id"]
    keep = [c for c in ("t_s", "kind", "instance", "event_id", "source") if c in ev.columns]
    if on == ["run_id"] and "planner_key" in ev.columns:
        # a keyed events frame repeats a run's events per planner key: keep one key's copy
        # (never drop_duplicates: distinct simultaneous actions can share the projected columns)
        pk = ev["planner_key"]
        first = pk.groupby(ev["run_id"], dropna=False).transform("first")
        ev = ev[(pk == first) | (pk.isna() & first.isna())]
    ev = ev[on + keep]
    ev = ev.sort_values(on + ["t_s"], kind="stable").copy()
    ev["event_idx"] = _groupby(ev, on).cumcount()
    ev = ev[on + ["t_s", "event_idx"] + (["instance"] if "instance" in ev.columns else [])]
    ev = ev.rename(columns={"t_s": "event_t", "instance": "event_instance"})
    j = ts.merge(ev, on=on, how="inner", sort=False)
    j["t_rel"] = j[tc].astype("float64") - j["event_t"]
    j = j[(j["t_rel"] >= window[0]) & (j["t_rel"] < window[1])]
    return j.reset_index(drop=True)


def cost_by(ts_role: pd.DataFrame, by=None, window_only: bool = True) -> pd.DataFrame:
    """Σ cost columns of ``ts_role`` (``final_bill_split.v1``) per group, in-window rows by
    default; Σ over a run's in-window rows plus ``ts_fleet.transfer_usd`` = ``bill.total``.
    ``by`` defaults to (run key, ``role``), the run key being ``planner_key`` when present."""
    by = _unit_cols(ts_role) + ["role"] if by is None else list(by)
    r = ts_role[ts_role["in_window"].astype(bool)] if window_only else ts_role
    return _groupby(r, by)[list(COST_COLS) + ["cost_total_usd"]].sum().reset_index()


def _frontier_unit(*frames) -> List[str]:
    """The per-run key shared by every frame: (planner_key, run_id) when all have planner_key,
    else run_id (refused when a frame has several planner keys per run_id: siblings would be
    merged)."""
    frames = [f for f in frames if f is not None]
    if all("planner_key" in f.columns for f in frames):
        return ["planner_key", "run_id"]
    for f in frames:
        if "planner_key" in f.columns and (f.groupby("run_id")["planner_key"].nunique(dropna=False) > 1).any():
            raise ValueError("frontier_points: a frame keys one run_id by several planner keys (ff_rebill "
                             "siblings) but another frame has no planner_key; load all of them with the same selection")
    return ["run_id"]


def frontier_points(req: pd.DataFrame, ts_fleet: pd.DataFrame, gpus, by: Optional[Sequence[str]] = None, *,
                    ts_role: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Epoch-style frontier points: per-user speed against throughput per GPU.

    * Per-user speed: ``1 / tpot_s`` of counted completed requests (``n``, ``user_tok_s_p50``,
      ``user_tok_s_mean``), over the group's requests.
    * ``tok_s_per_gpu`` (headline): client-committed work, Σ in-window ``ts_fleet.committed_tokens``
      / Σ (GPUs × window seconds). Rollback-free and identical for aggregated and P/D.
    * ``delivered_tok_s_per_gpu``: Σ ``delivered_tokens`` of counted requests / the same GPU·s
      (attributed to the release window, so tails past t_end count).
    * ``scheduled_tok_s_per_gpu`` (with ``ts_role``): Σ in-window ``ts_role.output_tokens`` over all
      roles: scheduled work including passes later rolled back by kills.
    * Latency (counted requests): ``n_counted``, ``n_completed``, ``completion`` = n_completed /
      n_counted; ``ttft_p50_s``, ``ttft_p90_s`` over completed requests; ``tpot_p50_s``,
      ``tpot_p90_s`` over completed requests with a TPOT (≥ 2 output tokens).
    * Cost (with ``ts_role``): ``cost_usd`` = Σ in-window ``ts_role.cost_total_usd`` + Σ in-window
      ``ts_fleet.transfer_usd`` (the window's share of ``bill.total``, `cost_by`);
      ``usd_per_mtok`` = cost_usd / committed_tokens × 1e6 (NaN at zero committed output);
      ``usd_per_request`` = cost_usd / n_completed (NaN with no completed request).

    Windows and GPU-seconds are computed per run and summed, so groups spanning several runs
    (``by=["candidate_key"]`` over reps) are averages, not inflated. ``gpus``: a number, a
    mapping keyed by planner_key or run_id, or a column of ``req`` (e.g. ``join=["gpus"]``).
    ``by``: columns of ``req`` constant per run; default per run (planner_key when every frame
    has it, else run_id)."""
    if "committed_tokens" not in ts_fleet.columns:
        raise ValueError("frontier_points: pass the ts_fleet series (committed_tokens) second; ts_role goes in ts_role=")
    unit = _frontier_unit(req, ts_fleet, ts_role)
    by = list(by) if by is not None else unit
    r = req[req["counted"].astype(bool)]
    fl = ts_fleet[ts_fleet["in_window"].astype(bool)]
    secs = (fl["t_hi"].astype("float64") - fl["t_lo"].astype("float64")).groupby(
        [fl[k] for k in unit], dropna=False).sum()
    U = pd.DataFrame({"window_s": secs, "committed_tokens": _groupby(fl, unit)["committed_tokens"].sum().astype("float64")})
    U["delivered_tokens"] = _groupby(r, unit)["delivered_tokens"].sum().astype("float64")
    if ts_role is not None:
        w = ts_role[ts_role["in_window"].astype(bool)]
        U["scheduled_tokens"] = _groupby(w, unit)["output_tokens"].sum().astype("float64")
        tr = _groupby(fl, unit)["transfer_usd"].sum().astype("float64") if "transfer_usd" in fl else 0.0
        U["cost_usd"] = _groupby(w, unit)["cost_total_usd"].sum().astype("float64").add(tr, fill_value=0.0)
    if isinstance(gpus, str):
        U["gpus"] = _groupby(req, unit)[gpus].first().astype("float64")
    elif isinstance(gpus, (int, float)):
        U["gpus"] = float(gpus)
    else:
        mp = dict(gpus)
        idx = U.index.to_frame(index=False)
        look = [mp.get(pk, mp.get(rid)) if "planner_key" in idx else mp.get(rid)
                for pk, rid in zip(idx["planner_key"] if "planner_key" in idx else idx["run_id"], idx["run_id"])]
        U["gpus"] = np.asarray(look, dtype="float64")
    U["gpu_s"] = U["gpus"] * U["window_s"]
    extra = [c for c in by if c not in unit]
    if extra:
        U = U.join(_groupby(req, unit)[extra].first())
    U = U.reset_index()
    sums = ["window_s", "gpu_s", "committed_tokens", "delivered_tokens"] + \
        (["scheduled_tokens", "cost_usd"] if ts_role is not None else [])
    G = _groupby(U, by)
    out = G[sums].sum(min_count=1)
    out.insert(0, "n_runs", G.size())
    done = r[(r["status"] == "completed") & r["tpot_s"].notna() & (r["tpot_s"] > 0)]
    sp = (1.0 / done["tpot_s"].astype("float64")).groupby([done[k] for k in by], dropna=False)
    out = out.join(pd.DataFrame({"n": sp.size(), "user_tok_s_p50": sp.median(), "user_tok_s_mean": sp.mean()}),
                   how="left")
    comp = r[r["status"] == "completed"]
    kc = [comp[k] for k in by]
    ttft = comp["ttft_s"].astype("float64").groupby(kc, dropna=False)
    tpot = done["tpot_s"].astype("float64").groupby([done[k] for k in by], dropna=False)
    lat = pd.DataFrame({"n_counted": _groupby(r, by).size(), "n_completed": comp.groupby(kc, dropna=False).size(),
                        "ttft_p50_s": ttft.quantile(0.5), "ttft_p90_s": ttft.quantile(0.9),
                        "tpot_p50_s": tpot.quantile(0.5), "tpot_p90_s": tpot.quantile(0.9)})
    out = out.join(lat, how="left")
    out[["n_counted", "n_completed"]] = out[["n_counted", "n_completed"]].fillna(0).astype("int64")
    out["completion"] = out["n_completed"] / out["n_counted"].where(out["n_counted"] > 0)
    out["tok_s_per_gpu"] = out["committed_tokens"] / out["gpu_s"]
    out["delivered_tok_s_per_gpu"] = out["delivered_tokens"] / out["gpu_s"]
    if ts_role is not None:
        out["scheduled_tok_s_per_gpu"] = out["scheduled_tokens"] / out["gpu_s"]
        out["usd_per_mtok"] = out["cost_usd"] / out["committed_tokens"].where(out["committed_tokens"] > 0) * 1e6
        out["usd_per_request"] = out["cost_usd"] / out["n_completed"].where(out["n_completed"] > 0)
    return out.reset_index()


# ------------------------------------------------------------------------------ index / compact
def _num(v):
    if isinstance(v, bool):
        return float(v)
    return float(v) if isinstance(v, (int, float)) else None


def write_index(runs_dir, out: Optional[Path] = None, plan_dir=None) -> Path:
    """``outputs_index.parquet``: one row per (run, file) of every v1 run (legacy runs get one
    row with ``file`` null): ``run_id, dir, level, workload_form, slo_names, roles, file, table,
    schema, rows, bytes, num_row_groups, outputs_json`` and ``stats`` (per column: null count,
    and min/max as float64 for numeric and boolean columns, from the Parquet footers)."""
    runs_dir = Path(runs_dir).resolve()
    real, _, _ = _catalog(runs_dir, plan_dir)  # always from the run dirs: never from an existing index
    stat_t = pa.list_(pa.struct([("column", pa.string()), ("null_count", pa.int64()), ("min", pa.float64()),
                                 ("max", pa.float64())]))
    rows = []
    for u in sorted(real, key=lambda u: u.run_id):
        base = {"run_id": u.run_id, "dir": str(u.dir.relative_to(runs_dir)) if u.dir.is_relative_to(runs_dir) else str(u.dir),
                "level": u.level, "workload_form": (u.outputs or {}).get("workload_form"), "slo_names": u.slo_names,
                "roles": (u.outputs or {}).get("roles"),
                "outputs_json": json.dumps(u.outputs, sort_keys=True) if u.outputs else None}
        if u.outputs is None:
            rows.append(dict(base, file=None, table=None, schema=None, rows=None, bytes=None, num_row_groups=None, stats=None))
            continue
        for t in S.TABLES:
            fname, sid = S.table_file(t, u.schema)
            if fname not in u.outputs["files"]:
                continue
            p = u.dir / fname
            md = pq.read_metadata(p)
            stats = []
            for ci in range(md.num_columns):
                name = md.schema.column(ci).path
                nulls, lo, hi, ok = 0, None, None, True
                for gi in range(md.num_row_groups):
                    st = md.row_group(gi).column(ci).statistics
                    if st is None:
                        ok = False
                        continue
                    nulls += st.null_count or 0
                    if st.has_min_max:
                        a, b = _num(st.min), _num(st.max)
                        if a is not None:
                            lo = a if lo is None else min(lo, a)
                            hi = b if hi is None else max(hi, b)
                stats.append({"column": name, "null_count": nulls if ok else None, "min": lo, "max": hi})
            rows.append(dict(base, file=fname, table=t, schema=sid, rows=md.num_rows, bytes=p.stat().st_size,
                             num_row_groups=md.num_row_groups, stats=stats))
    sch = pa.schema([("run_id", pa.string()), ("dir", pa.string()), ("level", pa.string()),
                     ("workload_form", pa.string()), ("slo_names", pa.list_(pa.string())), ("roles", pa.list_(pa.string())),
                     ("outputs_json", pa.string()), ("file", pa.string()), ("table", pa.string()), ("schema", pa.string()),
                     ("rows", pa.int64()), ("bytes", pa.int64()), ("num_row_groups", pa.int64()), ("stats", stat_t)])
    out = Path(out) if out is not None else runs_dir / INDEX_FILE
    pq.write_table(pa.Table.from_pylist(rows, schema=sch), out, compression="zstd")
    return out


def read_index(runs_dir) -> pd.DataFrame:
    """``outputs_index.parquet`` of a runs dir as a frame."""
    return pq.read_table(Path(runs_dir) / INDEX_FILE).to_pandas()


def _conform(t: pa.Table, sch: pa.Schema) -> pa.Table:
    """``t`` with exactly ``sch``'s columns (missing ones null), cast."""
    cols = [t[f.name].cast(f.type) if f.name in t.column_names else pa.nulls(t.num_rows, f.type) for f in sch]
    return pa.Table.from_arrays(cols, schema=sch)


def compact(runs_dir, out_dir, tables: Optional[Sequence[str]] = None, *, legacy: bool = True, plan_dir=None) -> Dict[str, int]:
    """A hive-partitioned copy (``out_dir/<table>/run_id=<id>/*.parquet``, `view_schema` over
    the union of SLO names of all runs, zstd) of each table; returns rows written per table.
    ``out_dir/<table>`` is replaced, so runs deleted from ``runs_dir`` disappear. v1 runs are
    streamed from their Parquet files (never materialized); legacy runs (converted, unless
    ``legacy=False``) and runs in non-standard dirs are written one at a time."""
    import shutil

    runs_dir = Path(runs_dir).resolve()
    out_dir = Path(out_dir)
    res = {}
    units, _ = _resolve(runs_dir, None, plan_dir)
    opts = ds.ParquetFileFormat().make_write_options(compression="zstd")
    for t in tables or list(S.TABLES):
        t = S.table_name(t)
        slos = _union_slos(units) if any(c.per_slo for c in S.COLUMNS[t]) else []
        sch = _with_run_id(view_schema(t, slos))
        dest = out_dir / t
        if dest.exists():
            shutil.rmtree(dest)
        kw = dict(format="parquet", partitioning=ds.partitioning(pa.schema([("run_id", pa.string())]), flavor="hive"),
                  existing_data_behavior="overwrite_or_ignore", file_options=opts,
                  max_open_files=64)  # one partition per run: stay well below `ulimit -n` (1024)
        direct = [u for u in units if u.outputs is not None and u.has(t) and u.dir.parent == runs_dir
                  and u.dir.name == u.run_id]
        n = 0
        if direct:
            d = table_dataset(runs_dir, t, legacy=False, _units=direct, _slos=slos)
            ds.write_dataset(d, str(dest), schema=sch, basename_template="part-{i}.parquet", **kw)
            n += d.count_rows()
        for k, u in enumerate(u for u in units if u not in direct):
            if u.outputs is None and not legacy:
                continue
            tb = table_dataset(runs_dir, t, legacy=legacy, _units=[u], _slos=slos).to_table()
            if tb.num_rows:
                ds.write_dataset(_conform(tb, sch), str(dest), schema=sch, basename_template=f"x{k}-{{i}}.parquet", **kw)
                n += tb.num_rows
        res[t] = n
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m analysis outputs", description="run outputs v1 (schemas.md §6.7)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index", help="write RUNS/outputs_index.parquet (files, rows, footer statistics)")
    p.add_argument("runs", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--plan", type=Path)
    c = sub.add_parser("compact", help="hive-partitioned copy of the tables for heavy scans")
    c.add_argument("runs", type=Path)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--tables", help=f"comma-separated subset of {','.join(S.TABLES)}")
    c.add_argument("--no-legacy", action="store_true", help="skip legacy runs (default: converted)")
    c.add_argument("--plan", type=Path)
    a = ap.parse_args(list(argv) if argv is not None else None)
    if a.cmd == "index":
        out = write_index(a.runs, a.out, a.plan)
        print(f"{pq.read_metadata(out).num_rows} rows -> {out}")
        return 0
    res = compact(a.runs, a.out, a.tables.split(",") if a.tables else None, legacy=not a.no_legacy, plan_dir=a.plan)
    for t, n in res.items():
        print(f"{t}: {n} rows -> {a.out / t}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
