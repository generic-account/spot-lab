"""`python -m tools.planner size`: failure-free N_min per shape (docs/design/search-v3.md §3.5, §3.11).

Follows the `calibrate` precedent: a tool runs spotlab-run and writes a JSON (`sizing.json`,
`spotlab.sizing.v1`) that `plan --stage main --sizing` reads.

* **Probes** are failure-free runs built by the planner's own `run_config`, with the
  representative candidate table of the size (first policy table in spec order, the largest spot
  fraction, standby 0) at the frozen failure-free cell, t_end, seeds and pool universe of the
  shapes stage. A probe that coincides with a main-plan failure-free run has its planner_key, so
  the runner skips it later. Probes carry ``meta.stage = "sizing"`` and ``meta.shape_key``.
* **Rule** (``smallest_passing_with_failing_predecessor`` v1): per SLO, N_min is the smallest
  evaluated N whose pooled (ratio-of-sums over the selection reps) failure-free Q ≥ q_min and
  whose N − 1 was evaluated and fails (N = 1 needs no predecessor). Q is not assumed monotone in N.
  "Evaluated" means every probe ok, or a proven infeasibility (status ``infeasible(...)``: fails).
  A probe execution error (error, timeout, missing) is **unresolved**, never Q = 0: an SLO whose
  N − 1 is unresolved, or that has no passing size while some size is unresolved, is
  ``unresolved_slos`` and the unit's status is ``unresolved``; `plan --stage main` refuses it
  (results audit: an error must not certify N_min or drop a shape).
* **Search**: one capacity probe at ``n_cap`` units (default 1, saturated) gives
  N₀ = ⌈offered token rate / per-unit completed token rate⌉; then N₀ − 1, N₀, N₀ + 1, stepping
  outward until every SLO's boundary is bracketed. All units advance in lock-step rounds so the
  runner executes each round's probes in parallel.
* A unit is an aggregated shape (N = instances) or a P/D (prefill shape, decode shape, ratio)
  triple (N = the scale k of §3.7).

Every decision is a pure function of the probes' failure-free summaries (deterministic given
seeds and binaries); sizing.json records spec / shapes hashes, commits, the spotlab-run sha256
and the planner options, and the main plan refuses any mismatch.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from tools.common.files import sha256_file

from . import plan as P
from . import search3 as S3
from .feasibility import check_role
from .ids import id_of, split_of
from .plan.candidates import _id_table, _policy_tables, _v3_role_choice

SCHEMA = "spotlab.sizing.v1"
RULE = {"name": "smallest_passing_with_failing_predecessor", "version": 1}


# ------------------------------------------------------------------------------ provenance
def file_sha256(p: Optional[Path]) -> Optional[str]:
    if p is None or not Path(p).exists():
        return None
    return sha256_file(p)


def _git_head(d: Path) -> Optional[str]:
    try:
        r = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return (r.stdout.strip() or None) if r.returncode == 0 else None


def current_commits(root: Path) -> dict:
    """spotlab (and the in-tree IL) commit of ``root``; AISim's from third_party/aisim."""
    root = Path(root)
    aisim = root / "third_party" / "aisim"
    if (aisim / ".git").exists():
        aisim_commit = _git_head(aisim)
    else:
        fetch = root / "tools" / "fetch_aisim.sh"
        pin = re.search(r"^AISIM_REV=([0-9a-f]{40})$", fetch.read_text(), re.MULTILINE) if fetch.is_file() else None
        aisim_commit = pin[1] if pin else None
    return {"spotlab": os.environ.get("SPOTLAB_COMMIT") or _git_head(root),
            "il": "in-tree (= spotlab)", "aisim": aisim_commit}


def _portable_options(options: dict) -> dict:
    from .runner import path_prefixes, relocate_paths

    # Compare layout and behavior while allowing workers to unpack equivalent inputs elsewhere.
    root, data_root = Path("/repo"), Path("/data-root")
    prefixes = path_prefixes(options, root, data_root)
    paths = {k: relocate_paths(options.get(k), prefixes) for k in ("coverage", "timing_dir", "systems")}
    if "pp_coverage" in options:  # only when set explicitly (sizing_options)
        paths["pp_coverage"] = relocate_paths(options["pp_coverage"], prefixes)
    return dict(options, **paths, root=str(root), data_root=str(data_root), data_dir=str(data_root / "data"))


def default_bin(opts: P.Options) -> Path:
    if opts.spotlab_bin is not None:
        return Path(opts.spotlab_bin)
    from .runner import DEFAULT_BIN

    return Path(opts.root) / DEFAULT_BIN


def load_checked(path: Path, spec_path: Path, shapes_hash: str, opts: P.Options) -> dict:
    """sizing.json, refused on any spec / shapes / commit / binary / option mismatch (§3.11.3)."""
    raw = Path(path).read_bytes()
    d = json.loads(raw)
    if d.get("schema") != SCHEMA:
        raise P.PlanError(f"{path}: schema {d.get('schema')!r} != {SCHEMA!r}")
    bad = []
    if d.get("spec_hash") != P.spec_hash(spec_path):
        bad.append("spec hash")
    if d.get("shapes_hash") != shapes_hash:
        bad.append("shapes hash")
    commits = current_commits(opts.root)
    if d.get("commits") != commits:
        bad.append(f"commits ({d.get('commits')} != {commits})")
    if d.get("spotlab_run_sha256") != file_sha256(default_bin(opts)):
        bad.append(f"spotlab-run sha256 ({default_bin(opts)})")
    recorded = _portable_options(d.get("planner_options") or {})
    current = _portable_options(P.sizing_options(opts))
    if recorded != current:
        diff = sorted(k for k in recorded.keys() | current.keys() if recorded.get(k) != current.get(k))
        bad.append(f"planner options {diff}")
    if d.get("rule") != RULE:
        bad.append("rule")
    if bad:
        raise P.PlanError(f"{path}: sizing.json does not match this plan: {'; '.join(bad)} (re-run `size`)")
    d["_hash"] = hashlib.sha256(raw).hexdigest()[:16]
    return d


# ------------------------------------------------------------------------------ units
@dataclass
class Unit:
    key: str
    kind: str  # "aggregated" | "pd"
    shapes: Dict[str, S3.Shape]
    ratio: Optional[str] = None
    max_n: int = 1
    # n -> slo -> pooled Q of sizes with a valid result: every probe ok, or a proven infeasibility
    # (a probe classified ``infeasible(...)``, Q = 0 for every SLO).
    evaluated: Dict[int, Dict[str, float]] = field(default_factory=dict)
    # n -> reason: sizes whose probes hit an execution error (error, timeout, missing). Never a
    # capacity decision (results audit): such a size is neither passing nor failing.
    unresolved: Dict[int, str] = field(default_factory=dict)
    probes: List[dict] = field(default_factory=list)
    n0: Optional[int] = None
    n_min: Dict[str, int] = field(default_factory=dict)
    infeasible_slos: List[str] = field(default_factory=list)
    unresolved_slos: Dict[str, str] = field(default_factory=dict)
    done: bool = False


def sizing_units(spec: dict, shapes: List[S3.Shape]) -> List[Unit]:
    search = spec["search"]
    out = []
    if "aggregated" in search:
        mx = int(search["aggregated"]["max_instances"])
        for sh in shapes:
            if sh.role == "aggregated" and sh.feasible:
                # N counts allocation units: instances, or PP placement groups of P instances.
                u = agg_unit_instances(sh)
                out.append(Unit(sh.key, "aggregated", {"aggregated": sh}, max_n=mx // u))
        return out
    ps = [s for s in shapes if s.role == "prefill" and s.feasible]
    ds = [s for s in shapes if s.role == "decode" and s.feasible]
    for ratio in S3.as_list(search.get("pd_ratio", [])):
        for p in ps:
            for d in ds:
                if not S3.pair_allowed(spec, p, d):
                    continue
                if p.result.derived.get("block_size") != d.result.derived.get("block_size"):
                    continue
                ip, id_ = S3.pd_increment(p.result.layout, d.result.layout, ratio)
                mx = min(int(search["prefill"]["max_instances"]) // ip,
                         int(search["decode"]["max_instances"]) // id_)
                out.append(Unit(S3.unit_key_pd(p, d, ratio), "pd", {"prefill": p, "decode": d}, ratio, max(mx, 0)))
    return out


def agg_unit_instances(sh: S3.Shape) -> int:
    """Instances per aggregated allocation unit: 1, or P for a PP group (pp.md §7 Sizing)."""
    return sh.result.layout.instances_per_replica if sh.result.layout is not None else 1


def representative(spec: dict, ctx, unit: Unit, n: int) -> P.Candidate:
    """The probe candidate at size n: first policy table in spec order, largest spot fraction,
    standby 0 (search-v3 §3.11; the ff_rebill representative uses the same rule)."""
    search = spec["search"]
    roles = list(unit.shapes)
    tables = _policy_tables(search, roles)
    pol = tables[0]
    if any(sh.rc.is_pp for sh in unit.shapes.values()):
        # A PP probe needs a PP-capable policy: the first such table in spec order.
        pol = next((t for t in tables if t["policy"] in P.PP_POLICIES), None)
        if pol is None:
            raise P.PlanError(f"PP shapes need a PP-capable policy in the spec ({list(P.PP_POLICIES)})")
    rcs = {}
    if unit.kind == "aggregated":
        sh = unit.shapes["aggregated"]
        sf = max(float(x) for x in S3.as_list(search["aggregated"].get("spot_fraction", [0.0])))
        ni = n * agg_unit_instances(sh)
        lay = sh.result.layout
        rcs["aggregated"] = _v3_role_choice(sh, lay.replicas_for_instances(ni),
                                           S3.spot_fraction_of(lay.spot_instances(ni, sf), ni), 0)
    else:
        p, d = unit.shapes["prefill"], unit.shapes["decode"]
        ip, id_ = S3.pd_increment(p.result.layout, d.result.layout, unit.ratio)
        for role, sh, ni in (("prefill", p, n * ip), ("decode", d, n * id_)):
            sf = max(float(x) for x in S3.as_list(search[role].get("spot_fraction", [0.0])))
            lay = sh.result.layout
            rcs[role] = _v3_role_choice(sh, lay.replicas_for_instances(ni),
                                       S3.spot_fraction_of(lay.spot_instances(ni, sf), ni), 0)
    first = next(iter(rcs.values()))
    table = dict(pol, **S3.candidate_extra(first.variant, first.scheduler_profile, ctx.model_entry))
    for r, rc in rcs.items():
        table[r] = rc.table()
    if unit.ratio is not None:
        table["pd_ratio"] = unit.ratio
    res = {r: check_role(rc, ctx) for r, rc in rcs.items()}
    reasons = [f"{r}:{x}" for r, rr in res.items() for x in rr.reasons]
    return P.Candidate(id_of(_id_table(table, rcs, res)), table, rcs, res, not reasons, reasons)


def next_needed(unit: Unit, slos: List[str], q_min: float, n_cap: int) -> List[int]:
    """Sizes still to evaluate for ``unit`` (empty = decided). Pure function of
    ``unit.evaluated`` and ``unit.unresolved`` (a size whose probe errored was tried: it is not
    re-requested, and it is not a result)."""
    ev = unit.evaluated
    tried = set(ev) | set(unit.unresolved)
    if unit.max_n < 1:
        return []
    if unit.n0 is None:
        return [min(n_cap, unit.max_n)]
    need = set()
    start = [n for n in (unit.n0 - 1, unit.n0, unit.n0 + 1) if 1 <= n <= unit.max_n]
    need |= {n for n in start if n not in tried}
    if need:
        return sorted(need)
    for slo in slos:
        passing = sorted(n for n, q in ev.items() if q.get(slo, 0.0) >= q_min)
        if not passing:
            nxt = max(tried) + 1
            if nxt <= unit.max_n:
                need.add(nxt)
            continue
        p = passing[0]
        if p > 1 and (p - 1) not in tried:
            need.add(p - 1)
    return sorted(need)


def decide(unit: Unit, slos: List[str], q_min: float) -> None:
    """N_min per SLO: the smallest passing size whose N − 1 has a valid failing result (an ok
    evaluation below q_min or a proven infeasibility); N = 1 needs none. A predecessor with an
    execution error leaves the SLO **unresolved** (never certified, never dropped); no passing
    size is infeasible only when no size is unresolved."""
    ev = unit.evaluated
    unit.n_min, unit.infeasible_slos, unit.unresolved_slos = {}, [], {}
    for slo in slos:
        passing = sorted(n for n, q in ev.items() if q.get(slo, 0.0) >= q_min)
        if passing and (passing[0] == 1 or (passing[0] - 1) in ev):
            unit.n_min[slo] = passing[0]
        elif passing and (passing[0] - 1) in unit.unresolved:
            p = passing[0]
            unit.unresolved_slos[slo] = f"N = {p} passes but N - 1 = {p - 1} is unresolved ({unit.unresolved[p - 1]})"
        elif not passing and unit.unresolved:
            bad = ", ".join(f"N = {n} ({r})" for n, r in sorted(unit.unresolved.items()))
            unit.unresolved_slos[slo] = f"no passing size; unresolved probes: {bad}"
        else:
            unit.infeasible_slos.append(slo)
    unit.done = True


def unit_status(u: Unit) -> str:
    """"unresolved" (some SLO undecided because of probe execution errors: the main plan
    refuses it), "ok" (some N_min) or "infeasible"."""
    if u.unresolved_slos:
        return "unresolved"
    return "ok" if u.n_min else "infeasible"


def summary_problem(s, slos: List[str]) -> Optional[str]:
    """Why a probe's summary cannot certify capacity, or None when it can: a dict with a positive
    measurement window, n_counted > 0, and numeric q and n_slo for every sized SLO. An ok probe
    whose summary fails this is unresolved, never a zero (review of the audit fixes)."""
    if not isinstance(s, dict):
        return "summary missing"
    try:
        w = s.get("window")
        if not (isinstance(w, (list, tuple)) and len(w) == 2
                and all(math.isfinite(float(v)) for v in w) and float(w[1]) > float(w[0])):
            return "summary window invalid"
        n = s.get("n_counted")
        if isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) or n <= 0:
            return "summary n_counted invalid"
        recorded = s.get("slo")
        if not isinstance(recorded, dict) or (not slos and not recorded):
            return "summary lacks SLO results"
        for slo in slos or list(recorded):
            r = recorded.get(slo)
            if not isinstance(r, dict):
                return f"summary lacks SLO {slo}"
            for k in ("q", "n_slo"):
                v = r.get(k)
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    return f"summary SLO {slo}.{k} invalid"
    except (TypeError, ValueError):
        return "summary malformed"
    return None


# run_fn(probes) -> {planner_key: {"status", "run_id", "summary"}}; each probe has keys
# planner_key, config, meta.
RunFn = Callable[[List[dict]], Dict[str, dict]]


def size(spec_path: Path, opts: P.Options, run_fn: RunFn, *, n_cap: int = 1, max_rounds: int = 64) -> dict:
    """Runs the sizing loop and writes ``<opts.out>/sizing.json``."""
    o = P.Options(**{**opts.__dict__, "stage": "shapes", "sizing": None})
    doc = P.plan(spec_path, o)
    # The shapes stage resolves calibration.json on its copy of the options.
    opts.calibrated_rate = o.calibrated_rate
    spec = P.load_spec(spec_path, opts.root)
    ctx = P.build_context(spec, opts)
    shapes, _ = P.shape_table(spec, ctx)
    if S3.shapes_hash([sh.row(ctx.types) for sh in shapes]) != doc["shapes_hash"]:
        raise P.PlanError("shapes changed between the shapes stage and sizing")
    cells = P.expand_cells(spec, opts) if "environment" in spec else P.expand_cells(dict(spec, environment={}), opts)
    P.mark_headline(spec, cells)
    P.resolve_t_end(spec, cells, [], opts)
    base = [c for c in cells if c.headline] or cells
    cell = base[0]
    universe = doc["pool_universe"]
    slos = [s["name"] for s in spec.get("slo", [])]
    q_min = float((spec.get("timeouts") or {}).get("q_min", 0.95))
    n_sel = int(spec["runs"].get("n_selection", 1))
    units = sizing_units(spec, shapes)
    for rnd in range(max_rounds):
        todo: List[Tuple[Unit, int]] = []
        for u in units:
            if u.done:
                continue
            need = next_needed(u, slos, q_min, n_cap)
            if not need:
                decide(u, slos, q_min)
                continue
            todo += [(u, n) for n in need]
        if not todo:
            break
        probes = []
        for u, n in todo:
            cand = representative(spec, ctx, u, n)
            for rep in range(n_sel):
                cfg = P.run_config(spec, cand, cell, "failure_free", rep, universe, opts, cell.t_end_s)
                key = id_of(cfg)
                meta = {"stage": "sizing", "shape_key": u.key, "n": n, "experiment": spec["name"],
                        "mode": "failure_free", "rep": rep, "split": split_of(rep, n_sel), "candidate_key": cand.key,
                        "cell": cell.ff_key(cell.t_end_s), "planner_key": key}
                probes.append({"planner_key": key, "config": cfg, "meta": meta, "unit": u, "n": n})
        results = run_fn([{k: v for k, v in p.items() if k not in ("unit", "n")} for p in probes])
        by_un: Dict[Tuple[str, int], List[dict]] = {}
        for p in probes:
            r = results.get(p["planner_key"]) or {"status": "missing"}
            s = r.get("summary") if r.get("status") == "ok" else None
            status = r.get("status")
            if status == "ok":
                bad = summary_problem(s, slos)
                if bad:  # an ok run without a usable summary is not a capacity result
                    status, s = f"invalid_summary ({bad})", None
            rec = {"n": p["n"], "rep": p["meta"]["rep"], "planner_key": p["planner_key"], "run_id": r.get("run_id"),
                   "status": status}
            if s:
                rec["q"] = {slo: float(((s.get("slo") or {}).get(slo) or {}).get("q", 0.0)) for slo in slos}
                rec["n_slo"] = {slo: int(((s.get("slo") or {}).get(slo) or {}).get("n_slo", 0)) for slo in slos}
                rec["n_counted"] = int(s.get("n_counted", 0) or 0)
                w = s.get("window") or [0.0, 1.0]
                T = float(w[1]) - float(w[0])
                rec["completed_tok_s"] = float(s.get("completed_tokens", 0) or 0) / T if T > 0 else 0.0
                rec["offered_tok_s"] = float(s.get("offered_tokens", 0) or 0) / T if T > 0 else 0.0
            p["unit"].probes.append(rec)
            by_un.setdefault((p["unit"].key, p["n"]), []).append(rec)
        umap = {u.key: u for u in units}
        for (uk, n), recs in by_un.items():
            u = umap[uk]
            st = [str(r.get("status")) for r in recs]
            if all(s == "ok" for s in st):
                pooled = {}
                for slo in slos:
                    num = sum(r.get("n_slo", {}).get(slo, 0) for r in recs)
                    den = sum(r.get("n_counted", 0) for r in recs)
                    pooled[slo] = (num / den) if den > 0 else 0.0
                u.evaluated[n] = pooled
            elif any(s.startswith("infeasible") for s in st):
                # A proven infeasibility (static / stderr-classified) fails every SLO.
                u.evaluated[n] = {slo: 0.0 for slo in slos}
            else:
                # An execution error (error, timeout, missing) is not a capacity result.
                u.unresolved[n] = ",".join(sorted(set(s for s in st if s != "ok")))
            if u.n0 is None:
                r0 = [r for r in recs if r["rep"] == 0 and r.get("status") == "ok"]
                if r0 and r0[0]["completed_tok_s"] > 0:
                    per_unit = r0[0]["completed_tok_s"] / n
                    u.n0 = max(1, min(u.max_n, int(math.ceil(r0[0]["offered_tok_s"] / per_unit - 1e-9))))
                else:
                    u.n0 = u.max_n
    else:
        raise P.PlanError(f"sizing did not converge in {max_rounds} rounds")
    out = {
        "schema": SCHEMA,
        "experiment": spec["name"],
        "spec_hash": P.spec_hash(spec_path),
        "shapes_hash": doc["shapes_hash"],
        "commits": current_commits(opts.root),
        "spotlab_run_sha256": file_sha256(default_bin(opts)),
        "planner_options": P.sizing_options(opts),
        "rule": RULE,
        "q_min": q_min,
        "slos": slos,
        "n_selection": n_sel,
        "capacity_probe_units": n_cap,
        "ff_cell": cell.ff_key(cell.t_end_s),
        "t_end_s": cell.t_end_s,
        "units": {u.key: _unit_record(u) for u in sorted(units, key=lambda u: u.key)},
    }
    unresolved = {k: v["unresolved_slos"] for k, v in out["units"].items() if v["status"] == "unresolved"}
    if unresolved:
        out["unresolved_units"] = sorted(unresolved)
    p = Path(opts.out) / "sizing.json"
    p.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return out


def _unit_record(u: Unit) -> dict:
    status = unit_status(u)
    rec = {"kind": u.kind, "shapes": {r: s.key for r, s in u.shapes.items()}, "pd_ratio": u.ratio,
           "max_n": u.max_n, "n0": u.n0, "status": status,
           "reason": {"ok": "", "infeasible": "fleet:n_min_exceeds_max", "unresolved": "sizing:probe_execution_error"}[status],
           "n_min": dict(sorted(u.n_min.items())), "infeasible_slos": u.infeasible_slos,
           "n_min_at_max": sorted(s for s, v in u.n_min.items() if v == u.max_n),
           "pooled_q": {str(n): q for n, q in sorted(u.evaluated.items())},
           "probes": sorted(u.probes, key=lambda r: (r["n"], r["rep"]))}
    if u.unresolved or u.unresolved_slos:  # only when present: unchanged records otherwise
        rec["unresolved"] = {str(n): r for n, r in sorted(u.unresolved.items())}
        rec["unresolved_slos"] = dict(sorted(u.unresolved_slos.items()))
    return rec


def runner_run_fn(plan_dir: Path, runs_dir: Path, bin_path: Path, workers: int = 3, **kw) -> RunFn:
    """Executes probes with `Runner._execute` into the main ``runs_dir`` (same index; probes
    already ok there are reused)."""
    import tomli_w

    from . import runner as R

    def run(probes: List[dict]) -> Dict[str, dict]:
        d = Path(plan_dir) / "sizing_runs"
        d.mkdir(parents=True, exist_ok=True)
        ro = R.RunnerOptions(plan_dir=Path(plan_dir), runs_dir=Path(runs_dir), bin=Path(bin_path), workers=workers, **kw)
        rn = R.Runner(ro)
        index = R.read_index(runs_dir)
        lines = []
        for pr in probes:
            k = pr["planner_key"]
            tp = d / f"{k}.toml"
            data = tomli_w.dumps(pr["config"]).encode()
            if not tp.exists() or tp.read_bytes() != data:
                tp.write_bytes(data)
            lines.append({"planner_key": k, "status": "planned", "reason": "", "toml": f"sizing_runs/{k}.toml",
                          "mode": "failure_free", "rep": pr["meta"]["rep"], "split": pr["meta"]["split"],
                          "horizon_s": pr["config"]["windows"]["t_end_s"], "meta": pr["meta"]})
        def summary_of(e):
            if e.get("status") == "ok" and e.get("dir"):
                try:
                    return json.loads((Path(runs_dir) / e["dir"] / "summary.json").read_text())
                except (OSError, ValueError):
                    return None
            return None

        retry = bool(kw.get("retry_errors"))
        slos = {p["planner_key"]: [s["name"] for s in p["config"].get("slo", [])] for p in probes}

        def done(l):
            e = index.get(l["planner_key"])
            if not R.is_done(e, retry):
                return False
            # --retry-errors also regenerates cached ok probes whose summary is unusable.
            return not (retry and e.get("status") == "ok" and summary_problem(summary_of(e), slos[l["planner_key"]]))

        todo = [l for l in lines if not done(l)]
        if todo:
            rn._execute(todo, index)
        out = {}
        for l in lines:
            e = index.get(l["planner_key"]) or {}
            out[l["planner_key"]] = {"status": e.get("status"), "run_id": e.get("run_id"), "summary": summary_of(e)}
        return out

    return run
