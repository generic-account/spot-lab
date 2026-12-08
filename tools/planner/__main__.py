"""CLI: python -m tools.planner {plan,calibrate,size,run,merge-runs,backfill-outputs,budget} ...

experiment.v3 staging (docs/design/search-v3.md §3.11):

    plan <spec> --out <plan> --stage shapes          shapes.parquet + shapes.json (prints the table)
    size <spec> --out <plan> --runs <runs>           failure-free N_min probes -> <plan>/sizing.json
    plan <spec> --out <plan> --stage main --sizing <plan>/sizing.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from tools.paths import data_root, repo_root

from . import calibrate as CAL
from . import outputs as OUT
from . import plan as P
from . import runner as R


def _default_bin() -> Path:
    """$SPOTLAB_RUN, else this checkout's bin/spotlab-run (tools/cargo_shared.sh copies builds there;
    docs/dev.md), else the main checkout's bin/."""
    env = os.environ.get("SPOTLAB_RUN")
    if env:
        return Path(env)
    for base in (repo_root(), data_root()):
        if (base / R.DEFAULT_BIN).exists():
            return base / R.DEFAULT_BIN
    return repo_root() / R.DEFAULT_BIN


def _shard(v: str):
    try:
        return R.parse_shard(v)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))


def _reps(v: str):
    try:
        return R.parse_reps(v)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))


def _plan_opts(a) -> P.Options:
    return P.Options(
        root=Path(a.root).resolve(), data_root=Path(a.data_root).resolve(), out=Path(a.out).resolve(), zone=a.zone,
        coverage=[Path(c) for c in a.coverage] if a.coverage else None,
        pp_coverage=[Path(c) for c in a.pp_coverage] if getattr(a, "pp_coverage", None) else None,
        max_horizon_s=a.max_horizon_days * 86400.0, first_order_window_s=a.first_order_window_s,
        timing_dir=Path(a.timing_dir) if a.timing_dir else None, systems=Path(a.systems) if a.systems else None,
        shape_paths=json.loads(Path(a.shape_paths).read_text()) if a.shape_paths else None,
        il_hardware=a.il_hardware, refstats_bin=_refstats_bin(a),
        refstats_horizon_s=a.refstats_horizon_days * 86400.0,
        stage=getattr(a, "stage", "main"), sizing=Path(a.sizing).resolve() if getattr(a, "sizing", None) else None,
        spotlab_bin=Path(a.spotlab_bin).resolve() if getattr(a, "spotlab_bin", None) else None,
    )


def _refstats_bin(a):
    """--refstats-bin, else the default binary if it exists (off with --no-refstats)."""
    if a.no_refstats:
        return None
    if a.refstats_bin:
        return Path(a.refstats_bin).resolve()
    from analysis.estimators import default_refstats_bin

    b = default_refstats_bin()
    return b.resolve() if b.exists() else None


def shape_table_text(doc: dict) -> str:
    """The shapes stage as a fixed-width table (one row per role x shape)."""
    cols = [("role", "role"), ("instance_type", "type"), ("tp", "tp"), ("ep", "ep"), ("dp_attention", "dpa"),
            ("variant", "variant"), ("scheduler_profile", "profile"), ("feasible", "ok"),
            ("max_num_seqs", "seqs"), ("max_num_batched_tokens", "tokens"), ("batch_tier", "tier"),
            ("kv_tokens_per_replica", "kv_tok/repl"), ("measured_frac", "meas"), ("on_demand_per_hour", "$/h"),
            ("shape_key", "shape_key"), ("reasons", "reasons / dominated_by")]

    def fmt(r, k):
        v = r.get(k)
        if k == "reasons":
            v = ";".join(x for x in (r.get("reasons") or "",
                                     f"dominated_by:{r['dominated_by']}" if r.get("dominated_by") else "") if x)
        if v is None or (isinstance(v, float) and v != v) or v == "":
            return "-"
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, float):
            return f"{v:.3g}" if k == "measured_frac" else f"{v:g}"
        return str(v)

    rows = [[fmt(r, k) for k, _ in cols] for r in doc["rows"]]
    w = [max([len(h)] + [len(x[i]) for x in rows]) for i, (_, h) in enumerate(cols)]
    lines = ["  ".join(h.ljust(w[i]) for i, (_, h) in enumerate(cols)).rstrip()]
    lines += ["  ".join(x[i].ljust(w[i]) for i in range(len(cols))).rstrip() for x in rows]
    lines.append(f"\n{doc['n_shapes']} shapes, {doc['n_statically_feasible']} statically feasible, "
                 f"{doc['n_feasible']} after exact dominance; pool universe {len(doc['pool_universe'])} pools; "
                 f"{len(doc['cells'])} cells (t_end_s {sorted({c['t_end_s'] for c in doc['cells']})})")
    for x in doc.get("dominance") or []:
        lines.append(f"  {x}")
    for x in doc.get("warnings") or []:
        lines.append(f"  warning: {x}")
    return "\n".join(lines)


def _keys(values):
    """--keys values: planner keys or run ids, or @FILE with one per line (blank lines and # comments skipped)."""
    out = []
    for v in values or []:
        if v.startswith("@"):
            out += [l.split("#", 1)[0].strip() for l in Path(v[1:]).read_text().splitlines()]
        else:
            out.append(v)
    return [k for k in out if k]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.planner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def plan_args(p):
        p.add_argument("spec", type=Path)
        p.add_argument("--out", required=True)
        p.add_argument("--root", default=str(repo_root()), help="repo root for catalog/, providers/ (env SPOTLAB_ROOT)")
        p.add_argument("--data-root", default=str(data_root()), help="directory containing data/ (env SPOTLAB_DATA_ROOT)")
        p.add_argument("--zone", default=P.DEFAULT_ZONE)
        p.add_argument("--coverage", nargs="*", help="coverage JSON files (default: <data-root>/data/coverage/{coverage,long_context}.json)")
        p.add_argument("--pp-coverage", nargs="*",
                       help="PP-stage coverage JSON files, read by PP roles only after --coverage (default: "
                            "<data-root>/data/coverage/pp_coverage.json unless --coverage is given)")
        p.add_argument("--max-horizon-days", type=float, default=30.0, help="t_end auto cap; beyond → first-order only")
        p.add_argument("--first-order-window-s", type=float, default=86400.0)
        p.add_argument("--timing-dir", help="compiled AISim specs <sha>.bin → [engine].spec (needs --systems)")
        p.add_argument("--systems")
        p.add_argument("--shape-paths", help='JSON {"<path>": {"<value>": {pi_t, kappa, tau_t_s, sev_mean, sev_c, sev_t}}}')
        p.add_argument("--il-hardware", choices=("auto", "registry"), default="auto",
                       help='[engine].hardware: "auto" (derived by spotlab-run) or the registry IL hardware name')
        p.add_argument("--refstats-bin", help="spotlab-refstats (default: $SPOTLAB_REFSTATS or <checkout>/bin/, if present)")
        p.add_argument("--no-refstats", action="store_true", help="no reference statistics / victim age files")
        p.add_argument("--refstats-horizon-days", type=float, default=365.0)
        p.add_argument("--spotlab-bin", help="spotlab-run whose sha256 sizing.json records / must match "
                                             "(default: <checkout>/bin/spotlab-run)")

    p = sub.add_parser("plan", help="experiment.v2/v3 → candidates.parquet + run.v2 TOMLs")
    plan_args(p)
    p.add_argument("--stage", choices=("shapes", "main", "frontier"), default="main",
                   help="'shapes' writes v3 shapes only, 'frontier' expands the [frontier] load grid")
    p.add_argument("--allow-pending-rust", action="store_true",
                   help="deprecated, no effect: spotlab-run implements [workload].fixed_concurrency")
    p.add_argument("--sizing", help="v3 fleet.mode = 'headroom': sizing.json from `size`")
    p = sub.add_parser("size", help="v3: failure-free N_min per shape -> <out>/sizing.json (runs spotlab-run)")
    plan_args(p)
    p.add_argument("--runs", type=Path, required=True, help="the experiment's runs dir (probes are reused)")
    p.add_argument("--bin", default=str(_default_bin()))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--capacity-probe-units", type=int, default=1)
    p.add_argument("--outputs", choices=OUT.LEVELS, help="spotlab-run --outputs level for the probes (they become "
                                                       "main-plan runs); default: not passed (the binary's default)")
    p.add_argument("--retry-errors", action="store_true",
                   help="re-execute probes whose index entry is an error (an errored probe leaves its unit unresolved)")
    p = sub.add_parser("calibrate", help="resolve rate = 'calibrate' with saturation runs")
    plan_args(p)
    p.add_argument("--bin", default=str(_default_bin()))
    p.add_argument("--initial-rate", type=float, default=0.01)
    p = sub.add_parser("run", help="execute a plan with spotlab-run")
    p.add_argument("plan_dir", type=Path)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--bin", default=str(_default_bin()))
    p.add_argument("--root", type=Path, help="local repo root, if the plan was made elsewhere (default: the plan's "
                                             "root if it exists here, else this checkout)")
    p.add_argument("--data-root", type=Path, help="local parent of data/ (default: the plan's if it exists here, "
                                                  "else $SPOTLAB_DATA_ROOT, else --root)")
    p.add_argument("--shard", type=_shard, metavar="I/N", help="run only the deterministic partition I of N (0 <= I < N)")
    p.add_argument("--only", choices=("failure_free", "failure"), help="run one phase only (no budget reduction)")
    p.add_argument("--reps", type=_reps, metavar="R[,R...]",
                   help="run only these replicate indices (meta.rep), selected before --shard (no budget reduction)")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--mem-cap-mb", type=float, default=1500.0)
    p.add_argument("--default-rss-mb", type=float, default=600.0)
    p.add_argument("--default-sec-per-sim-hour", type=float, default=None)
    p.add_argument("--retry-errors", action="store_true")
    p.add_argument("--ignore-budget", action="store_true")
    p.add_argument("--timeout-s", type=float, default=None)
    p.add_argument("--outputs", choices=OUT.LEVELS, help="spotlab-run --outputs level (not part of any id); "
                                                       "default: not passed (the binary's default)")
    p.add_argument("--passes", action="store_true",
                   help="spotlab-run --passes: per-pass tables (schemas §6.7.9; also on with the spec's "
                        "[outputs] passes = true); not part of any id")
    p = sub.add_parser("merge-runs", help="merge the runs dirs of `run --shard` into one runs dir")
    p.add_argument("out_runs", type=Path, help="new (empty) runs dir")
    p.add_argument("src_runs", nargs="+", type=Path)
    p.add_argument("--plan", type=Path,
                   help="plan dir to validate against and record in the merged index (default: entries' plan_dir if present, else <out>/../plan)")
    p.add_argument("--allow-partial", action="store_true",
                   help="downgrade missing planned keys to a warning (extra keys still fail)")
    p = sub.add_parser("backfill-outputs", help="re-run finished runs at a higher --outputs level; install the "
                                                "new output files only if the core set reproduces")
    p.add_argument("runs_dir", type=Path)
    p.add_argument("--plan", type=Path, help="plan dir, for relocation and --select (default: the entries' plan_dir)")
    p.add_argument("--root", type=Path, help="local repo root, as for `run`")
    p.add_argument("--data-root", type=Path, help="local parent of data/, as for `run`")
    p.add_argument("--bin", default=str(_default_bin()), help="the new spotlab-run (no sizing.json pin)")
    p.add_argument("--outputs", choices=OUT.LEVELS, default="standard")
    p.add_argument("--keys", nargs="+", help="planner keys or run ids, or @FILE (one per line)")
    p.add_argument("--select", choices=("headline",),
                   help="headline: runs in [robustness].headline_cells cells (other sets, e.g. regret pairs: --keys @FILE)")
    p.add_argument("--spec", type=Path, help="experiment spec for --select headline (default: plan.json spec)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--timeout-s", type=float, default=None)
    p.add_argument("--keep-scratch", action="store_true", help="keep <runs>/.backfill/<key> of mismatched/failed runs")
    p.add_argument("--dry-run", action="store_true", help="list the runs that would be backfilled")
    p = sub.add_parser("budget", help="budget projection for a plan and its runs")
    p.add_argument("plan_dir", type=Path)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--default-sec-per-sim-hour", type=float, default=None)

    a = ap.parse_args(argv)
    if a.cmd == "plan":
        try:
            s = P.plan(a.spec, _plan_opts(a))
        except P.PlanError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        if a.stage == "shapes":
            print(shape_table_text(s))
            return 0
        report = {k: s[k] for k in ("experiment", "n_candidates", "n_feasible", "n_runs", "n_runs_by_mode",
                                   "n_unsupported", "warnings")}
        if s.get("stage") == "frontier":
            report["estimated_cpu_hours"] = s["frontier"]["estimated_cpu_hours"]
        print(json.dumps(report, indent=1))
    elif a.cmd == "size":
        from . import sizing as SZ

        o = _plan_opts(a)
        o.spotlab_bin = o.spotlab_bin or Path(a.bin).resolve()
        try:
            spec = P.load_spec(a.spec, o.root)
            outputs = OUT.frontier_level(a.outputs) if "frontier" in spec else a.outputs
            fn = SZ.runner_run_fn(o.out, a.runs, Path(a.bin), workers=a.workers, outputs=outputs,
                                  retry_errors=a.retry_errors)
            r = SZ.size(a.spec, o, fn, n_cap=a.capacity_probe_units)
        except (P.PlanError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(json.dumps({k: {kk: vv for kk, vv in u.items() if kk != "probes"} for k, u in r["units"].items()},
                         indent=1))
    elif a.cmd == "calibrate":
        o = _plan_opts(a)
        fn = CAL.binary_run_fn(Path(a.bin), o.out / "calibration_runs")
        r = CAL.calibrate(a.spec, o, fn, initial_rate=a.initial_rate)
        print(json.dumps(r, indent=1))
    elif a.cmd == "run":
        ro = R.RunnerOptions(plan_dir=a.plan_dir, runs_dir=a.runs, bin=Path(a.bin), workers=a.workers,
                             mem_cap_mb=a.mem_cap_mb, default_rss_mb=a.default_rss_mb,
                             default_sec_per_sim_hour=a.default_sec_per_sim_hour, retry_errors=a.retry_errors,
                             ignore_budget=a.ignore_budget, timeout_s=a.timeout_s,
                             root=a.root, data_root=a.data_root, shard=a.shard, only=a.only, reps=a.reps,
                             outputs=a.outputs, passes=a.passes)
        try:
            print(json.dumps(R.Runner(ro).run(), indent=1))
        except R.BudgetExceeded as e:
            print(f"budget exceeded: {e}", file=sys.stderr)
            return 3
        except R.BinaryMismatch as e:
            print(f"error: {e}", file=sys.stderr)
            return 4
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    elif a.cmd == "merge-runs":
        try:
            print(json.dumps(R.merge_runs(a.out_runs, a.src_runs, a.plan, allow_partial=a.allow_partial), indent=1))
        except (R.RunMergeError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    elif a.cmd == "backfill-outputs":
        try:
            r = OUT.backfill(a.runs_dir, Path(a.bin), a.outputs, plan_dir=a.plan, root=a.root, data_root=a.data_root,
                             keys=_keys(a.keys) if a.keys else None, select=a.select, spec=a.spec,
                             workers=a.workers, timeout_s=a.timeout_s, keep_scratch=a.keep_scratch,
                             dry_run=a.dry_run, log=lambda s: print(s, file=sys.stderr, flush=True))
        except (ValueError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(json.dumps(r, indent=1))
        return 1 if r["counts"].get("mismatch") or r["counts"].get("error") else 0
    elif a.cmd == "budget":
        try:
            r = R.Runner(R.RunnerOptions(plan_dir=a.plan_dir, runs_dir=a.runs, default_sec_per_sim_hour=a.default_sec_per_sim_hour))
            print(json.dumps(r.check_budget(R.load_plan(a.plan_dir), R.read_index(a.runs)), indent=1))
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
