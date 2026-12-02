"""CLI: python -m tools.planner {plan,calibrate,run,budget} ..."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import calibrate as CAL
from . import plan as P
from . import runner as R


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_data_root() -> Path:
    env = os.environ.get("SPOTLAB_DATA_ROOT")
    if env:
        return Path(env)
    root = _repo_root()
    # Worktrees under <main>/.claude/worktrees/<name>: data/ lives in the main checkout.
    if not (root / "data").exists() and root.parent.name == "worktrees":
        return root.parents[2]
    return root


def _default_bin() -> Path:
    """$SPOTLAB_RUN, else this checkout's bin/spotlab-run (tools/cargo_shared.sh copies builds there;
    docs/dev.md), else the main checkout's bin/."""
    env = os.environ.get("SPOTLAB_RUN")
    if env:
        return Path(env)
    for base in (_repo_root(), _default_data_root()):
        if (base / R.DEFAULT_BIN).exists():
            return base / R.DEFAULT_BIN
    return _repo_root() / R.DEFAULT_BIN


def _plan_opts(a) -> P.Options:
    return P.Options(
        root=Path(a.root).resolve(), data_root=Path(a.data_root).resolve(), out=Path(a.out).resolve(), zone=a.zone,
        coverage=[Path(c) for c in a.coverage] if a.coverage else None,
        max_horizon_s=a.max_horizon_days * 86400.0, first_order_window_s=a.first_order_window_s,
        timing_dir=Path(a.timing_dir) if a.timing_dir else None, systems=Path(a.systems) if a.systems else None,
        shape_paths=json.loads(Path(a.shape_paths).read_text()) if a.shape_paths else None,
        il_hardware=a.il_hardware, refstats_bin=_refstats_bin(a),
        refstats_horizon_s=a.refstats_horizon_days * 86400.0,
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.planner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def plan_args(p):
        p.add_argument("spec", type=Path)
        p.add_argument("--out", required=True)
        p.add_argument("--root", default=str(_repo_root()), help="repo root for catalog/, providers/ (default: this checkout)")
        p.add_argument("--data-root", default=str(_default_data_root()), help="where data/ lives (env SPOTLAB_DATA_ROOT)")
        p.add_argument("--zone", default=P.DEFAULT_ZONE)
        p.add_argument("--coverage", nargs="*", help="coverage JSON files (default: <data-root>/data/coverage/{coverage,long_context}.json)")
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

    p = sub.add_parser("plan", help="experiment.v2 → candidates.parquet + run.v2 TOMLs")
    plan_args(p)
    p = sub.add_parser("calibrate", help="resolve rate = 'calibrate' with saturation runs")
    plan_args(p)
    p.add_argument("--bin", default=str(_default_bin()))
    p.add_argument("--initial-rate", type=float, default=0.01)
    p = sub.add_parser("run", help="execute a plan with spotlab-run")
    p.add_argument("plan_dir", type=Path)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--bin", default=str(_default_bin()))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--mem-cap-mb", type=float, default=1500.0)
    p.add_argument("--default-rss-mb", type=float, default=600.0)
    p.add_argument("--default-sec-per-sim-hour", type=float, default=None)
    p.add_argument("--retry-errors", action="store_true")
    p.add_argument("--ignore-budget", action="store_true")
    p.add_argument("--timeout-s", type=float, default=None)
    p = sub.add_parser("budget", help="budget projection for a plan and its runs")
    p.add_argument("plan_dir", type=Path)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--default-sec-per-sim-hour", type=float, default=None)

    a = ap.parse_args(argv)
    if a.cmd == "plan":
        s = P.plan(a.spec, _plan_opts(a))
        print(json.dumps({k: s[k] for k in ("experiment", "n_candidates", "n_feasible", "n_runs", "n_runs_by_mode",
                                            "n_unsupported", "warnings")}, indent=1))
    elif a.cmd == "calibrate":
        o = _plan_opts(a)
        fn = CAL.binary_run_fn(Path(a.bin), o.out / "calibration_runs")
        r = CAL.calibrate(a.spec, o, fn, initial_rate=a.initial_rate)
        print(json.dumps(r, indent=1))
    elif a.cmd == "run":
        ro = R.RunnerOptions(plan_dir=a.plan_dir, runs_dir=a.runs, bin=Path(a.bin), workers=a.workers,
                             mem_cap_mb=a.mem_cap_mb, default_rss_mb=a.default_rss_mb,
                             default_sec_per_sim_hour=a.default_sec_per_sim_hour, retry_errors=a.retry_errors,
                             ignore_budget=a.ignore_budget, timeout_s=a.timeout_s)
        try:
            print(json.dumps(R.Runner(ro).run(), indent=1))
        except R.BudgetExceeded as e:
            print(f"budget exceeded: {e}", file=sys.stderr)
            return 3
    elif a.cmd == "budget":
        r = R.Runner(R.RunnerOptions(plan_dir=a.plan_dir, runs_dir=a.runs, default_sec_per_sim_hour=a.default_sec_per_sim_hour))
        print(json.dumps(r.check_budget(R.load_plan(a.plan_dir), R.read_index(a.runs)), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
