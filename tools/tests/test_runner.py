"""Runner with a fake spotlab-run: resumability, failure classification, infeasibility
propagation, memory admission and budget reduction rules."""
import json
import os
import stat
import sys
from pathlib import Path

import pytest

from tools.planner import plan as P
from tools.planner import runner as R
from tools.tests.test_planner import FAIL_SPEC, ROOT, SHAPES

FAKE = r'''#!{py}
import json, os, sys, time, tomllib
sys.path.insert(0, {root!r})
from tools.planner.ids import id_of
cfg_path, out = sys.argv[1], sys.argv[2]
cfg = tomllib.loads(open(cfg_path).read())
log = os.environ["FAKE_LOG"]
a = cfg["candidate"]["aggregated"]
with open(log, "a") as f:
    f.write(json.dumps({{"ev": "start", "t": time.time(), "mode": cfg["mode"]}}) + "\n")
time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))
if cfg["mode"] == "failure_free" and a["replicas"] == 16 and a["spot_fraction"] == 0.5 and a["tp"] == 1:
    print("error: role aggregated: 16 replicas do not pack into instances", file=sys.stderr); sys.exit(1)
if cfg["mode"] == "long_horizon" and a["tp"] == 1 and a["replicas"] == 8 and cfg["rep"] == 3:
    print("thread 'main' panicked at invariant", file=sys.stderr); sys.exit(101)
os.makedirs(out, exist_ok=True)
h = cfg["windows"]["t_end_s"]
spsh = 1.0 if a["tp"] == 1 else 100.0
json.dump({{"schema": "run.v2", "run_id": id_of(cfg), "candidate_id": id_of(cfg["candidate"]), "env_id": "e",
           "mode": cfg["mode"], "rep": cfg["rep"], "split": cfg["split"], "status": "ok", "seeds": {{"run": 0}}}},
          open(os.path.join(out, "manifest.json"), "w"))
json.dump({{"schema": "summary.v1", "window": [cfg["windows"]["t_warm_s"], h], "bill": {{"total": 1.0}},
           "n_counted": 10, "slo": {{"L": {{"n_slo": 9, "n_slo_turns": 9, "q": 0.9}}}}, "hist": {{}}, "daily": [],
           "per_pool": {{}}, "secondary": {{}}, "event": None}}, open(os.path.join(out, "summary.json"), "w"))
json.dump({{"wall_s": h / 3600 * spsh, "sim_s": h + 3600, "peak_rss_kib": int(os.environ.get("FAKE_RSS_KIB", "100000"))}},
          open(os.path.join(out, "timing.json"), "w"))
open(os.path.join(out, "run.toml"), "w").write(open(cfg_path).read())
with open(log, "a") as f:
    f.write(json.dumps({{"ev": "end", "t": time.time()}}) + "\n")
'''


@pytest.fixture
def fake_bin(tmp_path, monkeypatch):
    p = tmp_path / "fake-spotlab-run"
    p.write_text(FAKE.format(py=sys.executable, root=str(ROOT)))
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "calls.jsonl"))
    return p


def _spec(tmp_path, cpu_hours):
    fit = {"schema": "env.fit.v2", "model": "regime_compound_k2", "h_estimate_per_instance_day": 1.0,
           "params": {"pi_T": 0.1, "kappa": 10.0, "tau_T_s": 1800.0,
                      "severity": {"C": {"mean": 0.1, "conc": 2.0}, "T": {"mean": 0.1, "conc": 2.0}}}}
    (tmp_path / "fit.json").write_text(json.dumps(fit))
    text = (FAIL_SPEC.replace("FIT", str(tmp_path / "fit.json")).replace("HEADS", "[]")
            .replace('t_end_s = "auto"', "t_end_s = 18000")
            .replace('modes = ["failure_free", "long_horizon", "event_conditioned"]', 'modes = ["failure_free", "long_horizon"]')
            .replace("cpu_hours = 1", f"cpu_hours = {cpu_hours}"))
    p = tmp_path / "spec.toml"
    p.write_text(text)
    return p


def _calls(tmp_path):
    f = tmp_path / "calls.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []


def _runner(tmp_path, fake_bin, **kw):
    return R.Runner(R.RunnerOptions(plan_dir=tmp_path / "plan", runs_dir=tmp_path / "runs", bin=fake_bin,
                                    poll_s=0.01, log=lambda s: None, **kw))


def test_budget_reduction_infeasible_skip_errors_and_resume(tmp_path, fake_bin):
    # 8 candidates; horizon 5 h; FF: 32 runs; LH: 2 cells × 32 runs. tp1 costs 1 s/h, tp2 100 s/h.
    # FF spent = 16×5 + 16×500 − (4 infeasible tp1 runs × 5) = 8060 s; all LH would add 32 000 s.
    # Budget 2.5 h = 9000 s: reduction rule 1 (fix tp = 1) leaves 24 runnable LH runs × 5 s.
    spec = _spec(tmp_path, 2.5)
    # Hermetic: no coverage (IL TOML fit only) and an empty data_root, so neither the checkout's
    # data/coverage nor any other data/ can change feasibility. The runner re-plans for budget
    # reduction from plan.json's options; coverage=[] must survive that round trip.
    P.plan(spec, P.Options(root=ROOT, data_root=tmp_path / "nodata", out=tmp_path / "plan", coverage=[], shape_paths=SHAPES))
    plan_json = tmp_path / "plan/plan.json"
    saved_plan = json.loads(plan_json.read_text())
    assert saved_plan["options"]["coverage"] == []
    saved_plan["options"]["allow_pending_rust"] = True  # Legacy saved no-op.
    plan_json.write_text(json.dumps(saved_plan))
    res = _runner(tmp_path, fake_bin).run()
    plan = json.loads((tmp_path / "plan/plan.json").read_text())
    assert plan["n_after_reduction"] == 4 and len(plan["reduction"]) == 1
    idx = R.read_index(tmp_path / "runs")
    ff_inf = [e for e in idx.values() if e["meta"]["mode"] == "failure_free" and e["status"] == "infeasible(packing)"]
    assert len(ff_inf) == 4  # 4 reps of the bad candidate
    lh_inf = [e for e in idx.values() if e["meta"]["mode"] == "long_horizon" and e["status"].startswith("infeasible")]
    assert len(lh_inf) == 8 and all(e["reason"] == "failure-free run infeasible" for e in lh_inf)
    errors = [e for e in idx.values() if e["status"] == "error"]
    assert len(errors) == 4 and all(e["meta"]["rep"] == 3 for e in errors)  # 2 cands × 2 cells; panics are errors
    assert (tmp_path / "runs/failed" / errors[0]["planner_key"] / "status.json").exists()
    assert res["budget"]["fits"]
    # The reduction dropped candidates whose failure-free runs had finished: reduced.jsonl keeps
    # them this plan's, so the (plan-scoped) ledger still has every finished run.
    from analysis import ledger as L

    reduced = [json.loads(l) for l in (tmp_path / "plan/reduced.jsonl").read_text().splitlines()]
    assert reduced and all(l["planner_key"] not in {p["planner_key"] for p in R.load_plan(tmp_path / "plan")}
                           for l in reduced)
    reduced_ff = {l["planner_key"] for l in reduced if l["mode"] == "failure_free"}
    assert reduced_ff and reduced_ff <= {k for k, e in idx.items() if e["status"] == "ok"}
    led = L.build(tmp_path / "runs", rebill=False)
    assert set(led["planner_key"]) == set(idx)
    ok = [e for e in idx.values() if e["status"] == "ok"]
    for e in ok:
        assert (tmp_path / "runs" / e["run_id"] / "manifest.json").exists() and "warning" not in e
    n = len(_calls(tmp_path))
    _runner(tmp_path, fake_bin).run()  # resume: nothing to do
    assert len(_calls(tmp_path)) == n
    _runner(tmp_path, fake_bin, retry_errors=True).run()
    assert len(_calls(tmp_path)) == n + 4  # only the 4 errored runs restart (failing runs log no "end")


def test_over_budget_after_all_rules_refuses_failure_runs(tmp_path, fake_bin):
    spec = _spec(tmp_path, 1.0)  # FF alone exceeds 3600 s
    P.plan(spec, P.Options(root=ROOT, data_root=ROOT, out=tmp_path / "plan", coverage=[], shape_paths=SHAPES))
    with pytest.raises(R.BudgetExceeded):
        _runner(tmp_path, fake_bin).run()
    idx = R.read_index(tmp_path / "runs")
    assert all(e["meta"]["mode"] == "failure_free" for e in idx.values())


def test_memory_admission_serializes_large_runs(tmp_path, fake_bin, monkeypatch):
    monkeypatch.setenv("FAKE_SLEEP", "0.2")
    monkeypatch.setenv("FAKE_RSS_KIB", str(800 * 1024))
    P.plan(ROOT / "experiments/examples/ff_tiny.toml", P.Options(root=ROOT, data_root=ROOT, out=tmp_path / "plan", coverage=[], shape_paths=SHAPES))
    # default_rss_mb 600 → two may start together; once 800 MB is measured (×1.1), one at a time.
    _runner(tmp_path, fake_bin, workers=3, mem_cap_mb=1500, default_rss_mb=1000).run()
    ev = _calls(tmp_path)
    running, peak = 0, 0
    for e in sorted(ev, key=lambda e: (e["t"], e["ev"] == "start")):
        running += 1 if e["ev"] == "start" else -1
        peak = max(peak, running)
    assert peak == 1 and len([e for e in ev if e["ev"] == "start"]) == 6


def test_est_rss_and_spsh_defaults():
    assert R.est_rss({}, "c", 600.0) == 600.0
    m = {"a": {"spsh": [2.0, 4.0], "rss_mb": [100.0]}, "b": {"spsh": [10.0], "rss_mb": [300.0]}}
    assert R.est_rss(m, "a", 600.0) == pytest.approx(110.0)
    assert R.est_rss(m, "z", 600.0) == pytest.approx(330.0)
    assert R.est_spsh(m, "a", None) == 3.0 and R.est_spsh(m, "z", None) == 10.0 and R.est_spsh({}, "z", 7.0) == 7.0
    assert R.classify_failure("x does not fit in HBM", "failure_free") == "infeasible(oom)"
    assert R.classify_failure("x does not fit in HBM", "long_horizon") == "error"


def test_foreign_failure_free_infeasibility_does_not_gate_this_plan(tmp_path, fake_bin):
    """Mixed-index resume: the runs index outlives plans. A failure-free entry written by another
    plan (another serving config, e.g. KV capacity, so another planner_key) for the same candidate
    and cell must not skip this plan's failure runs; only this plan's own failure-free runs gate."""
    spec = _spec(tmp_path, 100.0)
    P.plan(spec, P.Options(root=ROOT, data_root=tmp_path / "nodata", out=tmp_path / "plan", coverage=[],
                           shape_paths=SHAPES))
    lines = R.load_plan(tmp_path / "plan")
    lh = next(l for l in lines if l["mode"] == "long_horizon" and l["status"] == "planned"
              and l["meta"].get("ff_cell") is not None and l["meta"]["rep"] != 3)
    ff = next(l for l in lines if l["mode"] == "failure_free"
              and l["meta"]["candidate_key"] == lh["meta"]["candidate_key"]
              and l["meta"].get("cell") == lh["meta"]["ff_cell"])
    (tmp_path / "runs").mkdir()
    R.append_index(tmp_path / "runs", {"planner_key": "old-plan-ff", "meta": ff["meta"], "run_id": None, "dir": None,
                                       "status": "infeasible(oom)", "reason": "old capacity"})
    _runner(tmp_path, fake_bin).run()
    idx = R.read_index(tmp_path / "runs")
    assert idx[ff["planner_key"]]["status"] == "ok"
    assert idx[lh["planner_key"]]["status"] == "ok"
    assert idx["old-plan-ff"]["status"] == "infeasible(oom)"  # kept in the index, not consulted


def test_budget_report_ignores_foreign_plan_entries(tmp_path):
    """Mixed index: another plan's infeasible failure-free run of the same candidate and cell
    does not hide this plan's failure runs from the projection; this plan's own does. Another
    plan's failure results do not block reduction either."""
    spec = _spec(tmp_path, 100.0)
    P.plan(spec, P.Options(root=ROOT, data_root=tmp_path / "nodata", out=tmp_path / "plan", coverage=[],
                           shape_paths=SHAPES))
    lines = R.load_plan(tmp_path / "plan")
    lh = next(l for l in lines if l["mode"] == "long_horizon" and l["status"] == "planned"
              and l["meta"].get("ff_cell") is not None)
    ff = next(l for l in lines if l["mode"] == "failure_free"
              and l["meta"]["candidate_key"] == lh["meta"]["candidate_key"]
              and l["meta"].get("cell") == lh["meta"]["ff_cell"])
    runs = tmp_path / "runs"
    runs.mkdir()

    def remaining(index):
        return R.budget_report(lines, index, runs, None, 1.0)["remaining_est_s"]

    base = remaining({})
    foreign = {"old-plan-ff": {"planner_key": "old-plan-ff", "meta": ff["meta"], "status": "infeasible(oom)"},
               "old-plan-lh": {"planner_key": "old-plan-lh", "meta": lh["meta"], "status": "ok"}}
    assert remaining(foreign) == pytest.approx(base)
    own = {ff["planner_key"]: dict(foreign["old-plan-ff"], planner_key=ff["planner_key"])}
    assert remaining(own) < base - ff["horizon_s"] / 3600.0 + 1e-9  # its failure runs are skipped too

    r = _runner(tmp_path, None)
    r.check_budget = lambda lines, index: {"fits": False, "done_s": 0.0, "remaining_est_s": 1.0,
                                           "unmeasured_runs": 0, "budget_s": 0.0}
    r._needs_relocation = lambda lines: False
    r._budget = lambda: {"reduction_rules": []}
    with pytest.raises(R.BudgetExceeded, match="after all 0 reduction rules"):
        r.reduce_if_needed(lines, foreign)
    with pytest.raises(R.BudgetExceeded, match="failure results exist"):
        r.reduce_if_needed(lines, {lh["planner_key"]: dict(foreign["old-plan-lh"], planner_key=lh["planner_key"])})
