"""Burst support (docs/burst.md): sharded runs + merge, relocatable plans with stable run ids,
commit pinning without .git, and the failure-free provider copy used by ff_rebill."""
import json
import os
import shutil
import stat
import subprocess
import sys
import tomllib
from pathlib import Path

import pandas as pd
import pytest

from analysis import ff_rebill as FR
from tools.planner import plan as P
from tools.planner import runner as R
from tools.planner import sizing as SZ
from tools.planner.ids import id_of
from tools.tests.test_planner import ROOT, SHAPES
from tools.tests.test_runner import _spec, fake_bin  # noqa: F401  (pytest fixture)

# A fake spotlab-run that, like Rust, hashes the TOML it was given (run_id, env_id) and fails
# when a config path does not exist on this host (a stale, unrelocated path).
PATHS_FAKE = r'''#!{py}
import json, os, sys, tomllib
sys.path.insert(0, {root!r})
from tools.planner.runner import rust_id_of as id_of
cfg_path, out = sys.argv[1], sys.argv[2]
cfg = tomllib.loads(open(cfg_path).read())
def walk(v):
    if isinstance(v, dict):
        for x in v.values(): yield from walk(x)
    elif isinstance(v, list):
        for x in v: yield from walk(x)
    elif isinstance(v, str) and v.startswith("/"):
        yield v
missing = [p for p in walk(cfg) if not os.path.exists(p)]
if missing:
    print("error: missing path " + missing[0], file=sys.stderr); sys.exit(1)
env = {{k: cfg.get(k, {{}}) for k in ("environment", "lifecycle", "network", "provider")}}
bad = os.environ.get("FAKE_BAD_ID") == "1"
os.makedirs(out, exist_ok=True)
json.dump({{"schema": "run.v2", "run_id": "0" * 16 if bad else id_of(cfg), "candidate_id": id_of(cfg["candidate"]),
           "env_id": id_of(env), "mode": cfg["mode"], "rep": cfg["rep"], "status": "ok"}},
          open(os.path.join(out, "manifest.json"), "w"))
json.dump({{"schema": "summary.v1", "window": [0, cfg["windows"]["t_end_s"]], "n_counted": 1}},
          open(os.path.join(out, "summary.json"), "w"))
json.dump({{"wall_s": 1.0, "sim_s": 1.0, "peak_rss_kib": 1000}}, open(os.path.join(out, "timing.json"), "w"))
open(os.path.join(out, "run.toml"), "w").write(open(cfg_path).read())
'''


def _exe(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _runner(plan, runs, bin_, **kw):
    return R.Runner(R.RunnerOptions(plan_dir=plan, runs_dir=runs, bin=bin_, poll_s=0.01, log=lambda s: None, **kw))


# ------------------------------------------------------------------------------------- sharding
def _lines(n, cost=None):
    return [{"planner_key": f"{i:04x}", "status": "planned", "horizon_s": (cost(i) if cost else None)} for i in range(n)]


def test_shards_partition_the_planned_lines_deterministically():
    lines = _lines(50, cost=lambda i: 100.0 * (1 + i % 7)) + [{"planner_key": "zz", "status": "unsupported"}]
    shards = [R.shard_lines(lines, (i, 4)) for i in range(4)]
    keys = [{l["planner_key"] for l in s} for s in shards]
    assert set().union(*keys) == {l["planner_key"] for l in lines if l["status"] == "planned"}
    assert sum(len(k) for k in keys) == 50  # disjoint; unsupported lines go nowhere
    # Independent of plan order (and of anything but plan.jsonl).
    assert [{l["planner_key"] for l in R.shard_lines(lines[::-1], (i, 4))} for i in range(4)] == keys
    loads = [sum(l["horizon_s"] for l in s) for s in shards]
    assert max(loads) - min(loads) <= 700.0  # LPT: within the largest single cost


def test_shards_without_costs_round_robin_over_sorted_keys():
    lines = _lines(10)
    assert [l["planner_key"] for l in R.shard_lines(lines[::-1], (1, 3))] == ["0007", "0004", "0001"]
    assert R.parse_shard("2/3") == (2, 3)
    for bad in ("3/3", "-1/2", "1", "a/b"):
        with pytest.raises(ValueError):
            R.parse_shard(bad)


def test_sharded_runs_merge_to_the_single_runner_result(tmp_path, fake_bin):
    """FAIL_SPEC has a candidate whose failure-free runs are infeasible (its failure runs are
    skipped) and runs that panic. Three shards + merge-runs must give the single runner's index."""
    spec = _spec(tmp_path, 1000.0)
    P.plan(spec, P.Options(root=ROOT, data_root=tmp_path / "nodata", out=tmp_path / "plan", coverage=[],
                           shape_paths=SHAPES))
    _runner(tmp_path / "plan", tmp_path / "single", fake_bin).run()
    for i in range(3):
        _runner(tmp_path / "plan", tmp_path / f"shard{i}", fake_bin, shard=(i, 3)).run()
    res = R.merge_runs(tmp_path / "merged", [tmp_path / f"shard{i}" for i in range(3)], tmp_path / "plan")
    single, merged = R.read_index(tmp_path / "single"), R.read_index(tmp_path / "merged")
    assert set(single) == set(merged) and res["n_runs"] == len(single)
    for k, e in single.items():
        m = merged[k]
        assert (m["status"], m["run_id"], m["dir"]) == (e["status"], e["run_id"], e["dir"]), k
        assert m["plan_dir"] == str((tmp_path / "plan").resolve())
        if e["dir"]:
            assert (tmp_path / "merged" / e["dir"]).is_dir()
    skipped = [e for e in merged.values() if e.get("reason") == "failure-free run infeasible"]
    assert skipped and len(skipped) == sum(e.get("reason") == "failure-free run infeasible" for e in single.values())
    assert all(e["dir"] is None for e in skipped)
    # A rerun of a shard elsewhere (same deterministic results, other wall times) merges; a
    # tampered result does not; a finished result supersedes an error.
    _runner(tmp_path / "plan", tmp_path / "rerun", fake_bin, shard=(0, 3)).run()
    srcs = [tmp_path / f"shard{i}" for i in range(3)] + [tmp_path / "rerun"]
    assert R.merge_runs(tmp_path / "merged2", srcs)["n_runs"] == len(single)
    ok = next(e for e in R.read_index(tmp_path / "rerun").values() if e["status"] == "ok")
    (tmp_path / "rerun" / ok["dir"] / "summary.json").write_text("{}")
    with pytest.raises(R.RunMergeError, match="conflicting"):
        R.merge_runs(tmp_path / "merged3", srcs)
    assert not (tmp_path / "merged3").exists()
    err = dict(ok, status="error", run_id=None, dir=None, reason="killed")
    (tmp_path / "errs").mkdir()
    (tmp_path / "errs/index.jsonl").write_text(json.dumps(err) + "\n")
    out = R.merge_runs(tmp_path / "merged4", [tmp_path / "errs", tmp_path / "shard0", tmp_path / "shard1", tmp_path / "shard2"])
    assert out["superseded_errors"] == 1 and R.read_index(tmp_path / "merged4")[ok["planner_key"]]["status"] == "ok"
    with pytest.raises(R.RunMergeError, match="empty"):
        R.merge_runs(tmp_path / "merged4", [tmp_path / "shard0"])


def test_cli_run_shard_and_merge(tmp_path, fake_bin):
    spec = _spec(tmp_path, 1000.0)
    P.plan(spec, P.Options(root=ROOT, data_root=tmp_path / "nodata", out=tmp_path / "plan", coverage=[],
                           shape_paths=SHAPES))
    py = [sys.executable, "-m", "tools.planner"]
    for i in range(2):
        r = subprocess.run(py + ["run", str(tmp_path / "plan"), "--runs", str(tmp_path / f"s{i}"), "--bin", str(fake_bin),
                                 "--shard", f"{i}/2"], cwd=ROOT, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
    r = subprocess.run(py + ["merge-runs", str(tmp_path / "runs"), str(tmp_path / "s0"), str(tmp_path / "s1")],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert json.loads(r.stdout)["plan_dir"] == str((tmp_path / "plan").resolve())  # <out>/../plan
    r = subprocess.run(py + ["run", str(tmp_path / "plan"), "--runs", str(tmp_path / "x"), "--shard", "2/2"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 2 and "0 <= I < N" in r.stderr


# ----------------------------------------------------------------------------------- relocation
def _root_copy(dst: Path) -> Path:
    for d in ("providers", "experiments", "spotlab/configs", "catalog"):
        shutil.copytree(ROOT / d, dst / d)
    return dst


def _tiny_spec(root: Path, t_end_s=120) -> Path:
    text = (root / "experiments/examples/ff_tiny.toml").read_text()
    text = text.replace('instance_types = ["p5.48xlarge", "g6e.xlarge"]', 'instance_types = ["p5.48xlarge"]')
    text = text.replace("tp = [1, 2, 3]", "tp = [1]").replace("t_end_s = 120", f"t_end_s = {t_end_s}")
    p = root / "experiments/tiny.toml"
    p.write_text(text)
    return p


def _plan_then_move(tmp_path, t_end_s=120):
    """Plan under old/ (root, data root and plan dir), then move everything to new/ (another host)."""
    old = _root_copy(tmp_path / "old")
    P.plan(_tiny_spec(old, t_end_s), P.Options(root=old, data_root=old, out=old / "plan", coverage=[], shape_paths=SHAPES))
    return old


def test_relocated_plan_keeps_run_ids(tmp_path):
    old = _plan_then_move(tmp_path)
    original = {l["planner_key"]: (old / "plan" / l["toml"]).read_text()
                for l in map(json.loads, (old / "plan/plan.jsonl").read_text().splitlines())}
    new = tmp_path / "new"
    old.rename(new)
    exe = _exe(tmp_path / "fake", PATHS_FAKE.format(py=sys.executable, root=str(ROOT)))
    rn = _runner(new / "plan", tmp_path / "runs", exe, root=new, data_root=new)
    assert rn.relocated
    res = rn.run()
    assert res["counts"] == {"ok": len(original)}
    for key, e in R.read_index(tmp_path / "runs").items():
        d = tmp_path / "runs" / e["dir"]
        cfg = tomllib.loads(original[key])
        assert e["run_id"] == R.rust_id_of(cfg)  # the planned identity, not the relocated file's
        assert key == id_of(cfg)  # planner keys use ids.id_of (equal unless a float is in [1e-5, 1e-4))
        m = json.loads((d / "manifest.json").read_text())
        assert m["env_id"] == R.rust_id_of({k: cfg.get(k, {}) for k in R.ENV_ID_SECTIONS})
        assert m["relocated"]["run_id"] != m["run_id"]
        assert (d / "run.toml").read_text() == original[key]
        executed = (d / "relocated.toml").read_text()
        assert str(new) in executed and str(tmp_path / "old") not in executed
        if e["meta"]["mode"] == "failure_free":  # ff_rebill reprices from this copy
            assert (d / "provider.toml").read_bytes() == (new / "providers/aws.toml").read_bytes()


def test_relocation_refuses_when_python_and_rust_ids_disagree(tmp_path, monkeypatch):
    old = _plan_then_move(tmp_path)
    old.rename(tmp_path / "new")
    exe = _exe(tmp_path / "fake", PATHS_FAKE.format(py=sys.executable, root=str(ROOT)))
    monkeypatch.setenv("FAKE_BAD_ID", "1")
    _runner(tmp_path / "new/plan", tmp_path / "runs", exe, root=tmp_path / "new", data_root=tmp_path / "new").run()
    idx = R.read_index(tmp_path / "runs")
    assert idx and all(e["status"] == "error" and "relocation" in e["reason"] for e in idx.values())


def test_plan_on_its_own_host_is_not_relocated(tmp_path):
    P.plan(_tiny_spec(_root_copy(tmp_path / "r")), P.Options(root=tmp_path / "r", data_root=tmp_path / "r",
                                                               out=tmp_path / "plan", coverage=[], shape_paths=SHAPES))
    rn = _runner(tmp_path / "plan", tmp_path / "runs", Path("/bin/true"))
    assert not rn.relocated and rn.root == (tmp_path / "r").resolve()


def _real_bin():
    for base in (ROOT, ROOT.parents[2] if ROOT.parent.name == "worktrees" else None):
        if base is not None and (base / "bin/spotlab-run").exists():
            return base / "bin/spotlab-run"
    return None


@pytest.mark.skipif(_real_bin() is None, reason="spotlab-run not built")
def test_relocated_real_run_matches_the_unrelocated_run(tmp_path):
    """With the real spotlab-run: the same plan run in place and after moving its roots gives the
    same run ids (Rust's, restored) and byte-identical summaries."""
    old = _plan_then_move(tmp_path, t_end_s=60)
    lines = [json.loads(l) for l in (old / "plan/plan.jsonl").read_text().splitlines()]
    keep = [l for l in lines if l["mode"] == "failure_free"][:1]
    (old / "plan/plan.jsonl").write_text("".join(json.dumps(l) + "\n" for l in keep))
    _runner(old / "plan", tmp_path / "ref", _real_bin()).run()
    ref = R.read_index(tmp_path / "ref")
    assert [e["status"] for e in ref.values()] == ["ok"], [e.get("reason") for e in ref.values()]
    # Rust's own run_id of the planned TOML is what rust_id_of computes (ff_tiny has 2e-5, where
    # ids.id_of, the planner key, differs).
    (r0,) = ref.values()
    cfg = tomllib.loads((old / "plan" / keep[0]["toml"]).read_text())
    assert r0["run_id"] == R.rust_id_of(cfg) != id_of(cfg)
    new = tmp_path / "new"
    old.rename(new)
    _runner(new / "plan", tmp_path / "moved", _real_bin(), root=new, data_root=new).run()
    moved = R.read_index(tmp_path / "moved")
    assert {k: e["run_id"] for k, e in moved.items()} == {k: e["run_id"] for k, e in ref.items()}
    (e,) = moved.values()
    assert e["status"] == "ok" and "relocated" in json.loads((tmp_path / "moved" / e["dir"] / "manifest.json").read_text())
    for f in ("summary.json", "run.toml"):
        assert (tmp_path / "moved" / e["dir"] / f).read_bytes() == (tmp_path / "ref" / e["dir"] / f).read_bytes(), f


# --------------------------------------------------------------------------- commits / sizing pin
def test_commits_without_git(tmp_path, monkeypatch):
    (tmp_path / "tools").mkdir()
    shutil.copy(ROOT / "tools/fetch_aisim.sh", tmp_path / "tools/fetch_aisim.sh")
    pin = next(l.split("=", 1)[1] for l in (ROOT / "tools/fetch_aisim.sh").read_text().splitlines()
               if l.startswith("AISIM_REV="))
    monkeypatch.setenv("SPOTLAB_COMMIT", "a" * 40)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert SZ.current_commits(tmp_path) == {"spotlab": "a" * 40, "il": "in-tree (= spotlab)", "aisim": pin}
    monkeypatch.delenv("SPOTLAB_COMMIT")
    assert SZ.current_commits(tmp_path)["spotlab"] is None


def test_sizing_options_compare_across_roots(tmp_path):
    def opts(base):
        return P.sizing_options(P.Options(root=base / "repo", data_root=base / "repo", out=base / "plan",
                                          coverage=[base / "repo/data/coverage/coverage.json"],
                                          timing_dir=base / "repo/data/timing/specs",
                                          systems=base / "repo/data/vendor/systems"))
    a, b = opts(tmp_path / "a"), opts(tmp_path / "b")
    assert a != b and SZ._portable_options(a) == SZ._portable_options(b)
    c = dict(b, timing_dir=str(tmp_path / "b/repo/data/timing/other"))
    assert SZ._portable_options(a) != SZ._portable_options(c)


def test_ff_rebill_reads_the_provider_copied_beside_the_run(tmp_path):
    table = {"policy": "drain", "aggregated": {"instance_type": "p5.48xlarge", "tp": 4, "ep": 1, "replicas": 6,
                                                "spot_fraction": 1.0, "standby": 0}}
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run.toml").write_text(f'provider = "/elsewhere/providers/aws.toml"\n[environment]\ndiscount = 0.6\n'
                                      f'[candidate]\npolicy = "drain"\n[candidate.aggregated]\ninstance_type = "p5.48xlarge"\n'
                                      f'tp = 4\nep = 1\nreplicas = 6\nspot_fraction = 1.0\nstandby = 0\n')
    shutil.copy(ROOT / "providers/aws.toml", run_dir / "provider.toml")
    from tools.tests.test_search_v3 import _ff_row

    row = _ff_row(table, 100.0, 3, 3)
    row["run_dir"] = str(run_dir)
    sib = dict(table, policy="replay")
    row["meta_ff_siblings"] = json.dumps([{"candidate_key": "sib", "table": sib}])
    out = FR.expand(pd.DataFrame([row]))
    assert len(out) == 2 and out.iloc[1]["meta_candidate_key"] == "sib"


def test_rust_float_text_matches_serde_json_ryu():
    cases = {2e-5: "0.00002", 1.5e-5: "0.000015", -2e-5: "-0.00002", 1e-5: "0.00001", 9.9e-6: "9.9e-6",
             1e-4: "0.0001", 0.6: "0.6", 3600.0: "3600.0", 1e16: "1e16", 1.5e-7: "1.5e-7"}
    assert {x: R._rust_float(x) for x in cases} == cases


def test_two_phase_sharded_runs_merge_to_the_single_runner_result(tmp_path, fake_bin):
    """Budget gate (docs/burst.md): failure-free shards, then failure shards; the merge applies the
    failure-free-infeasible skip that the failure phase could not see."""
    spec = _spec(tmp_path, 1000.0)
    P.plan(spec, P.Options(root=ROOT, data_root=tmp_path / "nodata", out=tmp_path / "plan", coverage=[],
                           shape_paths=SHAPES))
    _runner(tmp_path / "plan", tmp_path / "single", fake_bin).run()
    srcs = []
    for only in ("failure_free", "failure"):
        for i in range(2):
            srcs.append(tmp_path / f"{only}{i}")
            _runner(tmp_path / "plan", srcs[-1], fake_bin, shard=(i, 2), only=only).run()
    assert all(e["meta"]["mode"] == "failure_free" for e in R.read_index(srcs[0]).values())
    assert all(e["meta"]["mode"] != "failure_free" for e in R.read_index(srcs[2]).values())
    R.merge_runs(tmp_path / "merged", srcs)
    single, merged = R.read_index(tmp_path / "single"), R.read_index(tmp_path / "merged")
    assert {k: (e["status"], e["run_id"]) for k, e in single.items()} == {k: (e["status"], e["run_id"]) for k, e in merged.items()}
