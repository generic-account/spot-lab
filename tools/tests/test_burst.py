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
from tools.planner.ids import _fmt_float, id_of
from tools.tests.test_planner import ROOT, SHAPES
from tools.tests.test_runner import _spec, fake_bin  # noqa: F401  (pytest fixture)

# A fake spotlab-run that, like Rust, hashes the TOML it was given (run_id, env_id) and fails
# when a config path does not exist on this host (a stale, unrelocated path).
PATHS_FAKE = r'''#!{py}
import json, os, sys, tomllib
sys.path.insert(0, {root!r})
from tools.planner.ids import id_of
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


def test_reps_select_replicates_before_sharding(tmp_path, fake_bin):
    """`run --reps` (a later top-up of extra seeds from one plan) keeps only the listed meta.rep,
    and --shard then partitions that subset."""
    lines = [dict(l, meta={"rep": i % 3}) for i, l in enumerate(_lines(30))]
    sub = R.select_reps(lines, R.parse_reps("1,2"))
    assert len(sub) == 20 and {l["meta"]["rep"] for l in sub} == {1, 2}
    parts = [{l["planner_key"] for l in R.shard_lines(sub, (i, 4))} for i in range(4)]
    assert set().union(*parts) == {l["planner_key"] for l in sub} and sum(map(len, parts)) == 20
    assert R.select_reps([{"planner_key": "a", "status": "planned"}], frozenset({0})) != []  # no meta: rep 0
    for bad in ("", "a", "-1", "1,,2"):
        with pytest.raises(ValueError):
            R.parse_reps(bad)
    spec = _spec(tmp_path, 1000.0)
    P.plan(spec, P.Options(root=ROOT, data_root=tmp_path / "nodata", out=tmp_path / "plan", coverage=[],
                           shape_paths=SHAPES))
    plan = R.load_plan(tmp_path / "plan")
    rep = max(l["meta"]["rep"] for l in plan)
    _runner(tmp_path / "plan", tmp_path / "runs", fake_bin, reps=frozenset({rep})).run()
    assert set(R.read_index(tmp_path / "runs")) == {l["planner_key"] for l in plan if l["meta"]["rep"] == rep}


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
        assert e["run_id"] == id_of(cfg)  # the planned identity, not the relocated file's
        assert key == id_of(cfg) == e["run_id"]  # unified id_of matches Rust's run_id
        m = json.loads((d / "manifest.json").read_text())
        assert m["env_id"] == id_of({k: cfg.get(k, {}) for k in R.ENV_ID_SECTIONS})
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
    # Rust's own run_id of the planned TOML equals ids.id_of (the planner key), including
    # floats in [1e-5, 1e-4) such as ff_tiny's 2e-5.
    (r0,) = ref.values()
    cfg = tomllib.loads((old / "plan" / keep[0]["toml"]).read_text())
    assert r0["run_id"] == id_of(cfg) == keep[0]["planner_key"]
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


def test_float_text_matches_serde_json():
    cases = {2e-5: "0.00002", 1.5e-5: "0.000015", -2e-5: "-0.00002", 1e-5: "0.00001", 9.9e-6: "9.9e-6",
             1e-4: "0.0001", 0.6: "0.6", 3600.0: "3600.0", 1e16: "1e+16", 1.5e-7: "1.5e-7"}
    assert {x: _fmt_float(x) for x in cases} == cases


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


# ---------------------------------------------------------------------------------- review fixes
def test_merge_runs_plan_completeness_and_membership(tmp_path, fake_bin, capsys):
    """merge-runs validates completeness & membership against --plan (or the plan_dir recorded
    in merged entries): missing keys fail unless --allow-partial warns; extra keys always fail."""
    spec = _spec(tmp_path, 1000.0)
    plan_dir = tmp_path / "elsewhere/plan"  # not <out>/../plan: forces default from recorded plan_dir
    P.plan(spec, P.Options(root=ROOT, data_root=tmp_path / "nodata", out=plan_dir, coverage=[], shape_paths=SHAPES))
    planned = {l["planner_key"] for l in R.load_plan(plan_dir) if l["status"] == "planned"}
    s0, s1 = tmp_path / "s0", tmp_path / "s1"
    _runner(plan_dir, s0, fake_bin, shard=(0, 2)).run()
    _runner(plan_dir, s1, fake_bin, shard=(1, 2)).run()
    missing_from_s0 = sorted(planned - set(R.read_index(s0)))
    assert missing_from_s0

    # Missing keys fail by default (resolving plan_dir from entries), writing nothing.
    with pytest.raises(R.RunMergeError) as exc:
        R.merge_runs(tmp_path / "out_missing", [s0])
    assert f"{len(missing_from_s0)} missing" in str(exc.value)
    assert missing_from_s0[0] in str(exc.value)
    assert not (tmp_path / "out_missing").exists()

    # --allow-partial downgrades missing keys to a warning and merges the subset.
    capsys.readouterr()
    res = R.merge_runs(tmp_path / "out_partial", [s0], allow_partial=True)
    err = capsys.readouterr().err
    assert res["plan_dir"] == str(plan_dir.resolve())
    assert res["n_runs"] == len(R.read_index(s0))
    assert f"{len(missing_from_s0)}/{len(planned)}" in err and missing_from_s0[0] in err
    assert res["warnings"] and missing_from_s0[0] in res["warnings"][0]

    # CLI --allow-partial vs default.
    py = [sys.executable, "-m", "tools.planner", "merge-runs"]
    r_fail = subprocess.run(py + [str(tmp_path / "cli_fail"), str(s0)], cwd=ROOT, capture_output=True, text=True)
    assert r_fail.returncode == 2 and f"{len(missing_from_s0)} missing" in r_fail.stderr
    r_ok = subprocess.run(py + [str(tmp_path / "cli_ok"), str(s0), "--allow-partial"],
                          cwd=ROOT, capture_output=True, text=True)
    assert r_ok.returncode == 0 and f"{len(missing_from_s0)}/{len(planned)}" in r_ok.stderr

    # Extra keys ALWAYS fail, even with allow_partial=True, and write nothing.
    extra_src = tmp_path / "extra"
    extra_src.mkdir()
    extra_entry = {"planner_key": "deadbeef00000001", "meta": {"mode": "failure_free"}, "run_id": None,
                   "dir": None, "status": "error", "reason": "rogue", "plan_dir": str(plan_dir.resolve())}
    (extra_src / "index.jsonl").write_text(json.dumps(extra_entry) + "\n")
    for allow_partial in (False, True):
        with pytest.raises(R.RunMergeError) as exc:
            R.merge_runs(tmp_path / f"out_extra_{allow_partial}", [s0, s1, extra_src],
                         plan_dir=plan_dir, allow_partial=allow_partial)
        assert "1 extra" in str(exc.value) and "deadbeef00000001" in str(exc.value)
        assert not (tmp_path / f"out_extra_{allow_partial}").exists()


def test_read_index_truncated_last_line_and_corrupt_middle(tmp_path, fake_bin):
    """A truncated last line (preempted worker) is ignored with a warning and reruns cleanly on
    resume; an unparsable line anywhere else raises ValueError / RunMergeError, never raw JSONDecodeError."""
    plan_dir = tmp_path / "plan"
    P.plan(ROOT / "experiments/examples/ff_tiny.toml",
           P.Options(root=ROOT, data_root=tmp_path / "nodata", out=plan_dir, coverage=[], shape_paths=SHAPES))
    runs_dir = tmp_path / "runs"
    _runner(plan_dir, runs_dir, fake_bin).run()
    idx_path = runs_dir / "index.jsonl"
    raw_lines = [l for l in idx_path.read_text().splitlines() if l.strip()]
    assert len(raw_lines) >= 3
    dropped_key = json.loads(raw_lines[-1])["planner_key"]

    # Truncate the last line mid-JSON (no trailing newline).
    idx_path.write_text("\n".join(raw_lines[:-1]) + "\n" + raw_lines[-1][:15])
    warns: list[str] = []
    partial = R.read_index(runs_dir, log=warns.append)
    assert dropped_key not in partial and len(partial) == len(raw_lines) - 1
    assert len(warns) == 1 and "warning" in warns[0]

    # Resume reruns the dropped key and leaves a clean index.jsonl with no warnings.
    _runner(plan_dir, runs_dir, fake_bin).run()
    warns2: list[str] = []
    resumed = R.read_index(runs_dir, log=warns2.append)
    assert dropped_key in resumed and len(resumed) == len(raw_lines) and not warns2

    # Corrupt a non-last line: read_index and Runner raise ValueError (not JSONDecodeError),
    # and merge_runs raises RunMergeError (not JSONDecodeError).
    idx_path.write_text(raw_lines[0] + "\n{truncated-middle\n" + "\n".join(raw_lines[1:]) + "\n")
    with pytest.raises(ValueError, match=":2:") as exc:
        R.read_index(runs_dir)
    assert not isinstance(exc.value, json.JSONDecodeError)
    with pytest.raises(ValueError, match=":2:") as exc:
        _runner(plan_dir, runs_dir, fake_bin).run()
    assert not isinstance(exc.value, json.JSONDecodeError)
    with pytest.raises(R.RunMergeError, match=":2:") as exc:
        R.merge_runs(tmp_path / "merged_bad", [runs_dir], plan_dir=plan_dir)
    assert not isinstance(exc.value, json.JSONDecodeError)


def test_runner_path_fallbacks_use_tools_paths(tmp_path, monkeypatch):
    """Runner.__init__ delegates root/data_root fallbacks to tools.paths.repo_root() and
    tools.paths.data_root(root), honoring SPOTLAB_ROOT and linked-worktree main-checkout data/."""
    assert not hasattr(R, "CHECKOUT_ROOT")
    old = _plan_then_move(tmp_path)
    plan_dir = tmp_path / "moved_plan"
    shutil.move(str(old / "plan"), str(plan_dir))
    shutil.rmtree(old)  # recorded root & data_root no longer exist

    # Main checkout with data/ + linked worktree without data/.
    main_co = tmp_path / "main_co"
    main_co.mkdir()
    git_env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    subprocess.run(["git", "init", "-q"], cwd=main_co, env=git_env, check=True)
    (main_co / "providers").mkdir()
    (main_co / "providers/aws.toml").write_text("")
    subprocess.run(["git", "add", "providers/aws.toml"], cwd=main_co, env=git_env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=main_co, env=git_env, check=True)
    (main_co / "data").mkdir()
    wt = tmp_path / "wt"
    subprocess.run(["git", "worktree", "add", "-q", "-b", "w1", str(wt)], cwd=main_co, env=git_env, check=True)
    assert not (wt / "data").exists()

    monkeypatch.setenv("SPOTLAB_ROOT", str(wt))
    monkeypatch.delenv("SPOTLAB_DATA_ROOT", raising=False)
    rn = _runner(plan_dir, tmp_path / "runs1", Path("/bin/true"))
    assert rn.root == wt.resolve()
    assert rn.data_root == main_co.resolve()

    custom_data = tmp_path / "custom_data"
    custom_data.mkdir()
    monkeypatch.setenv("SPOTLAB_DATA_ROOT", str(custom_data))
    rn2 = _runner(plan_dir, tmp_path / "runs2", Path("/bin/true"))
    assert rn2.data_root == custom_data.resolve()


def test_engine_spec_keeps_unresolved_sha_symlink_path(tmp_path):
    """[engine].spec writes absolute <timing_dir>/<sha>.bin without resolving the <sha>.bin
    symlink, so relocated burst runs find <sha>.bin in the staged dataset."""
    from tools.tests.test_planner import EXAMPLE, _cov, _opts

    cov = _cov()
    t = next(iter(cov))
    t.spec_sha = "00112233aabbccdd"
    spec = P.load_spec(EXAMPLE)
    td = tmp_path / "data/timing/specs"
    td.mkdir(parents=True)
    long_target = td / "llama3.1_70b_h100_vllm0.32.0_tp4_kv64.bin"
    long_target.write_bytes(b"compiled-spec")
    sha_link = td / "00112233aabbccdd.bin"
    sha_link.symlink_to(long_target.name)

    o = _opts(tmp_path / "p", timing_dir=td, systems=tmp_path / "data/systems")
    (tmp_path / "data/systems").mkdir(parents=True)
    cx = P.build_context(spec, o)
    cx.coverage = cov
    cand = next(c for c in P.enumerate_candidates(spec, cx)
                if c.feasible and c.roles["aggregated"].instance_type == "p5.48xlarge" and c.roles["aggregated"].tp == 1)
    eng = P.engine_section(spec, cand, o)
    assert Path(eng["spec"]).is_absolute()
    assert eng["spec"] == str(td.resolve() / "00112233aabbccdd.bin")
    assert long_target.name not in eng["spec"]

    # Relocating onto a burst dataset that only has the dereferenced <sha>.bin resolves to an existing file.
    burst_root = tmp_path / "worker"
    (burst_root / "data/timing/specs").mkdir(parents=True)
    (burst_root / "data/timing/specs/00112233aabbccdd.bin").write_bytes(b"compiled-spec")
    prefixes = R.path_prefixes({"root": str(ROOT), "data_root": str(tmp_path), "data_dir": str((tmp_path / "data").resolve())},
                               burst_root, burst_root)
    relocated = R.relocate_paths(eng, prefixes)
    assert Path(relocated["spec"]) == (burst_root / "data/timing/specs/00112233aabbccdd.bin").resolve()
    assert Path(relocated["spec"]).is_file()


def test_stamp_sh_refuses_untracked_except_allowed(tmp_path):
    """tools/burst/stamp.sh refuses untracked non-ignored files outside burst_plans/ and
    tools/burst/COMMIT unless --allow-dirty is passed."""
    repo = tmp_path / "repo"
    (repo / "tools/burst").mkdir(parents=True)
    stamp = repo / "tools/burst/stamp.sh"
    shutil.copy(ROOT / "tools/burst/stamp.sh", stamp)
    stamp.chmod(stamp.stat().st_mode | stat.S_IEXEC)
    (repo / ".gitignore").write_text("ignored.txt\n")
    git_env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    subprocess.run(["git", "init", "-q"], cwd=repo, env=git_env, check=True)
    subprocess.run(["git", "add", ".gitignore", "tools/burst/stamp.sh"], cwd=repo, env=git_env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, env=git_env, check=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    # Allowed untracked paths (burst_plans/, tools/burst/COMMIT) and gitignored files succeed cleanly.
    (repo / "burst_plans/exp").mkdir(parents=True)
    (repo / "burst_plans/exp/plan.json").write_text("{}\n")
    (repo / "ignored.txt").write_text("ignored\n")
    r = subprocess.run(["bash", str(stamp)], cwd=repo, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (repo / "tools/burst/COMMIT").read_text().strip() == head
    # Re-stamping with tools/burst/COMMIT already present still gives a clean stamp.
    r = subprocess.run(["bash", str(stamp)], cwd=repo, capture_output=True, text=True)
    assert r.returncode == 0 and (repo / "tools/burst/COMMIT").read_text().strip() == head

    # Stray untracked file (including a sibling prefix burst_plans_extra) is refused without --allow-dirty.
    (repo / "stray.txt").write_text("oops\n")
    (repo / "burst_plans_extra").write_text("oops\n")
    r = subprocess.run(["bash", str(stamp)], cwd=repo, capture_output=True, text=True)
    assert r.returncode == 1 and "stray.txt" in r.stderr and "burst_plans_extra" in r.stderr
    assert (repo / "tools/burst/COMMIT").read_text().strip() == head  # unchanged on failure

    # --allow-dirty stamps "<sha>-dirty", and does not double-append "-dirty" when tracked files are also dirty.
    r = subprocess.run(["bash", str(stamp), "--allow-dirty"], cwd=repo, capture_output=True, text=True)
    assert r.returncode == 0 and (repo / "tools/burst/COMMIT").read_text().strip() == f"{head}-dirty"
    (repo / ".gitignore").write_text("ignored.txt\nother.txt\n")
    r = subprocess.run(["bash", str(stamp), "--allow-dirty"], cwd=repo, capture_output=True, text=True)
    assert r.returncode == 0 and (repo / "tools/burst/COMMIT").read_text().strip() == f"{head}-dirty"
