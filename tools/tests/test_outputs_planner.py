"""WP P (outputs v1, docs/design/outputs.md §6/§9): --outputs passthrough, outputs_level, the
core-set comparison with the used_pools.v2 filter, merge-runs level upgrade with hard links, and
backfill-outputs. The binary is mocked with the WP S fixture (make_fixture.write_run); no real
spotlab-run is used."""
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from analysis.tests.fixtures.outputs_v1 import make_fixture as F
from tools.common import outputs_schema as S
from tools.planner import outputs as OUT
from tools.planner import runner as R
from tools.tests.test_planner import ROOT

RUN_A = "a0000000000000a1"
FIX = Path(F.__file__).parent / "runs"
META = {"candidate_key": "candA", "experiment": "outputs-v1-fixture", "mode": "long_horizon", "rep": 0,
        "split": "selection"}


def make_run(parent: Path, level, name: str = RUN_A) -> Path:
    """Scenario A at ``level`` (None = legacy) as run ``name`` under ``parent``: the legacy form is
    run A as an older binary wrote it with `[runs].artifacts = "none"` (F1/F2 v3): same run id, no
    outputs.json, no summary additions, unfiltered instance_events, no *.jsonl.zst."""
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    d = F.write_run(parent, "A", level)
    if level is None:
        (d / "requests.jsonl.zst").unlink()
        m = json.loads((d / "manifest.json").read_text())
        m["run_id"] = RUN_A
        (d / "manifest.json").write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")
    if d.name != name:
        if (parent / name).exists():
            shutil.rmtree(parent / name)
        d.rename(parent / name)
        d = parent / name
    return d


def make_runs_dir(runs: Path, level, key: str = "pk_a", **extra) -> Path:
    d = make_run(runs, level)
    entry = {"planner_key": key, "meta": META, "run_id": RUN_A, "dir": RUN_A, "status": "ok", "reason": "",
             "outputs_level": level or "legacy", **extra}
    (runs / "index.jsonl").write_text(json.dumps(entry, sort_keys=True) + "\n")
    return d


FAKE = r'''#!{py}
"""Mock spotlab-run [--outputs L] <run.toml> <out_dir>: writes fixture run A at L (FAKE_DEFAULT_LEVEL or
legacy without the flag). FAKE_PERTURB=1 changes summary.json; FAKE_IGNORE_FLAG=1 ignores --outputs."""
import json, os, shutil, sys
from pathlib import Path
sys.path.insert(0, {root!r})
from tools.tests.test_outputs_planner import make_run
args = sys.argv[1:]
if os.environ.get("FAKE_ARGV_LOG"):
    with open(os.environ["FAKE_ARGV_LOG"], "a") as f:
        f.write(json.dumps(args) + "\n")
level = None
if args[0] == "--outputs":
    level, args = args[1], args[2:]
if os.environ.get("FAKE_IGNORE_FLAG"):
    level = None
level = level or os.environ.get("FAKE_DEFAULT_LEVEL") or None
cfg, out = args
d = make_run(Path(out + ".fx"), level)
for p in d.iterdir():
    shutil.move(str(p), os.path.join(out, p.name))
shutil.rmtree(out + ".fx")
if os.environ.get("FAKE_PERTURB"):
    s = json.loads(open(os.path.join(out, "summary.json")).read())
    s["n_counted"] += 1
    open(os.path.join(out, "summary.json"), "w").write(json.dumps(s, indent=2, sort_keys=True) + "\n")
'''


@pytest.fixture
def fake_bin(tmp_path, monkeypatch):
    p = tmp_path / "fake-spotlab-run"
    p.write_text(FAKE.format(py=sys.executable, root=str(ROOT)))
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("FAKE_ARGV_LOG", str(tmp_path / "argv.jsonl"))
    for k in ("FAKE_DEFAULT_LEVEL", "FAKE_PERTURB", "FAKE_IGNORE_FLAG"):
        monkeypatch.delenv(k, raising=False)
    return p


def _argv(tmp_path):
    f = tmp_path / "argv.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []


def _snapshot(d: Path) -> dict:
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


# ------------------------------------------------------------------------------ filter / compare
def test_outputs_filter_reproduces_v1_bytes():
    """used_pools.v2 applied to the legacy file gives the v1 file byte for byte; idempotent on v1."""
    leg, v1 = FIX / "c0000000000000c3", FIX / RUN_A
    assert len(OUT._jsonl_lines(leg / "instance_events.jsonl")) > len(OUT._jsonl_lines(v1 / "instance_events.jsonl"))
    want = (v1 / "instance_events.jsonl").read_bytes()
    assert OUT.filtered_instance_events(leg / "instance_events.jsonl", leg / "instances.jsonl") == want
    assert OUT.filtered_instance_events(v1 / "instance_events.jsonl", v1 / "instances.jsonl") == want


def test_outputs_levels_read_back():
    assert [OUT.run_level(FIX / n) for n in (RUN_A, "b0000000000000b2", "c0000000000000c3")] == \
        ["standard", "full", "legacy"]
    assert OUT.outputs_args(None) == [] and OUT.outputs_args("full") == ["--outputs", "full"]
    with pytest.raises(ValueError):
        OUT.outputs_args("everything")


def test_outputs_core_set_legacy_vs_v1(tmp_path):
    legacy, std, mini = make_run(tmp_path / "l", None), make_run(tmp_path / "s", "standard"), make_run(tmp_path / "m", "minimal")
    assert OUT.compare_core(legacy, std) == []
    assert OUT.compare_core(mini, std) == []
    assert OUT.compare_run_dirs(legacy, std) == [] and OUT.compare_run_dirs(mini, std) == []
    # summary: the outputs-v1 keys are ignored only against a legacy side
    s = json.loads((mini / "summary.json").read_text())
    s["slo_fail"] = {}
    (mini / "summary.json").write_text(json.dumps(s))
    assert OUT.compare_core(mini, std) == ["summary.json: differs"]
    s = json.loads((std / "summary.json").read_text())
    s["occupancy"] = {}
    (std / "summary.json").write_text(json.dumps(s))
    assert OUT.compare_core(legacy, std) == []
    s["n_counted"] += 1
    (std / "summary.json").write_text(json.dumps(s))
    assert OUT.compare_core(legacy, std) == ["summary.json: differs"]
    # manifest: commits / il_patches ignored only when the spotlab shas differ; `relocated` always
    m = json.loads((legacy / "manifest.json").read_text())
    m["relocated"] = {"run_id": "x", "env_id": "y"}
    (legacy / "manifest.json").write_text(json.dumps(m))
    std2 = make_run(tmp_path / "s2", "standard")
    assert OUT.compare_core(legacy, std2) == []
    m2 = json.loads((std2 / "manifest.json").read_text())
    m2["il_patches"] = ["1"]
    (mini / "manifest.json").write_text(json.dumps(m2))  # same sha "fixture", different il_patches
    assert "manifest.json: differs" in OUT.compare_core(mini, std2)
    # instance_events: a kept row differs -> mismatch; a dropped pool_event row differing does not
    ev = (std2 / "instance_events.jsonl").read_text().splitlines()
    (std2 / "instance_events.jsonl").write_text("\n".join(ev[:-1]) + "\n")
    assert OUT.compare_core(legacy, std2) == ["instance_events.jsonl: differs"]
    # a legacy artifact present on one side only
    (std2 / "instance_events.jsonl").write_text("\n".join(ev) + "\n")
    (std2 / "flows.jsonl.zst").write_bytes(b"x")
    assert OUT.compare_core(legacy, std2) == ["flows.jsonl.zst: present in second only"]


def test_outputs_run_dir_unknown_file_and_equal_level_bytes(tmp_path):
    a, b = make_run(tmp_path / "a", "standard"), make_run(tmp_path / "b", "standard")
    (b / "timing.json").write_text("{}")
    assert OUT.compare_run_dirs(a, b, R.VOLATILE_FILES) == []
    o = json.loads((b / "outputs.json").read_text())
    o["backfilled_from"], o["spotlab"] = {"old_spotlab": "x", "new_spotlab": "y"}, "other"
    (b / "outputs.json").write_text(json.dumps(o))
    assert OUT.compare_run_dirs(a, b, R.VOLATILE_FILES) == []
    (b / "notes.txt").write_text("hi")
    assert any("notes.txt: unknown file" in d for d in OUT.compare_run_dirs(a, b, R.VOLATILE_FILES))
    (b / "notes.txt").unlink()
    (b / "ts_fleet.parquet").write_bytes((b / "ts_fleet.parquet").read_bytes() + b"\0")
    assert OUT.compare_run_dirs(a, b, R.VOLATILE_FILES) == ["ts_fleet.parquet: differs (same level standard)"]
    # at different levels the output files are not compared
    assert OUT.compare_run_dirs(make_run(tmp_path / "m", "minimal"), b, R.VOLATILE_FILES) == []


# ------------------------------------------------------------------------------ runner
def _plan(tmp_path) -> Path:
    plan = tmp_path / "plan"
    (plan / "runs").mkdir(parents=True)
    (plan / "runs" / "r.toml").write_text('schema = "run.v2"\n')
    (plan / "plan.json").write_text(json.dumps({"options": {}}))
    (plan / "plan.jsonl").write_text(json.dumps({"planner_key": "pk_a", "status": "planned", "reason": "",
                                                 "toml": "runs/r.toml", "mode": "long_horizon", "rep": 0,
                                                 "horizon_s": 95.0, "meta": META}) + "\n")
    return plan


@pytest.mark.parametrize("level", [None, "minimal", "full"])
def test_outputs_runner_passthrough_and_level(tmp_path, fake_bin, level, monkeypatch):
    if level is None:
        monkeypatch.setenv("FAKE_DEFAULT_LEVEL", "standard")  # a new binary's own default
    ro = R.RunnerOptions(plan_dir=_plan(tmp_path), runs_dir=tmp_path / "runs", bin=fake_bin, poll_s=0.01,
                         log=lambda s: None, outputs=level)
    R.Runner(ro).run()
    (argv,) = _argv(tmp_path)
    assert (argv[:2] == ["--outputs", level]) if level else not any(a.startswith("--") for a in argv)
    e = R.read_index(tmp_path / "runs")["pk_a"]
    assert e["status"] == "ok" and e["outputs_level"] == (level or "standard") and "warning" not in e


def test_outputs_runner_old_binary_and_ignored_flag(tmp_path, fake_bin, monkeypatch):
    """An old binary (no flag passed) yields legacy; a binary that ignores --outputs is flagged."""
    R.Runner(R.RunnerOptions(plan_dir=_plan(tmp_path), runs_dir=tmp_path / "runs", bin=fake_bin, poll_s=0.01,
                             log=lambda s: None)).run()
    assert R.read_index(tmp_path / "runs")["pk_a"]["outputs_level"] == "legacy"
    monkeypatch.setenv("FAKE_IGNORE_FLAG", "1")
    R.Runner(R.RunnerOptions(plan_dir=tmp_path / "plan", runs_dir=tmp_path / "runs2", bin=fake_bin, poll_s=0.01,
                             log=lambda s: None, outputs="full")).run()
    e = R.read_index(tmp_path / "runs2")["pk_a"]
    assert e["outputs_level"] == "legacy" and "requested outputs level full" in e["warning"]
    with pytest.raises(ValueError):
        R.Runner(R.RunnerOptions(plan_dir=tmp_path / "plan", runs_dir=tmp_path / "runs3", bin=fake_bin,
                                 outputs="max")).run()


def test_outputs_is_done_ignores_level(tmp_path, fake_bin):
    make_runs_dir(tmp_path / "runs", None)
    R.Runner(R.RunnerOptions(plan_dir=_plan(tmp_path), runs_dir=tmp_path / "runs", bin=fake_bin, poll_s=0.01,
                             log=lambda s: None, outputs="full")).run()
    assert _argv(tmp_path) == []


# ------------------------------------------------------------------------------ merge-runs
@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("low", [None, "minimal"])
def test_outputs_merge_level_upgrade_hard_links(tmp_path, low, order):
    lo, hi = tmp_path / "lo", tmp_path / "hi"
    make_runs_dir(lo, low, wall_s=1.0)
    make_runs_dir(hi, "standard", wall_s=2.0)
    srcs = [lo, hi] if order == 0 else [hi, lo]
    res = R.merge_runs(tmp_path / "merged", srcs)
    assert res["n_runs"] == 1 and res["level_upgrades"] == (1 if order == 0 else 0)
    e = R.read_index(tmp_path / "merged")["pk_a"]
    assert e["outputs_level"] == "standard" and e["wall_s"] == 2.0
    out = tmp_path / "merged" / RUN_A
    assert _snapshot(out) == _snapshot(hi / RUN_A)
    for p in out.iterdir():  # hard links, not copies
        assert p.stat().st_ino == (hi / RUN_A / p.name).stat().st_ino


def test_outputs_merge_refreshes_stale_index_level(tmp_path):
    make_runs_dir(tmp_path / "s", "full")
    idx = json.loads((tmp_path / "s" / "index.jsonl").read_text())
    idx.pop("outputs_level")  # an index written before outputs v1
    (tmp_path / "s" / "index.jsonl").write_text(json.dumps(idx) + "\n")
    R.merge_runs(tmp_path / "merged", [tmp_path / "s"])
    assert R.read_index(tmp_path / "merged")["pk_a"]["outputs_level"] == "full"


def test_outputs_merge_conflicts(tmp_path):
    make_runs_dir(tmp_path / "a", "standard")
    make_runs_dir(tmp_path / "b", None)
    (tmp_path / "b" / RUN_A / "extra.bin").write_bytes(b"?")
    with pytest.raises(R.RunMergeError, match="extra.bin: unknown file"):
        R.merge_runs(tmp_path / "m1", [tmp_path / "a", tmp_path / "b"])
    make_runs_dir(tmp_path / "c", "minimal")
    s = json.loads((tmp_path / "c" / RUN_A / "summary.json").read_text())
    s["bill"]["total"] += 1.0
    (tmp_path / "c" / RUN_A / "summary.json").write_text(json.dumps(s))
    with pytest.raises(R.RunMergeError, match="summary.json: differs"):
        R.merge_runs(tmp_path / "m2", [tmp_path / "a", tmp_path / "c"])
    make_runs_dir(tmp_path / "d", "standard")
    (tmp_path / "d" / RUN_A / "requests.parquet").write_bytes(b"not the same")
    with pytest.raises(R.RunMergeError, match="requests.parquet: differs"):
        R.merge_runs(tmp_path / "m3", [tmp_path / "a", tmp_path / "d"])
    assert not (tmp_path / "m1").exists() and not (tmp_path / "m3").exists()


# ------------------------------------------------------------------------------ backfill-outputs
def test_outputs_backfill_legacy_to_standard(tmp_path, fake_bin):
    runs = tmp_path / "runs"
    d = make_runs_dir(runs, None)
    old_manifest, old_toml = (d / "manifest.json").read_bytes(), (d / "run.toml").read_bytes()
    index_before = (runs / "index.jsonl").read_bytes()
    assert OUT.backfill(runs, fake_bin, "standard", dry_run=True)["counts"] == {"would_backfill": 1}
    r = OUT.backfill(runs, fake_bin, "standard")
    assert r["counts"] == {"backfilled": 1}, r
    assert _argv(tmp_path)[0][:2] == ["--outputs", "standard"]
    assert (d / "manifest.json").read_bytes() == old_manifest and (d / "run.toml").read_bytes() == old_toml
    assert (runs / "index.jsonl").read_bytes() == index_before
    ref = FIX / RUN_A
    assert (d / "instance_events.jsonl").read_bytes() == (ref / "instance_events.jsonl").read_bytes()
    assert json.loads((d / "summary.json").read_text()) == json.loads((ref / "summary.json").read_text())
    o = json.loads((d / "outputs.json").read_text())
    assert o["level"] == "standard" and o["backfilled_from"] == {"old_spotlab": "fixture-legacy", "new_spotlab": "fixture"}
    for name in o["files"]:
        assert (d / name).read_bytes() == (ref / name).read_bytes()
    assert not (runs / ".backfill").exists()
    assert S.validate_run_dir(d) == []
    # idempotent: now at standard -> skipped; minimal -> full upgrades again
    assert OUT.backfill(runs, fake_bin, "standard")["counts"] == {"skipped": 1}
    assert OUT.backfill(runs, fake_bin, "full")["counts"] == {"backfilled": 1}
    assert OUT.run_level(d) == "full" and (d / "flows.parquet").is_file()
    assert S.validate_run_dir(d) == []


def test_outputs_backfill_mismatch_and_errors_change_nothing(tmp_path, fake_bin, monkeypatch):
    runs = tmp_path / "runs"
    d = make_runs_dir(runs, None)
    before = _snapshot(d)
    monkeypatch.setenv("FAKE_PERTURB", "1")
    r = OUT.backfill(runs, fake_bin, "standard", keep_scratch=True)
    assert r["counts"] == {"mismatch": 1} and r["runs"]["pk_a"]["diffs"] == ["summary.json: differs"]
    assert Path(r["runs"]["pk_a"]["scratch"]).is_dir()
    assert _snapshot(d) == before
    monkeypatch.delenv("FAKE_PERTURB")
    monkeypatch.setenv("FAKE_IGNORE_FLAG", "1")  # a binary without --outputs support
    r = OUT.backfill(runs, fake_bin, "standard")
    assert r["counts"] == {"error": 1} and "outputs level 'legacy'" in r["runs"]["pk_a"]["error"]
    assert _snapshot(d) == before and not (runs / ".backfill" / "pk_a" / "outputs.json").exists()


def test_outputs_backfill_after_merge_leaves_source_intact(tmp_path, fake_bin):
    """Backfilling a merged (hard-linked) runs dir replaces files, so the shard is untouched."""
    make_runs_dir(tmp_path / "shard", None)
    before = _snapshot(tmp_path / "shard" / RUN_A)
    R.merge_runs(tmp_path / "merged", [tmp_path / "shard"])
    assert OUT.backfill(tmp_path / "merged", fake_bin, "minimal")["counts"] == {"backfilled": 1}
    assert _snapshot(tmp_path / "shard" / RUN_A) == before
    assert OUT.run_level(tmp_path / "merged" / RUN_A) == "minimal"


def test_outputs_backfill_selection(tmp_path, fake_bin):
    runs = tmp_path / "runs"
    make_runs_dir(runs, None)
    with pytest.raises(ValueError, match="not ok runs"):
        OUT.backfill(runs, fake_bin, "standard", keys=["nope"])
    assert OUT.backfill(runs, fake_bin, "standard", keys=[RUN_A], dry_run=True)["counts"] == {"would_backfill": 1}
    # headline: plan.json cells matched by the spec's [robustness].headline_cells
    plan = tmp_path / "plan"
    plan.mkdir()
    (tmp_path / "spec.toml").write_text('[robustness]\nheadline_cells = [{ h_per_instance_day = 10 }]\n')
    (plan / "plan.json").write_text(json.dumps({"options": {}, "spec": str(tmp_path / "spec.toml"), "cells": [
        {"key": "c10", "alt": False, "axes": {"environment.h_per_instance_day": 10}},
        {"key": "c10alt", "alt": True, "axes": {"environment.h_per_instance_day": 10}},
        {"key": "c3", "alt": False, "axes": {"environment.h_per_instance_day": 3}}]}))
    idx = {"k1": {"meta": {"cell": "c10"}}, "k2": {"meta": {"cell": "c3"}}, "k3": {"meta": {"cell": "c10alt"}}}
    assert OUT.headline_keys(plan, idx) == {"k1"}
    r = OUT.backfill(runs, fake_bin, "standard", plan_dir=plan, select="headline", dry_run=True)
    assert r["counts"] == {}


def test_outputs_backfill_cli(tmp_path, fake_bin):
    runs = tmp_path / "runs"
    make_runs_dir(runs, None)
    keys = tmp_path / "keys.txt"
    keys.write_text("# regret pairs\npk_a\n")
    py = [sys.executable, "-m", "tools.planner", "backfill-outputs", str(runs), "--bin", str(fake_bin)]
    env = {**os.environ, "FAKE_PERTURB": "1"}
    p = subprocess.run(py + ["--keys", f"@{keys}"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert p.returncode == 1 and json.loads(p.stdout)["counts"] == {"mismatch": 1}, p.stderr
    p = subprocess.run(py + ["--outputs", "minimal"], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0 and json.loads(p.stdout)["counts"] == {"backfilled": 1}, p.stderr
