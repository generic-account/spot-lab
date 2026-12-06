"""WP P (outputs v1, docs/design/outputs.md §6/§9): --outputs passthrough, outputs_level, the
core-set comparison with the used_pools.v2 filter, merge-runs level upgrade with hard links, and
backfill-outputs. The binary is mocked with the WP S fixture (make_fixture.write_run); no real
spotlab-run is used. Like the real binary, the mock echoes its config into run.toml, derives
run_id/env_id with `ids.id_of`, echoes the config's paths into manifest `components`, and fails
on an input path that does not exist."""
import json
import os
import shutil
import stat
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from analysis.tests.fixtures.outputs_v1 import make_fixture as F
from tools.common import outputs_schema as S
from tools.planner import outputs as OUT
from tools.planner import plan as P
from tools.planner import runner as R
from tools.planner.ids import id_of
from tools.tests.test_planner import ROOT, _fail_spec, _opts

RUN_A = "a0000000000000a1"
FIX = Path(F.__file__).parent / "runs"
META = {"candidate_key": "candA", "experiment": "outputs-v1-fixture", "mode": "long_horizon", "rep": 0,
        "split": "selection"}


def make_run(parent: Path, level, name: str = RUN_A, scenario: str = "A") -> Path:
    """Fixture ``scenario`` at ``level`` (None = legacy) as run ``name`` under ``parent``. The legacy
    form is the run as an older binary wrote it with `[runs].artifacts = "none"` (F1/F2 v3): same
    run id, no outputs.json, no summary additions, unfiltered instance_events, no *.jsonl.zst."""
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    d = F.write_run(parent, scenario, level)
    if level is None:
        for p in d.glob("*.jsonl.zst"):
            p.unlink()
    m = json.loads((d / "manifest.json").read_text())
    if m["run_id"] != name:
        m["run_id"] = name
        (d / "manifest.json").write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")
    if d.name != name:
        if (parent / name).exists():
            shutil.rmtree(parent / name)
        d.rename(parent / name)
        d = parent / name
    return d


def _entry(key, run_id, level, **extra):
    return {"planner_key": key, "meta": META, "run_id": run_id, "dir": run_id, "status": "ok", "reason": "",
            "outputs_level": level or "legacy", **extra}


def make_runs_dir(runs: Path, level, key: str = "pk_a", **extra) -> Path:
    d = make_run(runs, level)
    (runs / "index.jsonl").write_text(json.dumps(_entry(key, RUN_A, level, **extra), sort_keys=True) + "\n")
    return d


ENV_SECTIONS = R.ENV_ID_SECTIONS


def fake_output(cfg_path: str, out: str, level) -> None:
    """What the mock binary writes for ``cfg_path`` at ``level`` (None = legacy) into ``out``."""
    text = Path(cfg_path).read_text()
    cfg = tomllib.loads(text)
    paths = {"provider": cfg.get("provider"), "workload": (cfg.get("workload") or {}).get("file"),
             "fit": ((cfg.get("environment") or {}).get("process") or {}).get("fit")}
    for p in paths.values():
        if p and not Path(p).exists():
            print(f"error: {p}: No such file or directory", file=sys.stderr)
            sys.exit(1)
    tmp = Path(out + ".fx")
    d = make_run(tmp, level)
    for p in d.iterdir():
        shutil.move(str(p), os.path.join(out, p.name))
    shutil.rmtree(tmp)
    Path(out, "run.toml").write_text(text)  # the binary echoes the config it ran
    m = json.loads(Path(out, "manifest.json").read_text())
    m.update(run_id=id_of(cfg), env_id=id_of({k: cfg.get(k, {}) for k in ENV_SECTIONS}),
             components={"provider": {"file": paths["provider"]}, "workload": {"file": paths["workload"]},
                         "process": {"fit": paths["fit"], "files": [{"file": paths["fit"]}]}})
    Path(out, "manifest.json").write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")
    if os.environ.get("FAKE_PERTURB"):
        s = json.loads(Path(out, "summary.json").read_text())
        s["n_counted"] += 1
        Path(out, "summary.json").write_text(json.dumps(s, indent=2, sort_keys=True) + "\n")
    if os.environ.get("FAKE_BREAK_OUTPUTS"):  # a buggy new binary: a listed table is missing
        Path(out, "requests.parquet").unlink(missing_ok=True)


FAKE = r'''#!{py}
"""Mock spotlab-run [--outputs L] <run.toml> <out_dir> (see fake_output). FAKE_DEFAULT_LEVEL: level
without the flag (else legacy); FAKE_OLD=1: a pre-v1 binary (exit 2 on --outputs); FAKE_IGNORE_FLAG=1:
accepts --outputs but writes legacy."""
import json, os, sys
sys.path.insert(0, {root!r})
from tools.tests.test_outputs_planner import fake_output
args = sys.argv[1:]
if os.environ.get("FAKE_ARGV_LOG"):
    with open(os.environ["FAKE_ARGV_LOG"], "a") as f:
        f.write(json.dumps(args) + "\n")
level = None
if args[0] == "--outputs":
    if os.environ.get("FAKE_OLD"):
        print("error: unexpected argument '--outputs' found", file=sys.stderr); sys.exit(2)
    level, args = args[1], args[2:]
if args[0] == "--passes":
    args = args[1:]
if os.environ.get("FAKE_IGNORE_FLAG"):
    level = None
level = level or os.environ.get("FAKE_DEFAULT_LEVEL") or None
os.makedirs(args[1], exist_ok=True)
fake_output(args[0], args[1], level)
'''


@pytest.fixture
def fake_bin(tmp_path, monkeypatch):
    p = tmp_path / "fake-spotlab-run"
    p.write_text(FAKE.format(py=sys.executable, root=str(ROOT)))
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("FAKE_ARGV_LOG", str(tmp_path / "argv.jsonl"))
    for k in ("FAKE_DEFAULT_LEVEL", "FAKE_PERTURB", "FAKE_IGNORE_FLAG", "FAKE_OLD", "FAKE_BREAK_OUTPUTS"):
        monkeypatch.delenv(k, raising=False)
    return p


def _argv(tmp_path):
    f = tmp_path / "argv.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []


def _snapshot(d: Path) -> dict:
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def host(root: Path) -> Path:
    """A host checkout with the files a planned run config points at."""
    for rel in ("providers/p.toml", "workloads/w.jsonl", "workloads/w.meta.json", "data/fit.json"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(f"# {rel}\n")
    return root


def config_text(root: Path) -> str:
    return (f'provider = "{root}/providers/p.toml"\nschema = "run.v2"\n\n[workload]\nfile = "{root}/workloads/w.jsonl"\n\n'
            f'[environment]\nprocess = {{ name = "x", fit = "{root}/data/fit.json" }}\n')


def produce(bin_path: Path, runs: Path, level, cfg_text: str, key: str = "pk_a", provider_from: Path = None) -> Path:
    """An existing run, executed by the mock (no relocation) and indexed as the runner would."""
    runs.mkdir(parents=True, exist_ok=True)
    cfg = runs / f"{key}.toml"
    cfg.write_text(cfg_text)
    work = runs / f".w-{key}"
    subprocess.run([str(bin_path), *OUT.outputs_args(level), str(cfg), str(work)], check=True)
    cfg.unlink()
    run_id = json.loads((work / "manifest.json").read_text())["run_id"]
    if provider_from is not None:
        shutil.copyfile(provider_from, work / "provider.toml")
    work.rename(runs / run_id)
    with open(runs / "index.jsonl", "a") as f:
        f.write(json.dumps(_entry(key, run_id, level), sort_keys=True) + "\n")
    return runs / run_id


# ------------------------------------------------------------------------------ filter / compare
@pytest.mark.parametrize("scenario,level", [("A", "standard"), ("B", "full"), ("O", "standard")])
def test_outputs_filter_reproduces_v1_bytes(tmp_path, scenario, level):
    """used_pools.v2 applied to the legacy file gives the v1 file byte for byte (idempotent on
    v1), incl. scenario O's launch_unavailable fallback pool and closed-loop P/D scenario B."""
    leg, v1 = make_run(tmp_path / "l", None, "r", scenario), make_run(tmp_path / "v", level, "r", scenario)
    want = (v1 / "instance_events.jsonl").read_bytes()
    assert OUT.filtered_instance_events(leg / "instance_events.jsonl", leg / "instances.jsonl") == want
    assert OUT.filtered_instance_events(v1 / "instance_events.jsonl", v1 / "instances.jsonl") == want
    assert OUT.compare_core(leg, v1) == [] and OUT.compare_run_dirs(leg, v1, R.VOLATILE_FILES) == []
    if scenario == "O":  # the v2 rule is exercised: a kept pool_event of a pool no instance used
        rows = [json.loads(l) for l in want.splitlines()]
        inst_pools = {json.loads(l)["pool"] for l in (v1 / "instances.jsonl").read_text().splitlines() if l.strip()}
        assert any(r["kind"] == "pool_event" and r["details"]["pool"] not in inst_pools for r in rows)
    if scenario == "A":
        assert want == (FIX / RUN_A / "instance_events.jsonl").read_bytes()
        leg_fix = FIX / "c0000000000000c3"
        assert OUT.filtered_instance_events(leg_fix / "instance_events.jsonl", leg_fix / "instances.jsonl") == want


def test_outputs_levels_read_back(tmp_path):
    assert [OUT.run_level(FIX / n) for n in (RUN_A, "b0000000000000b2", "c0000000000000c3")] == \
        ["standard", "full", "legacy"]
    assert OUT.outputs_args(None) == [] and OUT.outputs_args("full") == ["--outputs", "full"]
    with pytest.raises(ValueError):
        OUT.outputs_args("everything")
    for bad in ("{", "[]", "null", '{"level": "max"}'):
        (tmp_path / "outputs.json").write_text(bad)
        assert OUT.run_level(tmp_path) == "legacy"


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
    # instance_events: a kept row differs -> mismatch
    ev = (std2 / "instance_events.jsonl").read_text().splitlines()
    (std2 / "instance_events.jsonl").write_text("\n".join(ev[:-1]) + "\n")
    assert OUT.compare_core(legacy, std2) == ["instance_events.jsonl: differs"]
    # a legacy artifact present on one side only
    (std2 / "instance_events.jsonl").write_text("\n".join(ev) + "\n")
    (std2 / "flows.jsonl.zst").write_bytes(b"x")
    assert OUT.compare_core(legacy, std2) == ["flows.jsonl.zst: present in second only"]
    # non-object JSON is a difference, not an exception (m1)
    (std2 / "flows.jsonl.zst").unlink()
    (std2 / "summary.json").write_text("[]")
    assert OUT.compare_core(legacy, std2)[0].startswith("summary.json: unreadable")


def test_outputs_run_dir_unknown_missing_and_equal_level_bytes(tmp_path):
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
    # at different levels the output files are not compared, but listed ones must exist (M2)
    m = make_run(tmp_path / "m", "minimal")
    assert OUT.compare_run_dirs(m, b, R.VOLATILE_FILES) == []
    (b / "requests.parquet").unlink()
    assert OUT.compare_run_dirs(m, b, R.VOLATILE_FILES) == \
        ["requests.parquet: listed in outputs.json but missing in second run dir"]
    (a / "requests.parquet").unlink()  # missing on both sides at equal level
    assert any("requests.parquet: listed" in d for d in OUT.compare_run_dirs(a, b, R.VOLATILE_FILES))


def test_outputs_run_dir_corrupt_outputs_json(tmp_path):
    """A corrupt outputs.json makes the dir legacy, and the file itself unknown: a diff, no exception (m1)."""
    a, b = make_run(tmp_path / "a", "standard"), make_run(tmp_path / "b", "standard")
    for d in (a, b):
        (d / "outputs.json").write_text("{trunc")
    diffs = OUT.compare_run_dirs(a, b, R.VOLATILE_FILES)
    assert any("outputs.json: unknown file in first" in d for d in diffs)
    leg = make_run(tmp_path / "l", None)
    (leg / "outputs.json").write_text("[]")
    assert any("outputs.json: unknown file in first" in d
               for d in OUT.compare_run_dirs(leg, make_run(tmp_path / "s", "standard"), R.VOLATILE_FILES))


# ------------------------------------------------------------------------------ relocation (C1)
def _manifest(provider, fit, extra=None):
    return {"run_id": "z", "components": {"provider": {"file": provider}, "process": {"fit": fit, "files": [{"file": fit}]},
                                          **(extra or {})}}


def _reloc(planned: dict, executed: dict, manifest: dict) -> dict:
    """_restore_identity's rewrite, then _comparable_manifest's second pass: must be idempotent."""
    mp = OUT.relocation_map(planned, executed)
    once = OUT.unrelocate(manifest, mp)
    assert OUT.unrelocate(once, mp) == once
    return once


def _cfg(provider, fit):
    return {"provider": provider, "environment": {"process": {"fit": fit}}, "rel": "a/b", "n": 1}


def test_outputs_relocation_container_mount():
    """/spot-lab container mount vs /home/agent/workspace/spot-lab: only echoed paths change."""
    pl = _cfg("/home/agent/workspace/spot-lab/providers/aws.toml", "/home/agent/workspace/spot-lab/data/fit.json")
    ex = _cfg("/spot-lab/providers/aws.toml", "/spot-lab/data/fit.json")
    got = _reloc(pl, ex, _manifest("/spot-lab/providers/aws.toml", "/spot-lab/data/fit.json", {"tmp": "/tmp/x"}))
    assert got == _manifest(pl["provider"], pl["environment"]["process"]["fit"], {"tmp": "/tmp/x"})


def test_outputs_relocation_data_root_same_parent():
    """data_root relocated to a sibling of the planned root; the unrelocated provider is untouched."""
    prov = "/home/agent/workspace/spot-lab/providers/aws.toml"
    pl = _cfg(prov, "/home/agent/workspace/spot-lab/data/fit.json")
    ex = _cfg(prov, "/home/agent/data/fit.json")
    assert OUT.relocation_map(pl, ex) == {"/home/agent/data/fit.json": "/home/agent/workspace/spot-lab/data/fit.json"}
    assert _reloc(pl, ex, _manifest(prov, "/home/agent/data/fit.json")) == _manifest(prov, pl["environment"]["process"]["fit"])


def test_outputs_relocation_two_roots_one_executed_dir():
    """Two planned roots (repo, data) landing in one executed dir map back to their own roots."""
    pl = _cfg("/a/repo/p.toml", "/a/data/f.json")
    ex = _cfg("/b/work/p.toml", "/b/work/f.json")
    assert _reloc(pl, ex, _manifest("/b/work/p.toml", "/b/work/f.json")) == _manifest("/a/repo/p.toml", "/a/data/f.json")
    # one executed string standing for two planned ones is rejected, not guessed
    with pytest.raises(ValueError, match="stands for both"):
        OUT.relocation_map({"x": "/a/repo/p.toml", "y": "/a/data/p.toml"}, {"x": "/b/work/p.toml", "y": "/b/work/p.toml"})


def test_outputs_relocation_keeps_real_differences():
    """alice/bob: a path outside the relocated leaves stays different; a different basename is
    never mapped; the map is exact."""
    pl = _cfg("/home/alice/spot-lab/providers/p.toml", "/home/alice/spot-lab/data/fit.json")
    ex = _cfg("/home/bob/spot-lab/providers/p.toml", "/home/bob/spot-lab/data/fit.json")
    got = _reloc(pl, ex, _manifest("/home/bob/spot-lab/providers/p.toml", "/home/bob/spot-lab/data/fit.json",
                                   {"model": "/home/bob/other/model.toml"}))
    assert got["components"]["model"] == "/home/bob/other/model.toml"
    assert got["components"]["provider"]["file"] == "/home/alice/spot-lab/providers/p.toml"
    assert OUT.relocation_map({"f": "/a/v1.json"}, {"f": "/b/v2.json"}) == {}
    with pytest.raises(ValueError, match="not idempotent"):  # a swap cannot be undone by exact strings twice
        OUT.relocation_map({"x": "/a/p.toml", "y": "/b/p.toml"}, {"x": "/b/p.toml", "y": "/c/p.toml"})


def _plan(tmp_path, cfg_text='schema = "run.v2"\n', options=None) -> Path:
    plan = tmp_path / "plan"
    (plan / "runs").mkdir(parents=True, exist_ok=True)
    (plan / "runs" / "r.toml").write_text(cfg_text)
    (plan / "plan.json").write_text(json.dumps({"options": options or {}}))
    (plan / "plan.jsonl").write_text(json.dumps({"planner_key": "pk_a", "status": "planned", "reason": "",
                                                 "toml": "runs/r.toml", "mode": "long_horizon", "rep": 0,
                                                 "horizon_s": 95.0, "meta": META}) + "\n")
    return plan


def test_outputs_backfill_relocated_cross_host(tmp_path, fake_bin):
    """C1: a run made on host A, backfilled on host B (relocated): the binary echoes host-B paths
    into manifest components; they are mapped back, so the core set matches."""
    a = host(tmp_path / "hostA")
    runs = tmp_path / "runs"
    d = produce(fake_bin, runs, None, config_text(a), provider_from=a / "providers/p.toml")
    old_manifest = (d / "manifest.json").read_bytes()
    plan = _plan(tmp_path, config_text(a), {"root": str(a), "data_root": str(a)})
    b = host(tmp_path / "hostB")
    shutil.rmtree(a)  # host A is elsewhere
    r = OUT.backfill(runs, fake_bin, "standard", plan_dir=plan, root=b, data_root=b)
    assert r["counts"] == {"backfilled": 1}, r
    assert _argv(tmp_path)[-1][2].endswith("relocated.toml")
    assert (d / "manifest.json").read_bytes() == old_manifest and S.validate_run_dir(d) == []


def test_outputs_runner_relocation_restores_manifest_paths(tmp_path, fake_bin):
    """The runner's relocated run gets planned paths in its manifest; an older relocated run
    (host paths left in the manifest) still compares equal through its relocated.toml."""
    a, b = host(tmp_path / "hostA"), host(tmp_path / "hostB")
    plan = _plan(tmp_path, config_text(a), {"root": str(a), "data_root": str(a)})
    R.Runner(R.RunnerOptions(plan_dir=plan, runs_dir=tmp_path / "runs", bin=fake_bin, poll_s=0.01,
                             log=lambda s: None, root=b, data_root=b)).run()
    e = R.read_index(tmp_path / "runs")["pk_a"]
    d = tmp_path / "runs" / e["dir"]
    assert e["status"] == "ok" and (d / "relocated.toml").is_file()
    m = json.loads((d / "manifest.json").read_text())
    assert m["components"]["provider"]["file"] == f"{a}/providers/p.toml" and "relocated" in m
    # merge with the same run executed on host A without relocation
    other = produce(fake_bin, tmp_path / "runsA", None, config_text(a))
    assert OUT.compare_run_dirs(d, other, R.VOLATILE_FILES) == []
    # a manifest written before this fix kept host-B paths: still equal via relocated.toml
    m["components"]["provider"]["file"] = f"{b}/providers/p.toml"
    m["components"]["process"]["files"] = [{"file": f"{b}/data/fit.json"}]
    (d / "manifest.json").write_text(json.dumps(m))
    assert OUT.compare_run_dirs(d, other, R.VOLATILE_FILES) == []
    r = OUT.backfill(tmp_path / "runs", fake_bin, "minimal", plan_dir=plan)  # on host A: no relocation
    assert r["counts"] == {"backfilled": 1}, r


# ------------------------------------------------------------------------------ runner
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
    assert e["status"] == "ok" and e["outputs_level"] == (level or "standard") and "outputs_warning" not in e


@pytest.mark.parametrize("via", ["option", "plan"])
def test_outputs_runner_passes_switch(tmp_path, fake_bin, via):
    """`run --passes` or the plan's `passes` (spec `[outputs] passes = true`) add `--passes` after
    the level; plan.json without it passes nothing."""
    plan = _plan(tmp_path)
    if via == "plan":
        (plan / "plan.json").write_text(json.dumps({"options": {}, "passes": True}))
    ro = R.RunnerOptions(plan_dir=plan, runs_dir=tmp_path / "runs", bin=fake_bin, poll_s=0.01,
                         log=lambda s: None, outputs="standard", passes=via == "option")
    R.Runner(ro).run()
    (argv,) = _argv(tmp_path)
    assert argv[:3] == ["--outputs", "standard", "--passes"]
    assert OUT.outputs_args(None, True) == ["--passes"] and OUT.outputs_args("full") == ["--outputs", "full"]
    assert OUT.spec_passes({}) is False and OUT.spec_passes({"outputs": {"passes": True}}) is True
    with pytest.raises(ValueError, match="boolean"):
        OUT.spec_passes({"outputs": {"passes": "yes"}})


def test_outputs_runner_old_binary_and_ignored_flag(tmp_path, fake_bin, monkeypatch):
    """No flag: an old binary yields legacy. A pre-v1 binary given --outputs exits 2 (error); one
    that ignores the flag is flagged with a volatile outputs_warning (m2)."""
    R.Runner(R.RunnerOptions(plan_dir=_plan(tmp_path), runs_dir=tmp_path / "runs", bin=fake_bin, poll_s=0.01,
                             log=lambda s: None)).run()
    assert R.read_index(tmp_path / "runs")["pk_a"]["outputs_level"] == "legacy"
    monkeypatch.setenv("FAKE_OLD", "1")
    R.Runner(R.RunnerOptions(plan_dir=tmp_path / "plan", runs_dir=tmp_path / "runs_old", bin=fake_bin, poll_s=0.01,
                             log=lambda s: None, outputs="standard")).run()
    e = R.read_index(tmp_path / "runs_old")["pk_a"]
    assert e["status"] == "error" and "unexpected argument '--outputs'" in e["reason"]
    monkeypatch.delenv("FAKE_OLD")
    monkeypatch.setenv("FAKE_IGNORE_FLAG", "1")
    R.Runner(R.RunnerOptions(plan_dir=tmp_path / "plan", runs_dir=tmp_path / "runs2", bin=fake_bin, poll_s=0.01,
                             log=lambda s: None, outputs="full")).run()
    e = R.read_index(tmp_path / "runs2")["pk_a"]
    assert e["outputs_level"] == "legacy" and "requested outputs level full" in e["outputs_warning"]
    # the warned shard merges with a clean rerun of the same run (same legacy outputs)
    assert R.merge_runs(tmp_path / "merged", [tmp_path / "runs", tmp_path / "runs2"])["n_runs"] == 1
    with pytest.raises(ValueError):
        R.Runner(R.RunnerOptions(plan_dir=tmp_path / "plan", runs_dir=tmp_path / "runs3", bin=fake_bin,
                                 outputs="max")).run()


def test_outputs_is_done_ignores_level(tmp_path, fake_bin):
    make_runs_dir(tmp_path / "runs", None)
    R.Runner(R.RunnerOptions(plan_dir=_plan(tmp_path), runs_dir=tmp_path / "runs", bin=fake_bin, poll_s=0.01,
                             log=lambda s: None, outputs="full")).run()
    assert _argv(tmp_path) == []


def test_outputs_size_passthrough(tmp_path, fake_bin, monkeypatch):
    """`size --outputs` reaches the probes' spotlab-run; sizing itself never sees the level."""
    from tools.planner import __main__ as M
    from tools.planner import sizing as SZ

    seen = {}
    real = SZ.runner_run_fn
    monkeypatch.setattr(SZ, "runner_run_fn", lambda *a, **kw: seen.update(kw) or real(*a, **kw))
    monkeypatch.setattr(SZ, "size", lambda spec, o, fn, n_cap: {"units": {}})
    # `size` reads the spec for its [frontier] table before sizing (ee94ef7); no spec file here.
    monkeypatch.setattr(M.P, "load_spec", lambda path, root: {})
    assert M.main(["size", str(tmp_path / "spec.toml"), "--out", str(tmp_path / "out"), "--runs", str(tmp_path / "r"),
                   "--bin", str(fake_bin), "--outputs", "minimal", "--no-refstats"]) == 0
    assert seen["outputs"] == "minimal"
    plan = _plan(tmp_path)
    fn = real(plan, tmp_path / "runs", fake_bin, workers=1, outputs="minimal", poll_s=0.01, log=lambda s: None)
    probe = {"planner_key": "probe1", "config": {"schema": "run.v2", "windows": {"t_end_s": 95.0}},
             "meta": {**META, "mode": "failure_free"}}
    out = fn([probe])
    assert out["probe1"]["status"] == "ok" and _argv(tmp_path)[-1][:2] == ["--outputs", "minimal"]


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
    # M2: an intact minimal shard is not replaced by a standard shard missing a listed table
    make_runs_dir(tmp_path / "e", "minimal")
    (tmp_path / "a" / RUN_A / "requests.parquet").unlink()
    with pytest.raises(R.RunMergeError, match="requests.parquet: listed in outputs.json but missing"):
        R.merge_runs(tmp_path / "m4", [tmp_path / "e", tmp_path / "a"])
    assert not any((tmp_path / m).exists() for m in ("m1", "m2", "m3", "m4"))


# ------------------------------------------------------------------------------ backfill-outputs
def test_outputs_backfill_legacy_to_standard(tmp_path, fake_bin):
    a = host(tmp_path / "host")
    runs = tmp_path / "runs"
    d = produce(fake_bin, runs, None, config_text(a), provider_from=a / "providers/p.toml")
    old_manifest, old_toml = (d / "manifest.json").read_bytes(), (d / "run.toml").read_bytes()
    index_before = (runs / "index.jsonl").read_bytes()
    assert OUT.backfill(runs, fake_bin, "standard", root=a, dry_run=True)["counts"] == {"would_backfill": 1}
    r = OUT.backfill(runs, fake_bin, "standard", root=a)
    assert r["counts"] == {"backfilled": 1}, r
    assert _argv(tmp_path)[-1][:2] == ["--outputs", "standard"]
    assert (d / "manifest.json").read_bytes() == old_manifest and (d / "run.toml").read_bytes() == old_toml
    assert (d / "provider.toml").read_bytes() == (a / "providers/p.toml").read_bytes()
    assert (runs / "index.jsonl").read_bytes() == index_before
    ref = FIX / RUN_A
    assert (d / "instance_events.jsonl").read_bytes() == (ref / "instance_events.jsonl").read_bytes()
    assert json.loads((d / "summary.json").read_text()) == json.loads((ref / "summary.json").read_text())
    o = json.loads((d / "outputs.json").read_text())
    assert o["level"] == "standard" and o["backfilled_from"] == {"old_spotlab": "fixture-legacy", "new_spotlab": "fixture"}
    for name in o["files"]:
        assert (d / name).read_bytes() == (ref / name).read_bytes()
    assert not (runs / ".backfill").exists() and not list(d.glob(".*"))
    assert S.validate_run_dir(d) == []
    assert OUT.backfill(runs, fake_bin, "standard", root=a)["counts"] == {"skipped": 1}
    assert OUT.backfill(runs, fake_bin, "full", root=a)["counts"] == {"backfilled": 1}
    assert OUT.run_level(d) == "full" and (d / "flows.parquet").is_file()
    assert S.validate_run_dir(d) == []


def test_outputs_backfill_mismatch_and_errors_change_nothing(tmp_path, fake_bin, monkeypatch):
    runs = tmp_path / "runs"
    d = produce(fake_bin, runs, None, 'schema = "run.v2"\n')
    before = _snapshot(d)
    monkeypatch.setenv("FAKE_PERTURB", "1")
    r = OUT.backfill(runs, fake_bin, "standard", keep_scratch=True)
    assert r["counts"] == {"mismatch": 1} and r["runs"]["pk_a"]["diffs"] == ["summary.json: differs"]
    assert Path(r["runs"]["pk_a"]["scratch"]).is_dir()
    assert _snapshot(d) == before
    monkeypatch.delenv("FAKE_PERTURB")
    for env, msg in (("FAKE_IGNORE_FLAG", "outputs level 'legacy'"), ("FAKE_OLD", "exited 2"),
                     ("FAKE_BREAK_OUTPUTS", "fail validation")):  # M3: invalid new outputs never installed
        monkeypatch.setenv(env, "1")
        r = OUT.backfill(runs, fake_bin, "standard")
        monkeypatch.delenv(env)
        assert r["counts"] == {"error": 1} and msg in r["runs"]["pk_a"]["error"], (env, r)
        assert _snapshot(d) == before


def test_outputs_backfill_interrupted_install_is_repairable(tmp_path, fake_bin, monkeypatch):
    """M4: a failure mid-install leaves no temp files in the run dir, no outputs.json claiming a
    level whose tables are not all there, and a rerun repairs it."""
    runs = tmp_path / "runs"
    d = produce(fake_bin, runs, "minimal", 'schema = "run.v2"\n')
    real = os.replace

    def boom(src, dst):
        if Path(dst).name == "summary.json" and Path(dst).parent == d:
            raise OSError(28, "No space left on device")
        return real(src, dst)

    monkeypatch.setattr(OUT.os, "replace", boom)
    r = OUT.backfill(runs, fake_bin, "standard")
    assert r["counts"] == {"error": 1} and "No space left" in r["runs"]["pk_a"]["error"]
    assert not (d / "outputs.json").exists() and not list(d.glob(".*"))
    monkeypatch.setattr(OUT.os, "replace", real)
    assert OUT.backfill(runs, fake_bin, "standard")["counts"] == {"backfilled": 1}
    assert S.validate_run_dir(d) == [] and not (runs / ".backfill").exists()


def test_outputs_backfill_batch_continues_after_failures(tmp_path, fake_bin):
    """M5: one bad run (missing run.toml) is reported; the others are backfilled (workers > 1)."""
    runs = tmp_path / "runs"
    dirs = [produce(fake_bin, runs, None, f'schema = "run.v2"\nn = {i}\n', key=f"pk_{i}") for i in range(3)]
    (dirs[1] / "run.toml").unlink()
    r = OUT.backfill(runs, fake_bin, "minimal", workers=2)
    assert r["counts"] == {"backfilled": 2, "error": 1} and "run.toml" in r["runs"]["pk_1"]["error"]
    assert [OUT.run_level(d) for d in dirs] == ["minimal", "legacy", "minimal"]


def test_outputs_backfill_after_merge_leaves_source_intact(tmp_path, fake_bin):
    """Backfilling a merged (hard-linked) runs dir replaces files, so the shard is untouched."""
    produce(fake_bin, tmp_path / "shard", None, 'schema = "run.v2"\n')
    (d,) = [p for p in (tmp_path / "shard").iterdir() if p.is_dir()]
    before = _snapshot(d)
    R.merge_runs(tmp_path / "merged", [tmp_path / "shard"])
    assert OUT.backfill(tmp_path / "merged", fake_bin, "minimal")["counts"] == {"backfilled": 1}
    assert _snapshot(d) == before
    assert OUT.run_level(tmp_path / "merged" / d.name) == "minimal"


def test_outputs_backfill_runs_dir_and_plan_discovery(tmp_path, fake_bin):
    with pytest.raises(FileNotFoundError, match="no index.jsonl"):  # m3
        OUT.backfill(tmp_path / "typo", fake_bin, "standard")
    runs = tmp_path / "runs"
    make_runs_dir(runs, None)
    with pytest.raises(ValueError, match="not ok runs"):
        OUT.backfill(runs, fake_bin, "standard", keys=["nope"])
    assert OUT.backfill(runs, fake_bin, "standard", keys=[RUN_A], dry_run=True)["counts"] == {"would_backfill": 1}
    # m4: two recorded plan dirs are ambiguous; equivalent spellings of one are not
    p1, p2 = _plan(tmp_path / "x"), _plan(tmp_path / "y")
    lines = [_entry("pk_a", RUN_A, None, plan_dir=str(p1)), _entry("pk_b", RUN_A + "b", None, plan_dir=str(p2))]
    (runs / "index.jsonl").write_text("".join(json.dumps(l) + "\n" for l in lines))
    with pytest.raises(ValueError, match="multiple plan dirs"):
        OUT.backfill(runs, fake_bin, "standard", dry_run=True)
    lines[1]["plan_dir"] = str(p1.parent / "runs" / ".." / "plan")
    (runs / "index.jsonl").write_text("".join(json.dumps(l) + "\n" for l in lines))
    OUT.backfill(runs, fake_bin, "standard", dry_run=True)


def test_outputs_headline_keys_from_real_plan(tmp_path):
    """M1: --select headline covers the headline cells' failure-free, long-horizon and
    event-conditioned runs, from a real P.plan; the spec path resolves when relative."""
    spec = _fail_spec(tmp_path)  # headline h_per_instance_day = 10
    out = tmp_path / "plan"
    P.plan(spec, _opts(out))
    lines = R.load_plan(out)
    idx = {l["planner_key"]: {"meta": l["meta"]} for l in lines}
    heads = OUT.headline_keys(out, idx)
    pj = json.loads((out / "plan.json").read_text())
    hcells = [c for c in pj["cells"] if c["axes"].get("environment.h_per_instance_day") == 10 and not c["alt"]]
    assert hcells
    want = {k for k, e in idx.items()
            if e["meta"]["cell"] in {c[f] for c in hcells for f in ("key", "ff_cell", "ec_cell", "ec_base_cell") if c.get(f)}}
    assert heads == want
    modes = {idx[k]["meta"]["mode"] for k in heads}
    assert {"failure_free", "long_horizon"} <= modes
    if any(l["meta"]["mode"] == "event_conditioned" for l in lines):
        assert "event_conditioned" in modes
    lo = {k for k, e in idx.items() if e["meta"]["mode"] == "long_horizon" and e["meta"]["cell"] not in {c["key"] for c in hcells}}
    assert lo and not (lo & heads)  # h = 0.001 long-horizon runs are out
    # relative spec path in plan.json, resolved against the root
    pj["spec"] = os.path.relpath(spec, tmp_path)
    (out / "plan.json").write_text(json.dumps(pj))
    assert OUT.headline_keys(out, idx, root=tmp_path) == heads
    # absolute spec path from another host, relocated by the plan prefixes
    pj["spec"] = "/elsewhere/" + spec.name
    (out / "plan.json").write_text(json.dumps(pj))
    assert OUT.headline_keys(out, idx, prefixes=[(Path("/elsewhere"), spec.parent)]) == heads


def test_outputs_backfill_cli(tmp_path, fake_bin):
    runs = tmp_path / "runs"
    produce(fake_bin, runs, None, 'schema = "run.v2"\n')
    keys = tmp_path / "keys.txt"
    keys.write_text("# regret pairs\npk_a\n")
    py = [sys.executable, "-m", "tools.planner", "backfill-outputs", str(runs), "--bin", str(fake_bin)]
    env = {**os.environ, "FAKE_PERTURB": "1"}
    p = subprocess.run(py + ["--keys", f"@{keys}"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert p.returncode == 1 and json.loads(p.stdout)["counts"] == {"mismatch": 1}, p.stderr
    p = subprocess.run(py + ["--outputs", "minimal"], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0 and json.loads(p.stdout)["counts"] == {"backfilled": 1}, p.stderr
    p = subprocess.run(py[:4] + [str(tmp_path / "nope"), "--bin", str(fake_bin)], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 2 and "no index.jsonl" in p.stderr
