"""Frontier planning checks. These tests never invoke a simulator."""

import json
import tomllib
from pathlib import Path

import pytest
import tomli_w

from tools.planner import plan as P, runner as R
from tools.planner.__main__ import main
from tools.planner.ids import id_of

ROOT = Path(__file__).resolve().parents[2]
TINY = ROOT / "experiments/examples/ff_tiny.toml"


@pytest.fixture
def experiment(tmp_path):
    spec = tomllib.loads(TINY.read_text())
    spec["frontier"] = {"arrival_rate_multipliers": [0.5, 1, 2]}
    opts = P.Options(root=ROOT, data_root=ROOT, out=tmp_path / "plan", coverage=[], stage="frontier")
    path = tmp_path / "spec.toml"

    def write():
        path.write_text(tomli_w.dumps(spec))
        return path

    return spec, opts, write


def configs(opts):
    return [(row, tomllib.loads((opts.out / row["toml"]).read_text())) for row in R.load_plan(opts.out)]


def test_open_loop_grid_ids_and_spec_hash(experiment):
    spec, opts, write = experiment
    # Use splice to check that the planner extends coverage at higher rates.
    spec["workload"]["composition"] = {"op": "splice", "copies": "auto"}
    first = P.plan(write(), opts)
    rows = configs(opts)
    assert first["stage"] == "frontier"
    assert first["outputs"] == "standard"
    assert first["n_runs"] == first["n_after_reduction"] * 3 * 2
    assert first["n_runs_by_mode"]["failure_free"] == first["n_runs"]
    assert first["frontier"]["estimated_cpu_hours"] == pytest.approx(first["n_runs"] * 120 * 15 / 3600**2)
    assert {r["meta"]["frontier"]["axis"] for r, _ in rows} == {"arrival_rate_multiplier"}
    assert len({r["meta"]["cell"] for r, _ in rows}) == 3
    original = ROOT / spec["workload"]["file"]
    arrival = json.loads(original.read_text().splitlines()[1])["arrival_s"]
    files = {}
    for row, cfg in rows:
        assert row["planner_key"] == id_of(cfg)
        value = row["meta"]["frontier"]["value"]
        workload = cfg["workload"]
        trace = Path(workload["file"])
        files[value] = trace
        assert json.loads(trace.read_text().splitlines()[1])["arrival_s"] == pytest.approx(arrival / value)
        assert workload["composition"]["copies"] >= (120 + 3600) / (120 / value)
    assert files[1.0] == original
    assert len(set(files.values())) == 3
    assert P.plan(write(), opts) == first
    assert configs(opts) == rows

    spec["frontier"]["arrival_rate_multipliers"] = [2, 0.5, 1, 1.5]
    changed = P.plan(write(), opts)
    assert changed["spec_hash"] != first["spec_hash"]
    assert changed["n_runs"] == first["n_after_reduction"] * 4 * 2
    assert {r["planner_key"] for r, _ in rows} < {r["planner_key"] for r, _ in configs(opts)}


def test_eviction_arms_pair_at_same_load(experiment):
    spec, opts, write = experiment
    spec["frontier"]["hazards"] = [3, 10]
    spec["environment"]["process"] = {"name": "regime_compound_k2", "fit": "data/env/fit_pooled.json"}
    spec["search"]["aggregated"]["spot_fraction"] = [0.0, 1.0]
    plan = P.plan(write(), opts)
    rows = configs(opts)
    baseline = {(r["meta"]["candidate_key"], r["rep"], r["meta"]["cell"]): c
                for r, c in rows if r["mode"] == "failure_free"}
    shifted = [(r, c) for r, c in rows if r["mode"] == "long_horizon"]
    assert len(baseline) == plan["n_after_reduction"] * 3 * 2
    assert len(shifted) == len(baseline)  # half the candidates are spot, at two hazards
    assert {c["environment"]["h_per_instance_day"] for _, c in shifted} == {3.0, 10.0}
    for row, cfg in shifted:
        base = baseline[row["meta"]["candidate_key"], row["rep"], row["meta"]["ff_cell"]]
        assert base["environment"]["process"]["name"] == "none"
        assert cfg["workload"] == base["workload"]
        assert cfg["windows"] == base["windows"]

    reduced = P.plan(write(), opts, reduction=[{"fix": "spot_fraction", "value": 1.0}])
    assert reduced["n_runs_by_mode"]["failure_free"] == len(baseline) / 2
    assert {r["planner_key"] for r, _ in configs(opts)} <= {r["planner_key"] for r, _ in rows}


@pytest.mark.parametrize("rate", [4, "calibrate"])
def test_closed_loop_session_arrival_rate(experiment, rate):
    spec, opts, write = experiment
    spec["workload"] = {"form": "session", "file": spec["workload"]["file"],
                        "composition": {"op": "sessions", "rate": rate, "horizon_s": 500}}
    spec["frontier"] = {}
    opts.calibrated_rate = 4.0
    plan = P.plan(write(), opts)
    assert plan["n_runs"] == plan["n_after_reduction"] * 3 * 2
    for row, cfg in configs(opts):
        load = row["meta"]["frontier"]
        assert load["axis"] == "session_arrival_rate_multiplier"
        assert cfg["workload"]["composition"] == {"op": "sessions", "rate": load["value"] * 4.0, "horizon_s": 500}
        assert cfg["workload"]["file"] == str(ROOT / spec["workload"]["file"])


def test_session_replay_scales_only_starts(experiment, tmp_path):
    spec, opts, write = experiment
    trace = tmp_path / "sessions.jsonl"
    rows = [{"rec_start_offset_s": 10, "requests": [{"rec_arrival_s": 5, "preds": [{"gap_s": 8}]}]}]
    trace.write_text(json.dumps(rows[0]) + "\n")
    trace.with_suffix(".meta.json").write_text(json.dumps({"duration_s": 500, "max_context": 131072}))
    spec["workload"] = {"form": "session", "file": str(trace), "composition": {"op": "replay"}}
    spec["frontier"] = {"session_arrival_rate_multipliers": [2]}
    P.plan(write(), opts)
    _, cfg = configs(opts)[0]
    scaled = json.loads(Path(cfg["workload"]["file"]).read_text())
    assert scaled["rec_start_offset_s"] == 5
    assert scaled["requests"] == rows[0]["requests"]


def test_concurrency_cli(experiment, capsys):
    spec, opts, write = experiment
    spec["workload"].update(form="session", composition={"op": "sessions", "rate": "calibrate"})
    spec["frontier"] = {"concurrency": [2, 4]}
    argv = ["plan", str(write()), "--out", str(opts.out), "--root", str(ROOT), "--data-root", str(ROOT),
            "--no-refstats", "--stage", "frontier"]
    # No gate: fixed_concurrency is implemented in spotlab-run.
    assert main(argv) == 0
    assert json.loads(capsys.readouterr().out)["estimated_cpu_hours"] > 0
    # The deprecated flag is still accepted (no effect).
    assert main(argv + ["--allow-pending-rust"]) == 0
    assert json.loads(capsys.readouterr().out)["estimated_cpu_hours"] > 0
    rows = configs(opts)
    assert {cfg["workload"]["fixed_concurrency"] for _, cfg in rows} == {2, 4}
    assert all(r["meta"]["frontier"]["axis"] == "concurrency" for r, _ in rows)
    assert all("rate" not in cfg["workload"]["composition"] for _, cfg in rows)


@pytest.mark.parametrize("override, expected", [(None, "standard"), ("standard", "standard"), ("full", "full")])
def test_runner_frontier_outputs(experiment, tmp_path, override, expected):
    _, opts, write = experiment
    P.plan(write(), opts)
    runner_opts = R.RunnerOptions(plan_dir=opts.out, runs_dir=tmp_path / "runs", outputs=override)
    assert R.Runner(runner_opts).o.outputs == expected
    with pytest.raises(ValueError, match="per-request latency"):
        R.Runner(R.RunnerOptions(plan_dir=opts.out, runs_dir=tmp_path / "runs", outputs="minimal"))


@pytest.mark.parametrize("section", [
    {"arrival_rate_multipliers": [0]},
    {"arrival_rate_multipliers": [1, 1.0]},
    {"arrival_rate_multipliers": [float("inf")]},
    {"concurrency": [2]},
    {"session_arrival_rate_multipliers": [2]},
    {"hazards": [10]},
])
def test_invalid_frontier_spec(experiment, section):
    spec, opts, write = experiment
    spec["frontier"] = section
    with pytest.raises(P.PlanError, match="frontier"):
        P.plan(write(), opts)


def test_concurrency_fits_u32(experiment):
    from tools.planner.plan.frontier import U32_MAX, Frontier
    spec, opts, write = experiment
    spec["workload"].update(form="session", composition={"op": "sessions", "rate": "calibrate"})
    spec["frontier"] = {"concurrency": [2, U32_MAX + 1]}
    with pytest.raises(P.PlanError, match="u32"):
        P.plan(write(), opts)
    spec["frontier"] = {"concurrency": [U32_MAX]}
    assert [p.value for p in Frontier.read(spec).points] == [U32_MAX]


def test_calibration_reused_only_for_its_serving_config(experiment):
    """calibration.json carries the reference candidate's serving digest ([engine] incl. KV
    capacity, [candidate], ...); plan() reuses the rate only when it still matches."""
    from tools.planner.calibrate import reference_run_config, serving_digest

    spec, opts, write = experiment
    spec["frontier"] = {}
    sp = P.load_spec(write(), ROOT)
    ref = next(c.key for c in P.enumerate_candidates(sp, P.build_context(sp, opts)) if c.feasible)
    spec["workload"] = {"form": "session", "file": spec["workload"]["file"],
                        "composition": {"op": "sessions", "rate": "calibrate", "reference_candidate": ref,
                                        "horizon_s": 500}}
    path = write()
    sp = P.load_spec(path, ROOT)
    cands = P.enumerate_candidates(sp, P.build_context(sp, opts))
    digest = serving_digest(reference_run_config(sp, opts, cands, 4.0))
    opts.out.mkdir(parents=True)
    cal = opts.out / "calibration.json"
    cal.write_text(json.dumps({"lambda_s": 4.0, "serving_digest": digest}))
    P.plan(path, P.Options(**opts.__dict__))
    rows = configs(opts)
    assert rows and all(cfg["workload"]["composition"]["rate"] == pytest.approx(4.0 * row["meta"]["frontier"]["value"])
                        for row, cfg in rows)
    cal.write_text(json.dumps({"lambda_s": 4.0, "serving_digest": "measured-on-other-kv"}))
    caller = P.Options(**opts.__dict__)
    with pytest.raises(P.PlanError, match="calibrate"):
        P.plan(path, caller)
    assert caller.calibrated_rate is None, "a rejected rate never reaches the caller's options"


def test_serving_digest_is_host_portable(experiment, tmp_path):
    """The same serving config resolved under two checkouts (absolute [engine] paths differ)
    digests the same: existing files enter by content, synthetic ones and the systems pin by
    name. Editing the model TOML, renaming the systems pin or a KV-capacity change changes it;
    the systems content (burst stages a subset) does not."""
    import copy
    import shutil

    from tools.planner.calibrate import serving_digest

    spec, opts, write = experiment
    sp = P.load_spec(write(), ROOT)
    cand = next(c for c in P.enumerate_candidates(sp, P.build_context(sp, opts)) if c.feasible)
    base = {"engine": P.engine_section(sp, cand, opts), "candidate": {"k": 1}}

    def checkout(name):
        r = tmp_path / name
        (r / "systems/h100").mkdir(parents=True)
        (r / "systems/h100/gpu.yaml").write_text("bw: 1\n")
        (r / "timing").mkdir()
        (r / "timing/0123.bin").write_bytes(b"spec")
        shutil.copy(base["engine"]["model"], r / "model.toml")
        cfg = copy.deepcopy(base)
        cfg["engine"].update(model=str(r / "model.toml"), spec=str(r / "timing/0123.bin"), systems=str(r / "systems"),
                             hardware=str(r / "hw.toml"))  # synthetic: file name only
        cfg["engine"]["prefill"] = {"spec": str(r / "timing/0123.bin"), "kv_blocks": 7}
        return r, cfg

    (ra, a), (rb, b) = checkout("a"), checkout("b")
    assert a["engine"]["model"] != b["engine"]["model"]
    assert serving_digest(a) == serving_digest(b)
    (rb / "systems/h100/gpu.yaml").write_text("bw: 2\n")
    (rb / "systems/extra.yaml").write_text("")
    assert serving_digest(a) == serving_digest(b)
    (rb / "systems").rename(rb / "systems-other-pin")
    b["engine"]["systems"] = str(rb / "systems-other-pin")
    assert serving_digest(a) != serving_digest(b)
    b["engine"]["systems"] = str(rb / "systems")
    assert serving_digest(a) == serving_digest(b)
    # The local <sha>.bin alias is a symlink to the spec: same content, same digest.
    (rb / "timing").rename(rb / "timing-link-target")
    (rb / "timing").mkdir()
    (rb / "timing/0123.bin").symlink_to(rb / "timing-link-target/0123.bin")
    assert serving_digest(a) == serving_digest(b)
    # Not a regular file (here a directory): by name, like a path that does not exist.
    (rb / "timing/0123.bin").unlink()
    (rb / "timing/0123.bin").mkdir()
    d = copy.deepcopy(b)
    for e in (d["engine"], d["engine"]["prefill"]):
        e["spec"] = "/nowhere/0123.bin"
    assert serving_digest(b) == serving_digest(d) != serving_digest(a)
    # An edited model TOML (here in a, whose spec is a regular file) changes it.
    (ra / "model.toml").write_text((ra / "model.toml").read_text() + "\n# edited\n")
    assert serving_digest(a) != serving_digest(checkout("c")[1])
    c = copy.deepcopy(a)
    c["engine"]["prefill"]["kv_blocks"] = 8
    assert serving_digest(c) != serving_digest(a)
    rel = copy.deepcopy(a)
    rel["engine"]["model"] = "model.toml"  # relative: resolved against the planner root
    assert serving_digest(rel, ra) == serving_digest(a)
