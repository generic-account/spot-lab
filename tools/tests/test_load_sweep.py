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


def _trace(tmp_path, duration_s=86400.0, source="skypilot:gpu|zz"):
    path = tmp_path / "trace_R1_indep.jsonl"
    rows = [{"event_id": i, "t_s": t, "pool": source, "severity": {"kind": "count", "value": 1},
             "unavailable_s": None, "shock_id": None} for i, t in enumerate([100.0, 50000.0])]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    meta = {"schema": "env.pool_events.v2", "conversion": {"semantics": "R1", "binning": "indep", "m_target": 4},
            "pool_map": {source: "gpu|zz|spot"}, "duration_s": duration_s}
    (tmp_path / "trace_R1_indep.meta.json").write_text(json.dumps(meta))
    return path


def test_trace_arm_replays_random_windows(experiment, tmp_path):
    spec, opts, write = experiment
    spec["search"]["aggregated"]["spot_fraction"] = [0.0, 1.0]
    spec["runs"].update(n_selection=3, n_heldout=0)
    P.plan(write(), opts)
    ff_keys = {r["planner_key"] for r in R.load_plan(opts.out)}
    trace = _trace(tmp_path)
    spec["frontier"]["trace_arms"] = [{"name": "az", "process": {"name": "trace", "file": str(trace),
                                                                 "semantics": "R1", "binning": "indep"}}]
    plan = P.plan(write(), opts)
    rows = configs(opts)
    ff = [(r, c) for r, c in rows if r["mode"] == "failure_free"]
    replay = [(r, c) for r, c in rows if r["mode"] == "long_horizon"]
    assert {r["planner_key"] for r, _ in ff} == ff_keys  # the arm adds no failure-free runs
    spot = {r["meta"]["candidate_key"] for r, _ in replay}
    assert replay and spot < {r["meta"]["candidate_key"] for r, _ in ff}  # spot candidates only
    assert len(replay) == sum(r["meta"]["candidate_key"] in spot for r, _ in ff)
    assert plan["frontier"]["trace_arms"][0]["name"] == "az"
    offsets = {}
    for row, cfg in replay:
        proc = cfg["environment"]["process"]
        assert row["meta"]["axes"]["frontier.trace_arm"] == "az"
        assert proc["name"] == "trace" and proc["semantics"] == "R1"
        assert Path(proc["file"]).parent == opts.out.resolve() / "traces"
        assert Path(proc["file"]).read_bytes() == trace.read_bytes()
        (src, pool), = proc["pool_map"].items()
        assert src == "skypilot:gpu|zz" and pool.endswith("|spot") and pool in cfg["pool_universe"]
        assert 0 <= proc["t_offset_s"] <= 86400.0 - cfg["windows"]["t_end_s"]
        offsets.setdefault(row["rep"], set()).add(proc["t_offset_s"])
        base = next(c for r, c in ff if r["meta"]["candidate_key"] == row["meta"]["candidate_key"]
                    and r["rep"] == row["rep"] and r["meta"]["cell"] == row["meta"]["ff_cell"])
        assert cfg["workload"] == base["workload"]
    # One window per replicate, shared by all candidates and loads; replicates differ.
    assert all(len(v) == 1 for v in offsets.values()) and len(set().union(*offsets.values())) == 3
    assert max(set().union(*offsets.values())) <= 86400.0 - 120 - 3600  # t_end + the AWS refund tail
    assert all("frontier.trace_arm" not in r["meta"]["axes"] and r["meta"]["paired_cell"] == "" for r, _ in ff)
    cells = {c["key"]: c for c in plan["cells"]}
    assert sorted(c["failure_free_only"] for c in cells.values()) == [False, False, False, True, True, True]
    from analysis.coverage import PlanIndex
    index = PlanIndex.load(opts.out)
    assert set(index.failure_cells()) == {r["meta"]["cell"] for r, _ in replay}
    assert index.planned_inputs(replay[0][0]["toml"])["trace_file"] == Path(
        replay[0][1]["environment"]["process"]["file"]).stem
    assert P.plan(write(), opts) == plan

    # Two arms on one file differ only in name and window: distinct cells and runs.
    spec["frontier"]["trace_arms"].append(dict(spec["frontier"]["trace_arms"][0], name="az2"))
    two = P.plan(write(), opts)
    assert len({c["key"] for c in two["cells"]}) == len(two["cells"]) == 9
    assert two["n_runs_by_mode"]["long_horizon"] == 2 * len(replay)
    spec["frontier"]["trace_arms"].pop()

    spec["frontier"]["trace_arms"][0]["offset_s"] = 25
    P.plan(write(), opts)
    assert {c["environment"]["process"]["t_offset_s"]
            for r, c in configs(opts) if r["mode"] == "long_horizon"} == {25.0}


def test_trace_arm_with_fitted_hazards(experiment, tmp_path):
    spec, opts, write = experiment
    spec["search"]["aggregated"]["spot_fraction"] = [0.0, 1.0]
    spec["environment"]["process"] = {"name": "regime_compound_k2", "fit": "data/env/fit_pooled.json"}
    spec["frontier"].update(hazards=[3, 10], trace_arms=[
        {"name": "a", "process": {"name": "trace", "file": str(_trace(tmp_path))}}])
    P.plan(write(), opts)
    by_process = {}
    for row, cfg in configs(opts):
        if row["mode"] != "long_horizon":
            continue
        env = cfg["environment"]
        by_process.setdefault(env["process"]["name"], []).append(row)
        if env["process"]["name"] == "trace":
            assert "h_per_instance_day" not in env and row["meta"]["axes"]["frontier.trace_arm"] == "a"
    assert by_process["trace"] and len(by_process["trace"]) * 2 == len(by_process["regime_compound_k2"])


@pytest.mark.parametrize("arms, match", [
    ([{"name": "a", "process": {"name": "trace", "file": "X", "t_offset_s": 5}}], "unsupported keys"),
    ([{"name": "a", "process": {"name": "regime_compound_k2", "file": "X"}}], "name = 'trace'"),
    ([{"name": "a", "process": {"name": "trace", "file": "X"}}] * 2, "unique"),
    ([{"name": "a b", "process": {"name": "trace", "file": "X"}}], "identifier"),
    ([{"name": "a", "process": {"name": "trace", "file": "X"}, "offset_s": -1}], "offset_s"),
    ([{"name": "a", "process": {"name": "trace", "file": "X"}}], "duration"),
    ([{"name": "a", "process": {"name": "trace", "file": "X", "pool_map": {"typo": "x"}}}], "not a pool_map source"),
])
def test_invalid_trace_arm(experiment, tmp_path, arms, match):
    spec, opts, write = experiment
    spec["search"]["aggregated"]["spot_fraction"] = [1.0]
    short = str(_trace(tmp_path, duration_s=3000.0))  # shorter than t_end_s + the refund horizon
    spec["frontier"]["trace_arms"] = [dict(a, process=dict(a["process"], file=short)) for a in arms]
    with pytest.raises(P.PlanError, match=match):
        P.plan(write(), opts)


def test_trace_arm_fixed_offset_must_fit(experiment, tmp_path):
    spec, opts, write = experiment
    spec["search"]["aggregated"]["spot_fraction"] = [1.0]
    arm = {"name": "a", "process": {"name": "trace", "file": str(_trace(tmp_path))}, "offset_s": 86400 - 3000}
    spec["frontier"]["trace_arms"] = [arm]
    with pytest.raises(P.PlanError, match="exceeds the trace duration"):
        P.plan(write(), opts)
