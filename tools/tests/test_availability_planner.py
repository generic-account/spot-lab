"""P2 planner contract and backwards compatibility."""
import hashlib
import json
import tomllib

import pytest
import tomli_w

from analysis.ledger import row_for_run
from tools.planner.runner import ENV_ID_SECTIONS
from tools.tests.test_planner import EXAMPLE, P, ROOT, _opts, _plan_cfgs
from tools.planner.ids import id_of

FIXTURES = ROOT / "tools/tests/fixtures"
PARAMS = "spotlab/tests/fixtures/availability/params_v3.json"
FIT = "spotlab-core/tests/fixtures/env/fit_us-east-2a.json"


@pytest.fixture
def params(tmp_path):
    if (ROOT / PARAMS).exists():
        return ROOT / PARAMS
    # P1 owns the canonical file. Until it lands, use the exact normative JSON bytes.
    design = (ROOT / "docs/design/availability.md").read_bytes()
    raw = design.split(b"### 4.2 ", 1)[1].split(b"```json\n", 1)[1].split(b"```", 1)[0]
    path = tmp_path / PARAMS
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    return path


def example_spec(params):
    spec = P.load_spec(EXAMPLE)
    spec.update(schema="experiment.v3", name="availability-v4")
    spec["workload"]["file"] = "spotlab/tests/golden/fixtures/w.jsonl"
    spec["windows"]["t_end_s"] = 43200
    spec["search"]["aggregated"].update(instance_types=["p5.48xlarge"], tp=[4], replicas=[4],
                                        spot_fraction=[0.5], standby=[1], policy=["overprovision_fallback"])
    spec["search"].update(replace_at="notice", rebalance="spothedge", rebalance_probe_s=180,
                          rebalance_cooldown_s=0, rebalance_budget_frac=0.1,
                          rebalance_drain_timeout_s=600, od_fallback=True)
    spec["environment"].update(process={"name": "regime_compound_k2", "fit": FIT},
                               h_per_instance_day=10, availability="windowed", availability_window_start="event",
                               unavailable={"params": str(params), "scale": 1.0})
    spec["runs"].update(modes=["failure_free", "long_horizon", "event_conditioned"],
                        long_horizon={}, event_conditioned={"t0_per_k": 2})
    spec["outputs"] = {"fleet_mix": True, "event_digest": True, "subwindow_s": 21600.0, "policy_notes": True}
    return spec


def write_spec(tmp_path, spec):
    path = tmp_path / "experiment.toml"
    path.write_text(tomli_w.dumps({k: v for k, v in spec.items() if not k.startswith("_")}))
    return path


def normalize(text, params=None):
    # Replace the one externally staged path with its canonical repo-relative path,
    # then strip only this checkout's absolute prefix. Preserve all other bytes.
    if params is not None:
        text = text.replace(str(params), PARAMS)
    return text.replace(str(ROOT) + "/", "").encode()


def test_complete_run_config_fixture(tmp_path, params):
    spec = example_spec(params)
    spec["environment"]["unavailable"]["params"] = PARAMS
    opts = _opts(tmp_path / "plan")
    opts.data_root = params.parents[4]
    P.plan(write_spec(tmp_path, spec), opts)
    line, cfg = next((line, cfg) for line, cfg in _plan_cfgs(opts.out)
                     if cfg["mode"] == "long_horizon" and cfg["rep"] == 0)
    assert cfg["environment"]["unavailable"]["params"] == str(params)
    assert cfg["environment"]["unavailable"]["params_sha256"] == hashlib.sha256(params.read_bytes()).hexdigest()
    assert cfg["candidate"]["replace_at"] == "notice"
    assert cfg["policy"]["name"] == "overprovision_fallback"
    assert "policy_notes" not in cfg["outputs"]
    assert normalize((opts.out / line["toml"]).read_text(), params) == (FIXTURES / "avail_run_v4.toml").read_bytes()


def test_no_availability_run_bytes(tmp_path):
    spec = P.load_spec(EXAMPLE)
    del spec["environment"]
    opts = _opts(tmp_path)
    candidate = next(c for c in P.enumerate_candidates(spec, P.build_context(spec, opts)) if c.feasible)
    cell, = P.expand_cells(spec, opts)
    cfg = P.run_config(spec, candidate, cell, "failure_free", 0, candidate.pools(opts.zone), opts, 120)
    assert normalize(tomli_w.dumps(cfg)) == (FIXTURES / "no_availability_run.toml").read_bytes()


def test_bracket_plan_pairs_and_emits_distinct_event_keys(tmp_path, params):
    spec = example_spec(params)
    spec["environment"]["availability"] = ["always", "windowed"]
    spec["environment"]["unavailable"]["scale"] = [0.5, 1, 2]
    spec["environment"]["launch"] = {"on_demand": {"in_spot_window": {"p_available": 0.0}}}
    # This nested list belongs to the process, outside the planner's axis whitelist.
    spec["environment"]["process"]["pools"] = ["p5.48xlarge|us-east-1a|spot"]
    opts = _opts(tmp_path / "plan")
    summary = P.plan(write_spec(tmp_path, spec), opts)
    rows = [(line["meta"], cfg) for line, cfg in _plan_cfgs(opts.out) if cfg["rep"] == 0]
    long = [(meta, cfg) for meta, cfg in rows if cfg["mode"] == "long_horizon"]
    assert len(long) == 4
    assert len({id_of({k: cfg[k] for k in ENV_ID_SECTIONS}) for _, cfg in long}) == 4
    assert len({(m["rep_seed"], tuple(c["pool_universe"]), c["windows"]["t_end_s"]) for m, c in long}) == 1
    assert {m["availability_scale"] for m, _ in long} == {0, 0.5, 1, 2}
    assert {m["axes"]["environment.unavailable.scale"] for m, _ in long if m["availability_scale"]} == {0.5, 1, 2}
    always, = [cfg for meta, cfg in long if meta["availability_scale"] == 0]
    assert always["outputs"]["fleet_mix"] is True
    assert set(always["environment"]).isdisjoint({"unavailable", "launch", "availability_window_start"})
    events = [(m, c) for m, c in rows if c.get("pair", {}).get("arm") == "event"]
    base, = [m for m, c in rows if c.get("pair", {}).get("arm") == "base"]
    assert len(events) == len({m["ec_key"] for m, _ in events}) == 4
    for m, cfg in events:
        assert m["pair"]["pair_id"] == base["pair"]["pair_id"]
        assert m["ec_key"] == id_of({"base": base["cell"], "environment": cfg["environment"]})
        if m["availability_scale"]:
            assert cfg["environment"]["launch"] == spec["environment"]["launch"]
    assert any("scaled availability p90" in warning for warning in summary["warnings"])


def test_robustness_and_hash_identity(tmp_path, params):
    spec = example_spec(params)
    path = tmp_path / "params.json"
    path.write_bytes(params.read_bytes())
    spec["environment"]["unavailable"]["params"] = str(path)
    spec["robustness"] = {"headline_cells": [{}], "alternatives": {"unavailable_scale": [0.5, 2],
                                                                  "availability": ["always"]}}
    opts = _opts(tmp_path)
    base, = P.expand_cells(spec, opts)
    variants = P.robustness_cells(spec, [base], opts)
    assert [c.environment.get("unavailable", {}).get("scale", 0) for c in variants] == [0, 0.5, 2]
    assert {c.ec_base_key for c in variants} == {base.ec_base_key}
    assert len({c.ec_key for c in [base, *variants]}) == 4
    path.write_bytes(path.read_bytes() + b"\n")
    changed, = P.expand_cells(spec, opts)
    assert base.key != changed.key
    assert id_of(base.sections(False)) != id_of(changed.sections(False))
    spec["search"]["_drop_opf_without_standby"] = True
    with pytest.raises(P.PlanError, match="_drop_opf_without_standby"):
        P.load_spec(write_spec(tmp_path, spec))


@pytest.mark.parametrize(("key", "value"), [
    ("rebalance", "other"), ("rebalance_probe_s", 0), ("rebalance_probe_s", float("inf")),
    ("rebalance_cooldown_s", -1), ("rebalance_budget_frac", 0), ("rebalance_budget_frac", 1.1),
    ("rebalance_drain_timeout_s", 0), ("od_fallback", 1),
])
def test_opf_axis_validation(key, value):
    with pytest.raises(P.PlanError, match=key):
        P._policy_tables({"aggregated": {"policy": "overprovision_fallback", key: value}}, ["aggregated"])


def test_opf_axes_cartesian_product():
    tables = P._policy_tables({"policy": ["drain", "overprovision_fallback"], "replace_at": ["kill", "notice"],
                               "rebalance": ["none", "spothedge"], "od_fallback": [True, False],
                               "aggregated": {}}, ["aggregated"])
    assert len(tables) == 10
    assert all("policy_params" not in t for t in tables if t["policy"] == "drain")
    assert {tuple(t["policy_params"].values()) for t in tables if "policy_params" in t} == {
        (flag, mode) for flag in (True, False) for mode in ("none", "spothedge")}


def test_availability_ledger(tmp_path):
    cfg = tomllib.loads((FIXTURES / "avail_run_v4.toml").read_text())
    (tmp_path / "run.toml").write_text(tomli_w.dumps(cfg))
    items = [{"k": 0, "cost": 1.3, "n_counted": 7, "n_slo": {"interactive": 5}}]
    (tmp_path / "summary.json").write_text(json.dumps({
        "event_stream": {"sha256": "seed-stream-digest"},
        "fleet_mix": {
            "prefill": {"realized_spot_share": 0.4, "deficit_s": 6, "od_fallback_instance_s": 12,
                        "rebalance": {"committed": 2}},
            "decode": {"realized_spot_share": None, "deficit_s": 9, "od_fallback_instance_s": 15},
        },
        "subwindows": {"subwindow_s": 21600, "items": items, "residual_cost": 0.0},
    }))
    row = row_for_run(tmp_path)
    assert row["availability_scale"] == 1.0
    assert row["availability_params_sha"] == cfg["environment"]["unavailable"]["params_sha256"]
    assert row["availability_trigger"] == "reference_loss"
    assert row["event_stream_sha256"] == "seed-stream-digest"
    assert row["realized_spot_share_prefill"] == 0.4
    assert row["realized_spot_share_decode"] is None
    assert row["deficit_s_decode"] == 9
    assert row["od_fallback_instance_s"] == 27
    assert row["rebalance_committed"] == 2
    assert json.loads(row["subwindows"]) == items
