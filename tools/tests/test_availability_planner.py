"""P2 planner contract and backwards compatibility."""
import hashlib
import json
import tomllib

import pytest
import tomli_w

from analysis.ledger import REBALANCE_COUNTERS, availability_columns, row_for_run
from tools.planner.ids import id_of
from tools.planner.plan.candidates import _policy_tables
from tools.planner.runner import ENV_ID_SECTIONS
from tools.tests.test_planner import EXAMPLE, P, ROOT, _opts, _plan_cfgs

FIXTURES = ROOT / "tools/tests/fixtures"
PARAMS = "spotlab/tests/fixtures/availability/params_v3.json"
# Scales {0.5, 1, 2} x p90 7200 s against h_rec_s = 3600 s: 0.5 (3600) is not below the horizon.
WARN_P90 = sorted(["h_rec_s 3600 < scaled availability p90 7200", "h_rec_s 3600 < scaled availability p90 14400"])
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
    # Legacy (no-availability) fixtures: strip this checkout's prefix.
    if params is not None:
        text = text.replace(str(params), PARAMS)
    return text.replace(str(ROOT) + "/", "").encode()


def normalize_v4(text, params):
    # availability.md §4.0: the absolute repo root becomes `<REPO>`; nothing else is normalized.
    # (Only a staged copy of the params file, used until P1 lands the canonical one, is mapped to it first.)
    text = text.replace(str(params), f"{ROOT}/{PARAMS}")
    return text.replace(str(ROOT), "<REPO>").encode()


def fixture_spec(params):
    """The committed minimal spec (§4.0), with its params path pointing at the staged copy if needed."""
    spec = P.load_spec(FIXTURES / "avail_spec_v4.toml")
    assert spec["environment"]["unavailable"]["params"] == PARAMS
    return spec


def test_complete_run_config_fixture(tmp_path, params):
    spec = fixture_spec(params)
    assert spec["outputs"]["policy_notes"] is True
    opts = _opts(tmp_path / "plan")
    opts.data_root = params.parents[4]
    P.plan(FIXTURES / "avail_spec_v4.toml", opts)
    line, cfg = next((line, cfg) for line, cfg in _plan_cfgs(opts.out)
                     if cfg["mode"] == "long_horizon" and cfg["rep"] == 0)
    assert cfg["environment"]["unavailable"]["params"] == str(params)
    assert cfg["environment"]["unavailable"]["params_sha256"] == hashlib.sha256(params.read_bytes()).hexdigest()
    assert cfg["candidate"]["replace_at"] == "notice"
    assert cfg["policy"]["name"] == "overprovision_fallback"
    assert cfg["outputs"]["policy_notes"] is True
    assert normalize_v4((opts.out / line["toml"]).read_text(), params) == (FIXTURES / "avail_run_v4.toml").read_bytes()


def test_outputs_validation(tmp_path, params):
    spec = example_spec(params)
    spec["outputs"]["policy_notes"] = "verbose"
    opts = _opts(tmp_path / "plan")
    with pytest.raises(P.PlanError, match="policy_notes must be a boolean"):
        P.plan(write_spec(tmp_path, spec), opts)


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
    warnings = [w for w in summary["warnings"] if "scaled availability p90" in w]
    assert sorted(w.split(": ", 1)[1] for w in warnings) == WARN_P90


def test_params_path_enters_key_only_as_recorded_path(tmp_path, params):
    spec = example_spec(params)
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_bytes(params.read_bytes())
    b.write_bytes(params.read_bytes())
    opts = _opts(tmp_path)
    keys = []
    for path in (a, b):
        spec["environment"]["unavailable"]["params"] = str(path)
        cell, = P.expand_cells(spec, opts)
        env = cell.sections(False)["environment"]
        assert env["unavailable"]["params_sha256"] == hashlib.sha256(params.read_bytes()).hexdigest()
        keys.append((cell.key, env))
    # Same bytes at two paths: the recorded path is the only difference in the identity sections.
    assert keys[0][0] != keys[1][0]
    assert id_of(keys[0][1]) != id_of(keys[1][1])
    swapped = json.loads(json.dumps(keys[1][1]))
    swapped["unavailable"]["params"] = str(a)
    assert id_of(swapped) == id_of(keys[0][1])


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
        _policy_tables({"aggregated": {"policy": "overprovision_fallback", key: value}}, ["aggregated"])


def test_opf_axes_cartesian_product():
    tables = _policy_tables({"policy": ["drain", "overprovision_fallback"], "replace_at": ["kill", "notice"],
                               "rebalance": ["none", "spothedge"], "od_fallback": [True, False],
                               "aggregated": {}}, ["aggregated"])
    assert len(tables) == 10
    assert all("policy_params" not in t for t in tables if t["policy"] == "drain")
    assert {tuple(t["policy_params"].values()) for t in tables if "policy_params" in t} == {
        (flag, mode) for flag in (True, False) for mode in ("none", "spothedge")}


def test_availability_ledger(tmp_path, params):
    cfg = tomllib.loads((FIXTURES / "avail_run_v4.toml").read_text().replace("<REPO>", str(ROOT)))
    cfg["environment"]["unavailable"]["params"] = str(params)
    cfg["environment"]["unavailable"]["params_sha256"] = hashlib.sha256(params.read_bytes()).hexdigest()
    (tmp_path / "run.toml").write_text(tomli_w.dumps(cfg))
    items = [{"k": 0, "cost": 1.3, "n_counted": 7, "n_slo": {"interactive": 5}}]
    (tmp_path / "summary.json").write_text(json.dumps({
        "event_stream": {"sha256": "seed-stream-digest"},
        "fleet_mix": {
            "prefill": {"realized_spot_share": 0.4, "deficit_s": 6, "od_fallback_instance_s": 12,
                        "rebalance": {"committed": 2, "committed_od_terminated": 1, "drain_interrupted": 3,
                                      "adopted_as_recovery": 4, "probe_deferred_deficit": 5,
                                      "probe_deferred_budget": 6}},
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
    assert [row[f"rebalance_{k}"] for k in REBALANCE_COUNTERS] == [0, 2, 1, 0, 0, 0, 3, 4, 5, 6]
    assert json.loads(row["subwindow_n_counted"]) == [7]
    assert json.loads(row["subwindow_n_slo"]) == [{"interactive": 5}]
    assert json.loads(row["subwindows"]) == items


def test_ledger_trigger_default_and_legacy_scale(tmp_path, params):
    cfg = {"environment": {"unavailable": {"params": str(params), "params_sha256": "x"}}}
    assert availability_columns({}, cfg)["availability_trigger"] == "reference_loss"  # params defaults.trigger
    assert availability_columns({}, {"environment": {"unavailable": {**cfg["environment"]["unavailable"],
                                                                      "trigger": "shock"}}})["availability_trigger"] == "shock"
    legacy = availability_columns({}, {"outputs": {"fleet_mix": True}})
    assert legacy == {"availability_scale": None, "availability_params_sha": None, "availability_trigger": None}
