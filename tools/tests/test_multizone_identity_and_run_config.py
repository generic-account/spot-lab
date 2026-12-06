"""Focused C1 multizone identity, run_config promotion, calib_key, matched_fleet_key and remap tests."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import tomllib
from pathlib import Path

import pytest
import tomli_w

from tools.planner.ids import calib_key, content_id, id_of, input_locations, matched_fleet_key, snapshot_inputs
from tools.planner.plan.common import Options, PlanError
from tools.planner.plan.run_config import (
    PlannedRun,
    load_verified_fit,
    needs_run_v3,
    normalized_placement,
    refstats_key,
)
from tools.planner.plan.stages import resolve_run_identities

ROOT = Path(__file__).resolve().parents[2]
A0_PATH = ROOT / "tools/tests/fixtures/multizone_run_v3.toml"
FIT_V2 = "spotlab-core/tests/fixtures/env/fit_us-east-2a.json"
FIT_V3 = "spotlab/tests/fixtures/env/fit_v3_wipe.json"


@pytest.fixture(scope="module")
def binary():
    path = Path(os.environ.get("SPOTLAB_RUN", ROOT / "bin/spotlab-run")).resolve()
    if not path.is_file():
        pytest.skip("spotlab-run has not been built")
    return path


def _base_v2_cfg() -> dict:
    return {
        "schema": "run.v2",
        "experiment": "mz-test",
        "mode": "long_horizon",
        "rep": 0,
        "split": "selection",
        "seed_base": 1,
        "provider": "providers/aws.toml",
        "zone": "us-east-1a",
        "pool_universe": ["p5.48xlarge|us-east-1a|spot"],
        "candidate": {
            "policy": "drain",
            "aggregated": {
                "instance_type": "p5.48xlarge",
                "tp": 8,
                "replicas": 3,
                "spot_fraction": 1.0,
            },
        },
        "network": {},
        "environment": {
            "process": {"name": "regime_compound_k2", "fit": FIT_V2},
            "victim": "fraction",
            "availability": "windowed",
            "discount": 0.6,
        },
    }


def test_run_config_promotion_triggers():
    base = _base_v2_cfg()
    assert not needs_run_v3(base, ROOT)

    # Normalized single-zone placement stays run.v2.
    norm = copy.deepcopy(base)
    norm["placement"] = {"zones": ["us-east-1a"], "launch": "same_zone", "assign": "round_robin"}
    assert normalized_placement(norm) is None
    assert not needs_run_v3(norm, ROOT)

    # Zero rho_region without per_region/regions does not promote on its own.
    rr0 = copy.deepcopy(base)
    rr0["environment"]["rho_region"] = {"frac_of_max": 0.0}
    assert not needs_run_v3(rr0, ROOT)

    triggers = [
        ("non_norm_placement_multi", lambda c: c.update(placement={"zones": ["us-east-1a", "us-east-1b"]})),
        ("non_norm_placement_other_zone", lambda c: c.update(placement={"zones": ["us-east-1b"]})),
        ("az_map", lambda c: c["environment"].update(az_map={"us-east-1a": "use1-az4"})),
        ("regions", lambda c: c["environment"].update(regions={"us-east-1a": "us-east-1"})),
        ("region_coupling", lambda c: c["environment"].update(region_coupling="regional")),
        ("region_coupling_reuse_az", lambda c: c["environment"].update(region_coupling_reuse_az={"us-east-1": "us-east-1a"})),
        ("rho_frac_zero", lambda c: c["environment"].update(rho={"frac_of_max": 0.0})),
        ("rho_frac_pos", lambda c: c["environment"].update(rho={"frac_of_max": 0.25})),
        ("rho_region_nonzero", lambda c: c["environment"].update(rho_region={"frac_of_max": 0.5})),
        ("per_region", lambda c: c["environment"].update(regime_chain="per_region")),
        ("regional_outage", lambda c: c["environment"].update(regional_outage={"params": "spotlab/tests/fixtures/env/regional_v1.json", "scale": 1.0})),
        ("sev_wipe", lambda c: c["environment"].update(shape={"sev_wipe": {"C": 0.0, "T": 0.2}})),
        ("fit_v3", lambda c: c["environment"]["process"].update(fit=FIT_V3)),
        ("inter_zone", lambda c: c["network"].update(inter_zone={"weight_store": "per_region"})),
    ]
    for name, mutate in triggers:
        cfg = copy.deepcopy(base)
        mutate(cfg)
        assert needs_run_v3(cfg, ROOT), f"expected run.v3 promotion for {name}"


def test_promote_schema_drops_normalized_placement_for_run_v2():
    from tools.planner.plan.run_config import promote_schema

    base = _base_v2_cfg()
    norm = copy.deepcopy(base)
    norm["placement"] = {"zones": ["us-east-1a"], "launch": "same_zone", "assign": "round_robin"}
    assert promote_schema(norm, ROOT) is False
    assert norm["schema"] == "run.v2" and "placement" not in norm
    # Identical to the config that never had a placement block (single-zone ids unchanged).
    assert id_of(norm) == id_of(base)

    multi = copy.deepcopy(base)
    multi["placement"] = {"zones": ["us-east-1a", "us-east-1b"]}
    assert promote_schema(multi, ROOT) is True
    assert multi["schema"] == "run.v3" and multi["placement"]["zones"] == ["us-east-1a", "us-east-1b"]


def test_run_v2_placement_parity_with_rust(binary, tmp_path):
    """Rust refuses any [placement] on run.v2; the planner never emits one (promote_schema)."""
    from tools.planner.plan.run_config import promote_schema

    cfg = tomllib.loads((ROOT / "spotlab/tests/golden/fixtures/drain.toml").read_text())
    cfg["placement"] = {"zones": [cfg["zone"]]}
    raw = tmp_path / "raw.toml"
    raw.write_text(tomli_w.dumps(cfg))
    rust = subprocess.run([str(binary), "identity", str(raw)], cwd=ROOT, capture_output=True, text=True)
    assert rust.returncode != 0 and "require run.v3" in (rust.stdout + rust.stderr)
    assert promote_schema(cfg, ROOT) is False and "placement" not in cfg
    emitted = tmp_path / "emitted.toml"
    emitted.write_text(tomli_w.dumps(cfg))
    subprocess.run([str(binary), "identity", str(emitted)], cwd=ROOT, check=True, capture_output=True)


def test_load_verified_fit_matches_rust_reader(tmp_path):
    v2 = json.loads((ROOT / FIT_V2).read_text())

    def write(name, doc):
        path = tmp_path / name
        path.write_text(json.dumps(doc))
        return str(path)

    no_h = {k: v for k, v in v2.items() if k != "h_estimate_per_instance_day"}
    with pytest.raises(PlanError, match="h_estimate_per_instance_day"):
        load_verified_fit(write("no_h.json", no_h))
    with pytest.raises(PlanError, match="h_estimate_per_instance_day"):
        load_verified_fit(write("null_h.json", dict(v2, h_estimate_per_instance_day=None)))
    for mutate, match in [
        (lambda p: p.update(pi_T=1.5), "pi_T"),
        (lambda p: p.update(kappa=0.0), "kappa"),
        (lambda p: p.pop("tau_T_s"), "tau_T_s"),
        (lambda p: p["severity"]["C"].update(mean=0.001), "severity.C.mean"),
        (lambda p: p["severity"]["T"].update(conc=-1.0), "severity.T.conc"),
        (lambda p: p.pop("severity"), "severity"),
    ]:
        doc = copy.deepcopy(v2)
        mutate(doc["params"])
        with pytest.raises(PlanError, match=match):
            load_verified_fit(write("bad.json", doc))


def test_missing_relative_fit_is_an_error_not_run_v2(tmp_path):
    cfg = _base_v2_cfg()
    cfg["environment"]["process"]["fit"] = "data/env/does_not_exist.json"
    with pytest.raises(PlanError, match="not found"):
        needs_run_v3(cfg, ROOT, data_root=tmp_path)
    with pytest.raises(PlanError, match="not found"):
        load_verified_fit("data/env/does_not_exist.json", ROOT, data_root=tmp_path)


def test_load_verified_fit_contract_and_digest(tmp_path):
    v2 = load_verified_fit(FIT_V2, ROOT)
    assert v2["schema"] == "env.fit.v2"
    v3 = load_verified_fit(FIT_V3, ROOT)
    assert v3["schema"] == "env.fit.v3"
    assert v3["params"]["sev_wipe"] == {"C": 0.0, "T": 0.2}

    # Verified InputRef passes; tampered digest fails.
    sha = content_id(ROOT / FIT_V3, "file")
    assert load_verified_fit({"path": FIT_V3, "sha256": sha}, ROOT)["schema"] == "env.fit.v3"
    with pytest.raises(PlanError, match="input_digest_mismatch"):
        load_verified_fit({"path": FIT_V3, "sha256": "0" * 64}, ROOT)

    # Mismatched schema/model combinations are refused.
    bad1 = tmp_path / "bad1.json"
    bad1.write_text(json.dumps(dict(v3, model="regime_compound_k2")))
    with pytest.raises(PlanError, match="regime_compound_k2_wipe"):
        load_verified_fit(str(bad1))

    bad2 = tmp_path / "bad2.json"
    bad2.write_text(json.dumps(dict(v2, model="regime_compound_k2_wipe")))
    with pytest.raises(PlanError, match="regime_compound_k2"):
        load_verified_fit(str(bad2))

    bad3 = tmp_path / "bad3.json"
    doc = copy.deepcopy(v3)
    doc["params"]["sev_wipe"]["T"] = 1.2
    bad3.write_text(json.dumps(doc))
    with pytest.raises(PlanError, match="sev_wipe"):
        load_verified_fit(str(bad3))


def test_refstats_key_extends_without_changing_single_zone():
    cfg = _base_v2_cfg()
    k_base = refstats_key(cfg, 86400.0, 200.0)

    # Normalized single-zone placement preserves key exactly.
    cfg_norm = copy.deepcopy(cfg)
    cfg_norm["placement"] = {"zones": ["us-east-1a"], "launch": "same_zone", "assign": "round_robin"}
    assert refstats_key(cfg_norm, 86400.0, 200.0) == k_base

    # Multi-zone placement, r_env, and observer each change the key.
    cfg_mz = copy.deepcopy(cfg)
    cfg_mz["placement"] = {"zones": ["us-east-1a", "us-east-1b", "us-east-1c"]}
    k_mz = refstats_key(cfg_mz, 86400.0, 200.0)
    assert k_mz != k_base
    assert refstats_key(cfg_mz, 86400.0, 200.0, r_env={"h_M": 10.0}) != k_mz
    assert refstats_key(cfg_mz, 86400.0, 200.0, observer={"kind": "aws2_collector"}) != k_mz


def test_input_locations_includes_regional_outage():
    cfg = tomllib.loads(A0_PATH.read_text())
    locs = input_locations(cfg)
    assert locs["environment.regional_outage.params"] == ("spotlab/tests/fixtures/env/regional_v1.json", "file")
    assert locs["environment.regional_outage.calib"] == ("spotlab/tests/fixtures/env/regional_calib_v1.json", "file")

    cfg_none = copy.deepcopy(cfg)
    cfg_none["environment"]["regional_outage"]["calib"] = "none"
    locs_none = input_locations(cfg_none)
    assert "environment.regional_outage.params" in locs_none
    assert "environment.regional_outage.calib" not in locs_none


def test_ident_calib_key_and_stages_remap_by_placement(binary, tmp_path):
    base = tomllib.loads(A0_PATH.read_text())
    # Two rotated single-AZ reps with discount pricing and a sibling that rotates identically.
    runs = {}
    for rep, az in [(0, "us-east-1a"), (1, "us-east-1b")]:
        rep_cfg = copy.deepcopy(base)
        rep_cfg["rep"] = rep
        rep_cfg["pricing"] = {"model": "discount"}
        rep_cfg["placement"] = {"zones": [az], "launch": "same_zone", "assign": "round_robin"}
        sib_cfg = copy.deepcopy(rep_cfg)
        sib_cfg["candidate"]["aggregated"]["spot_fraction"] = 0.0
        runs[f"rep-{rep}"] = PlannedRun(
            f"rep-{rep}",
            "planned",
            "",
            rep_cfg,
            {
                "candidate_key": "prov-rep",
                "preset": "single",
                "ff_siblings": [{"candidate_key": "prov-sib", "table": {}}],
            },
        )
        runs[f"sib-{rep}"] = PlannedRun(
            f"sib-{rep}",
            "planned",
            "",
            sib_cfg,
            {"candidate_key": "prov-sib", "preset": "single"},
        )

    opts = Options(ROOT, ROOT, tmp_path / "plan", spotlab_bin=binary)
    resolve_run_identities(runs, opts)
    by_rep = {
        (r.config["rep"], r.config["candidate"]["aggregated"]["spot_fraction"]): r
        for r in runs.values()
    }
    r0, s0 = by_rep[(0, 1.0)], by_rep[(0, 0.0)]
    r1, s1 = by_rep[(1, 1.0)], by_rep[(1, 0.0)]
    # Each rotated rep's ff_sibling maps to its OWN physical placement's candidate_id.
    assert r0.meta["ff_siblings"][0]["candidate_key"] == s0.meta["candidate_key"]
    assert r1.meta["ff_siblings"][0]["candidate_key"] == s1.meta["candidate_key"]
    assert s0.meta["candidate_key"] != s1.meta["candidate_key"]
    # Rotated singles share matched_fleet_key!
    assert r0.meta["matched_fleet_key"] == r1.meta["matched_fleet_key"]
    assert s0.meta["matched_fleet_key"] == s1.meta["matched_fleet_key"]
    assert r0.meta["matched_fleet_key"] != s0.meta["matched_fleet_key"]

    # Cross-check calib_key invariance via CLI on regional vs independent_az + reuse_az.
    indep = copy.deepcopy(base)
    indep["environment"]["region_coupling"] = "independent_az"
    indep["environment"]["region_coupling_reuse_az"] = {"us-east-1": "us-east-1a"}
    indep_path = tmp_path / "indep.toml"
    indep_path.write_text(tomli_w.dumps(indep))
    out_reg = json.loads(subprocess.check_output([str(binary), "identity", str(A0_PATH)], cwd=ROOT, text=True))
    out_ind = json.loads(subprocess.check_output([str(binary), "identity", str(indep_path)], cwd=ROOT, text=True))
    assert out_reg["calib_key"] == out_ind["calib_key"] == calib_key(out_reg["r"]) == calib_key(out_ind["r"])
    assert out_reg["env_id"] != out_ind["env_id"]
    assert snapshot_inputs(base, ROOT, {}) == out_reg["inputs"]
