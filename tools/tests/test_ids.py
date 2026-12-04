"""Exact Python/Rust identity parity (`tools.planner.ids` vs `spotlab::driver::build::manifest`).

Covers:
1. Property-style tests of `_fmt_float` / `canonical_json` over edge-case and pseudo-random IEEE-754
   floats against Rust `serde_json` 1.0.151 (`zmij` 1.0.23) formatting rules:
   - fixed decimal for `dec_exp` in `[-5, 15]` (`1e-5 <= |x| < 1e16`), keeping `.0` for integers
     and preserving `-0.0`;
   - scientific notation outside `[-5, 15]` with explicit `+`/`-`, no exponent zero-padding, and no
     `.0` on single-digit significands (e.g. `1e+16`, `9.9e-6`, `5e-324`);
   - NaN / +inf / -inf -> `"null"` (matching `serde_json::json!(f)` -> `Value::Null`).
2. Regression vectors computed directly by Rust's `manifest::{canonical_json, id_of, candidate_id}`
   (compiled with Cargo.lock's `serde_json 1.0.151`, `zmij 1.0.23`, `toml 0.8.23`, and
   `spotlab_core::keyhash`), covering:
   - float mismatch (1): SLO `b_s_per_input_token = 2e-5`, `1e16+`, `-0.0`, NaN/inf;
   - migration mismatch (2): planner `policy_params` vs run.v2 `[policy]` (alone, with `spec`, and
     P/D with a `2e-5` float inside `[policy]`);
   - unified single ID function (no `runner.rust_id_of`).
3. Backwards compatibility of `analysis.ledger.build` on old runs whose stored `planner_key` /
   `meta.candidate_key` predate this change and differ from Rust's `run_id` / `candidate_id`.
"""
from __future__ import annotations

import json
import math
import random
import re
import struct
import tomllib
from pathlib import Path

from tools.planner import plan as P
from tools.planner import runner as R
from tools.planner import sizing as SZ
from tools.planner.feasibility import RoleChoice
from tools.planner.ids import _fmt_float, canonical_json, id_of
from tools.planner.plan.candidates import _id_table


def _float_bits(x: float) -> int:
    return struct.unpack(">Q", struct.pack(">d", x))[0]


def _bits_to_float(b: int) -> float:
    return struct.unpack(">d", struct.pack(">Q", b))[0]


# ------------------------------------------------------------------------------ float formatting
def test_fmt_float_known_values_and_boundaries():
    exact = [
        (0.0, "0.0"),
        (-0.0, "-0.0"),
        (1.0, "1.0"),
        (-1.0, "-1.0"),
        (42.0, "42.0"),
        (3600.0, "3600.0"),
        (0.1 + 0.2, "0.30000000000000004"),
        (-(0.1 + 0.2), "-0.30000000000000004"),
        # [1e-5, 1e-4): fixed decimal in serde_json/zmij (was scientific in Python repr)
        (1e-5, "0.00001"),
        (-1e-5, "-0.00001"),
        (2e-5, "0.00002"),
        (-2e-5, "-0.00002"),
        (1.5e-5, "0.000015"),
        (9.999999999999999e-5, "0.00009999999999999999"),
        (1.2345678901234568e-5, "0.000012345678901234568"),
        # Boundary just below 1e-5 -> scientific without zero-padded exponent
        (9.999999999999999e-6, "9.999999999999999e-6"),
        (9.9e-6, "9.9e-6"),
        (1e-6, "1e-6"),
        (-1e-6, "-1e-6"),
        (1.5e-7, "1.5e-7"),
        (1e-9, "1e-9"),
        (1e-10, "1e-10"),
        # Boundary at 1e-4
        (1e-4, "0.0001"),
        # Boundary at 1e15..1e16: fixed up to < 1e16, explicit e+ at >= 1e16
        (999999999999999.0, "999999999999999.0"),
        (1e15, "1000000000000000.0"),
        (9999999999999998.0, "9999999999999998.0"),
        (1e16, "1e+16"),
        (-1e16, "-1e+16"),
        (1.5e16, "1.5e+16"),
        (-1.5e16, "-1.5e+16"),
        (1e100, "1e+100"),
        # Subnormals and extremes
        (5e-324, "5e-324"),
        (-5e-324, "-5e-324"),
        (2.2250738585072009e-308, "2.225073858507201e-308"),
        (1.7976931348623157e308, "1.7976931348623157e+308"),
        (-1.7976931348623157e308, "-1.7976931348623157e+308"),
        # Non-finite: serde_json::json!(f) -> Value::Null -> "null"
        (float("nan"), "null"),
        (-float("nan"), "null"),
        (float("inf"), "null"),
        (float("-inf"), "null"),
    ]
    for x, want in exact:
        assert _fmt_float(x) == want, f"_fmt_float({x!r}) = {_fmt_float(x)!r} != {want!r}"
        assert canonical_json(x) == want


def test_canonical_json_distinguishes_ints_and_floats():
    assert canonical_json(0) == "0" and canonical_json(0.0) == "0.0"
    assert canonical_json(1) == "1" and canonical_json(1.0) == "1.0"
    assert canonical_json(42) == "42" and canonical_json(42.0) == "42.0"
    assert canonical_json(True) == "true" and canonical_json(False) == "false"


_FIXED_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)\.[0-9]+$")
_SCI_RE = re.compile(r"^-?[1-9](?:\.[0-9]*[1-9])?e[+-][1-9][0-9]*$")


def test_fmt_float_properties_over_many_values():
    """Property-style check over boundary neighbors, powers of 10/2, subnormals, and 5,000 random
    IEEE-754 bit patterns: exact round-trip, zmij fixed/scientific split, and canonical syntax."""
    samples = [0.0, -0.0, float("nan"), float("inf"), float("-inf")]
    for exp in range(-324, 309, 7):
        for mult in (1.0, 1.5, 2.0, 9.999999999999998):
            try:
                v = float(f"{mult}e{exp}")
            except ValueError:
                continue
            if not math.isfinite(v):
                continue
            b = _float_bits(v)
            for delta in (-2, -1, 0, 1, 2):
                samples.append(_bits_to_float((b + delta) & 0xFFFFFFFFFFFFFFFF))
                samples.append(_bits_to_float(((1 << 63) | ((b + delta) & 0x7FFFFFFFFFFFFFFF))))
    # Dense sweep across [1e-6, 1e-3] and [1e15, 1e17] boundaries
    for exp in (-6, -5, -4, 15, 16):
        base = 10.0 ** exp
        for k in range(-20, 21):
            samples.append(_bits_to_float(_float_bits(base) + k))
            samples.append(-_bits_to_float(_float_bits(base) + k))
    rng = random.Random(20261203)
    for _ in range(5000):
        samples.append(_bits_to_float(rng.getrandbits(64)))

    for x in samples:
        s = _fmt_float(x)
        if not math.isfinite(x):
            assert s == "null"
            continue
        # Valid JSON number and bit-exact IEEE-754 round-trip (including -0.0 sign bit).
        parsed = json.loads(s)
        assert isinstance(parsed, float)
        assert _float_bits(parsed) == _float_bits(x), (x, s, parsed)
        if x == 0.0:
            assert s == ("-0.0" if math.copysign(1.0, x) < 0 else "0.0")
            continue
        ax = abs(x)
        if 1e-5 <= ax < 1e16:
            assert _FIXED_RE.match(s), f"expected fixed notation for {x!r}, got {s!r}"
            # No redundant trailing zeros except the single '.0' on integer values.
            if not s.endswith(".0"):
                assert not s.endswith("0"), f"trailing zero in {x!r} -> {s!r}"
        else:
            assert _SCI_RE.match(s), f"expected zmij scientific notation for {x!r}, got {s!r}"
            e = int(s.split("e")[1])
            assert e <= -6 or e >= 16, f"exponent {e} should be fixed for {x!r} -> {s!r}"


# ----------------------------------------------------------------- Rust manifest equality vectors
# All expected hashes below were computed directly by Rust's `spotlab::driver::build::manifest`
# (`canonical_json`, `id_of`, `candidate_id`) compiled with Cargo.lock's `serde_json 1.0.151`
# (`zmij 1.0.23`), `toml 0.8.23`, and `spotlab_core::keyhash`. The first three candidate_ids also
# appear in `spotlab/src/driver/build/manifest.rs::tests` and `tools/tests/test_planner.py`.

def _env_table(cfg: dict) -> dict:
    return {k: cfg.get(k, {}) for k in R.ENV_ID_SECTIONS}


def _rc(role: str, tbl: dict, spec: str = "off") -> RoleChoice:
    return RoleChoice(role, tbl["instance_type"], int(tbl["tp"]), int(tbl.get("ep", 1)),
                      int(tbl.get("pp", 1)), int(tbl["replicas"]), float(tbl["spot_fraction"]),
                      int(tbl.get("standby", 0)), False, spec=spec)


def test_python_ids_equal_rust_manifest_vectors():
    """Regression test for mismatches (1) and (2): Python `id_of` and `_id_table` reproduce
    Rust's `run_id`, `env_id`, and `candidate_id` across floats in [1e-5, 1e-4), 1e16+, -0.0,
    NaN/inf, `[policy]` migration parameters, and `[roles.*.spec]`."""
    # (A) Existing manifest.rs test vectors (plain and spec).
    plain_toml = """
[candidate]
policy = "drain"
[candidate.aggregated]
instance_type = "p5.48xlarge"
tp = 1
replicas = 8
spot_fraction = 1.0
"""
    plain = tomllib.loads(plain_toml)
    assert id_of(plain) == "3f468a6b8bb0d868"
    assert id_of(_env_table(plain)) == "0764f8eb30c239b3"
    assert id_of(_id_table(plain["candidate"], {"aggregated": _rc("aggregated", plain["candidate"]["aggregated"])})) == "895cd94d0623725c"

    spec_toml = plain_toml + """
[roles.aggregated.spec]
method = "eagle3"
nextn = 3
acceptance = [0.8, 0.5, 0.3]
draft_checkpoint = "x"
"""
    spec_cfg = tomllib.loads(spec_toml)
    assert id_of(spec_cfg) == "0454a3e0b8a4a7b9"
    assert id_of(_id_table(spec_cfg["candidate"],
                             {"aggregated": _rc("aggregated", spec_cfg["candidate"]["aggregated"], spec="eagle3-3")})) == "4b21406856afd1c5"

    # (B) Mismatch (1): config with SLO b_s_per_input_token = 2e-5 (used in every SLO config).
    slo_toml = """
schema = "run.v2"
mode = "failure_free"
rep = 0
provider = "/p/aws.toml"
[environment]
discount = 0.6
[environment.process]
name = "none"
[lifecycle]
boot_s = 120.0
[network]
deser_gbps = 40.0
[[slo]]
name = "interactive"
a_s = 1.0
b_s_per_input_token = 2e-5
tpot_s = 0.05
[candidate]
policy = "drain"
[candidate.aggregated]
instance_type = "p5.48xlarge"
tp = 2
ep = 1
replicas = 8
spot_fraction = 1.0
standby = 0
"""
    slo_cfg = tomllib.loads(slo_toml)
    assert id_of(slo_cfg) == "51272a0e55ecc8a8"
    assert id_of(_env_table(slo_cfg)) == "23d10b3ec8d0ea70"
    assert id_of(_id_table(slo_cfg["candidate"],
                             {"aggregated": _rc("aggregated", slo_cfg["candidate"]["aggregated"])})) == "c49374671a99b1f8"

    # (C) Mismatches (1) and (2) together: migration candidate with [policy] table and 2e-5 SLO.
    mig_toml = """
schema = "run.v2"
mode = "long_horizon"
rep = 0
provider = "/p/aws.toml"
[environment]
discount = 0.6
h_per_instance_day = 10.0
[environment.process]
name = "poisson"
[lifecycle]
boot_s = 120.0
[network]
deser_gbps = 40.0
[[slo]]
name = "interactive"
a_s = 1.0
b_s_per_input_token = 2e-5
[candidate]
policy = "migrate_all"
replace_at = "notice"
[candidate.aggregated]
instance_type = "p5.48xlarge"
tp = 2
ep = 1
replicas = 8
spot_fraction = 1.0
standby = 0
[policy]
name = "migrate_all"
max_concurrent_migrations_per_source = 1
migration_mode = "two_phase"
p_finish = 0.5
"""
    mig_cfg = tomllib.loads(mig_toml)
    assert id_of(mig_cfg) == "c115a29bcbc1c295"
    assert id_of(_env_table(mig_cfg)) == "1cb7e69ba4222651"
    # Planner candidate table carries `policy_params` (without `name`); `_id_table` maps it to Rust's
    # `{"candidate": ..., "policy": {..., "name": policy}}`.
    planner_mig_table = dict(mig_cfg["candidate"], policy_params={
        "max_concurrent_migrations_per_source": 1,
        "migration_mode": "two_phase",
        "p_finish": 0.5,
    })
    assert id_of(_id_table(planner_mig_table,
                             {"aggregated": _rc("aggregated", mig_cfg["candidate"]["aggregated"])})) == "f6cade31575e7417"

    # (D) Migration candidate WITH BOTH [policy] AND [roles.aggregated.spec].
    mig_spec_toml = """
schema = "run.v2"
mode = "long_horizon"
rep = 1
provider = "/p/aws.toml"
[environment]
discount = 0.6
[lifecycle]
boot_s = 120.0
[network]
deser_gbps = 40.0
[candidate]
policy = "migrate_all"
[candidate.aggregated]
instance_type = "p5.48xlarge"
tp = 1
replicas = 8
spot_fraction = 1.0
[policy]
name = "migrate_all"
max_concurrent_migrations_per_source = "inf"
migration_mode = "stop_and_copy"
safety_s = 5.0
[roles.aggregated.spec]
method = "eagle3"
nextn = 3
acceptance = [0.8, 0.5, 0.3]
"""
    ms_cfg = tomllib.loads(mig_spec_toml)
    assert id_of(ms_cfg) == "7f2a156149e81901"
    assert id_of(_env_table(ms_cfg)) == "469ef8fad5249a19"
    planner_ms_table = dict(ms_cfg["candidate"], policy_params={
        "max_concurrent_migrations_per_source": "inf",
        "migration_mode": "stop_and_copy",
        "safety_s": 5.0,
    })
    assert id_of(_id_table(planner_ms_table,
                             {"aggregated": _rc("aggregated", ms_cfg["candidate"]["aggregated"], spec="eagle3-3")})) == "0a545b62d95a9498"

    # (E) Migration candidate WITHOUT migration axes (no policy_params -> no [policy] table).
    mig_bare_toml = """
[candidate]
policy = "migrate_all"
[candidate.aggregated]
instance_type = "p5.48xlarge"
tp = 2
ep = 1
replicas = 8
spot_fraction = 1.0
standby = 0
"""
    mig_bare = tomllib.loads(mig_bare_toml)
    assert id_of(mig_bare) == "1066e3474992ed0d"
    assert id_of(_id_table(mig_bare["candidate"],
                             {"aggregated": _rc("aggregated", mig_bare["candidate"]["aggregated"])})) == "f7e537c612170c2f"

    # (F) P/D migration candidate with a 2e-5 float inside [policy].
    pd_mig_toml = """
schema = "run.v2"
mode = "long_horizon"
rep = 0
provider = "/p/aws.toml"
[environment]
discount = 0.6
[lifecycle]
boot_s = 120.0
[network]
deser_gbps = 40.0
[candidate]
policy = "migrate_all"
pd_ratio = "1:2"
[candidate.prefill]
instance_type = "p5.48xlarge"
tp = 2
ep = 1
replicas = 4
spot_fraction = 1.0
standby = 0
[candidate.decode]
instance_type = "p5.48xlarge"
tp = 4
ep = 1
replicas = 8
spot_fraction = 1.0
standby = 0
[policy]
name = "migrate_all"
migration_mode = "two_phase"
migration_setup_s = 2e-5
"""
    pd_cfg = tomllib.loads(pd_mig_toml)
    assert id_of(pd_cfg) == "19fa4b84bdcf542f"
    planner_pd_table = dict(pd_cfg["candidate"], policy_params={
        "migration_mode": "two_phase",
        "migration_setup_s": 2e-5,
    })
    pd_roles = {
        "prefill": _rc("prefill", pd_cfg["candidate"]["prefill"]),
        "decode": _rc("decode", pd_cfg["candidate"]["decode"]),
    }
    assert id_of(_id_table(planner_pd_table, pd_roles)) == "3790a3c46047b6b9"

    # (G) Float torture TOML (0, -0.0, 1e-5..1e-4, 1e15, 1e16, 1.5e16, 0.1+0.2, int vs float, NaN/inf).
    torture_toml = """
z_pos = 0.0
z_neg = -0.0
small_5 = 2e-5
edge_5 = 1e-5
edge_6 = 9.999999999999999e-6
edge_4 = 1e-4
big_15 = 1e15
big_16 = 1e16
big_16_frac = 1.5e16
sum_03 = 0.30000000000000004
int_val = 42
int_as_float = 42.0
nan_val = nan
inf_val = inf
ninf_val = -inf
"""
    torture = tomllib.loads(torture_toml)
    assert canonical_json(torture) == (
        '{"big_15":1000000000000000.0,"big_16":1e+16,"big_16_frac":1.5e+16,"edge_4":0.0001,'
        '"edge_5":0.00001,"edge_6":9.999999999999999e-6,"inf_val":null,"int_as_float":42.0,'
        '"int_val":42,"nan_val":null,"ninf_val":null,"small_5":0.00002,'
        '"sum_03":0.30000000000000004,"z_neg":-0.0,"z_pos":0.0}'
    )
    assert id_of(torture) == "1f76fd2f349da163"


def test_single_id_function_no_runner_workaround():
    assert not hasattr(R, "rust_id_of")
    assert not hasattr(R, "_rust_float")
    assert not hasattr(R, "_rust_canonical")


def test_sizing_representative_uses_rust_candidate_id(tmp_path: Path):
    """Sizing probes use `_id_table` too, so a migration representative's candidate_key equals
    the main plan's candidate_key and Rust's candidate_id."""
    root = Path(__file__).resolve().parents[2]
    p = tmp_path / "v3_mig.toml"
    p.write_text("""schema = "experiment.v3"
name = "mig-size-id-test"
model = "llama-3.1-8b"
provider = "providers/aws.toml"

[workload]
file = "experiments/examples/data/mooncake-conversation-slice120.c131072.jsonl"
form = "request"
composition = { op = "replay" }

[timing]
backend = "vllm"
backend_version = "0.32.0"
precision = "bf16"
kv_block_size = 16
silicon_frac_min = 0.0

[windows]
t_warm_s = 0.0
t_end_s = 60.0

[[slo]]
name = "interactive"
a_s = 1.0
b_s_per_input_token = 2e-5
tpot_s = 0.05

[runs]
modes = ["failure_free"]
n_selection = 1
n_heldout = 0
seed_base = 1

[search]
policy = ["migrate_all"]
migration_mode = ["two_phase"]
p_finish = [0.5]

[search.aggregated]
instance_types = ["p5.48xlarge"]
tp = [1]
spot_fraction = [1.0]
max_instances = 4
[search.aggregated.fleet]
mode = "headroom"
headroom = ["+0"]
""")
    o = P.Options(root=root, data_root=root, out=tmp_path / "o", coverage=[])
    sp = P.load_spec(p, root)
    ctx = P.build_context(sp, o)
    shapes, _ = P.shape_table(sp, ctx)
    unit = SZ.sizing_units(sp, shapes)[0]
    cand = SZ.representative(sp, ctx, unit, 2)
    assert cand.key == id_of(_id_table(cand.table, cand.roles))
    # Must match the Rust candidate_id formula on the run.v2 config written for the probe,
    # and equal the main-plan candidate_key for the same size.
    cell = P.expand_cells(dict(sp, environment={}), o)[0]
    cfg = P.run_config(sp, cand, cell, "failure_free", 0, [], o, 60.0)
    assert cand.key == id_of({"candidate": cfg["candidate"], "policy": cfg["policy"]})
    sizing_doc = {"units": {unit.key: {"status": "ok", "n_min": {"interactive": 2}}}}
    cands = P.enumerate_candidates(sp, ctx, shapes=shapes, sizing=sizing_doc)
    assert len(cands) == 1 and cands[0].key == cand.key


# ------------------------------------------------------------------ old-ledger compatibility
def test_analysis_loads_old_ledger_with_legacy_mismatched_keys(tmp_path: Path):
    """Old runs in data/runs have pre-fix planner_key != run_id (from 2e-5 floats) and
    meta.candidate_key != candidate_id (from migration policy_params). `analysis.ledger.build`
    must join on the stored keys in plan.jsonl / index.jsonl without recomputing them."""
    from analysis import ledger as L

    plan_dir = tmp_path / "plan"
    runs_dir = tmp_path / "runs"
    plan_dir.mkdir()
    legacy_pk = "aaaa1111bbbb2222"
    rust_run_id = "c115a29bcbc1c295"
    legacy_ck = "cccc3333dddd4444"
    rust_cid = "f6cade31575e7417"

    run_dir = runs_dir / rust_run_id
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(json.dumps({
        "schema": "run.v2",
        "run_id": rust_run_id,
        "experiment": "legacy_exp",
        "candidate_id": rust_cid,
        "env_id": "1cb7e69ba4222651",
        "mode": "long_horizon",
        "rep": 0,
        "split": "selection",
        "status": "ok",
        "seeds": {"run": 1},
    }))
    (run_dir / "summary.json").write_text(json.dumps({
        "schema": "summary.v1",
        "window": [0.0, 3600.0],
        "bill": {"total": 10.0, "transfer": 0.0},
        "n_counted": 100,
        "slo": {"interactive": {"n_slo": 98, "n_slo_turns": 98, "q": 0.98}},
        "hist": {},
        "daily": [],
        "per_pool": {},
        "secondary": {},
        "event": None,
    }))
    (run_dir / "run.toml").write_text(
        'schema = "run.v2"\nmode = "long_horizon"\nrep = 0\nprovider = "/p/aws.toml"\n'
        '[[slo]]\nname = "interactive"\na_s = 1.0\nb_s_per_input_token = 2e-5\n'
        '[candidate]\npolicy = "migrate_all"\nreplace_at = "notice"\n'
        '[candidate.aggregated]\ninstance_type = "p5.48xlarge"\ntp = 2\nep = 1\nreplicas = 8\n'
        'spot_fraction = 1.0\nstandby = 0\n'
        '[policy]\nname = "migrate_all"\nmax_concurrent_migrations_per_source = 1\n'
        'migration_mode = "two_phase"\np_finish = 0.5\n'
    )
    meta = {
        "experiment": "legacy_exp",
        "mode": "long_horizon",
        "rep": 0,
        "split": "selection",
        "candidate_key": legacy_ck,
        "cell": "legacy_cell",
        "planner_key": legacy_pk,
        "axes": {"environment.h_per_instance_day": 10.0},
    }
    (plan_dir / "plan.jsonl").write_text(json.dumps({
        "planner_key": legacy_pk,
        "status": "planned",
        "meta": meta,
    }) + "\n")
    (runs_dir / "index.jsonl").write_text(json.dumps({
        "planner_key": legacy_pk,
        "run_id": rust_run_id,
        "dir": rust_run_id,
        "status": "ok",
        "reason": "",
        "plan_dir": str(plan_dir),
        "meta": {"stage": "legacy_initial", "candidate_key": legacy_ck},
    }) + "\n")

    df = L.build(runs_dir, rebill=False)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["planner_key"] == legacy_pk
    assert row["run_id"] == rust_run_id
    assert row["meta_candidate_key"] == legacy_ck
    assert row["candidate_id"] == rust_cid
    assert row["meta_cell"] == "legacy_cell"
    assert row["axis_environment.h_per_instance_day"] == 10.0
