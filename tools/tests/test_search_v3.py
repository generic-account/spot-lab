"""Planner search v3 (docs/design/search-v3.md): schema, vLLM defaults, variants, shapes,
dominance, headroom sizing, P/D k-scaling, ff re-billing, reduction rules, reporting."""
import json
import math
import os
import shutil
import subprocess
import tomllib
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from analysis import estimators as E
from analysis import ff_rebill as FR
from analysis import ledger as L
from tools.coverage.records import SCHEMA, coverage_entry
from tools.paths import data_root, main_checkout
from tools.planner import catalog as C
from tools.planner import plan as P
from tools.planner import search3 as S3
from tools.planner import sizing as SZ
from tools.planner.feasibility import Context, RoleChoice, RoleResult, check_role, check_shape, vllm_batch_defaults
from tools.planner.ids import id_of
from tools.planner.layout import MarketCounts, RoleLayout
from tools.planner.plan.candidates import _id_table

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "experiments/examples/ff_tiny.toml"
PROVIDER = C.load_provider(ROOT / "providers/aws.toml")
REG = C.load_registry()

V3 = """schema = "experiment.v3"
name = "v3-test"
model = "llama-3.1-70b"
provider = "{provider}"
defaults = "experiments/defaults.toml"

[timing]
backend = "vllm"
backend_version = "0.32.0"
precision = "bf16"
kv_block_size = 16
kv_blocks = 0
mixed_prefill = true
prefix_caching = true
{timing_extra}

[workload]
file = "experiments/examples/data/mooncake-conversation-slice120.c131072.jsonl"
form = "request"
composition = {{ op = "replay" }}

[windows]
t_warm_s = 0
t_end_s = 120
t_sess_max_s = 3600

[[slo]]
name = "interactive"
ttft = {{ a_s = 1.0, b_s_per_input_token = 2e-5 }}
tpot_max_s = 0.1

[[slo]]
name = "relaxed"
ttft = {{ a_s = 10.0, b_s_per_input_token = 3e-4 }}
tpot_max_s = 0.2

[timeouts]
t_abandon_s = 600
q_min = 0.9

[search]
multi_instance = "none"
{search_extra}

{roles}

[lifecycle]
standby_weights_resident = [true]

[network]

[environment]
process = {{ name = "regime_compound_k2", fit = "data/env/fit_pooled.json" }}
h_per_instance_day = [3, 10]
discount = [0.6]
{env_extra}

[runs]
modes = {modes}
seed_base = 20261201
n_selection = 2
n_heldout = 2
long_horizon = {{ min_losses = 30, min_regime_cycles = 20 }}
artifacts = {{ requests = "none", flows = "none" }}

[budget]
cpu_hours = 1
reduction_rules = []

[robustness]
headline_cells = [{{ h_per_instance_day = 10 }}]
"""

AGG_HEADROOM = """[search.aggregated]
instance_types = {types}
ep = [1]
fleet = {{ mode = "headroom", headroom = ["+0", "+1", "x1.5"] }}
max_instances = {max_n}
spot_fraction = [0.0, 0.5, 1.0]
on_demand_base = ["n_min"]
standby = [0]
policy = ["drain", "overprovision_fallback"]
replace_at = ["kill", "notice"]
{tp}
"""

AGG_REPLICAS = """[search.aggregated]
instance_types = {types}
ep = [1]
replicas = [{replicas}]
spot_fraction = [0.0, 1.0]
standby = [0]
policy = ["drain", "replay"]
{tp}
"""


def spec(tmp_path, *, roles=None, types='["p5.48xlarge"]', tp="tp = [4, 8]", search_extra='variant = ["bf16"]',
         timing_extra="", env_extra="", modes='["failure_free", "long_horizon"]', provider="providers/aws.toml",
         max_n=12, name="v3.toml", replicas=4):
    roles = roles or AGG_HEADROOM.format(types=types, tp=tp, max_n=max_n)
    if roles == "replicas":
        roles = AGG_REPLICAS.format(types=types, tp=tp, replicas=replicas)
    text = V3.format(provider=provider, timing_extra=timing_extra, search_extra=search_extra, roles=roles,
                     env_extra=env_extra, modes=modes)
    p = tmp_path / name
    p.write_text(text)
    return p


def opts(out, **kw):
    kw.setdefault("coverage", [])
    kw.setdefault("data_root", ROOT)
    return P.Options(root=ROOT, out=out, **kw)


def ctx3(model="llama-3.1-70b", timing=None, coverage=None, variants=True, max_unit=20000):
    entry = REG["models"][model]
    tm = {"backend": "vllm", "backend_version": "0.32.0", "precision": "bf16", "kv_block_size": 16}
    tm.update(timing or {})
    wl = {"meta": {"max_context": 131072}, "max_unit_tokens": max_unit, "mean_unit_tokens": 10000.0}
    il = C.load_il_model(ROOT / entry["il_toml"])
    c = Context(ROOT, PROVIDER, il, entry, coverage, tm, wl, REG, v3=True)
    if variants and entry.get("variants"):
        c.variants = S3.load_variants(entry, lambda p: ROOT / p)
    return c


def rc(it="p5.48xlarge", tp=4, replicas=2, sf=1.0, standby=0, variant="bf16", profile="", dpa=False, ep=1):
    return RoleChoice("aggregated", it, tp, ep, 1, replicas, sf, standby, dpa, variant, profile)


# ----------------------------------------------------------------- §3.0 schema / identity
def test_v2_spec_with_v3_keys_is_refused(tmp_path):
    p = tmp_path / "v2.toml"
    p.write_text(EXAMPLE.read_text().replace('[search]\nmulti_instance = "none"',
                                             '[search]\nmulti_instance = "none"\nvariant = ["bf16"]'))
    with pytest.raises(P.PlanError, match="experiment.v3 keys"):
        P.load_spec(p, ROOT)
    p.write_text(EXAMPLE.read_text().replace("max_num_seqs = 256", 'max_num_seqs = "vllm_default"'))
    with pytest.raises(P.PlanError, match="experiment.v3 keys"):
        P.load_spec(p, ROOT)
    assert P.load_spec(EXAMPLE, ROOT)["_v3"] is False


def test_v3_spec_checks(tmp_path):
    assert P.load_spec(spec(tmp_path), ROOT)["_v3"] is True
    with pytest.raises(P.PlanError, match="DEFERRED"):
        P.load_spec(spec(tmp_path, search_extra='shape_screen = { enabled = true }'), ROOT)
    assert P.load_spec(spec(tmp_path, search_extra='shape_screen = { enabled = false }'), ROOT)
    with pytest.raises(P.PlanError, match="replicas and fleet"):
        P.load_spec(spec(tmp_path, tp="tp = [4]\nreplicas = [4]"), ROOT)
    p = spec(tmp_path)
    p.write_text(p.read_text().replace("reduction_rules = []", 'reduction_rules = [{ keep_first = "replicas", n = 1 }]'))
    with pytest.raises(P.PlanError, match="keep_first = 'replicas'"):
        P.load_spec(p, ROOT)
    p = spec(tmp_path)
    p.write_text(p.read_text().replace("t_end_s = 120", 't_end_s = "auto"'))
    with pytest.raises(P.PlanError, match="n_ref_instances"):
        P.load_spec(p, ROOT)


def test_candidate_table_variant_and_profile_keys():
    entry = REG["models"]["llama-3.1-70b"]
    assert S3.candidate_extra("bf16", "", entry) == {}
    assert S3.candidate_extra("fp8dyn", "", entry) == {"variant": "fp8dyn"}
    assert S3.candidate_extra("bf16", "kv_derived", entry) == {"scheduler_profile": "kv_derived"}


def test_candidate_identity_collision_is_refused():
    c = ctx3()
    a, b = rc(variant="bf16"), rc(variant="fp8dyn")
    table = {"policy": "drain", "aggregated": a.table()}  # variant missing from [candidate]
    ca = P.Candidate(id_of(table), table, {"aggregated": a}, {"aggregated": check_role(a, c)}, True, [])
    cb = P.Candidate(id_of(table), table, {"aggregated": b}, {"aggregated": check_role(b, c)}, True, [])
    P.assert_candidate_identity([ca])
    with pytest.raises(P.PlanError, match="identity collision"):
        P.assert_candidate_identity([ca, cb])


def test_variants_never_merge_in_a_plan(tmp_path):
    p = spec(tmp_path, roles="replicas", search_extra='variant = ["bf16", "fp8dyn"]', tp="tp = [4]",
             modes='["failure_free"]')
    s = P.plan(p, opts(tmp_path / "o"))
    cands = pd.read_parquet(tmp_path / "o/candidates.parquet")
    assert set(cands["variant"]) == {"bf16", "fp8dyn"}
    assert cands["candidate_key"].is_unique
    cfgs = [tomllib.loads(f.read_text()) for f in (tmp_path / "o/runs").iterdir()]
    by_var = {}
    for cfg in cfgs:
        by_var.setdefault(cfg["candidate"].get("variant", "bf16"), set()).add(Path(cfg["engine"]["model"]).name)
    assert by_var == {"bf16": {"llama-3.1-70b.toml"}, "fp8dyn": {"llama-3.1-70b-fp8dyn.toml"}}
    # All-on-demand dedup keeps one table per (fleet, variant), not one per fleet.
    od = [c for c in cfgs if c["candidate"]["aggregated"]["spot_fraction"] == 0.0]
    assert len({c["candidate"].get("variant", "bf16") for c in od}) == 2
    assert s["n_runs"] > 0


# ----------------------------------------------------------------- §3.1 vLLM defaults
def test_vllm_batch_tiers_by_backend_version():
    c = ctx3()
    d = lambda gpu, **kw: vllm_batch_defaults(c, gpu, max_model_len=131072, dp_attention=False, ep=1, tp=1, **kw)
    assert d("h100_sxm")["max_num_seqs"] == 1024 and d("h100_sxm")["max_num_batched_tokens"] == 8192
    assert (d("l40s")["max_num_seqs"], d("l40s")["max_num_batched_tokens"], d("l40s")["batch_tier"]) == (256, 2048, "small")
    assert d("b200_sxm")["max_num_batched_tokens"] == 16384 and d("b200_sxm")["batch_tier"] == "ge160"
    assert d("rtx_pro_6000_server")["batch_tier"] == "ge70"
    c.timing["backend_version"] = "0.19.0"
    assert d("b200_sxm")["batch_tier"] == "ge70" and d("b200_sxm")["max_num_batched_tokens"] == 8192
    c.timing["performance_mode"] = "throughput"
    assert (d("h100_sxm")["max_num_seqs"], d("h100_sxm")["max_num_batched_tokens"]) == (2048, 16384)
    c.timing.pop("performance_mode")
    c.timing["backend_version"] = "9.9.9"
    with pytest.raises(KeyError):
        d("h100_sxm")
    c.timing["backend_version"] = "0.32.0"
    # Clamps: tokens <= seqs * max_model_len; seqs <= tokens.
    v = vllm_batch_defaults(c, "h100_sxm", max_model_len=4, dp_attention=False, ep=1, tp=1)
    assert v["max_num_batched_tokens"] == 4096 and v["max_num_seqs"] == 1024
    # MoE batched-DP (use_batched_dp_moe): DP-attention + EP + deepep_low_latency -> 256 tokens.
    c.timing["all2all_backend"] = "deepep_low_latency"
    v = vllm_batch_defaults(c, "h100_sxm", max_model_len=131072, dp_attention=True, ep=8, tp=8)
    assert v["max_num_batched_tokens"] == 256 and v["max_num_seqs"] == 256
    assert vllm_batch_defaults(c, "h100_sxm", max_model_len=131072, dp_attention=False, ep=8, tp=8)[
        "max_num_batched_tokens"] == 8192


def test_shape_scheduler_limits_overrides_and_kv_derived():
    r = check_shape(rc(tp=4).shape(), ctx3())
    assert (r.derived["max_num_seqs"], r.derived["max_num_batched_tokens"], r.derived["batch_tier"]) == (1024, 8192, "ge70")
    r = check_shape(rc(tp=4).shape(), ctx3(timing={"max_num_seqs": 64}))
    assert (r.derived["max_num_seqs"], r.derived["max_num_batched_tokens"]) == (64, 8192)
    k = check_shape(rc(tp=4, profile="kv_derived").shape(), ctx3())
    kv = k.derived["kv_tokens_per_replica"]
    assert k.derived["max_num_seqs"] == min(1024, kv // 10000)
    r = check_shape(rc(tp=4).shape(), ctx3(timing={"backend_version": "0.0.1"}))
    assert any(x.startswith("vllm_default:") for x in r.reasons)


def test_scheduler_section_chunk_and_prefix_caching():
    d = {"max_num_seqs": 1024, "max_num_batched_tokens": 8192}
    s = P.scheduler_section({}, 16, d, True)
    assert s["long_prefill_token_threshold"] == 0 and s["enable_chunked_prefill"] is True
    assert (s["max_num_seqs"], s["max_num_batched_tokens"]) == (1024, 8192) and "enable_prefix_caching" not in s
    s = P.scheduler_section({"chunk_size": 2048, "prefix_caching": False}, 16, d, True)
    assert s["long_prefill_token_threshold"] == 2048 and s["enable_prefix_caching"] is False
    # v2: unchanged form, prefix_caching honored only when off.
    v2 = P.scheduler_section({"max_batched_tokens": 8192, "max_num_seqs": 256, "chunk_size": 2048}, 16)
    assert "long_prefill_token_threshold" not in v2 and "enable_prefix_caching" not in v2
    assert P.scheduler_section({"prefix_caching": False}, 16)["enable_prefix_caching"] is False


# ----------------------------------------------------------------- §3.3 variants
def test_variant_registry_and_il_tomls():
    v = S3.load_variants(REG["models"]["llama-3.1-70b"], lambda p: ROOT / p)
    assert set(v) == {"bf16", "fp8dyn", "fp8"}
    assert v["bf16"].model.weight_bytes == 70553706496 * 2
    # FP8 linears + BF16 embeddings/lm_head/norms (+ scales): ~72.7 GB, not 70 GB.
    assert v["fp8dyn"].model.weight_bytes == 72_669_806_592
    assert v["fp8"].model.weight_bytes == 72_656_376_832
    assert v["fp8dyn"].model.kv_bytes(1) == 327_680 and v["fp8"].model.kv_bytes(1) == 163_840
    assert all(x.model.max_seq_len == 131072 for x in v.values())
    assert (v["fp8dyn"].coverage_label, v["fp8dyn"].coverage_precision) == ("llama3.1-70b-fp8dyn", "fp8")
    assert v["fp8"].kv_dtype == "fp8" and v["fp8"].role == "sensitivity"
    # Feasibility uses the variant's model: fp8dyn fits TP2 on p5 where bf16 holds less KV.
    c = ctx3(max_unit=126527)
    b = check_shape(rc(tp=2, variant="bf16").shape(), c)
    f = check_shape(rc(tp=2, variant="fp8dyn").shape(), c)
    assert f.derived["kv_tokens_per_replica"] > 3 * b.derived["kv_tokens_per_replica"]


def test_coverage_key_includes_version_and_block_size():
    def t(ver, bs, usable=True, kv=100):
        return C.CovTuple("m", "h100_sxm", "vllm", ver, "checkpoint", 4, 1, bs, usable, None, True, True, 80.0, 30.0,
                          kv, 131072)

    idx = C.CoverageIndex([t("0.32.0", 32, kv=1), t("0.32.0", 16, kv=2), t("0.19.0", 16, kv=3)])
    assert idx.find("m", "h100_sxm", "vllm", "checkpoint", 4, 1, "0.32.0", 16).kv_tokens_per_replica == 2
    assert idx.find("m", "h100_sxm", "vllm", "checkpoint", 4, 1, "0.19.0", 16).kv_tokens_per_replica == 3
    assert idx.find("m", "h100_sxm", "vllm", "checkpoint", 4, 1, "0.32.0", 64) is None
    assert idx.find("m", "h100_sxm", "vllm", "checkpoint", 4, 1, None, None) is not None


@pytest.mark.parametrize("normalized", [False, True])
def test_shape_selects_coverage_for_its_pp_and_worker(tmp_path, normalized):
    row = dict(label="llama3.1-70b", gpu="h100_sxm", backend="sglang", backend_version="0.5.23",
               precision="checkpoint", tp=4, ep=1, pp=1, kv_block_size=16)
    rows = [
        dict(row, worker_types=["prefill"], usable=False, spec_path="pp1-prefill.bin"),
        dict(row, pp=2, worker_types=["prefill"], usable=True, spec_path="pp2-prefill.bin"),
        dict(row, worker_types=["decode"], usable=True, spec_path="pp1-decode.bin"),
    ]
    path = tmp_path / "coverage.json"
    doc = {"schema": SCHEMA, "entries": [coverage_entry(r) for r in rows]} if normalized else {"tuples": rows}
    path.write_text(json.dumps(doc))
    context = ctx3(timing={"backend": "sglang", "backend_version": "0.5.23",
                           "max_num_seqs": 256, "max_batched_tokens": 8192},
                   coverage=C.CoverageIndex(C.load_coverage([path])))
    prefill = replace(rc(), role="prefill")
    pp1 = check_shape(prefill, context)
    assert pp1.derived["spec_sha"] == "pp1-prefill"
    assert pp1.reasons == ["coverage_not_usable"]
    pp2 = check_shape(replace(prefill, pp=2), context)
    assert pp2.derived["spec_sha"] == "pp2-prefill"
    assert pp2.reasons == ["pp_deferred:2"]
    decode = check_shape(replace(prefill, role="decode"), context)
    assert decode.ok and decode.derived["spec_sha"] == "pp1-decode"
    aggregated = check_shape(rc(), context)
    assert aggregated.reasons == ["no_coverage_tuple:llama3.1-70b/h100_sxm/tp4/ep1/checkpoint"]
    assert "spec_sha" not in aggregated.derived


def test_dp_attention_rejected_for_non_gqa_kv():
    entry = REG["models"]["dsv4-flash-fp8"]
    il = C.load_il_model(ROOT / entry["il_toml"])
    assert il.has_non_attention_kv
    tm = {"backend": "vllm", "backend_version": "0.32.0", "precision": "fp8", "kv_block_size": 16}
    c = Context(ROOT, PROVIDER, il, entry, None, tm, {"meta": {}, "max_unit_tokens": 1000}, REG)
    r = check_role(RoleChoice("aggregated", "p5.48xlarge", 8, 8, 1, 1, 1.0, 0, True), c)
    assert "dp_attention_non_gqa_kv" in r.reasons


# ----------------------------------------------------------------- §3.4 shapes / dominance
def test_per_type_tp_and_shape_stage(tmp_path):
    tp = '[search.aggregated.tp]\ndefault = [2, 4, 8]\n"g7e.12xlarge" = [1, 2]'
    p = spec(tmp_path, types='["p5.48xlarge", "g7e.12xlarge"]', tp="", roles=AGG_HEADROOM.format(
        types='["p5.48xlarge", "g7e.12xlarge"]', tp=tp, max_n=12))
    doc = P.plan(p, opts(tmp_path / "o", stage="shapes"))
    rows = pd.read_parquet(tmp_path / "o/shapes.parquet")
    got = sorted(zip(rows["instance_type"], rows["tp"]))
    assert got == [("g7e.12xlarge", 1), ("g7e.12xlarge", 2), ("p5.48xlarge", 2), ("p5.48xlarge", 4), ("p5.48xlarge", 8)]
    assert not (tmp_path / "o/plan.jsonl").exists(), "shapes stage plans no runs"
    sj = json.loads((tmp_path / "o/shapes.json").read_text())
    assert sj["pool_universe"] == ["g7e.12xlarge|us-east-1a|on_demand", "g7e.12xlarge|us-east-1a|spot",
                                   "p5.48xlarge|us-east-1a|on_demand", "p5.48xlarge|us-east-1a|spot"][
                                  0 if rows[rows.instance_type == "g7e.12xlarge"]["statically_feasible"].any() else 2:]
    assert {c["t_end_s"] for c in sj["cells"]} == {120.0} and sum(c["headline"] for c in sj["cells"]) == 1
    bad = rows[~rows["statically_feasible"]]
    assert all(r for r in bad["reasons"]), "every rejected shape carries its reasons"
    assert doc["shapes_hash"] == S3.shapes_hash(doc["rows"])
    # Shape rows also print as a table.
    from tools.planner.__main__ import shape_table_text

    assert "shape_key" in shape_table_text(doc).splitlines()[0]


def _provider_with_twin(tmp_path, nic_same=True, cheaper=True):
    text = (ROOT / "providers/aws.toml").read_text()
    twin = """
[[instance_type]]
name = "p5twin.48xlarge"
gpu = "h100_sxm"
gpus = 8
hbm_gib_per_gpu = 80
intra_node = "nvlink"
nic_total_gbps = {nic}
nic_protocol_cap_gbps = {{ ip = 800, rdma = 3200 }}
burst = {{ baseline_gbps = 3200, burst_gbps = 3200, burst_s = 0 }}
single_flow_gbps = {{ ip = 5, ip_placement_group = 10, ip_ena_express = 25, rdma = 400 }}
on_demand_per_hour = {price}
weight_source_gbps = 48
offered_regions = ["us-east-1", "us-east-2", "us-west-2"]
""".format(nic=3200 if nic_same else 1600, price=50.0 if cheaper else 60.0)
    p = tmp_path / "prov.toml"
    p.write_text(text + twin)
    return p


def test_exact_dominance(tmp_path):
    prov = _provider_with_twin(tmp_path)
    p = spec(tmp_path, types='["p5.48xlarge", "p5twin.48xlarge"]', tp="tp = [4]", provider=str(prov))
    doc = P.plan(p, opts(tmp_path / "o", stage="shapes"))
    rows = pd.read_parquet(tmp_path / "o/shapes.parquet").set_index("instance_type")
    assert rows.loc["p5.48xlarge", "dominated_by"] == rows.loc["p5twin.48xlarge", "shape_key"]
    assert not rows.loc["p5.48xlarge", "feasible"] and rows.loc["p5.48xlarge", "statically_feasible"]
    assert len(doc["dominance"]) == 1
    # Universe: statically feasible shapes, before dominance.
    assert len(doc["pool_universe"]) == 4
    # Different NIC: nothing dominated.
    prov2 = _provider_with_twin(tmp_path, nic_same=False)
    P.plan(spec(tmp_path, types='["p5.48xlarge", "p5twin.48xlarge"]', tp="tp = [4]", provider=str(prov2)),
           opts(tmp_path / "o2", stage="shapes"))
    assert not pd.read_parquet(tmp_path / "o2/shapes.parquet")["dominated_by"].astype(bool).any()
    # Non-equal per-type hazard ratio: dominance is not exact -> off.
    P.plan(spec(tmp_path, types='["p5.48xlarge", "p5twin.48xlarge"]', tp="tp = [4]", provider=str(prov),
                env_extra='per_type_hazard_ratio = { mode = "ratios", ratios = { "p5.48xlarge" = 1.0, "p5twin.48xlarge" = 2.0 } }'),
           opts(tmp_path / "o3", stage="shapes"))
    assert not pd.read_parquet(tmp_path / "o3/shapes.parquet")["dominated_by"].astype(bool).any()


@pytest.mark.parametrize(("original", "different"), [
    ("hbm_gib_per_gpu = 80", "hbm_gib_per_gpu = 72"),
    ('intra_node = "nvlink"', 'intra_node = "pcie"'),
    ("{ ip = 5,", "{ ip = 2,"),
    ("rdma = 400 }", "rdma = 200 }"),
    ("baseline_gbps = 1600", "baseline_gbps = 800"),
    ("burst_gbps = 3200", "burst_gbps = 2000"),
    ("burst_s = 300", "burst_s = 60"),
])
def test_exact_dominance_requires_matching_instance_attributes(tmp_path, original, different):
    provider = _provider_with_twin(tmp_path)
    text = provider.read_text().replace("baseline_gbps = 3200, burst_gbps = 3200, burst_s = 0",
                                        "baseline_gbps = 1600, burst_gbps = 3200, burst_s = 300")
    base, twin = text.rsplit("[[instance_type]]", 1)
    assert original in twin
    provider.write_text(base + "[[instance_type]]" + twin.replace(original, different))
    experiment = spec(tmp_path, types='["p5.48xlarge", "p5twin.48xlarge"]', tp="tp = [4]",
                      provider=str(provider))
    doc = P.plan(experiment, opts(tmp_path / "plan", stage="shapes"))
    assert {row["instance_type"] for row in doc["rows"] if row["feasible"]} == {"p5.48xlarge", "p5twin.48xlarge"}
    assert doc["dominance"] == []


def test_eight_type_llama_drops_nothing_by_dominance(tmp_path):
    doc = P.plan(ROOT / "experiments/f1f2_v3_llama70b_bf16.toml", opts(tmp_path / "o", stage="shapes", coverage=None,
                                                                       data_root=_data_root()))
    assert doc["dominance"] == []


def _data_root():
    r = data_root(ROOT)
    if not (r / "data/workloads/mooncake-conversation.c131072.jsonl").exists():
        pytest.skip("Mooncake workload not available")
    return r


# ----------------------------------------------------------------- §3.5 headroom fleets
def test_fleet_grid_and_spot_counts():
    g = S3.fleet_grid({"interactive": 3, "relaxed": 2}, ["+0", "+1", "+2", "x1.5"], 10)
    assert [s.n for s in g] == [2, 3, 4, 5]
    by = {s.n: s for s in g}
    assert set(by[3].labels) == {"interactive:+0", "relaxed:+1", "relaxed:x1.5"}
    assert set(by[5].labels) == {"interactive:+2", "interactive:x1.5"} and not by[5].headline_only
    g = S3.fleet_grid({"interactive": 4}, ["+0", "x1.5"], 10)
    assert [(s.n, s.headline_only) for s in g] == [(4, False), (6, True)]
    assert [s.n for s in S3.fleet_grid({"interactive": 4}, ["+0", "+1"], 4)] == [4]
    assert S3.spot_counts(4, [3], [0.0, 0.5, 1.0], ["n_min"]) == [0, 1, 2, 4]
    assert S3.spot_counts(3, [3], [0.0, 0.5, 1.0], ["n_min"]) == [0, 2, 3], "n_min base at N_min = all on-demand"
    with pytest.raises(S3.SpecError):
        S3.parse_headroom("x0.5")


def _fake_sizing(spec_path, opts_, n_min):
    """sizing.json with the real provenance and given N_min per shape (no runs)."""
    o = P.Options(**{**opts_.__dict__, "stage": "shapes"})
    doc = P.plan(spec_path, o)
    sp = P.load_spec(spec_path, opts_.root)
    ctx = P.build_context(sp, opts_)
    shapes, _ = P.shape_table(sp, ctx)
    units = {}
    for u in SZ.sizing_units(sp, shapes):
        nm = n_min(u)
        units[u.key] = {"status": "ok" if nm else "infeasible", "n_min": nm or {}}
    d = {"schema": SZ.SCHEMA, "spec_hash": P.spec_hash(spec_path), "shapes_hash": doc["shapes_hash"],
         "commits": SZ.current_commits(opts_.root), "spotlab_run_sha256": SZ.file_sha256(SZ.default_bin(opts_)),
         "planner_options": P.sizing_options(opts_), "rule": SZ.RULE, "units": units}
    p = Path(opts_.out) / "sizing.json"
    p.write_text(json.dumps(d, sort_keys=True))
    return p


def test_headroom_candidates_from_sizing(tmp_path):
    p = spec(tmp_path, tp="tp = [4, 8]")
    o = opts(tmp_path / "o")
    sz = _fake_sizing(p, o, lambda u: {"interactive": 3, "relaxed": 2} if u.shapes["aggregated"].rc.tp == 4 else None)
    with pytest.raises(P.PlanError, match="needs --sizing"):
        P.plan(p, opts(tmp_path / "o"))
    s = P.plan(p, opts(tmp_path / "o", sizing=sz))
    c = pd.read_parquet(tmp_path / "o/candidates.parquet")
    assert set(c["aggregated_tp"]) == {4}, "the infeasible-by-sizing TP8 shape yields no candidate"
    assert set(c["fleet_n"]) == {2, 3, 4, 5}  # relaxed +0/+1, interactive +0/+1, interactive x1.5 = 5 (ceil 4.5)
    # Realized spot fraction = spot / N, recorded with the spot count.
    for _, r in c.iterrows():
        n = r["fleet_n"]
        assert r["aggregated_replicas"] == 2 * n
        assert math.isclose(r["aggregated_spot_fraction"], r["aggregated_spot_count"] / n)
    assert (c[c["fleet_n"] == 5]["scope"] == "headline").all() and (c[c["fleet_n"] == 3]["scope"] == "all").all()
    assert {"n_min_interactive", "n_min_relaxed", "headroom_labels"} <= set(c.columns)
    plan = json.loads((tmp_path / "o/plan.json").read_text())
    assert plan["sizing_hash"] and plan["options"]["sizing"] == str(sz.resolve())
    # Headline-only candidates have failure runs only at the headline cell.
    lines = [json.loads(l) for l in (tmp_path / "o/plan.jsonl").read_text().splitlines()]
    head = {c_["key"] for c_ in plan["cells"] if c_["axes"].get("environment.h_per_instance_day") == 10}
    hl = set(c[c["scope"] == "headline"]["candidate_key"])
    assert all(l["meta"]["cell"] in head for l in lines if l["mode"] == "long_horizon" and l["meta"]["candidate_key"] in hl)
    assert any(l["mode"] == "long_horizon" and l["meta"]["candidate_key"] in hl for l in lines)
    # Re-planning from the same spec and sizing is byte-identical.
    P.plan(p, opts(tmp_path / "o2", sizing=sz))
    assert (tmp_path / "o/plan.jsonl").read_bytes() == (tmp_path / "o2/plan.jsonl").read_bytes()
    assert s["n_runs"] == len(lines)


def test_sizing_json_mismatch_refused(tmp_path):
    p = spec(tmp_path, tp="tp = [4]")
    o = opts(tmp_path / "o")
    sz = _fake_sizing(p, o, lambda u: {"interactive": 2, "relaxed": 2})
    d = json.loads(sz.read_text())
    for k, v in (("spec_hash", "x"), ("shapes_hash", "y"), ("spotlab_run_sha256", "z"), ("commits", {"spotlab": "0"})):
        bad = tmp_path / f"bad_{k}.json"
        bad.write_text(json.dumps(dict(d, **{k: v})))
        with pytest.raises(P.PlanError, match="does not match"):
            P.plan(p, opts(tmp_path / "o", sizing=bad))
    bad = tmp_path / "bad_opt.json"
    bad.write_text(json.dumps(dict(d, planner_options=dict(d["planner_options"], zone="eu-west-1a"))))
    with pytest.raises(P.PlanError, match="planner options"):
        P.plan(p, opts(tmp_path / "o", sizing=bad))


def test_t_end_auto_uses_n_ref_instances(tmp_path):
    p = spec(tmp_path, tp="tp = [4]")
    p.write_text(p.read_text().replace("t_end_s = 120", 't_end_s = "auto"').replace(
        "min_regime_cycles = 20 }", "min_regime_cycles = 0, n_ref_instances = 10 }"))
    if not (ROOT / "data/env/fit_pooled.json").exists():
        p.write_text(p.read_text().replace('process = { name = "regime_compound_k2", fit = "data/env/fit_pooled.json" }',
                                           'process = { name = "regime_compound_k2" }'))
    doc = P.plan(p, opts(tmp_path / "o", stage="shapes"))
    # min_losses 30 / (h * 10 instances): h = 3 -> 1 day; h = 10 -> 7.2 h -> 8 h (rounded up).
    t = sorted(c["t_end_s"] for c in doc["cells"])
    assert t == [8 * 3600.0, 24 * 3600.0]


# ----------------------------------------------------------------- §3.5/§3.11 sizing loop
def test_sizing_decision_rule_non_monotone():
    u = SZ.Unit("k", "aggregated", {}, max_n=10)
    slos = ["interactive", "relaxed"]
    q = {1: (0.0, 0.5), 2: (0.5, 0.95), 3: (0.96, 0.99), 4: (0.93, 0.99), 5: (0.97, 1.0)}  # not monotone at 4
    assert SZ.next_needed(u, slos, 0.95, 1) == [1]
    u.evaluated[1] = dict(zip(slos, q[1]))
    u.n0 = 4
    need = SZ.next_needed(u, slos, 0.95, 1)
    assert need == [3, 4, 5]
    for n in need:
        u.evaluated[n] = dict(zip(slos, q[n]))
    assert SZ.next_needed(u, slos, 0.95, 1) == [2], "bracket downward: N_min - 1 must be evaluated"
    u.evaluated[2] = dict(zip(slos, q[2]))
    assert SZ.next_needed(u, slos, 0.95, 1) == []
    SZ.decide(u, slos, 0.95)
    assert u.n_min == {"interactive": 3, "relaxed": 2}
    # Never passes below max: infeasible SLO.
    v = SZ.Unit("k", "aggregated", {}, max_n=2, n0=2, evaluated={1: {"interactive": 0.1}, 2: {"interactive": 0.2}})
    assert SZ.next_needed(v, ["interactive"], 0.95, 1) == []
    SZ.decide(v, ["interactive"], 0.95)
    assert v.n_min == {} and v.infeasible_slos == ["interactive"]


def test_size_end_to_end_with_fake_runs(tmp_path):
    p = spec(tmp_path, tp="tp = [4, 8]", max_n=8)
    o = opts(tmp_path / "o")
    calls = []

    def run_fn(probes):
        out = {}
        for pr in probes:
            cfg = pr["config"]
            assert pr["meta"]["stage"] == "sizing" and cfg["mode"] == "failure_free"
            tbl = cfg["candidate"]["aggregated"]
            n = tbl["replicas"] // (8 // tbl["tp"])
            assert tbl["standby"] == 0 and tbl["spot_fraction"] == 1.0 and cfg["candidate"]["policy"] == "drain"
            cap = 2.0 if tbl["tp"] == 4 else 1.0  # tokens/s per instance
            q = min(1.0, n * cap / 5.0)
            calls.append((tbl["tp"], n))
            out[pr["planner_key"]] = {"status": "ok", "run_id": "r" + pr["planner_key"], "summary": {
                "window": [0.0, 1.0], "completed_tokens": min(5.0, n * cap), "offered_tokens": 5.0, "n_counted": 100,
                "slo": {"interactive": {"n_slo": int(100 * q), "q": q}, "relaxed": {"n_slo": int(100 * min(1, q + 0.1)), "q": min(1, q + 0.1)}}}}
        return out

    r = SZ.size(p, o, run_fn)
    us = {u["shapes"]["aggregated"]: u for u in r["units"].values()}
    assert len(us) == 2
    n_mins = sorted((min(u["n_min"].values()), u["n_min"]["interactive"]) for u in us.values())
    # tp4: 2 tok/s per instance, demand 5 -> Q >= 0.95 at N = 3 (relaxed: N = 3 too: 0.8 + 0.1 < 0.95)
    assert n_mins[0][1] == 3
    assert all(set(x["probes"][0]) >= {"n", "rep", "planner_key", "run_id", "q"} for x in us.values())
    sz = tmp_path / "o/sizing.json"
    assert json.loads(sz.read_text())["rule"] == SZ.RULE
    P.plan(p, opts(tmp_path / "o", sizing=sz))
    lines = [json.loads(l) for l in (tmp_path / "o/plan.jsonl").read_text().splitlines()]
    probe_keys = {pk for u in r["units"].values() for pk in (x["planner_key"] for x in u["probes"])}
    main_ff = {l["planner_key"] for l in lines if l["mode"] == "failure_free"}
    assert probe_keys & main_ff, "probes coinciding with main failure-free runs share their planner_key"


def test_stale_calibration_rejected_before_shapes_and_sizing(tmp_path):
    """calibration.json measured on another serving config (e.g. another KV capacity) is
    validated before the shapes stage returns and before `size` probes: never applied."""
    p = _audit_spec(tmp_path, 8)
    out = tmp_path / "o"
    out.mkdir()
    (out / "calibration.json").write_text(json.dumps({"lambda_s": 4.0, "serving_digest": "other-kv"}))
    o = opts(out, stage="shapes")
    doc = P.plan(p, o)
    assert o.calibrated_rate is None and doc["options"]["calibrated_rate"] is None
    assert any("not reused" in w for w in doc["warnings"])
    o = opts(out)
    SZ.size(p, o, _audit_sizing_run_fn(bad_n=None))
    assert o.calibrated_rate is None


def _audit_sizing_run_fn(bad_n, status="error"):
    """1 tok/s per tp4 instance, demand 5: the true N_min is 5. Probes at ``bad_n`` fail to execute."""
    def run_fn(probes):
        out = {}
        for pr in probes:
            tbl = pr["config"]["candidate"]["aggregated"]
            n = tbl["replicas"] // (8 // tbl["tp"])
            if n == bad_n:
                out[pr["planner_key"]] = {"status": status, "run_id": None}
                continue
            q = min(1.0, n / 5.0)
            out[pr["planner_key"]] = {"status": "ok", "run_id": "r" + pr["planner_key"], "summary": {
                "window": [0.0, 1.0], "completed_tokens": min(5.0, float(n)), "offered_tokens": 5.0, "n_counted": 100,
                "slo": {"interactive": {"n_slo": int(100 * q), "q": q}, "relaxed": {"n_slo": int(100 * q), "q": q}}}}
        return out
    return run_fn


def _audit_spec(tmp_path, max_n):
    p = spec(tmp_path, tp="tp = [4]", max_n=max_n)
    if not (ROOT / "data/env/fit_pooled.json").exists():
        p.write_text(p.read_text().replace('process = { name = "regime_compound_k2", fit = "data/env/fit_pooled.json" }',
                                           'process = { name = "regime_compound_k2" }'))
    return p


def test_audit_sizing_probe_error_is_unresolved_not_q0(tmp_path):
    """Results audit: a timed-out probe at the true N_min = 5 must not become Q = 0 and let N = 6
    be certified (size 5 skipped); the unit is unresolved, reported, and the main plan refuses it."""
    p = _audit_spec(tmp_path, 8)
    o = opts(tmp_path / "o")
    r = SZ.size(p, o, _audit_sizing_run_fn(5, "timeout"))
    (u,) = r["units"].values()
    assert u["n_min"] == {}, "N = 6 must not be certified over an errored N = 5"
    assert u["status"] == "unresolved" and u["reason"] == "sizing:probe_execution_error"
    assert u["unresolved"] == {"5": "timeout"} and set(u["unresolved_slos"]) == {"interactive", "relaxed"}
    assert r["unresolved_units"] == [next(iter(r["units"]))]
    with pytest.raises(P.PlanError, match="unresolved"):
        P.plan(p, opts(tmp_path / "o", sizing=tmp_path / "o/sizing.json"))
    # A proven infeasibility is still a capacity result (Q = 0).
    r = SZ.size(p, opts(tmp_path / "o2"), _audit_sizing_run_fn(5, "infeasible(oom)"))
    (u,) = r["units"].values()
    assert u["status"] == "ok" and u["n_min"]["interactive"] == 6


def _invalid_summary_run_fn(bad_n, summary):
    """``_audit_sizing_run_fn`` but the probes at ``bad_n`` are ok with an unusable summary."""
    good = _audit_sizing_run_fn(None)

    def run_fn(probes):
        out = good(probes)
        for pr in probes:
            tbl = pr["config"]["candidate"]["aggregated"]
            if tbl["replicas"] // (8 // tbl["tp"]) == bad_n:
                out[pr["planner_key"]] = {"status": "ok", "run_id": "r" + pr["planner_key"], "summary": summary}
        return out
    return run_fn


@pytest.mark.parametrize("summary", [
    None,  # summary.json missing or unreadable
    {"window": [0.0, 1.0], "n_counted": 0, "slo": {}},  # nothing counted
    {"n_counted": 100, "slo": {"interactive": {"n_slo": 100, "q": 1.0}}},  # no window, relaxed missing
    {"window": [0.0, 1.0], "n_counted": 100, "slo": {"interactive": {"n_slo": "x", "q": 1.0},
                                                     "relaxed": {"n_slo": 100, "q": 1.0}}},  # malformed
])
def test_review_sizing_ok_probe_with_invalid_summary_is_unresolved(tmp_path, summary):
    """Review of the audit fixes: a cached ok probe whose summary is missing or malformed counted as
    Q = 0 and could certify N = 6 over N = 5; it is unresolved instead."""
    p = _audit_spec(tmp_path, 8)
    r = SZ.size(p, opts(tmp_path / "o"), _invalid_summary_run_fn(5, summary))
    (u,) = r["units"].values()
    assert u["n_min"] == {} and u["status"] == "unresolved"
    assert u["unresolved"]["5"].startswith("invalid_summary")
    assert SZ.summary_problem(summary, ["interactive", "relaxed"]) is not None
    assert SZ.summary_problem({"window": [0.0, 1.0], "n_counted": 100, "slo": {
        "interactive": {"n_slo": 100, "q": 1.0}, "relaxed": {"n_slo": 100, "q": 1.0}}}, ["interactive", "relaxed"]) is None


def test_review_sizing_retry_errors_regenerates_invalid_ok_probe(tmp_path, monkeypatch):
    """``--retry-errors`` re-runs a cached ok probe whose summary is unusable; without it, the
    cached probe is reused (and size() then reports it unresolved)."""
    from tools.planner import runner as R

    runs = tmp_path / "runs"
    (runs / "d_ok").mkdir(parents=True)
    (runs / "d_ok" / "summary.json").write_text(json.dumps(
        {"window": [0.0, 1.0], "n_counted": 10, "slo": {"interactive": {"n_slo": 10, "q": 1.0}}}))
    (runs / "d_bad").mkdir()
    (runs / "d_bad" / "summary.json").write_text("{not json")
    for k, d in (("kok", "d_ok"), ("kbad", "d_bad")):
        R.append_index(runs, {"planner_key": k, "run_id": "r" + k, "status": "ok", "dir": d})
    executed = []

    class FakeRunner:
        def __init__(self, o):
            pass

        def _execute(self, todo, index):
            for l in todo:
                executed.append(l["planner_key"])
                (runs / "d_bad" / "summary.json").write_text((runs / "d_ok" / "summary.json").read_text())

    monkeypatch.setattr(R, "Runner", FakeRunner)
    probes = [{"planner_key": k, "config": {"windows": {"t_end_s": 10.0}, "mode": "failure_free"},
               "meta": {"rep": 0, "split": "selection"}} for k in ("kok", "kbad")]
    out = SZ.runner_run_fn(tmp_path / "plan", runs, tmp_path / "bin")(probes)
    assert executed == [] and out["kbad"]["summary"] is None, "no retry: the invalid cached probe is reused"
    out = SZ.runner_run_fn(tmp_path / "plan", runs, tmp_path / "bin", retry_errors=True)(probes)
    assert executed == ["kbad"], "only the ok probe with an unusable summary is regenerated"
    assert SZ.summary_problem(out["kbad"]["summary"], ["interactive"]) is None


def test_audit_sizing_errors_at_the_cap_do_not_drop_the_shape(tmp_path):
    p = _audit_spec(tmp_path, 5)
    r = SZ.size(p, opts(tmp_path / "o"), _audit_sizing_run_fn(5))
    (u,) = r["units"].values()
    assert u["status"] == "unresolved" and u["infeasible_slos"] == [], "an execution error is not infeasibility"


# ----------------------------------------------------------------- §3.7 P/D
PD = """[search.prefill]
instance_types = ["p5.48xlarge", "p5en.48xlarge"]
tp = [4, 8]
ep = [1]
fleet = {{ mode = "headroom", headroom = ["+0", "+1"] }}
max_instances = 16
spot_fraction = [0.0, 1.0]
on_demand_base = ["n_min"]
policy = ["drain"]

[search.decode]
instance_types = ["p5.48xlarge", "p5en.48xlarge"]
tp = [4]
ep = [1]
fleet = {{ mode = "headroom", headroom = ["+0", "+1"] }}
max_instances = 16
spot_fraction = [0.0, 1.0]
on_demand_base = ["n_min"]
standby = [0, 1]
policy = ["drain"]
"""


def test_pd_units_and_pairs():
    packed = RoleLayout.on_instance(4, 1, 1, 8)
    single = RoleLayout.on_instance(8, 1, 1, 8)
    assert S3.pd_units(packed, packed, "1:2") == (1, 2, 1, 1)
    assert S3.pd_units(single, packed, "1:1") == (1, 1, 2, 1)


def test_layout_represents_multiple_members():
    layout = RoleLayout(tp=4, ep=1, pp=2, replicas_per_instance=1, instances_per_replica=2)
    assert layout.gpus_per_replica == 8
    assert list(layout.member_slots) == [0, 1]
    assert layout.instances_for_replicas(3) == 6
    assert layout.replicas_for_instances(6) == 3


def test_pd_k_scaling_same_type_and_coupling(tmp_path):
    for coupling in ("same", "independent"):
        p = spec(tmp_path, roles=PD.format(), search_extra=f'pd_ratio = ["1:2"]\nspot_fraction_coupling = "{coupling}"',
                 name=f"pd_{coupling}.toml", modes='["failure_free"]')
        o = opts(tmp_path / coupling)
        sz = _fake_sizing(p, o, lambda u: {"interactive": 1, "relaxed": 1})
        P.plan(p, opts(tmp_path / coupling, sizing=sz))
        c = pd.read_parquet(tmp_path / coupling / "candidates.parquet")
        assert (c["prefill_instance_type"] == c["decode_instance_type"]).all(), "same_type pairs"
        assert set(zip(c["prefill_tp"], c["decode_tp"])) == {(4, 4), (8, 4)}
        # k = 1 (+0) and 2 (+1): prefill = k*a*u_p, decode = k*b*u_d instances (ratio 1:2 of replicas).
        assert set(c["fleet_n"]) == {1, 2}
        for _, r in c.iterrows():
            k, rpi_p, rpi_d = r["fleet_n"], 8 // r["prefill_tp"], 8 // r["decode_tp"]
            lp = RoleLayout.on_instance(r["prefill_tp"], 1, 1, 8)
            ld = RoleLayout.on_instance(r["decode_tp"], 1, 1, 8)
            a, b, up, ud = S3.pd_units(lp, ld, "1:2")
            assert r["prefill_replicas"] == k * a * up * rpi_p and r["decode_replicas"] == k * b * ud * rpi_d
            assert 2 * r["prefill_replicas"] == r["decode_replicas"]
        pairs = set(zip(c["prefill_spot_count"], c["decode_spot_count"], c["fleet_n"]))
        if coupling == "same":
            assert all((sp == 0) == (sd == 0) for sp, sd, _ in pairs), "coupled spot fractions"
        else:
            assert any((sp == 0) != (sd == 0) for sp, sd, _ in pairs)
        assert set(c["prefill_standby"]) == {0} and set(c["decode_standby"]) <= {0, 1}


# ----------------------------------------------------------------- §3.10 levers / rules
def test_ff_rebill_plans_one_run_per_serving_group(tmp_path):
    p = spec(tmp_path, roles="replicas", tp="tp = [4]", search_extra='variant = ["bf16"]\nff_rebill = true',
             modes='["failure_free"]')
    P.plan(p, opts(tmp_path / "o"))
    lines = [json.loads(l) for l in (tmp_path / "o/plan.jsonl").read_text().splitlines()]
    c = pd.read_parquet(tmp_path / "o/candidates.parquet")
    # 2 spot fractions x 2 policies (replay@kill, drain@kill): one serving group; dedup keeps one OD table.
    assert len(lines) == 4, "one representative x 4 reps"
    reps = {l["meta"]["candidate_key"] for l in lines}
    assert len(reps) == 1
    rep_key = reps.pop()
    r = c.set_index("candidate_key").loc[rep_key]
    assert r["aggregated_spot_fraction"] == 1.0 and r["policy"] == "drain", "most spot, then first policy in spec order"
    sibs = {s["candidate_key"] for s in lines[0]["meta"]["ff_siblings"]}
    assert len(sibs) == 2 and rep_key not in sibs


def test_policy_scope_and_new_reduction_rules(tmp_path):
    p = spec(tmp_path, roles="replicas", tp="tp = [4, 8]", search_extra='variant = ["bf16", "fp8dyn"]')
    sp = P.load_spec(p, ROOT)
    ctx = P.build_context(sp, opts(tmp_path / "o"))
    cands = [c for c in P.enumerate_candidates(sp, ctx) if c.feasible]
    keep, _ = P.apply_reduction(cands, sp, [{"fix_policies": ["drain"], "except": "headline"}])
    assert len(keep) == len(cands)
    assert {c.scope for c in keep if c.table["policy"] == "replay"} == {"headline"}
    assert {c.scope for c in keep if c.table["policy"] == "drain"} == {"all"}
    assert all(c.scope == "all" for c in cands), "rules never mutate their input"
    keep, _ = P.apply_reduction(cands, sp, [{"fix": "variant", "value": "fp8dyn"}])
    assert keep and {c.variant for c in keep} == {"fp8dyn"}
    keep, _ = P.apply_reduction(cands, sp, [{"drop_types": ["p5.48xlarge"]}])
    assert keep == []
    with pytest.raises(P.PlanError):
        P.apply_reduction(cands, sp, [{"keep_first": "headroom", "n": 1}])
    # keep_first tp works with per-type TP tables.
    keep, _ = P.apply_reduction(cands, sp, [{"keep_first": "tp", "n": 1}])
    assert {c.roles["aggregated"].tp for c in keep} == {4}


def test_keep_first_headroom_and_replicas_refused(tmp_path):
    p = spec(tmp_path, tp="tp = [4]")
    o = opts(tmp_path / "o")
    sz = _fake_sizing(p, o, lambda u: {"interactive": 3, "relaxed": 3})
    sp = P.load_spec(p, ROOT)
    ctx = P.build_context(sp, o)
    cands = [c for c in P.enumerate_candidates(sp, ctx, sizing=json.loads(sz.read_text())) if c.feasible]
    keep, _ = P.apply_reduction(cands, sp, [{"keep_first": "headroom", "n": 1}])
    assert {c.extra["fleet_n"] for c in keep} == {3}
    with pytest.raises(P.PlanError, match="replicas"):
        P.apply_reduction(cands, sp, [{"keep_first": "replicas", "n": 1}])


# ----------------------------------------------------------------- §3.10 ff_rebill math
def _ff_row(table, bill_serving, n_inst, spot, pools_zone="us-east-1a", it="p5.48xlarge"):
    days = 0.5
    pools = {f"{it}|{pools_zone}|on_demand": {"exposure_instance_days": (n_inst - spot) * days, "pool_events": 0, "provider_losses": 0},
             f"{it}|{pools_zone}|spot": {"exposure_instance_days": spot * days, "pool_events": 0, "provider_losses": 0}}
    row = {"planner_key": "pk", "status": "ok", "run_dir": None, "meta_candidate_key": "rep", "candidate_id": "rep",
           "mode": "failure_free", "bill_serving": bill_serving, "bill_standby": 0.0, "bill_idle": 0.0,
           "bill_startup": 0.0, "bill_noticed": 0.0, "bill_refunded": 0.0, "bill_transfer": 0.0,
           "bill_total": bill_serving, "transfer_cost": 0.0, "cost": bill_serving, "completed_units": 100.0,
           "delivered_tokens": 1000.0, "n_slo__interactive": 90, "n_counted": 100, "per_pool": json.dumps(pools)}
    return pd.Series(row)


def test_rebill_row_prices():
    table = {"policy": "drain", "aggregated": {"instance_type": "p5.48xlarge", "tp": 4, "ep": 1, "replicas": 6,
                                                "spot_fraction": 1.0, "standby": 0}}
    cfg = {"provider": str(ROOT / "providers/aws.toml"), "environment": {"discount": 0.6}, "candidate": table}
    h = 12.0
    rep = _ff_row(table, 3 * h * 55.04 * 0.4, 3, 3)
    sib = dict(table, policy="replay", aggregated=dict(table["aggregated"], spot_fraction=1 / 3))
    out = FR.rebill_row(rep, cfg, "sib", sib)
    assert math.isclose(out["cost"], h * (2 * 55.04 + 55.04 * 0.4), rel_tol=1e-12)
    assert out["n_slo__interactive"] == 90 and out["meta_candidate_key"] == "sib" and out["policy"] == "replay"
    pools = json.loads(out["per_pool"])
    assert pools["p5.48xlarge|us-east-1a|on_demand"]["exposure_instance_days"] == 1.0
    assert math.isclose(out["usd_per_completed_unit"], out["cost"] / 100.0)


def test_rebill_row_rescales_daily_blocks():
    """Σ daily[].cost = cost must survive re-billing (the daily-sum invariant)."""
    table = {"policy": "drain", "aggregated": {"instance_type": "p5.48xlarge", "tp": 4, "ep": 1, "replicas": 6,
                                                "spot_fraction": 1.0, "standby": 0}}
    cfg = {"provider": str(ROOT / "providers/aws.toml"), "environment": {"discount": 0.6}, "candidate": table}
    c = 12.0 * 3 * 55.04 * 0.4
    rep = _ff_row(table, c, 3, 3)
    rep["daily"] = json.dumps([{"day": 0, "cost": 0.25 * c, "n_counted": 10, "n_slo": {"interactive": 9}, "partial": False},
                               {"day": 1, "cost": 0.75 * c, "n_counted": 30, "n_slo": {"interactive": 27}, "partial": True}])
    sib = dict(table, policy="replay", aggregated=dict(table["aggregated"], spot_fraction=1 / 3))
    out = FR.rebill_row(rep, cfg, "sib", sib)
    days = json.loads(out["daily"])
    assert math.isclose(sum(b["cost"] for b in days), out["cost"], rel_tol=1e-12)
    assert math.isclose(days[0]["cost"] / days[1]["cost"], 1 / 3, rel_tol=1e-12)
    assert days[0]["n_slo"] == {"interactive": 9}  # serving columns unchanged


def test_rebill_row_daily_keeps_transfer_and_writes_no_nan():
    """Non-itemized transfer (cost = bill_total + transfer_cost) is not rescaled per day; an
    undefined billed-cost ratio writes null day costs, never JSON NaN."""
    table = {"policy": "drain", "aggregated": {"instance_type": "p5.48xlarge", "tp": 4, "ep": 1, "replicas": 6,
                                                "spot_fraction": 1.0, "standby": 0}}
    cfg = {"provider": str(ROOT / "providers/aws.toml"), "environment": {"discount": 0.6}, "candidate": table}
    c = 12.0 * 3 * 55.04 * 0.4
    rep = _ff_row(table, c, 3, 3)
    rep["transfer_cost"] = 8.0
    rep["cost"] = c + 8.0
    rep["daily"] = json.dumps([{"day": 0, "cost": 0.5 * (c + 8.0)}, {"day": 1, "cost": 0.5 * (c + 8.0)}])
    sib = dict(table, policy="replay", aggregated=dict(table["aggregated"], spot_fraction=1 / 3))
    out = FR.rebill_row(rep, cfg, "sib", sib)
    days = json.loads(out["daily"])
    assert math.isclose(out["cost"], out["bill_total"] + 8.0, rel_tol=1e-12)
    assert math.isclose(sum(b["cost"] for b in days), out["cost"], rel_tol=1e-12)
    assert math.isclose(days[0]["cost"], 0.5 * out["bill_total"] + 4.0, rel_tol=1e-12)
    # Zero billed cost turning non-zero: undefined ratio -> null, and the JSON stays standard.
    rep0 = _ff_row(table, 0.0, 3, 3)
    rep0["daily"] = json.dumps([{"day": 0, "cost": 0.0}])
    rep0["bill_serving"] = 0.0
    out0 = FR.rebill_row(rep0, cfg, "sib", sib)
    assert "NaN" not in out0["daily"]


def test_rebill_row_total_treats_refunded_as_a_credit():
    table = {"policy": "drain", "aggregated": {"instance_type": "p5.48xlarge", "tp": 4, "ep": 1, "replicas": 6,
                                                "spot_fraction": 1.0, "standby": 0}}
    cfg = {"provider": str(ROOT / "providers/aws.toml"), "environment": {"discount": 0.6}, "candidate": table}
    rep = _ff_row(table, 100.0, 3, 3)
    rep["bill_refunded"] = 10.0
    rep["bill_total"] = rep["cost"] = 90.0
    out = FR.rebill_row(rep, cfg, "sib", dict(table, policy="replay"))
    assert math.isclose(out["bill_total"], 90.0) and math.isclose(out["cost"], 90.0)


def _audit_rebill_case(standby=0):
    table = {"policy": "drain", "aggregated": {"instance_type": "p5.48xlarge", "tp": 4, "ep": 1, "replicas": 6,
                                                "spot_fraction": 0.0, "standby": standby}}
    cfg = {"provider": str(ROOT / "providers/aws.toml"), "environment": {"discount": 0.6}, "candidate": table}
    sib = dict(table, aggregated=dict(table["aggregated"], spot_fraction=1.0))
    return table, cfg, sib, FR.rebill_factors(cfg, sib)["aggregated"]


def test_audit_rebill_daily_transfer_stays_on_its_day(tmp_path):
    """Results audit: $100 compute per day, $100 transfer on day 2, compute rebilled at the spot
    discount → true daily costs $40 / $140 (not the proportional $60 / $120)."""
    table, cfg, sib, (fa, _) = _audit_rebill_case()
    assert math.isclose(fa, 0.4, rel_tol=1e-9)
    (tmp_path / "outputs.json").write_text("{}")
    pd.DataFrame({"t_lo": [0.0, 86400.0 + 60.0], "dt_s": [60.0, 60.0], "transfer_usd": [0.0, 100.0],
                  "in_window": [True, True]}).to_parquet(
        tmp_path / "ts_fleet.parquet")
    rep = _ff_row(table, 200.0, 3, 0)
    rep["run_dir"], rep["t_warm_s"] = str(tmp_path), 0.0
    rep["bill_transfer"], rep["bill_total"], rep["cost"] = 100.0, 300.0, 300.0
    rep["daily"] = json.dumps([{"day": 0, "cost": 100.0}, {"day": 1, "cost": 200.0}])
    out = FR.rebill_row(rep, cfg, "sib", sib)
    days = json.loads(out["daily"])
    assert [round(b["cost"], 9) for b in days] == [40.0, 140.0]
    assert math.isclose(sum(b["cost"] for b in days), out["cost"]) and out["daily_rebill"] == "exact"
    # Without the series: the proportional split, labelled approximate.
    (tmp_path / "outputs.json").unlink()
    out = FR.rebill_row(rep, cfg, "sib", sib)
    assert out["daily_rebill"].startswith("approximate")


@pytest.mark.parametrize("with_dt", [True, False])
def test_review_rebill_transfer_bin_straddling_a_day_boundary_is_approximate(tmp_path, with_dt):
    """Review of the audit fixes: t_warm = 5 s and 10 s bins put the day boundary at 86,405 s inside
    the bin starting at 86,400 s; a charge there (e.g. at 86,406 s, day 1) is binned to day 0, so the
    split is labelled approximate, never exact. A bin starting on or after the boundary is exact."""
    table, cfg, sib, _ = _audit_rebill_case()
    (tmp_path / "outputs.json").write_text("{}")
    rep = _ff_row(table, 200.0, 3, 0)
    rep["run_dir"], rep["t_warm_s"] = str(tmp_path), 5.0
    rep["bill_transfer"], rep["bill_total"], rep["cost"] = 100.0, 300.0, 300.0
    rep["daily"] = json.dumps([{"day": 0, "cost": 200.0}, {"day": 1, "cost": 100.0}])
    for t_hit, label in ((86400.0, "approximate"), (86410.0, "exact")):
        frame = {"t_lo": [5.0, 15.0, t_hit], "transfer_usd": [0.0, 0.0, 100.0], "in_window": [True, True, True]}
        if with_dt:
            frame["dt_s"] = [10.0, 10.0, 10.0]
        pd.DataFrame(frame).to_parquet(tmp_path / "ts_fleet.parquet")
        got, n = FR.daily_transfer(tmp_path, 5.0)
        assert got == {0 if t_hit < 86405.0 else 1: 100.0} and n == (1 if label == "approximate" else 0)
        out = FR.rebill_row(rep, cfg, "sib", sib)
        assert out["daily_rebill"].startswith(label), out["daily_rebill"]
        assert math.isclose(sum(b["cost"] for b in json.loads(out["daily"])), out["cost"])


def test_audit_rebill_standby_startup_at_the_standby_price(tmp_path):
    """A standby instance's boot / weight load is billed as ``startup``: it rescales by the
    standby factor, not the active one."""
    table, cfg, sib, (fa, fs) = _audit_rebill_case(standby=1)
    assert not math.isclose(fa, fs)
    inst = [{"id": 0, "role": "aggregated", "standby": False, "bill": {"serving": 300.0, "total": 300.0}},
            {"id": 1, "role": "aggregated", "standby": True, "bill": {"standby": 50.0, "startup": 20.0, "total": 70.0}}]
    (tmp_path / "instances.jsonl").write_text("".join(json.dumps(i) + "\n" for i in inst))
    rep = _ff_row(table, 300.0, 3, 0)
    rep["run_dir"] = str(tmp_path)
    rep["bill_standby"], rep["bill_startup"], rep["bill_total"], rep["cost"] = 50.0, 20.0, 370.0, 370.0
    out = FR.rebill_row(rep, cfg, "sib", sib)
    assert math.isclose(out["bill_startup"], 20.0 * fs) and math.isclose(out["bill_serving"], 300.0 * fa)
    assert math.isclose(out["bill_standby"], 50.0 * fs)


def _bin():
    for root in (ROOT, main_checkout(ROOT)):
        b = root / "bin/spotlab-run"
        if b.exists():
            return b
    return None


@pytest.mark.skipif(_bin() is None, reason="spotlab-run not built (tools/cargo_shared.sh build ...)")
def test_ff_rebill_acceptance_real_run_equals_rebilled_row(tmp_path):
    """search-v3 §3.10 acceptance: for a sibling, a real failure-free run equals the re-billed row
    (exact up to floating-point summation order)."""
    text = EXAMPLE.read_text().replace('instance_types = ["p5.48xlarge", "g6e.xlarge"]', 'instance_types = ["p5.48xlarge"]')
    text = text.replace("tp = [1, 2, 3]", "tp = [1]").replace("spot_fraction = [1.0]", "spot_fraction = [1.0, 0.5]")
    text = text.replace('policy = ["drain"]', 'policy = ["drain", "replay"]').replace("t_end_s = 120", "t_end_s = 60")
    text = text.replace("replicas = [8]", "replicas = [16]")  # 2 instances: spot 0.5 = 1 on-demand + 1 spot
    p = tmp_path / "s.toml"
    p.write_text(text)
    P.plan(p, P.Options(root=ROOT, data_root=ROOT, out=tmp_path / "plan", coverage=[]))
    lines = [json.loads(l) for l in (tmp_path / "plan/plan.jsonl").read_text().splitlines()]
    cfgs = [tomllib.loads((tmp_path / "plan" / l["toml"]).read_text()) for l in lines if l["rep"] == 0]
    rep_cfg = next(c for c in cfgs if c["candidate"]["aggregated"]["spot_fraction"] == 1.0
                   and c["candidate"]["policy"] == "drain")
    assert rep_cfg["candidate"]["aggregated"]["spot_fraction"] == 1.0
    sib_table = dict(rep_cfg["candidate"], policy="replay",
                     aggregated=dict(rep_cfg["candidate"]["aggregated"], spot_fraction=0.5))
    import tomli_w

    dirs = {}
    for name, cfg in (("rep", rep_cfg), ("sib", dict(rep_cfg, candidate=sib_table))):
        d = tmp_path / name
        d.mkdir()
        (d / "in.toml").write_text(tomli_w.dumps(cfg))
        r = subprocess.run([str(_bin()), str(d / "in.toml"), str(d)], capture_output=True, text=True, cwd=ROOT, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        dirs[name] = d
    rep_row = pd.Series(L.row_for_run(dirs["rep"], {"planner_key": "pk", "meta": {}}))
    real = L.row_for_run(dirs["sib"], {"planner_key": "pk2", "meta": {}})
    re = FR.rebill_row(rep_row, tomllib.loads((dirs["rep"] / "run.toml").read_text()), "sib", sib_table)
    assert real["n_slo__interactive"] == re["n_slo__interactive"] and real["n_counted"] == re["n_counted"]
    for k in ("cost", "bill_total", "bill_serving", "bill_standby"):
        assert math.isclose(real[k], re[k], rel_tol=1e-12, abs_tol=1e-9), (k, real[k], re[k])
    assert real["bill_serving"] != rep_row["bill_serving"], "the sibling's bill really differs"
    # Daily blocks too (the daily-sum invariant and per-day costs).
    rd, ed = json.loads(real["daily"]), json.loads(re["daily"])
    assert [b["day"] for b in rd] == [b["day"] for b in ed]
    for a, b in zip(rd, ed):
        assert math.isclose(a["cost"], b["cost"], rel_tol=1e-12, abs_tol=1e-9), (a, b)


# ----------------------------------------------------------------- §3.11 ledger meta re-join
def test_ledger_rejoins_meta_and_drops_sizing_rows(tmp_path):
    plan = tmp_path / "plan"
    plan.mkdir()
    (plan / "plan.jsonl").write_text(json.dumps({"planner_key": "a", "meta": {"mode": "failure_free", "candidate_key": "c1",
                                                                              "cell": "main"}}) + "\n")
    entries = [{"planner_key": "a", "status": "ok", "meta": {"stage": "sizing", "candidate_key": "c1", "n": 3}},
               {"planner_key": "b", "status": "ok", "meta": {"stage": "sizing", "candidate_key": "c0", "n": 2}},
               {"planner_key": "c", "status": "ok", "meta": {"mode": "failure_free"}}]
    out = L.rejoin_meta(entries, L.plan_meta(plan))
    assert [e["planner_key"] for e in out] == ["a", "c"]
    assert out[0]["meta"] == {"mode": "failure_free", "candidate_key": "c1", "cell": "main"}
    assert [e["planner_key"] for e in L.rejoin_meta(entries, None)] == ["c"]
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "index.jsonl").write_text("".join(json.dumps(dict(e, plan_dir=str(plan))) + "\n" for e in entries))
    assert L.find_plan_dir(runs, L.read_index(runs)) == plan


def test_ledger_is_scoped_to_its_plan(tmp_path):
    """A runs dir shared by two plans of the same candidate/cell/rep (e.g. another KV capacity,
    so other planner keys): the ledger keeps only its plan's keys (named, or the one plan found
    from the index), and the other plan's run dirs are not picked up as unindexed runs either.
    Index entries of several existing plans and no named plan raise; a named plan without
    plan.jsonl raises."""
    meta = {"mode": "failure_free", "candidate_key": "c1", "cell": "main", "rep": 0}
    plans = {}
    for name, key in (("plan", "new"), ("plan_old", "old")):
        plans[key] = tmp_path / name
        plans[key].mkdir()
        (plans[key] / "plan.jsonl").write_text(json.dumps({"planner_key": key, "meta": meta}) + "\n")
    runs = tmp_path / "runs"
    for k in ("new", "old"):
        (runs / k).mkdir(parents=True)
        (runs / k / "manifest.json").write_text(json.dumps({"run_id": k}))

    def index(plan_of):
        (runs / "index.jsonl").write_text("".join(
            json.dumps({"planner_key": k, "status": "ok", "dir": k, "run_id": k, "meta": meta,
                        "plan_dir": str(plan_of[k])}) + "\n" for k in ("old", "new")))

    def keys(plan_dir):
        return [(e and e["planner_key"], d.name) for e, d in L._discover_runs(runs, plan_dir)]

    index({"old": plans["new"], "new": plans["new"]})  # re-planned in place: one plan recorded
    assert keys(plans["new"]) == [("new", "new")]
    assert keys(None) == [("new", "new")]
    index({"old": tmp_path / "worker/plan", "new": plans["new"]})  # a burst worker's path: not here
    assert keys(None) == [("new", "new")]
    index(plans)  # two plans recorded
    with pytest.raises(L.MultiplePlansError, match="--plan"):
        keys(None)
    assert keys(plans["old"]) == [("old", "old")]
    with pytest.raises(FileNotFoundError, match="plan.jsonl"):
        keys(tmp_path / "missing")


def test_ledger_cli_takes_plan(tmp_path, monkeypatch):
    from analysis.__main__ import main as analysis_main

    seen = []
    monkeypatch.setattr(L, "build", lambda runs, plan_dir=None: seen.append(plan_dir) or pd.DataFrame())
    monkeypatch.setattr(L, "write", lambda df, path: None)
    analysis_main(["ledger", str(tmp_path), "--plan", str(tmp_path / "a")])
    analysis_main(["ledger", str(tmp_path), "--plan", str(tmp_path / "a"), "--plan", str(tmp_path / "b")])
    analysis_main(["ledger", str(tmp_path)])
    assert seen == [tmp_path / "a", [tmp_path / "a", tmp_path / "b"], None]


def test_outputs_cli_plan_is_repeatable(tmp_path, monkeypatch):
    from analysis import outputs as O

    seen = []
    out = tmp_path / "idx.parquet"
    pd.DataFrame({"x": [1]}).to_parquet(out)
    monkeypatch.setattr(O, "write_index", lambda runs, o, plan: seen.append(("index", plan)) or out)
    monkeypatch.setattr(O, "compact", lambda runs, o, t, legacy, plan_dir: seen.append(("compact", plan_dir)) or {})
    a, b = tmp_path / "a", tmp_path / "b"
    O.main(["index", str(tmp_path), "--plan", str(a), "--plan", str(b)])
    O.main(["index", str(tmp_path), "--plan", str(a)])
    O.main(["compact", str(tmp_path), "--out", str(tmp_path / "c"), "--plan", str(a), "--plan", str(b)])
    O.main(["compact", str(tmp_path), "--out", str(tmp_path / "c")])
    assert seen == [("index", [a, b]), ("index", a), ("compact", [a, b]), ("compact", None)]


# ----------------------------------------------------------------- §3.12 reporting
def _synthetic_ledger():
    rows = []
    # cell X failure (long_horizon) + paired ff cell F; variants bf16 and fp8dyn; 2 sel + 2 ho reps.
    specs = {"b1": ("", 1.0, 10.0), "b2": ("", 0.0, 12.0), "f1": ("fp8dyn", 1.0, 8.0), "f2": ("fp8dyn", 0.0, 9.0)}
    for cand, (var, sf, cost) in specs.items():
        for rep in range(4):
            split = "selection" if rep < 2 else "heldout"
            for mode, cell, c in (("failure_free", "F", cost), ("long_horizon", "X", cost * (1.3 if sf else 1.0))):
                rows.append({"meta_candidate_key": cand, "status": "ok", "mode": mode, "split": split, "rep": rep,
                             "meta_cell": cell, "meta_ff_cell": "F" if mode == "long_horizon" else None,
                             "cost": c + 0.1 * rep, "n_slo__interactive": 100, "n_counted": 100, "variant": var,
                             "aggregated_spot_fraction": sf, "aggregated_standby": 0, "policy": "drain",
                             "replace_at": "kill"})
    return pd.DataFrame(rows)


def test_regret_by_variant_and_f1_envelope():
    df = _synthetic_ledger()
    rv = E.regret_by_variant(df, "X", "interactive", 0.9, resamples=50)
    assert list(rv["variant"]) == ["default", "fp8dyn", "default+fp8dyn"]
    assert list(rv["table"]) == ["headline", "headline", "pooled"]
    assert rv.iloc[2]["label"] == E.FP8_EQUIVALENCE_LABEL
    assert rv.iloc[0]["c_A"] in ("b1", "b2") and rv.iloc[1]["c_A"] in ("f1", "f2")
    df2 = df.copy()
    df2.loc[df2["variant"] == "fp8dyn", "variant"] = "fp8"
    rv2 = E.regret_by_variant(df2, "X", "interactive", 0.9, resamples=50)
    assert list(rv2["table"]) == ["headline", "sensitivity"], "fp8 is never pooled"
    env = E.f1_envelope(df, "interactive", 0.9)
    spot = env[(env["mode"] == "long_horizon") & (env["spot_class"] == "1")].iloc[0]
    assert spot["chosen"] == "f1"
    # Evaluated on held-out reps (2, 3), not the selection reps.
    assert math.isclose(spot["J"], ((8.0 * 1.3 + 0.2) + (8.0 * 1.3 + 0.3)) / 200.0)
    assert math.isclose(spot["J_sel"], ((8.0 * 1.3) + (8.0 * 1.3 + 0.1)) / 200.0)
    od = env[env["policy_label"] == "all_on_demand"].iloc[0]
    assert od["chosen"] == "f2" and od["mode"] == "failure_free"


def test_headroom_boundary_flag():
    cands = pd.DataFrame({"candidate_key": ["a", "b", "c"], "unit_key": ["u", "u", "v"], "fleet_n": [3, 4, 2]})
    rows = E.flag_headroom_boundary([{"c_F": "b", "notes": ""}, {"c_F": "a", "notes": ""}, {"c_F": None}], cands)
    assert [r["cF_at_headroom_boundary"] for r in rows] == [True, False, False]
    assert "lower bound" in rows[0]["notes"]


def test_moe_ep_enumerated_only_at_coverage_values():
    c = ctx3("gpt-oss-120b", timing={"precision": "mxfp4"}, variants=False)
    sp = {"model": "gpt-oss-120b", "search": {"aggregated": {"instance_types": ["p5.48xlarge"], "tp": [4],
                                                              "ep": "divisors_of_tp"}}}
    shapes = S3.enumerate_shapes(sp, c, [""], ["vllm_default"])
    assert sorted(s.rc.ep for s in shapes) == [1, 4]
    # Dense models never expand EP.
    sp["search"]["aggregated"]["ep"] = "divisors_of_tp"
    assert [s.rc.ep for s in S3.enumerate_shapes(sp, ctx3(), ["bf16"], ["vllm_default"])] == [1]


def test_v2_run_configs_have_no_v3_keys(tmp_path):
    P.plan(EXAMPLE, opts(tmp_path / "o"))
    for f in (tmp_path / "o/runs").iterdir():
        cfg = tomllib.loads(f.read_text())
        assert not {"variant", "scheduler_profile"} & set(cfg["candidate"])
        assert not {"long_prefill_token_threshold", "enable_prefix_caching"} & set(cfg["engine"]["scheduler"])


@pytest.mark.skipif(_bin() is None, reason="spotlab-run not built")
def test_v3_run_config_accepted_by_spotlab_run(tmp_path):
    """A v3 config ([candidate] variant, v3 scheduler keys, prefix caching off) runs, and the
    manifest's candidate_id equals the planner's candidate key."""
    p = spec(tmp_path, roles="replicas", tp="tp = [4]", search_extra='variant = ["fp8dyn"]',
             timing_extra="chunk_size = 2048", modes='["failure_free"]')
    p.write_text(p.read_text().replace("t_end_s = 120", "t_end_s = 30").replace("prefix_caching = true",
                                                                               "prefix_caching = false"))
    P.plan(p, opts(tmp_path / "o"))
    line = json.loads((tmp_path / "o/plan.jsonl").read_text().splitlines()[0])
    cfg = tomllib.loads((tmp_path / "o" / line["toml"]).read_text())
    assert cfg["candidate"]["variant"] == "fp8dyn"
    assert cfg["engine"]["scheduler"]["enable_prefix_caching"] is False
    assert cfg["engine"]["scheduler"]["long_prefill_token_threshold"] == 2048
    d = tmp_path / "run"
    d.mkdir()
    r = subprocess.run([str(_bin()), str(tmp_path / "o" / line["toml"]), str(d)], capture_output=True, text=True,
                       cwd=ROOT, timeout=600)
    if r.returncode != 0 and "unknown field" in r.stderr and "enable_prefix_caching" in r.stderr:
        pytest.skip("spotlab-run predates enable_prefix_caching (rebuild bin/)")
    assert r.returncode == 0, r.stderr[-2000:]
    m = json.loads((d / "manifest.json").read_text())
    assert m["candidate_id"] == line["meta"]["candidate_key"]


# ----------------------------------------------------------------- spec axis identity (review H1)
def _spec_cand(spec_name: str, sf: float, policy: str) -> "P.Candidate":
    rc = RoleChoice("aggregated", "p5.48xlarge", 1, 1, 1, 8, sf, 0, False, "bf16", "", spec_name)
    table = {"policy": policy, "variant": "bf16", "scheduler_profile": "vllm_default", "aggregated": rc.table()}
    res = RoleResult(True, layout=RoleLayout(1, 1, 1, 1, markets=MarketCounts.from_fraction(8, sf, 0)))
    key = id_of(_id_table(table, {"aggregated": rc}))
    return P.Candidate(key, table, {"aggregated": rc}, {"aggregated": res}, True, [])


def test_spec_variants_never_share_ff_group_or_dedup():
    """Review H1: speculation lives in RoleChoice.spec, not in the table. Spec-on and spec-off
    candidates must neither share a failure-free re-billing group nor be on-demand deduped."""
    cands = [_spec_cand(s, sf, pol) for s in ("off", "eagle3-3", "ngram-3") for sf in (0.0, 1.0)
             for pol in ("drain", "replay")]
    assert len({c.key for c in cands}) == len(cands)
    sp = {"search": {"aggregated": {}, "policy": ["drain", "replay"]}}
    rep_of, _ = P.ff_rebill_groups(sp, cands)
    spec_of = {c.key: c.roles["aggregated"].spec for c in cands}
    assert all(spec_of[k] == spec_of[r] for k, r in rep_of.items()), "a failure-free group spans spec values"
    assert len(set(rep_of.values())) == 3, "one serving group per spec value"
    keep, log = P.dedup_on_demand(cands)
    od = [c for c in keep if c.spot_fleet() == 0]
    assert sorted(c.roles["aggregated"].spec for c in od) == ["eagle3-3", "ngram-3", "off"]
    assert len([l for l in log if l.startswith("on_demand_duplicate")]) == 3


def test_dedup_on_demand_never_keeps_only_an_oracle():
    """Round-2 review C2: an ``oracle_*`` policy table sorting first must not be the one row that
    stands in for an all-on-demand fleet (oracles are reference-only and never selectable)."""
    import dataclasses

    base = [_spec_cand("off", 0.0, pol) for pol in ("oracle_admission", "drain", "replay")]
    keys = {"oracle_admission": "0-oracle", "drain": "1-drain", "replay": "2-replay"}
    cands = [dataclasses.replace(c, key=keys[c.table["policy"]]) for c in base]
    keep, log = P.dedup_on_demand(cands)
    assert [c.table["policy"] for c in keep] == ["drain"]
    assert sorted(l.split()[1] for l in log if l.startswith("on_demand_duplicate")) == ["0-oracle", "2-replay"]


def test_mixed_discount_trace_plan(tmp_path, caplog):
    binary = Path(os.environ.get("SPOTLAB_RUN", ROOT / "bin/spotlab-run"))
    if not binary.exists():
        pytest.skip("spotlab-run has not been built")
    prices = ROOT / "tools/tests/fixtures/pricing/spot.jsonl"
    provider = _provider_with_twin(tmp_path, nic_same=True)
    p = spec(tmp_path, roles="replicas", tp="tp = [4, 8]", types='["p5.48xlarge", "p5twin.48xlarge"]',
             provider=str(provider), search_extra='variant = ["bf16"]\nff_rebill = true',
             env_extra='pricing = [{model = "discount"}, {model = "trace", rows = "' + str(prices) + '"}]', modes='["failure_free"]')
    p.write_text(p.read_text().replace("h_per_instance_day = [3, 10]", "h_per_instance_day = 3")
                 .replace("discount = [0.6]\n", ""))
    out = tmp_path / "o"
    summary = P.plan(p, opts(out, spotlab_bin=binary))
    assert len(summary["cells"]) == 2
    lines = [json.loads(line) for line in (out / "plan.jsonl").read_text().splitlines()]
    legacy = [line for line in lines if line["meta"]["axes"]["environment.pricing"]["model"] == "discount"]
    trace = [line for line in lines if line["meta"]["axes"]["environment.pricing"]["model"] == "trace"]
    # Two TP choices × two types, three candidates per group after on-demand policy dedup,
    # and four reps per cell. Shared shapes cannot prune the more expensive type.
    groups, candidates, reps = 4, 12, 4
    assert len(legacy) == groups * reps
    assert len(trace) == candidates * reps
    assert len(lines) == (groups + candidates) * reps
    assert len({line["meta"]["cell"] for line in legacy}) == len({line["meta"]["cell"] for line in trace}) == 1
    assert {line["planner_key"] for line in legacy}.isdisjoint(line["planner_key"] for line in trace)
    for rep in range(reps):
        trace_keys = {line["meta"]["candidate_key"] for line in trace if line["rep"] == rep}
        represented = []
        for line in legacy:
            if line["rep"] == rep:
                meta = line["meta"]
                assert len(meta["ff_siblings"]) == 2
                represented.extend([meta["candidate_key"], *(s["candidate_key"] for s in meta["ff_siblings"])])
        assert len(represented) == len(trace_keys)
        assert set(represented) == trace_keys
    for line in legacy:
        cfg = tomllib.loads((out / line["toml"]).read_text())
        for sibling in line["meta"]["ff_siblings"]:
            FR.require_rebill_eligible(cfg, sibling["table"])
    assert all("ff_siblings" not in line["meta"] for line in trace)
    assert "dominance_disabled" in caplog.text and "trace" in caplog.text


def test_ineligible_ff_alias_keeps_headline_siblings_as_real_runs(tmp_path):
    p = spec(
        tmp_path, roles="replicas", tp="tp = [4]", modes='["failure_free"]',
        search_extra='variant = ["bf16"]\nff_rebill = true\n'
                     'policy_scope = {fix_policies = ["drain"], except = "headline"}',
        env_extra='availability = ["always", "windowed"]\n'
                  'unavailable = {params = "spotlab/tests/fixtures/availability/params_v3.json"}',
    )
    p.write_text(p.read_text().replace("h_per_instance_day = [3, 10]", "h_per_instance_day = 3")
                 .replace("headline_cells = [{ h_per_instance_day = 10 }]",
                          'headline_cells = [{ availability = "always" }]'))
    out = tmp_path / "o"
    summary = P.plan(p, opts(out))
    assert len(summary["cells"]) == 2
    assert len({cell["ff_cell"] for cell in summary["cells"]}) == 1
    lines = [json.loads(line) for line in (out / "plan.jsonl").read_text().splitlines()]
    # Both drain fleets and the headline-only spot replay fleet are real runs.
    assert len(lines) == 3 * 4
    assert all("ff_siblings" not in line["meta"] for line in lines)
    assert all(line["meta"]["ff_rebill_eligible"] is False for line in lines)


@pytest.mark.parametrize("output", ["fleet_mix = true", "subwindow_s = 21600.0",
                                    "fleet_mix = true\nsubwindow_s = 21600.0"])
def test_output_flags_keep_failure_free_siblings_as_real_runs(tmp_path, output):
    p = spec(tmp_path, roles="replicas", tp="tp = [4]", modes='["failure_free"]',
             search_extra='variant = ["bf16"]\nff_rebill = true', env_extra='availability = "always"')
    p.write_text(p.read_text().replace("h_per_instance_day = [3, 10]", "h_per_instance_day = 10")
                 .replace("spot_fraction = [0.0, 1.0]", "spot_fraction = [0.5, 1.0]")
                 .replace('policy = ["drain", "replay"]', 'policy = ["drain"]')
                 + f"\n[outputs]\n{output}\n")
    out = tmp_path / "plan"
    P.plan(p, opts(out))
    rows = [json.loads(line) for line in (out / "plan.jsonl").read_text().splitlines()]
    assert len(rows) == 8
    assert len({row["meta"]["candidate_key"] for row in rows}) == 2
    for row in rows:
        assert row["status"] == "planned"
        assert row["meta"]["ff_rebill_eligible"] is False
        assert "ff_siblings" not in row["meta"]


def test_semantic_run_identity_refuses_mixed_rebill_eligibility(tmp_path, monkeypatch):
    from tools.planner.plan import stages

    runs = {
        key: stages.PlannedRun(key, "planned", "", {"schema": "run.v3"}, meta)
        for key, meta in (("headline", {"ff_siblings": ["sibling"]}),
                          ("other", {"ff_rebill_eligible": False}))
    }
    identity = {"run_id": "same", "candidate_id": "candidate", "inputs": {}}
    monkeypatch.setattr(stages, "identity_batch", lambda *args: [identity, identity])
    with pytest.raises(stages.PlanError, match="conflicting ff_rebill_eligible.*same"):
        stages.resolve_run_identities(runs, opts(tmp_path))


@pytest.mark.parametrize("bad", [
    {"slo": {"interactive": {"n_slo": 10, "q": 1.0}}},
    {"window": [0.0, float("inf")]},
    {"n_counted": float("inf")},
])
def test_round3_sizing_retry_uses_required_slos_and_finite_summary(tmp_path, monkeypatch, bad):
    from tools.planner import runner as R

    runs = tmp_path / "runs"
    (runs / "cached").mkdir(parents=True)
    file = runs / "cached" / "summary.json"
    slos = ["interactive", "relaxed"]
    good = {"window": [0.0, 1.0], "n_counted": 10, "slo": {s: {"n_slo": 10, "q": 1.0} for s in slos}}
    file.write_text(json.dumps(dict(good, **bad)))
    R.append_index(runs, {"planner_key": "k", "status": "ok", "dir": "cached"})
    executed = []

    class FakeRunner:
        def __init__(self, opts):
            pass

        def _execute(self, todo, index):
            executed.extend(row["planner_key"] for row in todo)
            file.write_text(json.dumps(good))

    monkeypatch.setattr(R, "Runner", FakeRunner)
    probes = [{"planner_key": "k", "config": {"windows": {"t_end_s": 10.0}, "slo": [{"name": s} for s in slos]},
               "meta": {"rep": 0, "split": "selection"}}]
    before = SZ.runner_run_fn(tmp_path / "plan", runs, tmp_path / "bin")(probes)
    assert executed == []
    after = SZ.runner_run_fn(tmp_path / "plan", runs, tmp_path / "bin", retry_errors=True)(probes)
    assert executed == ["k"] and after["k"]["summary"] == good
    assert SZ.summary_problem(before["k"]["summary"], slos) is not None
