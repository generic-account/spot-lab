"""PP package 6, planner side (docs/design/pp.md §4, §7): the `pp` search axis and
`multi_instance = "pp"` gating, stage layout and rank-local memory, feasibility, whole-group
counts and P/D sizing, PP identity and dominance, and PP run configs."""
import json
import math
import tomllib
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from tools.planner import catalog as C
from tools.planner import plan as P
from tools.planner import pp as PPL
from tools.planner import search3 as S3
from tools.planner import sizing as SZ
from tools.planner.feasibility import Context, RoleChoice, check_role, check_shape
from tools.planner.ids import id_of
from tools.planner.layout import MarketCounts, RoleLayout
from tools.planner.plan.candidates import _id_table
from tools.tests.test_search_v3 import PROVIDER, REG, ROOT, V3, _fake_sizing, ctx3, opts

GB = 1e9
L40S = PROVIDER["g6e.2xlarge"].hbm_gib_per_gpu * C.GIB


def pp_rc(it="g6e.2xlarge", tp=1, ep=1, pp=2, replicas=0, sf=0.0, standby=0, variant="", role="aggregated", **kw):
    return RoleChoice(role, it, tp, ep, pp, replicas, sf, standby, kw.pop("dpa", False), variant, "",
                      kw.pop("spec", "off"), "pp" if pp > 1 else "")


def fixture_ctx(tmp_path, *, kv_heads=4, heads=64, layers=94, params=235e9, experts=128, family="moe",
                max_unit=32768, max_seq=32768, pp=True, hidden=4096):
    """A Qwen3-235B-A22B-shaped BF16 fixture (the registry carries only the FP8 checkpoint)."""
    routing = f"routing = {{ routed_experts = {experts}, experts_per_token = 8 }}\n" if experts else ""
    toml = (f'name = "fixture"\nhidden_dim = {hidden}\nmax_seq_len = {max_seq}\nattention_precision = "bf16"\n\n'
            f'[[weights]]\nprecision = "bf16"\nactive_params = 22000000000\nresident_params = {int(params)}\n{routing}\n'
            f'[[layers]]\nkind = "attention"\ncount = {layers}\nheads = {heads}\nhead_dim = 128\n'
            f'kv_heads = {kv_heads}\nkv_precision = "bf16"\n')
    p = tmp_path / f"fixture_{kv_heads}_{heads}_{experts}.toml"
    p.write_text(toml)
    entry = {"family": family, "coverage_label": "fixture", "il_toml": str(p)}
    if pp:
        entry["pp"] = {"vocab_size": 151936, "tie_word_embeddings": False, "embedding_precision": "bf16"}
    tm = {"backend": "vllm", "backend_version": "0.32.0", "precision": "bf16", "kv_block_size": 16}
    wl = {"meta": {"max_context": max_seq}, "max_unit_tokens": max_unit, "mean_unit_tokens": 4000.0}
    return Context(ROOT, PROVIDER, C.load_il_model(p), entry, None, tm, wl, REG, v3=True)


# ----------------------------------------------------------------- layout rules (pp.md §2.4, §4)
def test_stage_layers_follow_vllm_get_pp_indices():
    assert PPL.stage_layers(80, 3) == [27, 27, 26]
    assert PPL.stage_layers(80, 4) == [20, 20, 20, 20]
    # Remainder to stages -2, -3, ... never the last.
    assert PPL.stage_layers(94, 12) == [7] + [8] * 10 + [7]
    assert PPL.stage_layers(94, 13) == [7] * 9 + [8, 8, 8, 7]
    assert PPL.stage_layers(5, 5) == [1] * 5 and PPL.stage_layers(7, 4) == [2, 2, 2, 1]
    assert PPL.layer_ranges([27, 27, 26]) == [(0, 27), (27, 54), (54, 80)]
    with pytest.raises(ValueError):
        PPL.stage_layers(4, 5)


def test_rank_kv_head_layouts():
    assert PPL.rank_kv_heads(8, 4) == (2, 1)
    assert PPL.rank_kv_heads(2, 4) == (1, 2), "one head per rank, two copies per head"
    assert PPL.rank_kv_heads(4, 8) == (1, 2) and PPL.rank_kv_heads(1, 4) == (1, 4)
    assert PPL.rank_kv_heads(3, 4) is None and PPL.rank_kv_heads(6, 4) is None


def test_pp_md_worked_numbers():
    """pp.md §4 table: max per-GPU weights and tightest-stage KV tokens (L40S, 0.9, 2 GB)."""
    inp = PPL.PPInputs.from_entry(REG["models"]["llama-3.1-70b"])

    def lay(toml, tp, pp):
        m = C.load_il_model(ROOT / "spotlab/configs/models" / toml)
        layout, why = PPL.resolve_layout(m, inp, tp=tp, ep=1, pp=pp, hbm_bytes=L40S, gpu_memory_utilization=0.9,
                                         workspace_bytes=2 * GB, block_size=16)
        assert why == []
        return layout

    for toml, tp, pp, w_gb, kv_k in (("llama-3.1-70b-fp8dyn.toml", 1, 2, 36.3, 26),
                                     ("llama-3.1-70b-fp8dyn.toml", 1, 3, 25.2, 138),
                                     ("llama-3.1-70b.toml", 1, 4, 36.3, 52),
                                     ("llama-3.1-70b.toml", 4, 2, 17.6, 560)):
        layout = lay(toml, tp, pp)
        assert round(layout.max_weight_bytes_per_rank / GB, 1) == w_gb
        assert abs(layout.kv_blocks * 16 / 1000 - kv_k) / kv_k < 0.03
    l3 = lay("llama-3.1-70b-fp8dyn.toml", 1, 3)
    assert [s.layers for s in l3.stages] == [(0, 27), (27, 54), (54, 80)]
    # Stage 0 (27 layers + embedding) is the tightest; the 26-layer last stage holds lm_head.
    assert l3.kv_blocks == l3.stages[0].kv_blocks < min(s.kv_blocks for s in l3.stages[1:])


# ----------------------------------------------------------------- spec gating (§7 Search)
def pp_spec(tmp_path, roles, *, search_extra='variant = ["fp8dyn"]', mi="pp", schema="experiment.v3",
            modes='["failure_free"]', name="pp.toml"):
    text = V3.format(provider="providers/aws.toml", timing_extra="", search_extra=search_extra, roles=roles,
                     env_extra="", modes=modes)
    text = text.replace('multi_instance = "none"', f'multi_instance = "{mi}"').replace(
        'schema = "experiment.v3"', f'schema = "{schema}"')
    p = tmp_path / name
    p.write_text(text)
    return p


AGG_PP = """[search.aggregated]
instance_types = ["g6e.2xlarge"]
tp = [1]
ep = [1]
pp = {pp}
replicas = [2, 3]
spot_fraction = [0.0, 0.5]
standby = [0]
policy = {policy}
{extra}
"""


def agg(pp="[1, 2, 3, 4]", policy='["vllm_restart"]', extra=""):
    return AGG_PP.format(pp=pp, policy=policy, extra=extra)


def test_multi_instance_gating(tmp_path):
    assert P.load_spec(pp_spec(tmp_path, agg()), ROOT)["search"]["multi_instance"] == "pp"
    with pytest.raises(P.PlanError, match="'none' or 'pp'"):
        P.load_spec(pp_spec(tmp_path, agg(), mi="A"), ROOT)
    with pytest.raises(P.PlanError, match="pp = 'all' needs multi_instance"):
        P.load_spec(pp_spec(tmp_path, agg(pp='"all"'), mi="none"), ROOT)
    with pytest.raises(P.PlanError, match="positive integers"):
        P.load_spec(pp_spec(tmp_path, agg(pp="[0, 2]")), ROOT)
    p = pp_spec(tmp_path, agg(), schema="experiment.v2", search_extra="")
    with pytest.raises(P.PlanError, match="experiment.v3"):
        P.load_spec(p, ROOT)
    # multi_instance = "none" keeps the legacy behavior: width > 1 is a pp_deferred rejection.
    p = pp_spec(tmp_path, agg(pp="[1, 2]"), mi="none")
    sp = P.load_spec(p, ROOT)
    shapes, _ = P.shape_table(sp, P.build_context(sp, opts(tmp_path / "o")))
    two = [s for s in shapes if s.rc.pp == 2]
    assert two and all(not s.rc.is_pp and "pp_deferred:2" in s.result.reasons for s in two)
    assert all("multi_instance" not in s.rc.shape_table() for s in shapes)


def test_legacy_tables_and_shape_keys_unchanged():
    rc = RoleChoice("aggregated", "p5.48xlarge", 4, 1, 1, 2, 0.5, 0, False, "bf16", "")
    assert rc.table() == {"instance_type": "p5.48xlarge", "tp": 4, "ep": 1, "replicas": 2, "spot_fraction": 0.5,
                          "standby": 0}
    assert rc.shape_table() == {"instance_type": "p5.48xlarge", "tp": 4, "ep": 1, "pp": 1, "dp_attention": False,
                                "variant": "bf16", "scheduler_profile": "vllm_default"}
    p = pp_rc(pp=3, replicas=2)
    assert p.table() == {"instance_type": "g6e.2xlarge", "tp": 1, "ep": 1, "replicas": 2, "spot_fraction": 0.0,
                         "standby": 0, "pp": 3, "multi_instance": "pp"}
    assert p.shape_table()["multi_instance"] == "pp" and S3.shape_key(p.shape()) != S3.shape_key(replace(p, multi_instance=""))
    # Legacy layouts and P/D increments are unchanged.
    packed, single = RoleLayout.on_instance(4, 1, 1, 8), RoleLayout.on_instance(8, 1, 1, 8)
    for lp, ld, ratio in ((packed, packed, "1:2"), (single, packed, "1:1"), (packed, single, "2:4")):
        a, b, up, ud = S3.pd_units(lp, ld, ratio)
        assert S3.pd_increment(lp, ld, ratio) == (a * up, b * ud)
    assert RoleLayout.from_role({"tp": 2, "pp": 1}, 8).replicas_per_instance == 4


def test_enumerates_every_width_including_uneven_and_p_ge_12(tmp_path):
    """Qwen3-235B BF16 on 1-GPU L40S: widths below 12 fail stage weights, every width from 12
    through the layer count (uneven splits included) is feasible; 95+ is never requested by 'all'."""
    ctx = fixture_ctx(tmp_path)
    spec = {"search": {"multi_instance": "pp", "aggregated": {"instance_types": ["g6e.2xlarge"], "tp": [1],
                                                              "ep": [1], "pp": "all"}}}
    shapes = S3.enumerate_shapes(spec, ctx, [""], ["vllm_default"])
    assert sorted(s.rc.pp for s in shapes) == list(range(1, 95))
    ok = sorted(s.rc.pp for s in shapes if s.result.ok)
    assert ok == list(range(12, 95))
    s11 = next(s for s in shapes if s.rc.pp == 11)
    assert any(r.startswith("pp_hbm_fit:weights:stage") for r in s11.result.reasons)
    s12 = next(s for s in shapes if s.rc.pp == 12)
    assert s12.result.derived["pp_stage_layers"] == ",".join(map(str, [7] + [8] * 10 + [7]))
    s13 = next(s for s in shapes if s.rc.pp == 13)
    assert s13.result.derived["pp_stage_layers"] == ",".join(map(str, PPL.stage_layers(94, 13)))
    assert s13.result.layout.instances_per_replica == 13 and s13.result.derived["replicas_per_instance"] == 1
    # Explicit widths beyond the layer count are rejected per shape, not dropped.
    spec["search"]["aggregated"]["pp"] = [95]
    (s95,) = S3.enumerate_shapes(spec, ctx, [""], ["vllm_default"])
    assert "pp_exceeds_layers:95>94" in s95.result.reasons
    # A width-one shape stays the legacy single-instance shape (weights do not fit one L40S).
    s1 = next(s for s in shapes if s.rc.pp == 1)
    assert not s1.rc.is_pp and "hbm_fit:weights" in s1.result.reasons


# ----------------------------------------------------------------- feasibility (§4, §7)
def test_moe_stage_local_ep_and_kv_head_replication(tmp_path):
    """g6e.12xlarge members (TP = 4 GPUs): MoE TP4/EP2 rejected, TP4/EP4 accepted; two KV heads
    at TP4 store one head per rank with two copies per head; rank-local bytes and capacity."""
    ctx = fixture_ctx(tmp_path, kv_heads=2, params=120e9, layers=48)
    rej = check_shape(pp_rc("g6e.12xlarge", tp=4, ep=2, pp=2), ctx)
    assert "pp_ep_not_stage_local:2∉{1,4}" in rej.reasons
    ok = check_shape(pp_rc("g6e.12xlarge", tp=4, ep=4, pp=2), ctx)
    assert ok.ok, ok.reasons
    assert check_shape(pp_rc("g6e.12xlarge", tp=4, ep=1, pp=2), ctx).ok, "EP disabled: EP = 1"
    pl = ok.pp
    assert (pl.kv_heads_per_rank, pl.kv_head_copies) == (1, 2)
    assert (ok.derived["pp_kv_heads_per_rank"], ok.derived["pp_kv_head_copies"]) == (1, 2)
    # Rank-local bytes by hand: K/V projections (2 heads) replicated per owning rank.
    m = ctx.model
    embed = 151936 * 4096 * 2
    per_layer = (120e9 * 2 - 2 * embed) / 48
    kv_proj = 4096 * 128 * 2 * 2 * 2  # hidden x head_dim x (K, V) x 2 heads x BF16
    rank_layer = (per_layer - kv_proj) / 4 + kv_proj / 2
    assert math.isclose(m.attn_weight_bytes / 48 * 2 / (64 + 2), kv_proj)
    assert math.isclose(pl.stages[0].weight_bytes_per_rank, 24 * rank_layer + embed / 4)
    assert math.isclose(pl.stages[1].weight_bytes_per_rank, 24 * rank_layer + embed / 4)
    per_block = 16 * 24 * 2 * 1 * 128 * 2  # one head per rank
    assert pl.stages[0].kv_bytes_per_block_per_rank == per_block
    budget = L40S * 0.9 - 2 * GB
    assert pl.kv_blocks == math.floor((budget - pl.stages[0].weight_bytes_per_rank) / per_block)
    assert ok.derived["kv_blocks"] == pl.kv_blocks and ok.derived["kv_tokens_per_replica"] == pl.kv_blocks * 16
    t = pl.table()
    assert t["stage_layers"] == [24, 24] and t["expect"]["kv_blocks"] == pl.kv_blocks
    assert t["expect"]["kv_head_copies"] == 2


def test_rejected_pp_layouts(tmp_path):
    ctx = fixture_ctx(tmp_path, kv_heads=3, heads=48, params=60e9, layers=48)
    r = check_shape(pp_rc("g6e.12xlarge", tp=4, ep=4, pp=2), ctx)
    assert "pp_kv_heads_layout:3_heads_tp4" in r.reasons
    ctx = fixture_ctx(tmp_path, kv_heads=6, heads=48, params=60e9, layers=48)
    assert "pp_kv_heads_layout:6_heads_tp4" in check_shape(pp_rc("g6e.12xlarge", tp=4, ep=4, pp=2), ctx).reasons
    ctx = fixture_ctx(tmp_path, kv_heads=2, heads=6, params=60e9, layers=48)
    assert "tp_not_divide_heads:4∤6" in check_shape(pp_rc("g6e.12xlarge", tp=4, ep=4, pp=2), ctx).reasons
    ctx = fixture_ctx(tmp_path, kv_heads=4, params=60e9, layers=48)
    r = check_shape(pp_rc("g6e.12xlarge", tp=2, ep=2, pp=2), ctx)
    assert "pp_tp_not_full_node:2!=4" in r.reasons, "full-node TP rule for P > 1"
    r = check_shape(pp_rc("g6e.12xlarge", tp=4, ep=4, pp=2, dpa=True, spec="mtp-1"), ctx)
    assert {"pp_dp_attention", "pp_speculation:mtp-1"} <= set(r.reasons)
    assert "experts_not_divide_ep:6∤4" in check_shape(
        pp_rc("g6e.12xlarge", tp=4, ep=4, pp=2), fixture_ctx(tmp_path, experts=6, params=60e9, layers=48)).reasons
    # One full max_model_len sequence (model.max_seq_len, as vLLM's startup check) must fit the
    # tightest stage, even when the workload's longest request is short.
    tight = fixture_ctx(tmp_path, max_unit=1000, max_seq=262144, params=70e9, layers=48)
    r = check_shape(pp_rc("g6e.2xlarge", pp=4), tight)
    assert any(x.startswith("pp_hbm_fit:kv_max_model_len:") for x in r.reasons), r.reasons
    assert check_shape(pp_rc("g6e.2xlarge", pp=4), fixture_ctx(tmp_path, max_unit=1000, max_seq=131072,
                                                               params=70e9, layers=48)).ok
    assert "pp_layout_inputs_missing" in check_shape(pp_rc(pp=4), fixture_ctx(tmp_path, pp=False)).reasons
    # Dense model: EP must be 1.
    dense = fixture_ctx(tmp_path, experts=0, family="dense", params=60e9, layers=48)
    assert "ep_on_dense:4" in check_shape(pp_rc("g6e.12xlarge", tp=4, ep=4, pp=2), dense).reasons


def test_coverage_uses_the_stage_local_pp1_tuple(tmp_path):
    """The AISim PP1 compute tuple at the stage-local TP/EP; its whole-model fit is ignored."""
    cov = C.CovTuple("fixture", "l40s", "vllm", "0.32.0", "checkpoint", 1, 1, 16, True, None, True, False, 44.0,
                     470.0, 0, 262144, [("prefill", 0, 262144, 1.0), ("decode", 0, 262144, 1.0)], "cov.json", "abc")
    ctx = fixture_ctx(tmp_path)
    ctx.coverage = C.CoverageIndex([cov])
    ctx.model_entry["precision"] = {"bf16": "checkpoint"}
    r = check_shape(pp_rc(pp=16), ctx)
    assert r.ok, r.reasons
    assert r.derived["spec_sha"] == "abc" and r.derived["fit_source"] == "pp_stage_layout"
    ctx.coverage = C.CoverageIndex([replace(cov, tp=2)])
    assert any(x.startswith("no_coverage_tuple:") and x.endswith("/pp1") for x in check_shape(pp_rc(pp=16), ctx).reasons)


# ----------------------------------------------------------------- counts and sizing (§7)
def test_whole_group_market_counts(tmp_path):
    ctx = fixture_ctx(tmp_path)
    r = check_role(pp_rc(pp=16, replicas=3, sf=0.5, standby=1), ctx)
    assert r.ok, r.reasons
    # Spot rounds on replicas (3 x 0.5 -> 2 groups, half away), then x P. Standby is physical.
    assert r.derived["instances"] == 48 and r.derived["spot_instances"] == 32 and r.derived["standby_instances"] == 1
    assert r.derived["gpus_total"] == 49
    assert r.layout.markets.whole_groups(16)
    # Same counts as Rust plan_roles: (spot_fraction * groups).round() * width.
    lay = RoleLayout.pp_group(1, 1, 4)
    for groups, sf, spot in ((3, 0.5, 8), (5, 0.3, 8), (2, 0.25, 4), (7, 2 / 7, 8), (4, 0.0, 0)):
        assert lay.spot_instances(4 * groups, sf) == spot
    assert RoleLayout.from_role({"tp": 1, "pp": 4, "multi_instance": "pp"}) == RoleLayout.pp_group(1, 1, 4)
    assert not MarketCounts({("active", "spot"): 3, ("active", "on_demand"): 1}).whole_groups(2)


def test_pd_increment_reduced_ratio_rule():
    pre = RoleLayout.pp_group(4, 1, 2)  # PP2 prefill: one replica per group of two instances
    dec = RoleLayout.on_instance(1, 1, 1, 2)  # PP1 decode packed two replicas per VM
    assert dec.replicas_per_instance == 2
    assert S3.pd_increment(pre, dec, "1:2") == (2, 1), "one prefill group and one decode VM"
    assert S3.pd_increment(pre, dec, "2:4") == (2, 1), "ratio reduced to coprime a:b"
    # m = lcm(1 / gcd(1, 1), 4 / gcd(4, 2)) = 2: two prefill groups, four decode replicas on one VM.
    assert S3.pd_increment(pre, RoleLayout.on_instance(1, 1, 1, 4), "1:2") == (4, 1)
    # 3:3 -> 1:1, m = lcm(1, 2 / gcd(2, 1)) = 2: two prefill groups, two decode replicas on one VM.
    assert S3.pd_increment(pre, dec, "3:3") == (4, 1)
    # m = lcm(1 / gcd(1, 2), 2 / gcd(2, 3)) = 2: four prefill groups, six decode replicas on three VMs.
    assert S3.pd_increment(pre, dec, "2:3") == (8, 3)
    assert S3.pd_increment(dec, RoleLayout.pp_group(1, 1, 3), "1:1") == (1, 6)


PD_PP = """[search.prefill]
instance_types = ["g6e.12xlarge"]
tp = [4]
ep = [1]
pp = [2]
fleet = {{ mode = "headroom", headroom = ["+0", "+1"] }}
max_instances = 2
spot_fraction = [0.0, 0.5, 1.0]
policy = ["vllm_restart"]

[search.decode]
instance_types = ["p5.48xlarge"]
tp = [4]
ep = [1]
fleet = {{ mode = "headroom", headroom = ["+0", "+1"] }}
max_instances = 1
spot_fraction = [0.0, 1.0]
policy = ["vllm_restart"]
"""


def test_pd_pp_sizing_probe_and_main_plan_admit_first_increment(tmp_path):
    """PP2 prefill (g6e.12xlarge) and PP1 decode packed two per p5.48xlarge at 1:2: the first
    increment is 2 prefill + 1 decode instances, admitted under exactly those per-role bounds in a
    sizing probe and the main plan (the legacy m = lcm(rpi) rule would need 4 + 2)."""
    pairs = 'pd_pairs = [{ prefill = { instance_type = "g6e.12xlarge" }, decode = { instance_type = "p5.48xlarge" } }]'
    p = pp_spec(tmp_path, PD_PP.format(), search_extra=f'variant = ["bf16"]\npd_ratio = ["1:2"]\n{pairs}')
    o = opts(tmp_path / "o")
    P.plan(p, P.Options(**{**o.__dict__, "stage": "shapes"}))
    sp = P.load_spec(p, ROOT)
    ctx = P.build_context(sp, o)
    shapes, _ = P.shape_table(sp, ctx)
    (unit,) = SZ.sizing_units(sp, shapes)
    assert unit.max_n == 1
    probe = SZ.representative(sp, ctx, unit, 1)
    assert probe.feasible, probe.reasons
    assert probe.table["prefill"]["replicas"] == 1 and probe.table["prefill"]["pp"] == 2
    assert probe.table["decode"]["replicas"] == 2 and "pp" not in probe.table["decode"]
    assert probe.results["prefill"].derived["instances"] == 2 and probe.results["decode"].derived["instances"] == 1
    # The largest prefill spot fraction (1.0) as whole groups.
    assert probe.results["prefill"].derived["spot_instances"] == 2
    sz = _fake_sizing(p, o, lambda u: {"interactive": 1, "relaxed": 1})
    P.plan(p, opts(tmp_path / "o", sizing=sz))
    c = pd.read_parquet(tmp_path / "o/candidates.parquet")
    assert set(c["fleet_n"]) == {1}, "+1 would exceed the per-role bounds"
    assert set(c["prefill_replicas"]) == {1} and set(c["decode_replicas"]) == {2}
    assert set(c["prefill_instances"]) == {2} and set(c["decode_instances"]) == {1}
    assert set(c["prefill_spot_count"]) <= {0, 2}, "prefill spot counts form whole groups"
    assert c["feasible"].all()


def test_aggregated_pp_headroom_sizes_whole_groups(tmp_path):
    roles = """[search.aggregated]
instance_types = ["g6e.2xlarge"]
tp = [1]
ep = [1]
pp = [3]
fleet = { mode = "headroom", headroom = ["+0", "+1"] }
max_instances = 10
spot_fraction = [0.0, 0.5, 1.0]
on_demand_base = ["n_min"]
policy = ["drain", "vllm_restart"]
"""
    p = pp_spec(tmp_path, roles)
    o = opts(tmp_path / "o")
    sp = P.load_spec(p, ROOT)
    ctx = P.build_context(sp, o)
    shapes, _ = P.shape_table(sp, ctx)
    (unit,) = SZ.sizing_units(sp, shapes)
    assert unit.max_n == 3, "10 instances hold three PP3 groups"
    probe = SZ.representative(sp, ctx, unit, 2)
    assert probe.table["policy"] == "vllm_restart", "a PP probe takes the first PP-capable policy"
    assert probe.table["aggregated"]["replicas"] == 2 and probe.results["aggregated"].derived["instances"] == 6
    sz = _fake_sizing(p, o, lambda u: {"interactive": 2, "relaxed": 1})
    P.plan(p, opts(tmp_path / "o", sizing=sz))
    c = pd.read_parquet(tmp_path / "o/candidates.parquet")
    assert set(c["fleet_n"]) == {1, 2, 3}
    assert (c["aggregated_instances"] == 3 * c["fleet_n"]).all() and (c["aggregated_replicas"] == c["fleet_n"]).all()
    assert (c["aggregated_spot_count"] % 3 == 0).all()
    assert set(c[c["fleet_n"] == 3]["aggregated_spot_count"]) == {0, 3, 6, 9}, "n_min base in whole groups"
    drain = c[c["policy"] == "drain"]
    assert not drain["feasible"].any() and drain["reasons"].str.contains("aggregated:pp_policy:drain").all()
    assert c[c["policy"] == "vllm_restart"]["feasible"].all()


# ----------------------------------------------------------------- identity, dominance, run configs
def test_pp_run_configs_identity_and_policy_params(tmp_path):
    p = pp_spec(tmp_path, agg(extra="pp_restart_s = [60, 120]\npp_reload = [\"remote_all\"]"))
    P.plan(p, opts(tmp_path / "o"))
    c = pd.read_parquet(tmp_path / "o/candidates.parquet").set_index("candidate_key")
    lines = [json.loads(l) for l in (tmp_path / "o/plan.jsonl").read_text().splitlines()]
    cfgs = {l["meta"]["candidate_key"]: tomllib.loads((tmp_path / "o" / l["toml"]).read_text()) for l in lines}
    by_pp = {}
    for key, cfg in cfgs.items():
        role = cfg["candidate"]["aggregated"]
        by_pp.setdefault(role.get("pp", 1), []).append((key, cfg))
        # The planner key is the Rust run.v2 candidate_id form ([candidate] + [policy]).
        assert key == id_of({"candidate": cfg["candidate"], "policy": cfg["policy"]})
        assert cfg["policy"]["name"] == "vllm_restart" and cfg["policy"]["pp_reload"] == "remote_all"
        assert cfg["policy"]["pp_restart_s"] in (60.0, 120.0) and isinstance(cfg["policy"]["pp_restart_s"], float)
    # PP2 does not fit one maximum sequence; PP1 does not fit at all; PP3 and PP4 run.
    assert set(by_pp) == {3, 4}
    for width, items in by_pp.items():
        for key, cfg in items:
            role = cfg["candidate"]["aggregated"]
            assert role["multi_instance"] == "pp" and "replicas_per_instance" not in role
            lay = cfg["roles"]["aggregated"]["pp"]
            assert lay["stage_layers"] == PPL.stage_layers(80, width)
            assert lay["vocab_size"] == 128256 and lay["workspace_bytes"] == 2_000_000_000
            assert cfg["engine"]["kv_blocks"] == lay["expect"]["kv_blocks"]
            assert len(lay["expect"]["weight_bytes_per_rank"]) == width
            assert c.loc[key, "aggregated_pp_stage_layers"] == ",".join(map(str, lay["stage_layers"]))
    # Candidates differing only in P have distinct keys; two restart values are two candidates.
    assert len({k for k, _ in by_pp[3]} & {k for k, _ in by_pp[4]}) == 0
    assert len({cfg["policy"]["pp_restart_s"] for _, cfg in by_pp[3]}) == 2
    # Legacy width-one rows carry no PP keys.
    legacy = c[c["aggregated_instance_type"].notna() & c["aggregated_multi_instance"].isna()]
    assert len(legacy) and not legacy["feasible"].any()


def test_pp_params_need_a_pp_role(tmp_path):
    p = pp_spec(tmp_path, agg(pp="[1]", extra="pp_detect_s = [5]"), search_extra='variant = ["bf16"]').read_text()
    p = p.replace('instance_types = ["g6e.2xlarge"]', 'instance_types = ["p5.48xlarge"]').replace("tp = [1]", "tp = [4]")
    f = tmp_path / "legacy_pp_params.toml"
    f.write_text(p)
    P.plan(f, opts(tmp_path / "o"))
    c = pd.read_parquet(tmp_path / "o/candidates.parquet")
    assert c["reasons"].str.contains("policy:pp_params_without_pp_role").all()


def test_pp_dominance_signature_and_engine_identity(tmp_path):
    ctx = fixture_ctx(tmp_path)
    spec = {"search": {"multi_instance": "pp", "aggregated": {"instance_types": ["g6e.2xlarge", "g6e.4xlarge"],
                                                              "tp": [1], "ep": [1], "pp": [16]}},
            "timing": {}, "network": {}}
    shapes = S3.enumerate_shapes(spec, ctx, [""], ["vllm_default"])
    a = shapes[0]
    x0 = S3.pp_dominance_extra(spec, a)
    assert json.loads(x0)["layout"]["stage_layers"] == PPL.stage_layers(94, 16)
    assert S3.pp_dominance_extra(dict(spec, timing={"cudagraph_mode": "FULL_AND_PIECEWISE"}), a) != x0
    assert S3.pp_dominance_extra(dict(spec, network={"parallel_streams": 4}), a) != x0
    # g6e.2xlarge and g6e.4xlarge differ in their NIC burst schedule: no dominance between them.
    assert S3.apply_dominance(shapes, spec, PROVIDER) == []
    # Same catalog entry at a lower price dominates (a renamed, cheaper copy of g6e.4xlarge).
    cheap = replace(PROVIDER["g6e.4xlarge"], name="g6e.4xlarge-cheap", on_demand_per_hour=1.0)
    types = dict(PROVIDER, **{cheap.name: cheap})
    ctx.types = types
    spec["search"]["aggregated"]["instance_types"] = ["g6e.4xlarge", "g6e.4xlarge-cheap"]
    shapes = S3.enumerate_shapes(spec, ctx, [""], ["vllm_default"])
    log = S3.apply_dominance(shapes, spec, types)
    assert len(log) == 1 and shapes[0].dominated_by == shapes[1].key
    # Engine identity records the PP layout.
    rc = replace(shapes[0].rc, replicas=1)
    res = check_role(rc, ctx)
    table = {"policy": "vllm_restart", "aggregated": rc.table()}
    cand = P.Candidate(id_of(_id_table(table, {"aggregated": rc})), table, {"aggregated": rc}, {"aggregated": res},
                       True, [])
    from tools.planner.plan.candidates import _engine_signature

    assert "stage_layers" in _engine_signature(cand)


def test_replace_delay_uses_the_largest_stage(tmp_path):
    p = pp_spec(tmp_path, agg(pp="[4]"))
    P.plan(p, opts(tmp_path / "o"))
    line = json.loads((tmp_path / "o/plan.jsonl").read_text().splitlines()[0])
    cfg = tomllib.loads((tmp_path / "o" / line["toml"]).read_text())
    wb = C.load_il_model(ROOT / "spotlab/configs/models/llama-3.1-70b-fp8dyn.toml").weight_bytes
    member = max(cfg["roles"]["aggregated"]["pp"]["expect"]["weight_bytes_per_rank"])
    assert member < wb / 3
    legacy = dict(cfg, roles={})
    nw = cfg.get("network") or {}
    itype = {"gpus": 1}
    assert P.weight_load_s(nw, cfg["candidate"]["aggregated"], itype, member) < \
        P.weight_load_s(nw, cfg["candidate"]["aggregated"], itype, wb)
    assert P.replace_delay_s(cfg, wb) < P.replace_delay_s(legacy, wb)


def test_kv_blocks_override_rejected_for_pp(tmp_path):
    ctx = fixture_ctx(tmp_path)
    ctx.timing["kv_blocks"] = 1234
    r = check_shape(pp_rc(pp=16), ctx)
    assert "pp_kv_blocks_override" in r.reasons and r.derived["kv_blocks"] == r.pp.kv_blocks != 1234


def test_width_beyond_max_instances_rejected_per_shape(tmp_path):
    ctx = fixture_ctx(tmp_path)
    spec = {"search": {"multi_instance": "pp", "aggregated": {"instance_types": ["g6e.2xlarge"], "tp": [1],
                                                              "ep": [1], "pp": [16, 20], "max_instances": 16}}}
    by_pp = {s.rc.pp: s for s in S3.enumerate_shapes(spec, ctx, [""], ["vllm_default"])}
    assert by_pp[16].result.ok
    assert not by_pp[20].result.ok and "pp_exceeds_max_instances:20>16" in by_pp[20].result.reasons


def test_pp_shapes_without_vllm_restart_policy_refused(tmp_path):
    p = pp_spec(tmp_path, agg(policy='["drain"]'))
    with pytest.raises(P.PlanError, match="PP-capable policy"):
        P.plan(p, opts(tmp_path / "o"))


def test_avail_grid_fleet_class_for_pp_groups():
    from analysis import avail_grid as AG

    classes = ["on_demand", "full_spot", "on_demand_base", "spot_fraction_0.5"]
    # P = 3, 9 instances (3 groups), f = 0.5: the planner rounds on groups -> 2 groups = 6 spot.
    assert AG.role_fleet_class(9, 6, [], classes, width=3) == "spot_fraction_0.5"
    # on_demand_base in groups: N_min = 1 group (3 instances) -> 2 groups spot.
    assert AG.role_fleet_class(9, 6, [3], ["on_demand_base"], width=3) == "on_demand_base"
    with pytest.raises(AG.FleetClassError):
        AG.role_fleet_class(9, 5, [], classes, width=3)
    df = pd.DataFrame([{"candidate_key": "k", "fleet_n": 3, "aggregated_spot_count": 6, "n_min_interactive": 1,
                        "aggregated_multi_instance": "pp", "aggregated_pp": 3}])
    assert AG.fleet_classes_from_candidates(df, ["on_demand_base"]) == {"k": "on_demand_base"}
    assert AG.fleet_classes_from_candidates(df, ["spot_fraction_0.5"]) == {"k": "spot_fraction_0.5"}
