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
from tools.planner.feasibility import Context, RoleChoice, check_pair, check_role, check_shape
from tools.planner.ids import id_of
from tools.planner.layout import MarketCounts, RoleLayout
from tools.planner.plan.candidates import _id_table
from tools.tests.test_search_v3 import PROVIDER, REG, ROOT, V3, _fake_sizing, ctx3, opts

GB = 1e9
L40S = int(round(PROVIDER["g6e.2xlarge"].hbm_gib_per_gpu * C.GIB))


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
            modes='["failure_free"]', name="pp.toml", timing_extra="", network_extra=""):
    text = V3.format(provider="providers/aws.toml", timing_extra=timing_extra, search_extra=search_extra,
                     roles=roles, env_extra="", modes=modes)
    if network_extra:
        text = text.replace("[network]\n", f"[network]\n{network_extra}\n", 1)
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


def test_pd_with_pp_prefill_is_sized_and_pp_decode_is_gated(tmp_path):
    """PP package 4 (pp.md §6.7, §7): a PP2 prefill handing off to a PP1 decoder (NIXL) is a
    feasible pair, sized in whole allocation units by the reduced-ratio rule (PP2 prefill one
    replica per group, decode packed two TP4 replicas per p5.48xlarge, 1:2 -> one prefill group
    and one decode VM: two and one physical instances, max_n bounded by both roles'
    max_instances). A PP decode role (PP->PP hand-off) is not supported: its shape is infeasible
    with a clear reason and the pair rule rejects it too."""
    pairs = 'pd_pairs = [{ prefill = { instance_type = "g6e.12xlarge" }, decode = { instance_type = "p5.48xlarge" } }]'
    p = pp_spec(tmp_path, PD_PP.format(), search_extra=f'variant = ["bf16"]\npd_ratio = ["1:2"]\n{pairs}')
    o = opts(tmp_path / "o")
    sp = P.load_spec(p, ROOT)
    ctx = P.build_context(sp, o)
    shapes, _ = P.shape_table(sp, ctx)
    pre = [s for s in shapes if s.role == "prefill" and s.rc.is_pp]
    assert pre and all(s.feasible and not any(r.startswith("pp_pd_unsupported") for r in s.result.reasons)
                       for s in pre)
    dec = next(s for s in shapes if s.role == "decode" and s.feasible)
    assert check_pair(pre[0].rc, dec.rc, pre[0].result, dec.result) == []
    units = SZ.sizing_units(sp, shapes)
    assert len(units) == 1 and units[0].kind == "pd"
    assert S3.pd_increment(pre[0].result.layout, dec.result.layout, "1:2") == (2, 1)
    assert units[0].max_n == min(2 // 2, 1 // 1)
    # A PP decode role is gated at the shape and the pair.
    p2 = pp_spec(tmp_path, PD_PP.format().replace('[search.decode]\n', '[search.decode]\npp = [2]\n', 1)
                 .replace('instance_types = ["p5.48xlarge"]', 'instance_types = ["g6e.12xlarge"]'),
                 search_extra='variant = ["bf16"]\npd_ratio = ["1:2"]', name="pp_dec.toml")
    sp2 = P.load_spec(p2, ROOT)
    shapes2, _ = P.shape_table(sp2, P.build_context(sp2, o))
    pdec = [s for s in shapes2 if s.role == "decode" and s.rc.is_pp]
    assert pdec and all(not s.feasible and "pp_pd_unsupported:pp_decode" in s.result.reasons for s in pdec)
    assert "pp_pd_unsupported:pp_decode" in check_pair(pre[0].rc, pdec[0].rc, pre[0].result, pdec[0].result)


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
        # The planner key: [candidate] + [policy], plus the role's [roles.<role>.pp] table for a
        # configured PP role (docs/schemas.md "Configured PP roles", identity).
        ident = {"candidate": cfg["candidate"], "policy": cfg["policy"]}
        if role.get("multi_instance") == "pp":
            ident["roles"] = {"aggregated": {"pp": cfg["roles"]["aggregated"]["pp"]}}
        assert key == id_of(ident)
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


def test_shrink_policy_writes_prevalidated_narrower_layouts(tmp_path):
    """pp_shrink_restart (pp.md §6.5): each PP candidate carries every narrower layout that fits
    one max_model_len sequence under the same inputs (here PP4 -> [3]; PP2 does not fit), with
    the planner's expect values Rust recomputes; vllm_restart candidates carry none."""
    p = pp_spec(tmp_path, agg(policy='["vllm_restart", "pp_shrink_restart"]',
                              extra='pp_shrink_grace_s = [0, 30]\npp_restore = ["drain", "restart"]'))
    P.plan(p, opts(tmp_path / "o"))
    lines = [json.loads(l) for l in (tmp_path / "o/plan.jsonl").read_text().splitlines()]
    cfgs = [tomllib.loads((tmp_path / "o" / l["toml"]).read_text()) for l in lines]
    seen = set()
    for cfg in cfgs:
        width = cfg["candidate"]["aggregated"]["pp"]
        lay = cfg["roles"]["aggregated"]["pp"]
        pol = cfg.get("policy", {})
        if cfg["candidate"]["policy"] == "vllm_restart":
            assert "shrink" not in lay and "pp_shrink_grace_s" not in pol
            continue
        seen.add((width, pol["pp_shrink_grace_s"], pol["pp_restore"]))
        assert isinstance(pol["pp_shrink_grace_s"], float)
        want = [3] if width == 4 else []
        assert [len(s["stage_layers"]) for s in lay.get("shrink", [])] == want
        for s in lay.get("shrink", []):
            assert s["stage_layers"] == PPL.stage_layers(80, len(s["stage_layers"]))
            assert s["expect"]["kv_blocks"] > 0 and len(s["expect"]["weight_bytes_per_rank"]) == 3
            assert set(s) == {"stage_layers", "expect"}
    assert seen == {(w, g, r) for w in (3, 4) for g in (0.0, 30.0) for r in ("drain", "restart")}


def _rust_candidate_id(cfg: dict) -> str:
    """Python mirror of Rust `driver::build::manifest::candidate_id` on a written run config:
    `[candidate]` (+ speculation), `[policy]` when present, and every role's `[roles.<role>.pp]`
    exactly as written."""
    cand = dict(cfg["candidate"])
    spec = {r: f"{t['spec']['method']}-{t['spec']['nextn']}" for r, t in (cfg.get("roles") or {}).items()
            if isinstance(t.get("spec"), dict) and "method" in t["spec"] and "nextn" in t["spec"]}
    if spec:
        cand["spec"] = spec
    pp = {r: {"pp": t["pp"]} for r, t in (cfg.get("roles") or {}).items() if "pp" in t}
    if "policy" not in cfg and not pp:
        return id_of(cand)
    out = {"candidate": cand}
    if "policy" in cfg:
        out["policy"] = cfg["policy"]
    if pp:
        out["roles"] = pp
    return id_of(out)


def test_shrink_candidate_id_hashes_the_written_pp_table(tmp_path):
    """Review fix: the planner candidate key of a pp_shrink_restart candidate hashes the
    `[roles.<role>.pp]` table as written (with its `shrink` entries), as spotlab-run does;
    vllm_restart ids are the pre-shrink ids (`table()` alone)."""
    p = pp_spec(tmp_path, agg(policy='["vllm_restart", "pp_shrink_restart"]'))
    P.plan(p, opts(tmp_path / "o"))
    lines = [json.loads(l) for l in (tmp_path / "o/plan.jsonl").read_text().splitlines()]
    n_shrink = 0
    for l in lines:
        cfg = tomllib.loads((tmp_path / "o" / l["toml"]).read_text())
        lay = cfg["roles"]["aggregated"]["pp"]
        assert l["meta"]["candidate_key"] == _rust_candidate_id(cfg), (cfg["candidate"]["policy"], lay.get("shrink"))
        n_shrink += bool(lay.get("shrink"))
        if cfg["candidate"]["policy"] == "vllm_restart":
            assert "shrink" not in lay
    assert n_shrink, "no candidate carried shrink layouts"


def test_spotserve_policy_reads_narrower_layouts_and_init_s(tmp_path):
    """pp_spotserve (pp.md §6.5 option (b)): its candidates carry the same prevalidated narrower
    layouts as pp_shrink_restart (the re-shard's candidate layouts), take spotserve_init_s but no
    shrink parameters, and their keys hash the written PP table as spotlab-run does."""
    p = pp_spec(tmp_path, agg(policy='["pp_spotserve"]',
                              extra='spotserve_init_s = [0, 45]\npp_shrink_grace_s = [30]'))
    P.plan(p, opts(tmp_path / "o"))
    lines = [json.loads(l) for l in (tmp_path / "o/plan.jsonl").read_text().splitlines()]
    seen = set()
    for l in lines:
        cfg = tomllib.loads((tmp_path / "o" / l["toml"]).read_text())
        assert cfg["candidate"]["policy"] == "pp_spotserve"
        width = cfg["candidate"]["aggregated"]["pp"]
        lay = cfg["roles"]["aggregated"]["pp"]
        pol = cfg["policy"]
        assert "pp_shrink_grace_s" not in pol and isinstance(pol["spotserve_init_s"], float)
        assert [len(s["stage_layers"]) for s in lay.get("shrink", [])] == ([3] if width == 4 else [])
        assert l["meta"]["candidate_key"] == _rust_candidate_id(cfg)
        seen.add((width, pol["spotserve_init_s"]))
    assert seen == {(w, s) for w in (3, 4) for s in (0.0, 45.0)}


def test_shrink_candidate_id_matches_spotlab_run(tmp_path):
    """End to end: spotlab-run's manifest `candidate_id` of a shrink candidate is the planner key."""
    import subprocess

    from tools.tests.test_search_v3 import _bin

    if _bin() is None:
        pytest.skip("spotlab-run not built (tools/cargo_shared.sh build ...)")

    import tomli_w

    p = pp_spec(tmp_path, agg(policy='["pp_shrink_restart"]'))
    P.plan(p, opts(tmp_path / "o"))
    lines = [json.loads(l) for l in (tmp_path / "o/plan.jsonl").read_text().splitlines()]
    for l in lines:
        cfg = tomllib.loads((tmp_path / "o" / l["toml"]).read_text())
        if not cfg["roles"]["aggregated"]["pp"].get("shrink"):
            continue
        d = tmp_path / "run"
        d.mkdir()
        (d / "in.toml").write_text(tomli_w.dumps(cfg))
        r = subprocess.run([str(_bin()), str(d / "in.toml"), str(d / "out")], capture_output=True, text=True,
                           cwd=ROOT, timeout=900)
        assert r.returncode == 0, r.stderr[-3000:]
        assert json.loads((d / "out/manifest.json").read_text())["candidate_id"] == l["meta"]["candidate_key"]
        return
    pytest.fail("no shrink candidate planned")


def test_shrink_layouts_are_monotone_and_fit_max_context(tmp_path):
    ctx = fixture_ctx(tmp_path)
    model = ctx.model
    inputs = PPL.PPInputs.from_entry(ctx.model_entry)
    for pp in range(2, 9):
        pl, why = PPL.resolve_layout(model, inputs, tp=4, ep=4, pp=pp, hbm_bytes=48 << 30,
                                     gpu_memory_utilization=0.9, workspace_bytes=2_000_000_000, block_size=16)
        if pl is None or why:
            continue
        out = PPL.shrink_layouts(model, pl, model.max_seq_len)
        widths = [s.pp for s in out]
        assert widths == list(range(pp - 1, pp - 1 - len(widths), -1))
        assert all(s.kv_blocks * 16 >= model.max_seq_len for s in out)
        if widths:
            nxt, why2 = PPL.resolve_layout(model, inputs, tp=4, ep=4, pp=widths[-1] - 1, hbm_bytes=48 << 30,
                                           gpu_memory_utilization=0.9, workspace_bytes=2_000_000_000,
                                           block_size=16) if widths[-1] > 1 else (None, ["end"])
            assert nxt is None or why2 or nxt.kv_blocks * 16 < model.max_seq_len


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


# ----------------------------------------------------------------- round 2 (review fixes)
def _plan_pp(tmp_path, pp="[3]", **kw):
    """Plan aggregated Llama-70B fp8dyn PP on g6e.2xlarge; return the PP run configs."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    p = pp_spec(tmp_path, agg(pp=pp), **kw)
    P.plan(p, opts(tmp_path / "o"))
    lines = [json.loads(l) for l in (tmp_path / "o/plan.jsonl").read_text().splitlines()]
    cfgs = [(l["meta"]["candidate_key"], tomllib.loads((tmp_path / "o" / l["toml"]).read_text())) for l in lines]
    return [(k, c) for k, c in cfgs if c["candidate"]["aggregated"].get("multi_instance") == "pp"]


def test_pp_table_carries_integer_hbm_and_workspace(tmp_path):
    """`hbm_bytes` (per GPU) and `workspace_bytes` are the integers the layout was sized from; a
    fractional workspace (2.00051056649 GB) is rounded once and sized from that integer."""
    (_, cfg), *_ = _plan_pp(tmp_path, timing_extra="pp_workspace_gb = 2.00051056649")
    lay = cfg["roles"]["aggregated"]["pp"]
    assert lay["hbm_bytes"] == L40S and isinstance(lay["hbm_bytes"], int)
    assert lay["workspace_bytes"] == 2000510566
    m = C.load_il_model(ROOT / "spotlab/configs/models/llama-3.1-70b-fp8dyn.toml")
    inp = PPL.PPInputs.from_entry(REG["models"]["llama-3.1-70b"])
    want, _ = PPL.resolve_layout(m, inp, tp=1, ep=1, pp=3, hbm_bytes=lay["hbm_bytes"], gpu_memory_utilization=0.9,
                                 workspace_bytes=lay["workspace_bytes"], block_size=16)
    assert lay == want.table() and cfg["engine"]["kv_blocks"] == want.kv_blocks
    with pytest.raises(ValueError, match="integers"):
        PPL.resolve_layout(m, inp, tp=1, ep=1, pp=3, hbm_bytes=L40S, gpu_memory_utilization=0.9,
                           workspace_bytes=2000510566.49, block_size=16)


@pytest.mark.parametrize("prec,ok", [("bf16", True), ("fp16", True), ("fp8", True), ("fp4", False), ("fp32", False)])
def test_embedding_precision_restricted(prec, ok):
    entry = {"pp": {"vocab_size": 1000, "embedding_precision": prec}}
    if ok:
        assert PPL.PPInputs.from_entry(entry).embedding_precision == prec
    else:
        with pytest.raises(ValueError, match="embedding_precision"):
            PPL.PPInputs.from_entry(entry)


def test_pp_identity_includes_the_layout_table(tmp_path):
    """Candidate keys hash `[roles.<role>.pp]` for configured PP roles: a workspace change of one
    byte or a tied-embedding toggle changes the key even when kv_blocks does not."""
    (k0, c0), *_ = _plan_pp(tmp_path / "a")
    k1, c1 = next((k, c) for k, c in _plan_pp(tmp_path / "b", timing_extra="pp_workspace_gb = 2.000000001")
                 if c["candidate"] == c0["candidate"] and c.get("policy") == c0.get("policy"))
    l0, l1 = c0["roles"]["aggregated"]["pp"], c1["roles"]["aggregated"]["pp"]
    assert l1["workspace_bytes"] == l0["workspace_bytes"] + 1
    assert c0["engine"]["kv_blocks"] == c1["engine"]["kv_blocks"] and c0["candidate"] == c1["candidate"]
    assert k0 != k1
    # Tied embeddings: same table and kv_blocks otherwise (a synthetic layout), different key.
    (tmp_path / "f").mkdir()
    ctx = fixture_ctx(tmp_path / "f")
    rc = replace(pp_rc(it="g6e.2xlarge", tp=1, pp=16), replicas=1)
    res = check_role(rc, ctx)
    assert res.pp is not None
    tied = replace(res, pp=replace(res.pp, inputs=replace(res.pp.inputs, tie_word_embeddings=True)))
    assert tied.pp.kv_blocks == res.pp.kv_blocks
    table = {"policy": "vllm_restart", "aggregated": rc.table()}
    ka = id_of(_id_table(table, {"aggregated": rc}, {"aggregated": res}))
    kb = id_of(_id_table(table, {"aggregated": rc}, {"aggregated": tied}))
    assert ka != kb
    assert _id_table(table, {"aggregated": rc}, {"aggregated": res})["roles"]["aggregated"]["pp"] == res.pp.table()
    # PP1 / legacy keys are unchanged: no roles projection without a configured PP role.
    legacy = replace(rc, pp=1, multi_instance="")
    lt = {"policy": "drain", "aggregated": legacy.table()}
    assert _id_table(lt, {"aggregated": legacy}, {"aggregated": res}) == lt


def test_pipeline_knobs_reach_the_run_config(tmp_path):
    knobs = ('max_num_scheduled_tokens = 10\ncudagraph_mode = "none"\ncudagraph_capture_sizes = [1, 2, 4]')
    pp_cfgs = _plan_pp(tmp_path, pp="[1, 3]", timing_extra=knobs)
    assert pp_cfgs
    for _, cfg in pp_cfgs:
        assert cfg["engine"]["scheduler"]["pipeline"] == {
            "max_num_scheduled_tokens": 10, "cudagraph_mode": "none", "cudagraph_capture_sizes": [1, 2, 4]}
    # Non-PP roles never carry the table (Rust rejects it there).
    lines = [json.loads(l) for l in (tmp_path / "o/plan.jsonl").read_text().splitlines()]
    for l in lines:
        cfg = tomllib.loads((tmp_path / "o" / l["toml"]).read_text())
        if cfg["candidate"]["aggregated"].get("multi_instance") != "pp":
            assert "pipeline" not in cfg["engine"]["scheduler"]
    # Without the knobs no pipeline table is written (pinned vLLM 0.32 defaults).
    (_, cfg), *_ = _plan_pp(tmp_path / "d")
    assert "pipeline" not in cfg["engine"]["scheduler"]
    from tools.planner.plan.run_config import pipeline_section

    with pytest.raises(P.PlanError, match="cudagraph_mode"):
        pipeline_section({"cudagraph_mode": "FULL"})


def test_pipeline_budget_above_batched_tokens_is_infeasible(tmp_path):
    p = pp_spec(tmp_path, agg(pp="[3]"), timing_extra="max_num_scheduled_tokens = 100000000")
    sp = P.load_spec(p, ROOT)
    shapes, _ = P.shape_table(sp, P.build_context(sp, opts(tmp_path / "o")))
    pp = [s for s in shapes if s.rc.is_pp]
    assert pp and all(any(r.startswith("pp_max_num_scheduled_tokens:") for r in s.result.reasons) for s in pp)


def test_pp_hop_network_knobs(tmp_path):
    ctx = fixture_ctx(tmp_path)
    spec = {"search": {"multi_instance": "pp", "aggregated": {"instance_types": ["g6e.2xlarge"],
                                                              "tp": [1], "ep": [1], "pp": [16]}},
            "timing": {}, "network": {}}
    a = S3.enumerate_shapes(spec, ctx, [""], ["vllm_default"])[0]
    x0 = S3.pp_dominance_extra(spec, a)
    assert S3.pp_dominance_extra(dict(spec, network={"pp_hop_latency_us": 50.0}), a) != x0
    assert S3.pp_dominance_extra(dict(spec, network={"pp_hop_streams": 8}), a) != x0
    (_, cfg), *_ = _plan_pp(tmp_path / "p", network_extra="pp_hop_latency_us = 50.0\npp_hop_streams = 8")
    assert cfg["network"]["pp_hop_latency_us"] == 50.0 and cfg["network"]["pp_hop_streams"] == 8
    assert isinstance(cfg["network"]["pp_hop_streams"], int)


def _pp_bin():
    from tools.tests.test_search_v3 import _bin

    return _bin()


@pytest.mark.skipif(_pp_bin() is None, reason="spotlab-run not built (tools/cargo_shared.sh build ...)")
def test_planner_pp_config_runs_through_the_cli(tmp_path):
    """End to end: a planner-generated Llama-70B fp8dyn PP3 run config (with pipeline knobs) is
    accepted by spotlab-run, whose recomputed layout matches `expect` (bytes within 4 B per rank,
    block counts exactly) and whose manifest records the pipeline knobs."""
    import subprocess

    import tomli_w

    knobs = 'max_num_scheduled_tokens = 512\ncudagraph_mode = "none"'
    pp_cfgs = _plan_pp(tmp_path / "p", timing_extra=knobs)
    key, cfg = pp_cfgs[0]
    d = tmp_path / "run"
    d.mkdir()
    (d / "in.toml").write_text(tomli_w.dumps(cfg))
    r = subprocess.run([str(_pp_bin()), str(d / "in.toml"), str(d / "out")], capture_output=True, text=True,
                       cwd=ROOT, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    man = json.loads((d / "out/manifest.json").read_text())
    assert man["candidate_id"] == key  # runner.py's candidate_id == candidate_key check
    engines = man["components"]["engine"]
    got = next(e["pp"] for e in (engines.values() if isinstance(engines, dict) else engines) if e.get("pp"))
    want = cfg["roles"]["aggregated"]["pp"]
    assert got["stage_layers"] == want["stage_layers"]
    assert got["kv_blocks"] == want["expect"]["kv_blocks"] == cfg["engine"]["kv_blocks"]
    assert got["kv_heads_per_rank"] == want["expect"]["kv_heads_per_rank"]
    assert got["kv_head_copies"] == want["expect"]["kv_head_copies"]
    for key in ("weight_bytes_per_rank", "kv_bytes_per_block_per_rank"):
        assert len(got[key]) == len(want["expect"][key])
        assert all(abs(a - b) <= 4 for a, b in zip(got[key], want["expect"][key])), key
    assert got["timing"]["max_num_scheduled_tokens"] == 512 and got["timing"]["cudagraph_mode"] == "none"


# ----------------------------------------------------------------- pp-exp1 planner scope
PP_TABLE = """[search.aggregated]
instance_types = ["g6e.2xlarge", "g6e.12xlarge"]
tp = {{ default = [1], "g6e.12xlarge" = [4] }}
ep = [1]
pp = {pp}
replicas = [2]
spot_fraction = [0.5]
standby = [0]
policy = ["vllm_restart"]
"""


def test_per_type_pp_table(tmp_path):
    """`[search.aggregated.pp] default = [1], "<type>" = [...]` mirrors the per-type tp table: the
    PP widths apply to the named type only (a static, pre-declared search-space restriction)."""
    p = pp_spec(tmp_path, PP_TABLE.format(pp='{ default = [1], "g6e.2xlarge" = [3, 4] }'),
                search_extra='variant = ["bf16"]')
    sp = P.load_spec(p, ROOT)
    shapes, _ = P.shape_table(sp, P.build_context(sp, opts(tmp_path / "o")))
    got = sorted({(s.rc.instance_type, s.rc.tp, s.rc.pp) for s in shapes})
    assert got == [("g6e.12xlarge", 4, 1), ("g6e.2xlarge", 1, 3), ("g6e.2xlarge", 1, 4)]
    assert all(s.rc.is_pp for s in shapes if s.rc.pp > 1)
    # "all" per type, and the plain list form still works.
    p = pp_spec(tmp_path, PP_TABLE.format(pp='{ default = [1], "g6e.2xlarge" = "all" }'),
                search_extra='variant = ["bf16"]', name="all.toml")
    sp = P.load_spec(p, ROOT)
    shapes, _ = P.shape_table(sp, P.build_context(sp, opts(tmp_path / "o2")))
    assert {s.rc.pp for s in shapes if s.rc.instance_type == "g6e.2xlarge"} == set(range(1, 81))
    assert {s.rc.pp for s in shapes if s.rc.instance_type == "g6e.12xlarge"} == {1}
    p = pp_spec(tmp_path, PP_TABLE.format(pp="[1, 3]"), search_extra='variant = ["bf16"]', name="list.toml")
    sp = P.load_spec(p, ROOT)
    shapes, _ = P.shape_table(sp, P.build_context(sp, opts(tmp_path / "o3")))
    assert {(s.rc.instance_type, s.rc.pp) for s in shapes} == {("g6e.2xlarge", 1), ("g6e.2xlarge", 3),
                                                              ("g6e.12xlarge", 1), ("g6e.12xlarge", 3)}
    # Validation: a default is required, values are positive integers or "all", v3 only.
    for bad, msg in (('{ "g6e.2xlarge" = [3] }', "needs a 'default'"), ('{ default = [0] }', "positive integers")):
        with pytest.raises((P.PlanError, S3.SpecError), match=msg):
            P.load_spec(pp_spec(tmp_path, PP_TABLE.format(pp=bad), name="bad.toml"), ROOT)
    with pytest.raises((P.PlanError, S3.SpecError), match="experiment.v3 keys"):
        P.load_spec(pp_spec(tmp_path, PP_TABLE.format(pp='{ default = [1] }'), schema="experiment.v2",
                            search_extra="", name="v2.toml"), ROOT)


DETECT = 'pp_detect_s = [0.0, 5.0, 60.0]\npp_restart_s = [60.0]\npp_reload = ["local_survivors"]'


def test_policy_scope_by_policy_params(tmp_path):
    """`fix_policies` entries can name policy parameters: detect-delay sensitivities run at headline
    cells only within one spec. Candidate keys are unchanged by the scope."""
    scope = 'policy_scope = { fix_policies = [{ policy = "vllm_restart", pp_detect_s = 0 }], except = "headline" }'
    p = pp_spec(tmp_path, agg(pp="[3]", extra=DETECT), search_extra=f'variant = ["fp8dyn"]\n{scope}')
    sp = P.load_spec(p, ROOT)
    ctx = P.build_context(sp, opts(tmp_path / "o"))
    cands = [c for c in P.enumerate_candidates(sp, ctx) if c.feasible]
    assert {c.table["policy_params"]["pp_detect_s"] for c in cands} == {0.0, 5.0, 60.0}
    keep, _ = P.apply_reduction(cands, sp, [sp["search"]["policy_scope"]])
    assert [c.key for c in keep] == [c.key for c in cands], "scope never changes identity or membership"
    for c in keep:
        assert c.scope == ("all" if c.table["policy_params"]["pp_detect_s"] == 0.0 else "headline")
    # The full label with parameters as a string entry selects exactly one combination.
    c0 = next(c for c in cands if c.table["policy_params"]["pp_detect_s"] == 5.0)
    label = S3.policy_label(c0.table, params=True)
    assert label.startswith("vllm_restart{") and S3.policy_label(c0.table) == "vllm_restart"
    keep, _ = P.apply_reduction(cands, sp, [{"fix_policies": [label], "except": "headline"}])
    assert {c.key for c in keep if c.scope == "all"} == {c.key for c in cands
                                                          if c.table["policy_params"] == c0.table["policy_params"]}
    # A bare label keeps every parameter combination (unchanged behavior).
    keep, _ = P.apply_reduction(cands, sp, [{"fix_policies": ["vllm_restart"], "except": "headline"}])
    assert all(c.scope == "all" for c in keep)
    with pytest.raises(S3.SpecError, match="fix_policies entry"):
        S3._check_fix_policies({"fix_policies": [{"pp_detect_s": 0}], "except": "headline"}, "x")


def test_policy_scope_by_params_limits_runs_to_headline_cells(tmp_path):
    scope = 'policy_scope = { fix_policies = [{ policy = "vllm_restart", pp_detect_s = 0.0 }], except = "headline" }'
    p = pp_spec(tmp_path, agg(pp="[3]", extra=DETECT), search_extra=f'variant = ["fp8dyn"]\n{scope}',
                modes='["failure_free", "long_horizon"]')
    P.plan(p, opts(tmp_path / "o"))
    lines = [json.loads(l) for l in (tmp_path / "o/plan.jsonl").read_text().splitlines()]
    cells = {}
    for l in lines:
        if l["meta"]["mode"] == "failure_free":
            continue
        cfg = tomllib.loads((tmp_path / "o" / l["toml"]).read_text())
        cells.setdefault(cfg["policy"]["pp_detect_s"], set()).add(l["meta"].get("cell"))
    assert len(cells[0.0]) == 2, cells
    assert len(cells[5.0]) == len(cells[60.0]) == 1 and cells[5.0] == cells[60.0] < cells[0.0], cells


def test_stage_timing_reaches_the_pp_table_pipeline_and_identity(tmp_path):
    """pp.md §3.2: [timing].stage_timing (default per_stage) is recorded in [roles.<role>.pp]
    (so it enters the candidate id), written to [engine.scheduler.pipeline] when set, and part
    of the PP dominance signature."""
    (k0, c0), *_ = _plan_pp(tmp_path / "d")
    assert c0["roles"]["aggregated"]["pp"]["stage_timing"] == "per_stage"
    assert "pipeline" not in c0["engine"]["scheduler"]
    (k1, c1), *_ = _plan_pp(tmp_path / "e", timing_extra='stage_timing = "equal"')
    assert c1["roles"]["aggregated"]["pp"]["stage_timing"] == "equal"
    assert c1["engine"]["scheduler"]["pipeline"] == {"stage_timing": "equal"}
    assert k0 != k1  # the candidate id hashes the [roles.<role>.pp] table
    from tools.planner.plan.run_config import pipeline_section

    with pytest.raises(P.PlanError, match="stage_timing"):
        pipeline_section({"stage_timing": "fancy"})
    with pytest.raises(P.PlanError, match="analytic_stage_extras_s"):
        pipeline_section({"analytic_stage_extras_s": [-1.0]})
    spec = {"search": {"multi_instance": "pp", "aggregated": {"instance_types": ["g6e.2xlarge"],
                                                              "tp": [1], "ep": [1], "pp": [16]}},
            "timing": {}, "network": {}}
    a = S3.enumerate_shapes(spec, fixture_ctx(tmp_path), [""], ["vllm_default"])[0]
    assert S3.pp_dominance_extra(dict(spec, timing={"stage_timing": "equal"}), a) != S3.pp_dominance_extra(spec, a)


def test_runner_reaches_the_pp_table_pipeline_and_identity(tmp_path):
    """pp.md §3.3 A8: [timing].pp_runner = "async_v2" is recorded (with its stop rule) in
    [roles.<role>.pp] and [engine.scheduler.pipeline], changes the candidate id and the PP
    dominance signature; the sync default leaves tables, ids and signatures unchanged."""
    (k0, c0), *_ = _plan_pp(tmp_path / "d")
    assert "runner" not in c0["roles"]["aggregated"]["pp"]
    (ks, cs), *_ = _plan_pp(tmp_path / "s", timing_extra='pp_runner = "sync_v1"')
    assert ks == k0 and cs["roles"] == c0["roles"] and "pipeline" not in cs["engine"]["scheduler"]
    (k1, c1), *_ = _plan_pp(tmp_path / "a", timing_extra='pp_runner = "async_v2"')
    assert c1["roles"]["aggregated"]["pp"]["runner"] == "async_v2"
    assert c1["roles"]["aggregated"]["pp"]["async_stop"] == "eos"
    assert c1["engine"]["scheduler"]["pipeline"] == {"runner": "async_v2", "async_stop": "eos"}
    assert k1 != k0
    (k2, c2), *_ = _plan_pp(tmp_path / "m", timing_extra='pp_runner = "async_v2"\npp_async_stop = "max_tokens"')
    assert c2["engine"]["scheduler"]["pipeline"]["async_stop"] == "max_tokens" and k2 not in (k0, k1)
    from tools.planner.plan.run_config import pipeline_section

    with pytest.raises(P.PlanError, match="pp_runner"):
        pipeline_section({"pp_runner": "fancy"})
    with pytest.raises(P.PlanError, match="pp_async_stop"):
        pipeline_section({"pp_async_stop": "eos"})
    spec = {"search": {"multi_instance": "pp", "aggregated": {"instance_types": ["g6e.2xlarge"],
                                                              "tp": [1], "ep": [1], "pp": [16]}},
            "timing": {}, "network": {}}
    a = S3.enumerate_shapes(spec, fixture_ctx(tmp_path), [""], ["vllm_default"])[0]
    base = S3.pp_dominance_extra(spec, a)
    async_eos = S3.pp_dominance_extra(dict(spec, timing={"pp_runner": "async_v2"}), a)
    assert async_eos != base
    # the default spelled out is the default: explicit sync V1 keeps the pre-A8 signature,
    # and async V2's implied stop rule equals the explicit "eos"
    assert S3.pp_dominance_extra(dict(spec, timing={"pp_runner": "sync_v1"}), a) == base
    assert S3.pp_dominance_extra(dict(spec, timing={"pp_runner": "async_v2", "pp_async_stop": "eos"}),
                                 a) == async_eos
    assert S3.pp_dominance_extra(dict(spec, timing={"pp_runner": "async_v2",
                                                    "pp_async_stop": "max_tokens"}), a) != async_eos


def test_detect_s_axis_needs_a_legacy_role(tmp_path):
    """arch §8.9: vllm_restart takes the legacy detect_s axis for its legacy (non-PP) roles. A PP3
    candidate has no legacy role, so its non-zero value is rejected and only its d = 0 candidate
    (no detect_s written) is feasible; a width-one (legacy) candidate is never rejected for it
    (here it fails for other reasons: PP1 does not fit, PP parameters need a PP role)."""
    p = pp_spec(tmp_path, agg(pp="[1, 3]", extra=f"{DETECT}\ndetect_s = [0.0, 5.0]"))
    sp = P.load_spec(p, ROOT)
    ctx = P.build_context(sp, opts(tmp_path / "o"))
    cands = P.enumerate_candidates(sp, ctx)
    det = lambda c: (c.table.get("policy_params") or {}).get("detect_s", 0.0)
    why = "policy:detect_s_without_legacy_role"
    pp3 = [c for c in cands if c.roles["aggregated"].is_pp]
    legacy = [c for c in cands if not c.roles["aggregated"].is_pp]
    assert pp3 and legacy and {det(c) for c in legacy} == {0.0, 5.0}
    assert {det(c) for c in pp3 if c.feasible} == {0.0}
    assert all((why in c.reasons) == (det(c) == 5.0) for c in pp3)
    assert not any(why in c.reasons for c in legacy)


def test_spotserve_needs_a_pp_role_and_unreplicated_kv_heads():
    """Review fix: pp_spotserve on a run without a PP role is rejected (the Rust config refuses
    it), and so is a PP role with replicated KV heads (the Rust build has no validated re-shard
    mapping for them)."""
    from types import SimpleNamespace as NS

    from tools.planner.plan.candidates import pp_policy_reasons

    pol = {"policy": "pp_spotserve"}
    legacy = {"aggregated": NS(is_pp=False)}
    assert pp_policy_reasons(pol, legacy) == ["policy:pp_spotserve_without_pp_role"]
    assert pp_policy_reasons({"policy": "vllm_restart"}, legacy) == []
    pp = {"aggregated": NS(is_pp=True)}
    res = lambda copies: {"aggregated": NS(pp=NS(kv_head_copies=copies))}
    assert pp_policy_reasons(pol, pp, res(1)) == []
    assert pp_policy_reasons(pol, pp, res(2)) == ["aggregated:pp_spotserve_replicated_kv_heads"]
    assert pp_policy_reasons({"policy": "pp_shrink_restart"}, pp, res(2)) == []


def test_pp_policies_take_replace_at():
    """The PP policies read replace_at (Rust policy::from_name), so a declared replace_at axis
    multiplies them like drain; an undeclared one leaves their tables (and keys) unchanged."""
    from tools.planner.plan.candidates import _policy_tables

    pols = ["vllm_restart", "pp_shrink_restart", "pp_spotserve"]
    tables = _policy_tables({"policy": pols, "replace_at": ["kill", "notice"], "aggregated": {}}, ["aggregated"])
    assert sorted((t["policy"], t["replace_at"]) for t in tables) == sorted(
        (p, at) for p in pols for at in ("kill", "notice"))
    plain = _policy_tables({"policy": pols, "aggregated": {}}, ["aggregated"])
    assert plain == [{"policy": p} for p in pols]
