"""tools/kv_sizing.py against vLLM startup logs ("Available KV cache memory: X GiB"), and the
planner's opt-in use of it (feasibility `[timing].kv_sizing`).

Each LOGS case is one logged vLLM start (docs/design/ttft-kv-sizing.md §2, table numbers in
the ids). ``role`` says how far the case is independent of the constants:

- ``fit``: a constant was fitted on this log; agreement is by construction.
- ``weights_from_log``: the reserve constants are independent, but the loaded weights come from
  this same log (LOADED_WEIGHT_GIB), so only the reserve is tested.
- ``independent``: nothing was taken from this log.
- ``outlier``: a documented miss, pinned so a change is noticed.

Tolerance 3% of the logged KV bytes, except outliers (their pinned band).
"""

from dataclasses import replace
from pathlib import Path

import pytest

from tools import kv_sizing as K
from tools.planner import catalog as C
from tools.planner.feasibility import Context, RoleChoice, check_role

ROOT = Path(__file__).resolve().parents[2]
GIB = K.GIB
LLAMA8 = ROOT / "catalog/models/llama-3.1-8b-instruct.toml"
LLAMA70 = ROOT / "spotlab/configs/models/llama-3.1-70b.toml"
GPTOSS = ROOT / "catalog/models/gpt-oss-120b.toml"
V_LLAMA, V_GPTOSS = 128256, 201088
GPTOSS_FULL = 18 * 2 * 8 * 64 * 2  # bytes/token at TP1 in the 18 full-attention layers


def _weights(label, gpu, tp, prof, toml):
    il = K.Weights(C.load_il_model(toml).load_bytes_per_rank(tp), "il_toml")
    return K.resolve_weights(prof, label, gpu, tp, 1, il)


# (id, profile, util or None (profile's), total GiB, model TOML, (label, gpu) for logged weights,
#  tp, max_num_seqs, vocab, logged KV GiB, role, band (lo, hi) of rel. error for outliers)
LOGS = [
    # 1: vllm#42510 / #42593 (v0.14.1), H100 80GB HBM3, defaults. Fits base_reserve_gib.
    ("1-llama8b-h100-tp1-v0.14", K.VLLM_LE_0_19, None, 79.19, LLAMA8, None, 1, 1024, V_LLAMA, 51.39, "fit", None),
    # 2: vllm#24230 (v0.10.1.1), H100 PCIe 80GB (same device total assumed).
    ("2-llama8b-h100pcie-tp1-v0.10", K.VLLM_LE_0_19, None, 79.19, LLAMA8, None, 1, 1024, V_LLAMA, 51.37,
     "independent", None),
    # 3: vllm#33756 (v0.15.0), 141 GB part (H200 inferred), defaults. Fits the sampler constant;
    # the TP1 loaded weights (64.38) are this log's.
    ("3-gptoss-h200-tp1-v0.15", K.VLLM_LE_0_19, None, 139.72, GPTOSS, ("gpt-oss-120b", "h200_sxm"), 1, 1024,
     V_GPTOSS, 53.94, "fit", None),
    # 4: vllm#29095 (v0.11.0), H200 NVL TP2, util 0.92, --max-num-seqs 128.
    ("4-gptoss-h200nvl-tp2-v0.11", K.VLLM_LE_0_19, 0.92, 139.72, GPTOSS, ("gpt-oss-120b", "h200_sxm"), 2, 128,
     V_GPTOSS, 93.39, "weights_from_log", None),
    # 5: EuroEval#1120 (v0.10.1.1), H100 TP2, defaults: +5% (TP2 communication buffers unmodeled).
    ("5-gptoss-h100-tp2-v0.10", K.VLLM_LE_0_19, None, 79.19, GPTOSS, ("gpt-oss-120b", "h100_sxm"), 2, 1024,
     V_GPTOSS, 28.03, "outlier", (0.03, 0.08)),
    # 6: vllm#46933 (v0.23.1), H100 TP2, defaults (0.92, graph estimate 0.60 GiB subtracted), V1
    # runner, CPU-offload connector. Fits VLLM_0_32's sampler constant and graph term; weights
    # (31.36) are this log's. The ONLY log behind the vllm_0.32 profile.
    ("6-gptoss-h100-tp2-v0.23", K.VLLM_0_32, None, 79.19, GPTOSS, ("gpt-oss-120b", "h100_sxm"), 2, 1024,
     V_GPTOSS, 37.06, "fit", None),
    # 7: vllm#19668 (v0.9.1), A100 80GB PCIe TP4, defaults (A100: max_num_seqs 256); Llama-3.3-70B
    # has the 3.1-70B geometry. A100 total 79.15 GiB assumed.
    ("7-llama70b-a100-tp4-v0.9", K.VLLM_LE_0_19, None, 79.15, LLAMA70, None, 4, 256, V_LLAMA, 37.57,
     "independent", None),
    # 9: vllm#33155 (v0.14-0.15), H100 TP1, util 0.97, max_num_seqs 1: +9%, unexplained (the
    # issue's other flags are not all stated).
    ("9-gptoss-h100-tp1-v0.15", K.VLLM_LE_0_19, 0.97, 79.19, GPTOSS, ("gpt-oss-120b", "h100_sxm"), 1, 1,
     V_GPTOSS, 11.02, "outlier", (0.05, 0.12)),
]


def _pool(case):
    _id, prof, util, total, toml, key, tp, seqs, vocab, _logged, _role, _band = case
    if util is not None:
        prof = replace(prof, gpu_memory_utilization=util)
    label, gpu = key or (None, None)
    w = _weights(label, gpu, tp, prof, toml)
    m = C.load_il_model(toml)
    full = m.kv_bytes_per_rank(10**7 + 1, tp) - m.kv_bytes_per_rank(10**7, tp)
    return K.size_pool(prof, total_gib=total, weights=w, max_num_seqs=seqs, max_num_batched_tokens=8192,
                       vocab=vocab, full_bytes_per_token=full, block_size=16)


@pytest.mark.parametrize("case", LOGS, ids=[c[0] for c in LOGS])
def test_pool_bytes_match_vllm_log(case):
    logged, role, band = case[9], case[10], case[11]
    err = _pool(case).budget_bytes / GIB / logged - 1
    if role == "outlier":
        assert band[0] <= err <= band[1]
    else:
        assert abs(err) <= 0.03


def test_fit_points_are_labeled():
    """Three of the eight checks are fits; two more take their weights from the log under test."""
    roles = [c[10] for c in LOGS]
    assert roles.count("fit") == 3 and roles.count("weights_from_log") == 1
    assert roles.count("independent") == 2 and roles.count("outlier") == 2


def test_pool_is_physical_bytes_rounded_once():
    """Pool: bytes → blocks of full-attention-group bytes, floored once; no per-request window
    is subtracted (sliding windows are charged per request, below)."""
    pool = _pool(LOGS[2])
    assert pool.bytes_per_block == GPTOSS_FULL * 16
    assert pool.blocks == int(pool.budget_bytes // (GPTOSS_FULL * 16))
    assert pool.tokens == pool.blocks * 16
    assert pool.meta()["kv_weights_source"] == "logged"
    assert pool.meta()["kv_sampler_rows"] == 1024


def test_per_request_window_charge_is_separate():
    """Per request, the simulator holds the sliding-window layers' blocks on top of the content
    blocks (src/kv_cache/manager.rs `blocks_for_context` = content + aux). The IL model's bytes
    split the same way: full layers grow with context, window layers stop at 128 tokens."""
    m = C.load_il_model(GPTOSS)
    full = m.kv_bytes(1001) - m.kv_bytes(1000)
    assert full == GPTOSS_FULL
    window = m.kv_bytes(10**6) - 10**6 * full
    assert window == 18 * 2 * 8 * 64 * 2 * 128
    assert m.kv_bytes(100) == 100 * 2 * GPTOSS_FULL  # inside the window both groups grow


def test_sampler_rows_and_overrides():
    w = K.Weights(60 * GIB, "x")
    kw = dict(total_gib=139.72, weights=w, vocab=V_GPTOSS, full_bytes_per_token=GPTOSS_FULL, block_size=16)
    a = K.size_pool(K.VLLM_LE_0_19, max_num_seqs=1024, max_num_batched_tokens=256, **kw)
    assert a.sampler_rows == 256  # min(max_num_seqs, max_num_batched_tokens)
    b = K.size_pool(K.VLLM_LE_0_19, max_num_seqs=256, max_num_batched_tokens=8192, **kw)
    assert a.budget_bytes == b.budget_bytes
    c = K.size_pool(K.VLLM_LE_0_19, max_num_seqs=256, max_num_batched_tokens=8192,
                    overrides=K.Overrides(extra_reserve_gib=1.0, cudagraph_gib=0.5), **kw)
    assert b.budget_bytes - c.budget_bytes == pytest.approx(1.5 * GIB)
    assert K.Overrides.from_timing({"kv_sampler_bytes_per_logit": 20}).sampler_bytes_per_logit == 20.0


def test_profiles_restricted_to_supported_tuples():
    assert K.VLLM_0_32.unsupported("h200_sxm", 1, 8192) is None
    assert K.VLLM_0_32.unsupported("l40s", 1, 8192) == "no_device_total:l40s"
    assert K.VLLM_0_32.unsupported("h200_sxm", 1, 16384) == "max_num_batched_tokens>8192"
    assert K.VLLM_0_32.unsupported("h200_sxm", 16, 8192) == "tp>8"
    with pytest.raises(ValueError):
        K.check_name("vllm_pre_0.21")


def test_il_weights_match_logged_loads():
    """IL TOML load bytes vs "Model loading took" (dense BF16: within 1%)."""
    assert C.load_il_model(LLAMA8).load_bytes_per_rank(1) / GIB == pytest.approx(14.9889, rel=0.01)  # vllm#24230
    assert C.load_il_model(LLAMA70).load_bytes_per_rank(4) / GIB == pytest.approx(32.8894, rel=0.01)  # vllm#19668
    # gpt-oss: checkpoint bytes (65.25e9) incl. MXFP4 scales; vLLM loads ~6% more (logged table).
    assert C.load_il_model(GPTOSS).load_bytes_per_rank(1) == pytest.approx(65_248_815_744, rel=0.01)


def test_block_scale_bytes_honored(tmp_path):
    base = GPTOSS.read_text()
    assert "scale = { group = 32 }" in base
    two = tmp_path / "m.toml"
    two.write_text(base.replace("scale = { group = 32 }", "scale = { group = 32, bytes = 2.0 }"))
    assert C.load_il_model(two).scale_bytes == pytest.approx(2 * C.load_il_model(GPTOSS).scale_bytes)


# ----------------------------------------------------------------- planner (feasibility) integration
PROVIDER = C.load_provider(ROOT / "providers/aws.toml")
REG = C.load_registry()
H200 = next(t.name for t in PROVIDER.values() if t.gpu == "h200_sxm" and t.gpus == 8)
H100 = "p5.48xlarge"


def _cov(label, gpu, tp, kv_tokens=1_900_000, prec="checkpoint", weights=None, ctx_len=131072):
    t = C.CovTuple(label, gpu, "vllm", "0.32.0", prec, tp, 1, 16, True, ["aggregated", "prefill", "decode"], True,
                   True, 141.0, weights, kv_tokens, ctx_len, [("prefill", 1, ctx_len, 1.0), ("decode", 1, ctx_len, 1.0)],
                   "test")
    return t


def _ctx(model, tuples, timing=None, v3=False, variants=None):
    entry = REG["models"][model]
    il = C.load_il_model(ROOT / entry["il_toml"])
    tm = {"backend": "vllm", "backend_version": "0.32.0", "precision": "bf16", "kv_block_size": 16,
          "silicon_frac_min": 0.0, "mixed_prefill": True}
    tm.update(timing or {})
    wl = {"meta": {"max_context": il.max_seq_len}, "max_unit_tokens": 20000, "mean_unit_tokens": 9216}
    c = Context(ROOT, PROVIDER, il, entry, C.CoverageIndex(tuples), tm, wl, REG)
    c.v3 = v3
    if variants:
        from tools.planner import search3 as S3
        c.variants = S3.load_variants(entry, lambda p: ROOT / p)
    return c


def _rc(it, tp=1, role="aggregated", **kw):
    return RoleChoice(role, it, tp, 1, 1, 1, 0.0, 0, **kw)


def test_planner_default_is_aisim_and_unchanged():
    ctx = _ctx("gpt-oss-120b", [_cov("gpt-oss-120b", "h200_sxm", 1)])
    d = check_role(_rc(H200), ctx).derived
    assert d["fit_source"] == "coverage" and d["kv_tokens_per_replica"] == 1_900_000
    assert not any(k.startswith("kv_sizing") or k.startswith("kv_reserve") for k in d)


def test_planner_opt_in_sizes_pool_from_emitted_limits():
    """gpt-oss H200 TP1, v2 (emitted 256 / 8192), le_0.19: logged weights, sampler at 256 rows."""
    ctx = _ctx("gpt-oss-120b", [_cov("gpt-oss-120b", "h200_sxm", 1)], {"kv_sizing": "vllm_le_0.19"})
    d = check_role(_rc(H200), ctx).derived
    want = K.size_pool(K.VLLM_LE_0_19, total_gib=139.72, weights=K.Weights(64.38 * GIB, "logged"),
                       max_num_seqs=256, max_num_batched_tokens=8192, vocab=V_GPTOSS,
                       full_bytes_per_token=GPTOSS_FULL, block_size=16)
    assert d["fit_source"] == "coverage+vllm_le_0.19" and d["kv_sizing"] == "vllm_le_0.19"
    assert d["kv_weights_source"] == "logged" and d["kv_sampler_rows"] == 256
    assert d["kv_tokens_per_replica"] == want.tokens and d["kv_blocks"] == want.blocks
    assert d["kv_tokens_aisim"] == 1_900_000
    # v3 vllm_default on H200 = ge70 tier (1024 / 8192): the sampler reserve grows.
    ctx3 = _ctx("gpt-oss-120b", [_cov("gpt-oss-120b", "h200_sxm", 1)], {"kv_sizing": "vllm_le_0.19"}, v3=True)
    d3 = check_role(_rc(H200), ctx3).derived
    assert d3["kv_sampler_rows"] == 1024 and d3["max_num_seqs"] == 1024
    assert d3["kv_budget_gib_per_rank"] == pytest.approx(53.94, rel=0.01)  # log 3


def test_planner_kv_derived_sized_at_uncapped_limits():
    ctx = _ctx("gpt-oss-120b", [_cov("gpt-oss-120b", "h200_sxm", 1)], {"kv_sizing": "vllm_le_0.19"}, v3=True)
    d = check_role(_rc(H200, scheduler_profile="kv_derived"), ctx).derived
    assert d["kv_sampler_rows"] == 1024  # the uncapped default (conservative)
    assert d["max_num_seqs"] == d["kv_tokens_per_replica"] // 9216 < 1024


def test_planner_heterogeneous_pd_roles_sized_separately():
    ctx = _ctx("gpt-oss-120b", [_cov("gpt-oss-120b", "h200_sxm", 1), _cov("gpt-oss-120b", "h100_sxm", 2)],
               {"kv_sizing": "vllm_0.32"})
    p = check_role(_rc(H200, role="prefill"), ctx).derived
    d = check_role(_rc(H100, tp=2, role="decode"), ctx).derived
    assert p["kv_weights_source"] == "il_toml"  # no 0.32 TP1 load logged
    assert d["kv_weights_source"] == "logged" and d["kv_weights_gib_per_rank"] == 31.36
    # log 6 (37.06 GiB at 1024 rows) plus the sampler reserve of the 768 rows not emitted here
    assert d["kv_budget_gib_per_rank"] == pytest.approx(37.06 + 768 * 17.76 * V_GPTOSS / GIB, rel=0.03)
    assert p["kv_blocks"] != d["kv_blocks"]


def test_planner_tp_head_replication():
    """Qwen3-235B (4 KV heads) at TP8: one replicated head per rank, so per-rank bytes per token
    are 2× the sharded share."""
    model = "qwen3-235b-2507-fp8"
    il = C.load_il_model(ROOT / REG["models"][model]["il_toml"])
    ctx = _ctx(model, [_cov(model, "h200_sxm", 8, ctx_len=il.max_seq_len)], {"kv_sizing": "vllm_0.32", "precision": "fp8"})
    r = check_role(_rc(H200, tp=8), ctx)
    d = r.derived
    assert d["fit_source"] == "coverage+vllm_0.32", r.reasons
    per_rank = il.kv_bytes_per_rank(10**7 + 1, 8) - il.kv_bytes_per_rank(10**7, 8)
    assert il.kv_replicated(8) and per_rank == pytest.approx(2 * (il.kv_bytes(10**7 + 1) - il.kv_bytes(10**7)) / 8)
    budget = d["kv_budget_gib_per_rank"] * GIB
    assert d["kv_blocks"] == pytest.approx(budget / (per_rank * 16), abs=1)


def test_planner_fp8_variant_weights_from_its_toml():
    model = "llama-3.1-70b"
    tuples = [_cov("llama3.1-70b-fp8dyn", "h200_sxm", 4, prec="fp8"), _cov("llama3.1-70b", "h200_sxm", 4)]
    ctx = _ctx(model, tuples, {"kv_sizing": "vllm_0.32"}, v3=True, variants=True)
    fp8 = check_role(_rc(H200, tp=4, variant="fp8dyn"), ctx).derived
    bf16 = check_role(_rc(H200, tp=4, variant="bf16"), ctx).derived
    assert fp8["kv_weights_source"] == bf16["kv_weights_source"] == "il_toml"
    assert fp8["kv_weights_gib_per_rank"] < 0.6 * bf16["kv_weights_gib_per_rank"]
    assert fp8["kv_blocks"] > bf16["kv_blocks"]


def test_planner_runtime_quant_uses_coverage_weights():
    """v2 precision fp8 on the BF16 checkpoint TOML: the IL TOML is the wrong precision, so the
    coverage tuple's AISim weights are used; none → fallback with the reason."""
    tm = {"kv_sizing": "vllm_0.32", "precision": "fp8"}
    ctx = _ctx("llama-3.1-8b", [_cov("llama3.1-8b", "h100_sxm", 1, prec="fp8", weights=8.5)], tm)
    d = check_role(_rc(H100), ctx).derived
    assert d["kv_weights_source"] == "aisim_coverage" and d["kv_weights_gib_per_rank"] == 8.5
    ctx = _ctx("llama-3.1-8b", [_cov("llama3.1-8b", "h100_sxm", 1, prec="fp8")], tm)
    d = check_role(_rc(H100), ctx).derived
    assert d["kv_sizing_fallback"] == "no_weights_for_precision:fp8" and d["fit_source"] == "coverage"


def test_planner_fallbacks_are_published():
    on = {"kv_sizing": "vllm_0.32"}
    # unsupported tuple: L40S has no device total
    l40s = next(t.name for t in PROVIDER.values() if t.gpu == "l40s" and t.gpus == 1)
    d = check_role(_rc(l40s), _ctx("llama-3.1-8b", [_cov("llama3.1-8b", "l40s", 1)], on)).derived
    assert d["kv_sizing_fallback"] == "no_device_total:l40s" and d["fit_source"] == "coverage"
    # token budget beyond the fitted one
    d = check_role(_rc(H100), _ctx("llama-3.1-8b", [_cov("llama3.1-8b", "h100_sxm", 1)],
                                   dict(on, max_batched_tokens=16384))).derived
    assert d["kv_sizing_fallback"] == "max_num_batched_tokens>8192"
    # explicit kv_blocks wins
    d = check_role(_rc(H100), _ctx("llama-3.1-8b", [_cov("llama3.1-8b", "h100_sxm", 1)],
                                   dict(on, kv_blocks=1234))).derived
    assert d["kv_blocks"] == 1234 and d["kv_sizing_fallback"] == "explicit_kv_blocks"
    # ... and the profile is not applied: the same metadata as any fallback
    assert d["fit_source"] == "coverage" and "kv_sizing" not in d and "kv_tokens_aisim" not in d
    assert d["kv_tokens_per_replica"] == 1_900_000
    # DP-attention (IL TOML path)
    ctx = _ctx("gpt-oss-120b", [_cov("gpt-oss-120b", "h200_sxm", 2)], on)
    d = check_role(_rc(H200, tp=2, dp_attention=True), ctx).derived
    assert d["fit_source"] == "il_toml_dp_attention" and d["kv_sizing_fallback"] == "dp_attention"
    # no coverage tuple
    d = check_role(_rc(H100), _ctx("llama-3.1-8b", [], on)).derived
    assert d["kv_sizing_fallback"] == "no_coverage"


def test_planner_rejects_unknown_profile():
    with pytest.raises(ValueError):
        check_role(_rc(H200), _ctx("gpt-oss-120b", [_cov("gpt-oss-120b", "h200_sxm", 1)], {"kv_sizing": "bogus"}))


@pytest.mark.parametrize("k", ["kv_extra_reserve_gib", "kv_cudagraph_gib", "kv_sampler_bytes_per_logit"])
@pytest.mark.parametrize("v", [True, "1.0", -5.0, float("inf"), float("nan")])
def test_override_knobs_validated(k, v):
    with pytest.raises(ValueError, match=k):
        K.Overrides.from_timing({k: v})
    assert K.Overrides.from_timing({k: 0}) is not None


def _pd_plan_spec(tmp_path, timing=""):
    """tools/tests/test_planner's P/D spec (llama-3.1-8b) with H200 prefill, H100 decode, TP1."""
    from tools.tests.test_planner import _pd_spec

    p = _pd_spec(tmp_path, it=f'"{H200}"')
    p.write_text(p.read_text().replace("[timing]\n", "[timing]\n" + timing, 1))
    return p


def _pd_engine(tmp_path, timing=""):
    from tools.planner import plan as P
    from tools.tests.test_planner import _opts

    o = _opts(tmp_path / "plan")
    sp = P.load_spec(_pd_plan_spec(tmp_path, timing), ROOT)
    ctx = P.build_context(sp, o)
    ctx.coverage = C.CoverageIndex([_cov("llama3.1-8b", "h200_sxm", 1), _cov("llama3.1-8b", "h100_sxm", 1)])
    (cand,) = [c for c in P.enumerate_candidates(sp, ctx) if c.feasible]
    return P.engine_section(sp, cand, o), ctx


def test_plan_emits_per_role_kv_blocks_under_a_profile(tmp_path):
    """Through build_context / enumerate_candidates / engine_section: the default keeps one flat
    [engine] with the coverage figure; vllm_0.32 sizes each role on its own GPU and emits
    [engine.prefill] / [engine.decode] kv_blocks."""
    eng, _ = _pd_engine(tmp_path)
    assert eng["kv_blocks"] == 1_900_000 // 16 and "prefill" not in eng and "decode" not in eng
    eng, ctx = _pd_engine(tmp_path, 'kv_sizing = "vllm_0.32"\n')
    want = {r: check_role(_rc(it, role=r), ctx).derived["kv_blocks"]
            for r, it in (("prefill", H200), ("decode", H100))}
    assert {r: eng[r]["kv_blocks"] for r in want} == want
    assert want["prefill"] > want["decode"] > 0 and eng["kv_blocks"] == want["prefill"]


@pytest.mark.parametrize("timing", ['kv_sizing = "bogus"\n', "kv_cudagraph_gib = -1.0\n"])
def test_plan_rejects_invalid_kv_sizing(tmp_path, timing):
    from tools.planner import plan as P
    from tools.tests.test_planner import _opts

    with pytest.raises(P.PlanError, match="kv_sizing|kv_cudagraph_gib"):
        P.plan(_pd_plan_spec(tmp_path, timing), _opts(tmp_path / "plan"))


def test_planner_pp_keeps_its_stage_layout(tmp_path):
    from tools.planner.feasibility import check_shape
    from tools.tests import test_pp_planner as PPT

    cov = C.CovTuple("fixture", "l40s", "vllm", "0.32.0", "checkpoint", 1, 1, 16, True, None, True, False, 44.0,
                     470.0, 0, 262144, [("prefill", 0, 262144, 1.0), ("decode", 0, 262144, 1.0)], "cov.json", "abc")
    ctx = PPT.fixture_ctx(tmp_path)
    ctx.coverage = C.CoverageIndex([cov])
    ctx.model_entry["precision"] = {"bf16": "checkpoint"}
    ctx.timing["kv_sizing"] = "vllm_0.32"
    r = check_shape(PPT.pp_rc(pp=16), ctx)
    assert r.ok, r.reasons
    assert r.derived["fit_source"] == "pp_stage_layout" and r.derived["kv_sizing_fallback"] == "pp_stage_layout"


def _coverage_file(path, gpus):
    from tools.coverage.records import SCHEMA

    entries = [{"label": "llama3.1-8b", "usable": True, "worker_types": ["aggregated", "prefill", "decode"],
                "mixed_ops_supported": True, "model_max_context": 131072, "spec_path": None,
                "key": {"gpu": g, "backend": "vllm", "backend_version": "0.32.0", "precision": "checkpoint",
                        "tp": 1, "ep": 1, "pp": 1, "kv_block_size": 16},
                "memory": {"fits": True, "gpu_capacity_gib": 141.0, "weights_gib_per_rank": None,
                           "kv_tokens_per_replica": 1_900_000},
                "provenance_by_context": [{"phase": ph, "context": [1, 131072], "silicon_frac": 1.0}
                                          for ph in ("prefill", "decode")]} for g in gpus]
    path.write_text(__import__("json").dumps({"schema": SCHEMA, "entries": entries}))
    return path


@pytest.mark.parametrize("timing", ["", 'kv_sizing = "vllm_0.32"\n'])
def test_plan_round_trip_candidates_and_run_tomls(tmp_path, timing):
    """P.plan() from a coverage file, prefill on H200 (profile applies) or L40S (no device
    total: fallback) and decode on H100. candidates.parquet carries the published kv_* columns
    only under a profile, mixed supported and fallback rows; every run TOML's kv_blocks match
    its candidate's rows."""
    import json
    import tomllib

    import pandas as pd

    from tools.planner import plan as P
    from tools.tests.test_planner import _opts, _pd_spec

    l40s = next(t.name for t in PROVIDER.values() if t.gpu == "l40s" and t.gpus == 1)
    cov = _coverage_file(tmp_path / "coverage.json", ["h200_sxm", "h100_sxm", "l40s"])
    spec = _pd_spec(tmp_path, it=f'"{H200}", "{l40s}"')
    spec.write_text(spec.read_text().replace("[timing]\n", "[timing]\n" + timing, 1))
    out = tmp_path / "plan"
    s = P.plan(spec, replace(_opts(out), coverage=[cov]))
    assert s["n_feasible"] == 2 and s["n_runs"] > 0
    cands = pd.read_parquet(out / "candidates.parquet")
    feas = cands[cands["feasible"]].set_index("prefill_gpu")
    assert sorted(feas.index) == ["h200_sxm", "l40s"]
    aisim = 1_900_000 // 16
    if timing:
        assert feas.loc["h200_sxm", "prefill_fit_source"] == "coverage+vllm_0.32"
        assert feas.loc["h200_sxm", "prefill_kv_sizing"] == "vllm_0.32"
        assert feas.loc["l40s", "prefill_fit_source"] == "coverage"
        assert feas.loc["l40s", "prefill_kv_sizing_fallback"] == "no_device_total:l40s"
        assert feas.loc["l40s", "prefill_kv_blocks"] == aisim
        assert set(feas["decode_kv_sizing"]) == {"vllm_0.32"} and (feas["decode_kv_blocks"] < aisim).all()
        assert feas.loc["h200_sxm", "prefill_kv_blocks"] != aisim
    else:
        assert not [c for c in cands.columns if "kv_sizing" in c]
        assert set(feas["prefill_fit_source"]) == set(feas["decode_fit_source"]) == {"coverage"}
        assert set(feas["prefill_kv_blocks"]) == set(feas["decode_kv_blocks"]) == {aisim}
    want = {r["candidate_key"]: {role: int(r[f"{role}_kv_blocks"]) for role in ("prefill", "decode")}
            for _, r in feas.iterrows()}
    lines = [json.loads(l) for l in (out / "plan.jsonl").read_text().splitlines()]
    assert {l["meta"]["candidate_key"] for l in lines} == set(want)
    for l in lines:
        eng = tomllib.loads((out / l["toml"]).read_text())["engine"]
        blocks = want[l["meta"]["candidate_key"]]
        got = ({r: eng[r]["kv_blocks"] for r in blocks} if "prefill" in eng
               else {r: eng["kv_blocks"] for r in blocks})
        assert got == blocks
        assert ("prefill" in eng) == (blocks["prefill"] != blocks["decode"])
