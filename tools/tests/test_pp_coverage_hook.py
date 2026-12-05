"""Planner hook for PP-stage coverage (docs/design/pp.md §7 "Feasibility"; docs/schemas.md §4).

PP roles price with the AISim PP1 tuple at the stage-local TP/EP. Where the whole model does not
fit one instance at that TP, the legacy coverage.json holds only a no-fit (unusable) row and the
tuple lives in pp_coverage.json, a separate index that check_pp_shape reads after the legacy one.
Fixtures are the real rows (2026-12-05): fixtures/coverage_llama70b_l40s.json (the four
llama3.1-70b / l40s / vllm rows of coverage.json) and fixtures/pp_coverage_l40s_tp1.json.
"""
import json
from pathlib import Path

from tools.planner import catalog as C
from tools.planner import plan as P
from tools.planner.feasibility import check_shape
from tools.planner.plan.common import options_dict
from tools.tests.test_pp_planner import agg, pp_rc, pp_spec
from tools.tests.test_search_v3 import REG, ROOT, ctx3, opts, rc

FIX = Path(__file__).resolve().parent / "fixtures"
LEGACY = FIX / "coverage_llama70b_l40s.json"
PPCOV = FIX / "pp_coverage_l40s_tp1.json"
SHA_TP1 = "49f728cd6b1b7f15"  # AISim PP1 spec, Llama-3.1-70B BF16, L40S TP1, vLLM 0.32.0, kv16
SHA_TP4 = "f182430c0ce2e09b"  # legacy usable tuple, L40S TP4


def index(path):
    return C.CoverageIndex(C.load_coverage([path]))


def ctx70(pp_coverage=True):
    ctx = ctx3("llama-3.1-70b")
    ctx.coverage = index(LEGACY)
    ctx.pp_coverage = index(PPCOV) if pp_coverage else None
    return ctx


def test_pp_role_falls_back_to_pp_stage_coverage():
    """L40S TP1 PP>1: legacy has only the unusable whole-model no-fit row; the PP index supplies
    the PP1 compute tuple. PP4 resolves coverage but its tightest stage cannot hold one
    131,072-token max_model_len sequence; PP5 is feasible."""
    without = check_shape(pp_rc("g6e.2xlarge", pp=5, variant="bf16"), ctx70(pp_coverage=False))
    assert without.reasons == ["coverage_not_usable"] and without.derived["spec_sha"] is None

    ctx = ctx70()
    p4 = check_shape(pp_rc("g6e.2xlarge", pp=4, variant="bf16"), ctx)
    assert p4.derived["spec_sha"] == SHA_TP1 and p4.derived["coverage_source"] == PPCOV.name
    assert p4.reasons == ["pp_hbm_fit:kv_max_model_len:51168<131072"]

    p5 = check_shape(pp_rc("g6e.2xlarge", pp=5, variant="bf16"), ctx)
    assert p5.ok, p5.reasons
    d = p5.derived
    assert d["spec_sha"] == SHA_TP1 and d["coverage_source"] == PPCOV.name
    assert d["fit_source"] == "pp_stage_layout" and d["kv_tokens_per_replica"] == 168416
    assert d["pp_stage_layers"] == "16,16,16,16,16"


def test_legacy_usable_row_wins_and_legacy_shapes_are_unchanged():
    ctx = ctx70()
    # A usable legacy tuple at the stage TP is used as before (L40S TP4 PP2).
    r = check_shape(pp_rc("g6e.12xlarge", tp=4, pp=2, variant="bf16"), ctx)
    assert r.derived["spec_sha"] == SHA_TP4 and r.derived["coverage_source"] == LEGACY.name
    # Legacy (PP1) shapes never read the PP index: identical results with and without it.
    for choice in (rc("g6e.2xlarge", tp=1, replicas=1), rc("g6e.12xlarge", tp=4, replicas=1),
                   rc("g6e.12xlarge", tp=2, replicas=2)):
        a, b = check_shape(choice, ctx70()), check_shape(choice, ctx70(pp_coverage=False))
        assert (a.ok, a.reasons, a.derived) == (b.ok, b.reasons, b.derived)
    no_fit = check_shape(rc("g6e.2xlarge", tp=1, replicas=1), ctx)
    assert "coverage_not_usable" in no_fit.reasons and "hbm_fit:weights" in no_fit.reasons


def test_plan_llama70b_l40s_tp1_pp_spec_is_feasible_with_stage_tuple(tmp_path):
    """End to end (plan): a Llama-70B BF16 L40S TP1 spec at widths 4 and 5. Both resolve the
    PP1 stage tuple 49f728cd6b1b7f15; PP5 plans runs whose [engine].spec is that artifact."""
    import pandas as pd
    import tomllib

    timing = tmp_path / "specs"
    timing.mkdir()
    (timing / f"{SHA_TP1}.bin").write_bytes(b"spec")
    spec = pp_spec(tmp_path, agg(pp="[4, 5]"), search_extra='variant = ["bf16"]')
    out = tmp_path / "o"
    P.plan(spec, opts(out, coverage=[LEGACY], pp_coverage=[PPCOV], timing_dir=timing, systems=tmp_path))
    shapes = pd.read_parquet(out / "shapes.parquet").set_index("pp")
    assert set(shapes.index) == {4, 5} and (shapes.coverage_source == PPCOV.name).all()
    assert bool(shapes.loc[5, "feasible"]) and not bool(shapes.loc[4, "feasible"])
    assert shapes.loc[4, "reasons"] == "pp_hbm_fit:kv_max_model_len:51168<131072"
    cands = pd.read_parquet(out / "candidates.parquet")
    assert set(cands.aggregated_spec_sha) == {SHA_TP1}
    assert set(cands[cands.feasible].aggregated_pp) == {5} and set(cands[~cands.feasible].aggregated_pp) == {4}
    assert json.loads((out / "plan.json").read_text())["options"]["pp_coverage"] == [str(PPCOV)]
    runs = sorted((out / "runs").glob("*.toml"))
    assert runs
    for run in runs:
        cfg = tomllib.loads(run.read_text())
        assert cfg["engine"]["spec"].endswith(f"{SHA_TP1}.bin")


def test_default_paths_and_options_serialization(tmp_path):
    data = tmp_path / "data" / "coverage"
    data.mkdir(parents=True)
    (data / "pp_coverage.json").write_bytes(PPCOV.read_bytes())
    sp = P.load_spec(pp_spec(tmp_path, agg(pp="[5]"), search_extra='variant = ["bf16"]'), ROOT)
    # Defaulted coverage: <data_root>/data/coverage/pp_coverage.json is loaded into ctx.pp_coverage.
    ctx = P.build_context(sp, P.Options(root=ROOT, data_root=tmp_path, out=tmp_path / "o"))
    assert ctx.pp_coverage is not None and len(ctx.pp_coverage) == 3
    # Explicit coverage (tests, goldens): no PP index unless asked for.
    assert P.build_context(sp, opts(tmp_path / "o", data_root=tmp_path)).pp_coverage is None
    # Options serialization: absent unless set, so existing plan.json and sizing keys are unchanged.
    plain = P.Options(root=ROOT, data_root=tmp_path, out=tmp_path / "o")
    assert "pp_coverage" not in options_dict(plain) and "pp_coverage" not in P.sizing_options(plain)
    set_ = P.Options(root=ROOT, data_root=tmp_path, out=tmp_path / "o", pp_coverage=[PPCOV])
    assert P.sizing_options(set_)["pp_coverage"] == [str(PPCOV)]


def test_registry_large_models_have_pp_inputs_and_matching_il_geometry():
    """llama-3.1-405b and the Qwen3-235B-A22B BASE checkpoint (BF16, 40,960 native)."""
    for model, label, layers, hidden, ctx_len, params, vocab in (
            ("llama-3.1-405b", "llama3.1-405b", 126, 16384, 131072, 405853388800, 128256),
            ("qwen3-235b-a22b", "qwen3-235b-a22b", 94, 4096, 40960, 235093634560, 151936)):
        e = REG["models"][model]
        assert e["coverage_label"] == label and e["precision"] == {"bf16": "checkpoint"}
        assert e["pp"] == {"vocab_size": vocab, "tie_word_embeddings": False, "embedding_precision": "bf16"}
        m = C.load_il_model(ROOT / e["il_toml"])
        assert (m.n_layers, m.hidden_dim, m.max_seq_len) == (layers, hidden, ctx_len)
        assert m.weight_bytes == 2 * params
    # 2507-Instruct is not aliased to the base checkpoint's tuples.
    assert REG["models"]["qwen3-235b-2507-fp8"]["coverage_label"] == "qwen3-235b-2507-fp8"


def test_large_models_plannable_on_one_gpu_l40s_with_pp():
    """Qwen3-235B-A22B BF16 (40,960 context) at P >= 12 and Llama-3.1-405B BF16 (131,072) at
    P >= 26 on 1-GPU L40S, priced by their PP1 TP1 stage tuples from pp_coverage.json."""
    from tools.planner import search3 as S3
    from tools.planner.feasibility import Context
    from tools.tests.test_search_v3 import PROVIDER

    ppc = index(PPCOV)
    for model, max_ctx, first, sha in (("qwen3-235b-a22b", 40960, 12, "f1f18715950317c3"),
                                       ("llama-3.1-405b", 131072, 26, "183df721e26c4250")):
        e = REG["models"][model]
        tm = {"backend": "vllm", "backend_version": "0.32.0", "precision": "bf16", "kv_block_size": 16}
        wl = {"meta": {"max_context": max_ctx}, "max_unit_tokens": max_ctx, "mean_unit_tokens": 4000.0}
        ctx = Context(ROOT, PROVIDER, C.load_il_model(ROOT / e["il_toml"]), e, None, tm, wl, REG, v3=True,
                      pp_coverage=ppc)
        spec = {"search": {"multi_instance": "pp", "aggregated": {"instance_types": ["g6e.2xlarge"], "tp": [1],
                                                                  "ep": [1], "pp": "all"}}}
        shapes = S3.enumerate_shapes(spec, ctx, [""], ["vllm_default"])
        ok = sorted(s.rc.pp for s in shapes if s.result.ok)
        assert ok == list(range(first, ctx.model.n_layers + 1)), (model, ok[:3])
        assert {s.result.derived["spec_sha"] for s in shapes if s.result.ok} == {sha}
        below = next(s for s in shapes if s.rc.pp == first - 1)
        assert not any(r.startswith(("no_coverage", "coverage_not")) for r in below.result.reasons)
