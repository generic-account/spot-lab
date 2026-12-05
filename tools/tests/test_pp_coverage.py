"""PP-stage coverage (tools/coverage/pp_coverage.py; docs/design/pp.md §7 "Feasibility").

AISim is replaced by a deterministic fake (memory model, compiler, engine, model configs and
op-latency tables), so these tests run in the tools venv. The legacy check compares
`coverage.evaluate` (pp_stage off) with a golden produced by the pre-PP `coverage.py` (main at
0fe1f36) under the same fake: `fixtures/coverage_legacy_golden.json`.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).resolve().parent / "fixtures" / "coverage_legacy_golden.json"
# Wall-clock measurements: not part of the compared record.
TIMING_KEYS = {"estimate_s", "compile_s", "engine_load_s", "first_query_s", "py_call_us_mixed", "py_call_us_decode"}
WORKERS = ["aggregated", "prefill", "decode"]

# Fake checkpoints: whole-model weight bytes and config.
MODELS = {
    "fake/Dense-70B": (140e9, {"architectures": ["LlamaForCausalLM"], "num_hidden_layers": 80,
                               "num_attention_heads": 64, "num_key_value_heads": 8, "hidden_size": 8192,
                               "max_position_embeddings": 131072}),
    "fake/Dense-8B": (16e9, {"architectures": ["LlamaForCausalLM"], "num_hidden_layers": 32,
                             "num_attention_heads": 32, "num_key_value_heads": 8, "hidden_size": 4096,
                             "max_position_embeddings": 131072}),
    "fake/MoE-30B": (60e9, {"architectures": ["Qwen3MoeForCausalLM"], "num_hidden_layers": 48,
                            "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": 128,
                            "hidden_size": 2048, "num_experts": 128, "num_experts_per_tok": 8,
                            "max_position_embeddings": 40960}),
    "fake/MoE-235B": (470e9, {"architectures": ["Qwen3MoeForCausalLM"], "num_hidden_layers": 94,
                              "num_attention_heads": 64, "num_key_value_heads": 4, "head_dim": 128,
                              "hidden_size": 4096, "num_experts": 128, "num_experts_per_tok": 8,
                              "moe_intermediate_size": 1536, "max_position_embeddings": 40960}),
}
CAPACITY = 48e9


def _write_tables(root: Path, window_column=True):
    import pandas as pd

    base = root / "l40s"
    (base / "gemm/vllm/0.32.0").mkdir(parents=True)
    pd.DataFrame({"m": [1, 8192, 32768]}).to_parquet(base / "gemm/vllm/0.32.0/gemm_perf.parquet")
    (base / "attention/vllm/0.32.0").mkdir(parents=True)
    rows = []
    for h, kv, hd in ((64, 8, 128), (32, 8, 128), (8, 1, 128), (64, 4, 128)):
        for b, isl in ((1, 2048), (1, 16384), (4, 4096)):
            rows.append(dict(num_heads=h, num_key_value_heads=kv, head_dim=hd, window_size=0, batch_size=b, isl=isl,
                             step=isl * 2))
        rows.append(dict(num_heads=h, num_key_value_heads=kv, head_dim=hd, window_size=128, batch_size=1,
                         isl=999_999, step=999_999))
    df = pd.DataFrame(rows)
    if not window_column:
        df = df[df.window_size == 0].drop(columns="window_size")
    df.drop(columns="step").to_parquet(base / "attention/vllm/0.32.0/context_attention_perf.parquet")
    df.drop(columns="isl").to_parquet(base / "attention/vllm/0.32.0/generation_attention_perf.parquet")
    (base / "moe/vllm/0.32.0").mkdir(parents=True)
    pd.DataFrame({"hidden_size": [4096], "num_experts": [128], "topk": [8], "moe_tp_size": [1], "moe_ep_size": [1],
                  "num_tokens": [16384], "moe_dtype": ["bfloat16"]}).to_parquet(base / "moe/vllm/0.32.0/moe_perf.parquet")


def install_fake_aisim(monkeypatch, tmp_path: Path, *, fail_isl_above=None, compile_fails=False,
                       window_column=True):
    """Install a deterministic fake AISim into sys.modules; return the call log."""
    pkg = tmp_path / "aisim_core"
    (pkg / "model_configs").mkdir(parents=True)
    for hf_id, (_, cfg) in MODELS.items():
        (pkg / "model_configs" / (hf_id.replace("/", "--") + "_config.json")).write_text(json.dumps(cfg))
    data = tmp_path / "aisim-data"
    _write_tables(data / "data" / "op-latency", window_column)
    monkeypatch.setenv("SPOTLAB_COVERAGE_DATA", "pin")
    monkeypatch.setenv("AISIM_OP_LATENCY_LOCAL", str(data))
    calls = {"estimate": [], "compile": []}

    core = ModuleType("aisim_core")
    core.__file__ = str(pkg / "__init__.py")
    # Canonical (sorted-key) JSON stands in for bincode: re-encoding a decoded spec is byte-stable.
    core.engine_spec_bincode_from_json = lambda s: json.dumps(json.loads(s), sort_keys=True).encode()
    native = ModuleType("aisim_core._native")
    native.engine_spec_json_from_bincode = bytes.decode
    core._native = native
    sdk = ModuleType("aisim_core.sdk")
    engine = ModuleType("aisim_core.sdk.engine")
    perf = ModuleType("aisim_core.sdk.perf_database")
    perf.get_latest_database_version = lambda gpu, backend: "0.32.0"
    aisim = ModuleType("aisim")
    capacity = ModuleType("aisim.capacity")

    def estimate_num_gpu_blocks(*, backend_name, system, model_path, tp_size, pp_size, block_size,
                                max_num_batched_tokens, backend_version, systems_path, diagnostics,
                                moe_tp_size, moe_ep_size, gemm_dtype):
        calls["estimate"].append((model_path, tp_size, pp_size))
        weights = MODELS[model_path][0] / (tp_size * pp_size) * (0.5 if gemm_dtype == "fp8" else 1.0)
        free = CAPACITY * 0.9 - weights - 2e9
        if free <= 0:
            raise ValueError(f"no KV budget: non-KV memory ({int(weights)} bytes) meets/exceeds the limit")
        per_tok = 2 * 128 * 2 * MODELS[model_path][1]["num_hidden_layers"] // pp_size
        blocks = int(free // (per_tok * block_size))
        diagnostics.update(total_gpu_capacity_bytes=CAPACITY, memory_breakdown={"weights_bytes": weights},
                           total_kv_size_bytes=free, kv_size_per_token_bytes=per_tok, kvcache_quant_mode="bfloat16",
                           total_kv_size_tokens=blocks * block_size)
        return blocks

    capacity.estimate_num_gpu_blocks = estimate_num_gpu_blocks

    def compile_engine(model, system, backend, backend_version, *, tp_size, kv_block_size, systems_path,
                       pp_size=1, moe_tp_size=None, moe_ep_size=None, database_mode="SILICON",
                       gemm_quant_mode=None, attention_dp_size=1, nextn=0, worker_type=None):
        calls["compile"].append((model, system, tp_size, database_mode))
        if compile_fails:
            raise RuntimeError("InvalidEngineConfigurationError: fake refusal")
        spec = {"engine": {"model": model, "system": system, "backend": backend, "backend_version": backend_version,
                           "tp": tp_size, "pp": pp_size, "moe_tp": moe_tp_size, "moe_ep": moe_ep_size,
                           "kv_block_size": kv_block_size, "database_mode": database_mode,
                           "gemm_quant_mode": gemm_quant_mode, "systems_path": systems_path}}
        return sys.modules["aisim_core"].engine_spec_bincode_from_json(json.dumps(spec, sort_keys=True))

    class EngineHandle:
        def __init__(self, spec, systems_path=None):
            self.scale = 1.0 + (hashlib.sha256(spec).digest()[0] % 7) / 10

        def _ops(self, phase, tokens):
            if fail_isl_above is not None and tokens > fail_isl_above:
                raise RuntimeError("PerfDataNotAvailableError: fake hole")
            t = tokens * 1e-3 * self.scale
            return [(f"{phase}_gemm", 3 * t, None, "silicon"), (f"{phase}_attention", t, None, "mixed"),
                    (f"{phase}_add_norm", 0.1 * t, None, "empirical")]

        def run_static_per_op(self, batch_size, isl, osl):
            return self._ops("context", batch_size * isl), self._ops("generation", batch_size * (isl // 64 + 1))

        def mixed_step_latency(self, ctx, gen, isl, osl):
            return sum(op[1] for op in self._ops("mixed", ctx + gen))

        def mixed_step_breakdown_per_op(self, ctx, gen, isl, osl):
            return self._ops("mixed", ctx), self._ops("context", ctx)[1:2], self._ops("generation", gen)[1:2]

        def decode_step_latency(self, batch, kv, osl):
            return 1.0

    engine.compile_engine = compile_engine
    engine.EngineHandle = EngineHandle
    for name, mod in (("aisim_core", core), ("aisim_core._native", native), ("aisim_core.sdk", sdk), ("aisim_core.sdk.engine", engine),
                      ("aisim_core.sdk.perf_database", perf), ("aisim", aisim), ("aisim.capacity", capacity)):
        monkeypatch.setitem(sys.modules, name, mod)
    return calls


def load_coverage_module(monkeypatch, path: Path = ROOT / "tools/coverage/coverage.py", name="tools.coverage.coverage"):
    """Import coverage.py fresh (it reads SPOTLAB_COVERAGE_DATA at import)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    if name == "tools.coverage.coverage":
        import tools.coverage

        monkeypatch.setattr(tools.coverage, "coverage", mod, raising=False)
    return mod


def strip_timing(x):
    if isinstance(x, dict):
        return {k: strip_timing(v) for k, v in x.items() if k not in TIMING_KEYS}
    if isinstance(x, list):
        return [strip_timing(v) for v in x]
    return x


# (label, hf_id, family, extra, gpu, backend, tp, ep, pp, worker_types): fit, no-fit, MoE, fp8.
CASES = [
    ("dense-70b", "fake/Dense-70B", "dense", {}, "l40s", "vllm", 4, 1, 1, WORKERS),
    ("dense-70b", "fake/Dense-70B", "dense", {}, "l40s", "vllm", 1, 1, 1, WORKERS),
    ("dense-8b", "fake/Dense-8B", "dense", {}, "l40s", "vllm", 1, 1, 1, WORKERS),
    ("dense-70b-fp8dyn", "fake/Dense-70B", "dense", {"gemm_quant_mode": "fp8"}, "l40s", "vllm", 2, 1, 1, WORKERS),
    ("moe-30b", "fake/MoE-30B", "moe", {}, "l40s", "vllm", 2, 2, 1, WORKERS),
    ("moe-235b", "fake/MoE-235B", "moe", {}, "l40s", "vllm", 1, 1, 1, WORKERS),
]


def evaluate_all(cov):
    cap = cov._Capture()
    # As written to the parts files (JSON: integer keys become strings).
    return json.loads(json.dumps([strip_timing(cov.evaluate(*case, cap=cap)) for case in CASES]))


# ------------------------------------------------------------------------------ legacy path


def test_legacy_evaluate_matches_pre_pp_golden(monkeypatch, tmp_path):
    """pp_stage off: every record is identical to the pre-PP coverage.py's (fit and no-fit)."""
    install_fake_aisim(monkeypatch, tmp_path)
    cov = load_coverage_module(monkeypatch)
    golden = json.loads(GOLDEN.read_text())
    assert evaluate_all(cov) == golden["records"]
    nofit = golden["records"][1]
    assert nofit["compile"] == {"attempted": False} and "coverage_scope" not in nofit


def test_legacy_candidate_space_unchanged():
    """The legacy sweep's candidate data (MODELS, EXTRA, TPs, GPUs, probes) is unchanged."""
    sys.path.insert(0, str(ROOT / "tools/coverage"))
    import candidates as C

    blob = repr((C.BACKENDS, C.KV_BLOCK_SIZE, C.TPS, C.GPUS, C.MODELS, C.EXTRA, C.PREFILL_ISL, C.DECODE_POINTS,
                 C.MIXED_POINT, C.AGENTX_MAIN_TURN_MEDIAN))
    assert hashlib.sha256(blob.encode()).hexdigest() == json.loads(GOLDEN.read_text())["candidates_sha256"]
    assert not {m[0] for m in C.PP_STAGE_MODELS} & {m[0] for m in C.MODELS}


def test_grid_envelope_without_window_column(monkeypatch, tmp_path):
    """Older tables without window_size (A100 vLLM 0.14.0) read as all full-attention rows; the
    windowed-table result is unchanged."""
    install_fake_aisim(monkeypatch, tmp_path / "a")
    cov = load_coverage_module(monkeypatch)
    info = cov.arch_info("fake/Dense-70B")
    with_window = cov.grid_envelope("l40s", "vllm", "0.32.0", info, 4, 1)
    install_fake_aisim(monkeypatch, tmp_path / "b", window_column=False)
    cov = load_coverage_module(monkeypatch)
    assert cov.grid_envelope("l40s", "vllm", "0.32.0", info, 4, 1) == with_window
    assert with_window["ctx_attn_max_isl_b1"] == 16384  # the windowed 999,999 row is excluded


# ------------------------------------------------------------------------------ PP-stage path


def test_pp_stage_compiles_past_whole_model_memory(monkeypatch, tmp_path):
    calls = install_fake_aisim(monkeypatch, tmp_path)
    cov = load_coverage_module(monkeypatch)
    cap = cov._Capture()
    legacy = cov.evaluate(*CASES[1], cap=cap)
    rec = cov.evaluate(*CASES[1], cap=cap, pp_stage=True)
    assert legacy["compile"] == {"attempted": False}
    assert rec["memory"]["fits"] is False and rec["memory"]["reason"].startswith("ValueError: no KV budget")
    assert rec["memory"]["gate"] == "relaxed_pp_stage"
    assert rec["coverage_scope"] == "pp_stage" and rec["pp_only"] is True
    assert rec["compile"]["ok"] and rec["usable"] is True and rec["pp"] == 1
    # The relaxed check: AISim's own memory model at pp_size = 1, 2, ... (140 GB over 48 GB GPUs).
    assert rec["pp_stage_memory"]["fits"] and rec["pp_stage_memory"]["aisim_min_pp"] == 4
    assert [c[2] for c in calls["estimate"] if c[1] == 1][-4:] == [1, 2, 3, 4]
    # Every other part of the record is computed exactly as for a fitting legacy tuple.
    fit = strip_timing(cov.evaluate(*CASES[0], cap=cap))
    assert set(fit) - {"memory"} == set(strip_timing(rec)) - {"memory", "coverage_scope", "pp_only",
                                                              "pp_stage_memory"}
    assert rec["provenance"]["decode"] and rec["prefill_points"] and rec["decode_points"]


def test_pp_stage_fitting_tuple_is_not_pp_only(monkeypatch, tmp_path):
    install_fake_aisim(monkeypatch, tmp_path)
    cov = load_coverage_module(monkeypatch)
    cap = cov._Capture()
    rec = cov.evaluate(*CASES[0], cap=cap, pp_stage=True)
    legacy = cov.evaluate(*CASES[0], cap=cap)
    assert rec["pp_only"] is False and rec["pp_stage_memory"]["aisim_min_pp"] == 1
    drop = {"coverage_scope", "pp_only", "pp_stage_memory"}
    rec_mem = {k: v for k, v in rec["memory"].items() if k != "gate"}
    assert strip_timing({**{k: v for k, v in rec.items() if k not in drop}, "memory": rec_mem}) == strip_timing(legacy)


def test_pp_stage_keeps_compile_and_probe_checks(monkeypatch, tmp_path):
    install_fake_aisim(monkeypatch, tmp_path / "a", compile_fails=True)
    cov = load_coverage_module(monkeypatch)
    rec = cov.evaluate(*CASES[1], cap=cov._Capture(), pp_stage=True)
    assert rec["compile"] == {"ok": False} and rec["usable"] is False
    assert set(rec["compile_attempts"]) == {"SILICON", "HYBRID"}

    install_fake_aisim(monkeypatch, tmp_path / "b", fail_isl_above=20000)
    cov = load_coverage_module(monkeypatch)
    rec = cov.evaluate(*CASES[1], cap=cov._Capture(), pp_stage=True)
    assert rec["compile"]["ok"] and rec["usable"] is False and rec["point_errors"]

    with pytest.raises(ValueError, match="pp = 1"):
        cov.evaluate(*CASES[1][:8], 2, WORKERS, cap=cov._Capture(), pp_stage=True)


def test_pp_stage_memory_reports_no_fit_at_any_p(monkeypatch, tmp_path):
    install_fake_aisim(monkeypatch, tmp_path)
    cov = load_coverage_module(monkeypatch)
    out = cov.pp_stage_memory(lambda **kw: (_ for _ in ()).throw(ValueError("no KV budget")),
                              {"block_size": 16}, 3)
    assert out == {"fits": False, "scanned_max_pp": 3, "last_reason": "ValueError: no KV budget"}


# ------------------------------------------------------------------------------ driver + planner


@pytest.fixture
def ppcov(monkeypatch, tmp_path):
    install_fake_aisim(monkeypatch, tmp_path / "aisim")
    cov = load_coverage_module(monkeypatch)
    sys.modules.pop("tools.coverage.pp_coverage", None)
    import tools.coverage.pp_coverage as pc

    assert pc.COV is cov
    monkeypatch.setattr(pc.C, "PP_STAGE", [("dense-70b", "l40s", "vllm", 1, 1, "pp_stage"),
                                          ("dense-70b", "l40s", "vllm", 4, 1, "pp_stage"),
                                          ("moe-235b", "l40s", "vllm", 1, 1, "survey")])
    monkeypatch.setattr(pc.C, "PP_STAGE_MODELS", [("dense-70b", "fake/Dense-70B", "dense", {}),
                                                 ("moe-235b", "fake/MoE-235B", "moe", {})])
    return pc


def test_driver_writes_separate_outputs_and_planner_finds_tuples(ppcov, tmp_path):
    from tools.aisim_probe.compile_spec import compile_spec
    from tools.planner import catalog

    out, specs = tmp_path / "cov", tmp_path / "specs"
    (out / "parts-pin").mkdir(parents=True)
    (out / "parts-pin" / "l40s.jsonl").write_text("legacy\n")
    rows = ppcov.run(out, specs=specs, compile_fn=compile_spec)
    assert len(rows) == 3 and all(r["coverage_scope"] == "pp_stage" for r in rows)
    assert (out / "parts-pin" / "l40s.jsonl").read_text() == "legacy\n"
    assert not (out / "coverage.json").exists()
    doc = json.loads((out / "pp_coverage.json").read_text())
    assert doc["scope"] == "pp_stage" and doc["schema"] == "timing.coverage.v2"

    # The planner's loader and index read the file; lookups use the PP1 key (pp = 1).
    index = catalog.CoverageIndex(catalog.load_coverage([out / "pp_coverage.json"]))
    t = index.find("dense-70b", "l40s", "vllm", "checkpoint", 1, 1, "0.32.0", 16, pp=1, worker_type="decode")
    assert t is not None and t.usable and t.fits is False and t.kv_tokens_per_replica is None
    assert t.measured_frac({("prefill", 512): 1.0, ("decode", 1536): 1.0}) is not None
    # Runtime spec staged under the planner's <sha16>.bin name, identical to the probe compile.
    rec = next(r for r in rows if r["tp"] == 1 and r["label"] == "dense-70b")
    assert rec["runtime_spec"]["ok"], rec["runtime_spec"]
    alias = specs / f"{t.spec_sha}.bin"
    assert alias.is_file() and not alias.is_symlink()
    assert hashlib.sha256(alias.read_bytes()).hexdigest()[:16] == t.spec_sha
    meta = json.loads((specs / "dense_70b_l40s_vllm_tp1_kv16.bin.json").read_text())
    assert meta["coverage_scope"] == "pp_stage"
    moe = index.find("moe-235b", "l40s", "vllm", "checkpoint", 1, 1, pp=1, worker_type="prefill")
    assert moe is not None and moe.usable


def test_driver_resumes_and_rejects_foreign_rows(ppcov, tmp_path):
    out = tmp_path / "cov"
    ppcov.run(out)
    calls = []
    ppcov.run(out, evaluate=lambda *a, **k: calls.append(a))
    assert calls == []
    part = out / "parts-pp-pin" / "l40s.jsonl"
    row = json.loads(part.read_text().splitlines()[0])
    del row["coverage_scope"]
    part.write_text(part.read_text() + json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="not a PP-stage record"):
        ppcov.write_report(out)


def assert_planner_loads_every_alias(coverage: Path, timing_dir: Path) -> int:
    """Every usable tuple pp_coverage.json advertises resolves as the planner resolves it
    (plan/run_config.py: <timing-dir>/<spec_sha>.bin), and the file is that digest's spec."""
    from tools.planner import catalog

    tuples = [t for t in catalog.load_coverage([coverage]) if t.usable]
    assert tuples
    for t in tuples:
        assert t.spec_sha, (t.label, t.gpu, t.tp)
        alias = timing_dir / f"{t.spec_sha}.bin"
        assert alias.is_file(), f"{t.label} {t.gpu} tp{t.tp}: {alias} missing"
        assert hashlib.sha256(alias.read_bytes()).hexdigest()[:16] == t.spec_sha, alias
    return len(tuples)


def test_rerun_with_specs_stages_rows_evaluated_without(ppcov, tmp_path):
    from tools.aisim_probe.compile_spec import compile_spec

    out, specs = tmp_path / "cov", tmp_path / "specs"
    rows = ppcov.run(out)
    assert all("runtime_spec" not in r for r in rows) and not specs.exists()
    calls = []
    rows = ppcov.run(out, specs=specs, evaluate=lambda *a, **k: calls.append(a), compile_fn=compile_spec)
    assert calls == []  # tuples were not re-evaluated; only their artifacts were staged
    assert all(r["runtime_spec"]["ok"] for r in rows if r["usable"]), [r.get("runtime_spec") for r in rows]
    assert assert_planner_loads_every_alias(out / "pp_coverage.json", specs) == sum(r["usable"] for r in rows)
    # Staged rows are left alone on the next run; a deleted alias is restaged.
    before = (out / "parts-pp-pin" / "l40s.jsonl").read_text()
    ppcov.run(out, specs=specs, compile_fn=lambda *a, **k: pytest.fail("restaged a staged row"))
    assert (out / "parts-pp-pin" / "l40s.jsonl").read_text() == before
    gone = specs / f"{rows[0]['compile']['probe_sha256_16']}.bin"
    gone.unlink()
    ppcov.run(out, specs=specs, compile_fn=compile_spec)
    assert gone.is_file()


def test_aic_mode_probe_digest_names_the_staged_runtime_spec(ppcov, monkeypatch, tmp_path):
    """With an explicit systems root the probe compile embeds systems_path but compile_spec
    clears it: the probe digest must hash the runtime bytes, or no alias would ever match."""
    from tools.aisim_probe.compile_spec import compile_spec

    monkeypatch.setattr(ppcov.COV, "systems_path", lambda: "/fake/aic/systems")
    out, specs = tmp_path / "cov", tmp_path / "specs"
    rows = ppcov.run(out, specs=specs, compile_fn=compile_spec)
    assert all(r["runtime_spec"]["ok"] for r in rows if r["usable"]), [r.get("runtime_spec") for r in rows]
    assert_planner_loads_every_alias(out / "pp_coverage.json", specs)
    raw = sys.modules["aisim_core.sdk.engine"].compile_engine(
        "fake/Dense-70B", "l40s", "vllm", "0.32.0", tp_size=1, kv_block_size=16, systems_path="/fake/aic/systems")
    rec = next(r for r in rows if r["label"] == "dense-70b" and r["tp"] == 1)
    assert hashlib.sha256(raw).hexdigest()[:16] != rec["compile"]["probe_sha256_16"]


def test_installed_pp_coverage_aliases_load():
    """The PP coverage this checkout (or a burst worker's staged inputs) carries: every alias it
    advertises is staged next to it (tools/burst/inputs.txt lists them)."""
    from tools.paths import data_root

    data = data_root() / "data"
    coverage = data / "coverage" / "pp_coverage.json"
    if not coverage.is_file():
        pytest.skip(f"{coverage} not installed")
    assert_planner_loads_every_alias(coverage, data / "timing" / "specs")


def test_stage_spec_refuses_digest_mismatch(ppcov, tmp_path):
    rec = {"model": "fake/Dense-70B", "gpu": "l40s", "backend": "vllm", "backend_version": "0.32.0", "tp": 1,
           "ep": None, "kv_block_size": 16, "label": "dense-70b",
           "compile": {"database_mode": "SILICON", "probe_sha256_16": "0" * 16}}
    out = ppcov.stage_spec(rec, {}, tmp_path / "specs", lambda *a, **k: (b"x", {"spec_sha256": "f" * 64}))
    assert out["ok"] is False and not (tmp_path / "specs").exists()


# ------------------------------------------------------------------------------ compile_spec


def test_compile_spec_defaults_unchanged_and_pp_stage_tag(monkeypatch, tmp_path):
    calls = install_fake_aisim(monkeypatch, tmp_path)
    from tools.aisim_probe.compile_spec import compile_spec

    spec, meta = compile_spec("fake/Dense-70B", "l40s", "vllm", backend_version="0.32.0", tp=1, kv_block_size=16)
    spec2, meta2 = compile_spec("fake/Dense-70B", "l40s", "vllm", backend_version="0.32.0", tp=1, kv_block_size=16,
                                pp_stage=True, database_mode="SILICON")
    assert spec == spec2  # the PP-stage spec is the plain PP1 compute spec
    assert "coverage_scope" not in meta and meta2 == {**meta, "coverage_scope": "pp_stage"}
    assert list(meta) == ["model", "system", "backend", "tp", "attention_dp", "moe_tp", "moe_ep", "nextn",
                          "spec_method", "draft_checkpoint", "speculation", "kv_block_size", "gemm_quant_mode",
                          "cleared_systems_path", "backend_version", "database_mode", "spec_sha256", "spec_bytes"]
    hybrid, _ = compile_spec("fake/Dense-70B", "l40s", "vllm", backend_version="0.32.0", tp=1, kv_block_size=16,
                             database_mode="HYBRID")
    assert hybrid != spec and calls["compile"][-1][3] == "HYBRID"
    with pytest.raises(ValueError, match="pp_stage"):
        compile_spec("fake/Dense-70B", "l40s", "vllm", tp=1, nextn=1, spec_method="ngram", pp_stage=True)
