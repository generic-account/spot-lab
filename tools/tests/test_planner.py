"""Planner: feasibility rules (incl. real AWS shapes), seed families, ids, determinism, t_end."""
import json
import math
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

from tools.common.keyhash import key_hash
from tools.planner import catalog as C
from tools.planner import plan as P
from tools.planner import search3 as S3
from tools.planner.feasibility import Context, RoleChoice, check_role, round_half_away
from tools.planner.ids import canonical_json, id_of, rep_seed, split_of
from tools.planner.plan.candidates import _role_choices

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "experiments/examples/ff_tiny.toml"
PROVIDER = C.load_provider(ROOT / "providers/aws.toml")
REG = C.load_registry()


def ctx(model="llama-3.1-8b", coverage=None, timing=None, max_unit=20000, max_context=131072):
    entry = REG["models"][model]
    il = C.load_il_model(ROOT / entry["il_toml"])
    tm = {"backend": "vllm", "backend_version": "0.32.0", "precision": "bf16", "kv_block_size": 16,
          "silicon_frac_min": 0.5, "mixed_prefill": True}
    tm.update(timing or {})
    wl = {"meta": {"max_context": max_context}, "max_unit_tokens": max_unit}
    return Context(ROOT, PROVIDER, il, entry, coverage, tm, wl, REG)


def rc(it="p5.48xlarge", tp=1, ep=1, replicas=8, sf=1.0, standby=0, pp=1, role="aggregated"):
    return RoleChoice(role, it, tp, ep, pp, replicas, sf, standby)


def reasons(r):
    return ";".join(r.reasons)


# ----------------------------------------------------------------- AWS shapes (arch §12.4/§12.5)
def test_aws_catalog_shapes():
    g6e = {t.name: t.gpus for t in PROVIDER.values() if t.gpu == "l40s"}
    assert 2 not in g6e.values(), "AWS has no 2-GPU g6e"
    assert sorted(set(g6e.values())) == [1, 4, 8]
    assert {t.gpus for t in PROVIDER.values() if t.gpu == "h200_sxm"} == {8}, "H200 only in 8-GPU p5e/p5en"
    assert PROVIDER["g7e.12xlarge"].gpus == 2


def test_unknown_shape_and_missing_price_rejected():
    assert "type_not_in_catalog" in reasons(check_role(rc("g6e.2gpu"), ctx()))
    # p5e.48xlarge has no on_demand price in providers/aws.toml.
    assert "type_has_no_price" in reasons(check_role(rc("p5e.48xlarge"), ctx()))


def test_tp_rules():
    assert "tp_exceeds_gpus:16>8" in reasons(check_role(rc(tp=16, replicas=1), ctx()))
    r = reasons(check_role(rc(tp=3, replicas=6), ctx()))
    assert "tp_not_divide_gpus" in r and "tp_not_divide_heads:3∤32" in r and "tp_not_divide_kv_heads:3∤8" in r
    # TP 4 on a 1-GPU g6e: exceeds GPUs per instance (CORE: replicas within one instance).
    assert "tp_exceeds_gpus:4>1" in reasons(check_role(rc("g6e.xlarge", tp=4, replicas=1), ctx()))


def test_replicated_kv_heads():
    """TP above the KV-head count is legal when the heads divide TP (vLLM replicates each head on
    tp / kv_heads ranks); each rank then holds one whole head, so per-rank KV is not KV / tp."""
    q = ctx("qwen3-235b-a22b", max_unit=40960, max_context=40960)
    il = q.model
    assert set(il.kv_heads) == {4}
    r = check_role(rc(tp=8, ep=8, replicas=1), q)
    assert not any(x.startswith("tp_not_divide_kv_heads") for x in r.reasons)
    assert r.derived["fit_source"] == "il_toml" and r.derived["kv_replicated"] is True
    assert il.kv_replicated(8) and not il.kv_replicated(4)
    assert il.kv_bytes_per_rank(1, 8) == pytest.approx(il.kv_bytes(1) / 4)
    assert il.kv_bytes_per_rank(1, 4) == pytest.approx(il.kv_bytes(1) / 4)
    assert il.kv_bytes_per_rank(1, 2) == pytest.approx(il.kv_bytes(1) / 2)
    # K/V projection weights replicate with the heads: 94 layers x 2 x 4096 x 128 x 2 B x (1 - 4/8).
    assert il.kv_proj_replicated_bytes(4) == 0.0
    assert il.kv_proj_replicated_bytes(8) == pytest.approx(94 * 2 * 4096 * 128 * 2 * 0.5)
    assert il.weight_bytes_per_rank(8) - il.weight_bytes / 8 == pytest.approx(94 * 2 ** 20, rel=0.02)
    # The drafter's KV follows the same rule (MTP: one layer of the target's first group).
    from tools.planner import speculation as S
    assert S.drafter_kv_bytes_per_rank(il, "mtp", None, 8) == pytest.approx(2 * 1 * 128 * 2)
    assert S.drafter_kv_bytes_per_rank(il, "mtp", None, 2) == pytest.approx(2 * 2 * 128 * 2)
    assert S.adjust_capacity(1000, 10.0, 8, 64.0, 0.0, kv_extra_rank=10.0) == 500
    assert S.adjust_capacity(1000, 10.0, 8, 80.0, 0.0) == 500
    # Heads that neither divide nor are divided by TP stay rejected (8 KV heads, TP 3; TP 16 > 8 GPUs).
    assert "tp_not_divide_kv_heads:3∤8" in reasons(check_role(rc(tp=3, replicas=6), ctx()))


def test_ep_rules():
    assert "ep_on_dense:2" in reasons(check_role(rc(tp=2, ep=2, replicas=4), ctx()))
    moe = ctx("gpt-oss-120b", max_unit=1000)
    assert "ep_not_divide_tp:3∤4" in reasons(check_role(rc(tp=4, ep=3, replicas=2), moe))
    assert "experts_not_divide_ep:128∤3" in reasons(check_role(rc(tp=4, ep=3, replicas=2), moe))
    ok = check_role(rc(tp=4, ep=4, replicas=2), moe)
    assert not any(x.startswith("ep_") or x.startswith("experts") for x in ok.reasons)


def test_packing():
    r = check_role(rc(tp=2, replicas=6), ctx())
    assert "packing:6_replicas_not_multiple_of_4_per_instance" in reasons(r)
    r = check_role(rc(tp=2, replicas=12, sf=0.5, standby=1), ctx())
    assert r.ok, r.reasons
    d = r.derived
    assert (d["replicas_per_instance"], d["instances"], d["spot_instances"], d["standby_instances"]) == (4, 3, 2, 1)
    assert d["gpus_total"] == 32
    assert round_half_away(1.5) == 2 and round_half_away(2.5) == 3 and round(2.5) == 2


def test_il_hardware_gpus_per_node():
    # Explicit (registry) hardware: IL rtx-pro-6000 is a 2-GPU node, so only g7e.12xlarge matches.
    reg = ctx()
    reg.il_hardware_mode = "registry"
    r = check_role(rc("g7e.2xlarge", replicas=1), reg)
    assert "il_hardware_gpus_per_node:rtx-pro-6000=2!=1" in reasons(r)
    ok = check_role(rc("g7e.12xlarge", replicas=2), reg)
    assert not any("il_hardware" in x for x in ok.reasons) and ok.derived["il_hardware"] == "rtx-pro-6000"
    # hardware = "auto" (default): spotlab-run derives the IL hardware, no per-shape TOML needed.
    r = check_role(rc("g7e.2xlarge", replicas=1), ctx())
    assert not any("il_hardware" in x for x in r.reasons) and r.derived["il_hardware"] == "auto"
    # L40S (g6e) has an IL GPU spec: feasible under "auto"; the 4-GPU l40s.toml does not match a
    # 1-GPU g6e.xlarge with explicit (registry) hardware.
    r = check_role(rc("g6e.xlarge", replicas=1), ctx())
    assert r.ok and r.derived["il_hardware"] == "auto"
    assert "il_hardware_gpus_per_node:l40s=4!=1" in reasons(check_role(rc("g6e.xlarge", replicas=1), reg))
    # A GPU without a GPU spec is still rejected in both modes.
    for c in (ctx(), reg):
        c.registry = {**c.registry, "il_hardware": {k: v for k, v in c.registry["il_hardware"].items() if k != "l40s"}}
        assert "no_il_hardware:l40s" in reasons(check_role(rc("g6e.xlarge", replicas=1), c))


def test_registry_models():
    assert REG["models"]["llama-3.1-70b"]["il_toml"] == "spotlab/configs/models/llama-3.1-70b.toml"
    assert C.load_il_model(ROOT / REG["models"]["llama-3.1-70b"]["il_toml"]).max_seq_len == 131072
    for m in ("deepseek-v4-flash", "dsv4-flash-fp8"):
        assert REG["models"][m]["il_toml"] == "spotlab/configs/models/deepseek-v4-flash-fp8.toml"
        assert (ROOT / REG["models"][m]["il_toml"]).exists()


def test_hbm_fit_il_toml_fallback():
    big = ctx("llama-3.1-70b", max_context=131072, max_unit=8000)  # spotlab Llama-3.1-70B: 128k context
    assert "hbm_fit:weights" in reasons(check_role(rc("p5.48xlarge", tp=1, replicas=8), big))
    assert not any("hbm_fit" in x for x in check_role(rc("p5.48xlarge", tp=4, replicas=2), big).reasons)
    # A full 128k unit fits at TP4 (80 KiB/token/rank KV), and the 8k workload meta is a mismatch.
    long = ctx("llama-3.1-70b", max_context=131072, max_unit=131072)
    assert not any("hbm_fit" in x for x in check_role(rc("p5.48xlarge", tp=4, replicas=2), long).reasons)
    assert "workload_max_context:8192!=131072" in reasons(check_role(rc(tp=4, replicas=2), ctx("llama-3.1-70b", max_context=8192)))
    # KV of one maximal unit: 8B at TP1 holds ~400k tokens of KV on an 80 GiB GPU, not 10M.
    assert "hbm_fit:kv_one_max_unit" in reasons(check_role(rc(replicas=8), ctx(max_unit=10_000_000)))


def test_context_mismatch_rejected():
    assert "workload_max_context:262144!=131072" in reasons(check_role(rc(), ctx(max_context=262144)))


def _cov(silicon_long=0.3, mixed=True, kv_tokens=400_000, fits=True):
    t = C.CovTuple("llama3.1-8b", "h100_sxm", "vllm", "0.32.0", "checkpoint", 1, 1, 16, True,
                   ["aggregated", "prefill", "decode"], mixed, fits, 80.0, 15.0, kv_tokens, 131072,
                   [("prefill", 1, 2048, 0.82), ("prefill", 2049, 16384, 0.66), ("prefill", 16385, 65536, 0.5),
                    ("prefill", 65537, 131072, silicon_long), ("decode", 1, 131072, 0.95)], "test")
    return C.CoverageIndex([t])


def test_silicon_coverage_over_context_range():
    tm = {"silicon_frac_min": 0.5}
    assert check_role(rc(), ctx(coverage=_cov(), timing=tm, max_unit=60_000)).ok
    r = check_role(rc(), ctx(coverage=_cov(), timing=tm, max_unit=100_000))
    assert "silicon_coverage:0.300<0.5" in reasons(r)
    assert check_role(rc(), ctx(coverage=_cov(silicon_long=0.6), timing=tm, max_unit=100_000)).ok
    assert "no_coverage_tuple" in reasons(check_role(rc(tp=2, replicas=4), ctx(coverage=_cov(), timing=tm)))


def test_extrapolation_labeled_not_rejected():
    # default silicon_frac_min = 0: low-silicon long context is accepted and labeled.
    work = {("prefill", 1024 + 512): 1000.0, ("prefill", 100_000 + 512 - 512 % 1024): 1000.0, ("decode", 1536): 500.0}
    r = check_role(rc(), ctx(coverage=_cov(), timing={"silicon_frac_min": 0.0}, max_unit=100_000))
    assert r.ok and r.derived["silicon_min"] == pytest.approx(0.3)
    cov = next(iter(_cov()))
    # prefill: 1000 @0.82 + 1000 @0.3 ; decode: 500 @0.95  -> (820+300+475)/2500
    assert cov.measured_frac(work) == pytest.approx((820 + 300 + 475) / 2500)
    assert cov.measured_frac(work, ("prefill",)) == pytest.approx(0.56)
    assert cov.measured_frac({("prefill", 200_000): 10.0}) == 0.0  # beyond every bucket: extrapolated
    assert cov.measured_frac({}) is None
    wl = dict(ctx(coverage=_cov()).workload, work=work)
    c2 = ctx(coverage=_cov(), timing={"silicon_frac_min": 0.0}, max_unit=100_000)
    c2.workload = wl
    assert check_role(rc(), c2).derived["measured_frac"] == pytest.approx((820 + 300 + 475) / 2500)


def test_workload_work_histogram():
    w = C.workload_stats(str(EXAMPLE.parent / "data/mooncake-conversation-slice120.c131072.jsonl"))["work"]
    assert w and {ph for ph, _ in w} == {"prefill", "decode"}


def test_mixed_ops_and_coverage_memory():
    tm = {"silicon_frac_min": 0.0, "kv_sizing": "aisim"}  # the coverage tuple's own KV figure
    assert "mixed_ops_unsupported" in reasons(check_role(rc(), ctx(coverage=_cov(mixed=False), timing=tm)))
    r = check_role(rc(), ctx(coverage=_cov(kv_tokens=10_000), timing=tm, max_unit=20_000))
    assert "hbm_fit:kv_one_max_unit:10000<20000" in reasons(r)
    r = check_role(rc(), ctx(coverage=_cov(), timing=tm))
    assert r.derived["kv_blocks"] == 400_000 // 16 and r.derived["fit_source"] == "coverage"


# ----------------------------------------------------------------- seeds and ids
def test_seed_families():
    assert rep_seed(20261201, 3) == key_hash(20261201, ["rep", 3])
    assert len({rep_seed(7, i) for i in range(100)}) == 100
    assert [split_of(i, 10) for i in (0, 9, 10, 19)] == ["selection", "selection", "heldout", "heldout"]


def test_canonical_json_matches_serde():
    assert canonical_json({"b": 1, "a": [1.0, 0.5, "x"], "c": {"z": True}}) == '{"a":[1.0,0.5,"x"],"b":1,"c":{"z":true}}'
    assert canonical_json(2e-5) == "0.00002" and canonical_json(1e16) == "1e+16"


def test_candidate_id_matches_rust_manifest():
    # candidate_id written by spotlab-run (Rust id_of(canonical_json([candidate]))) for ff_tiny's
    # p5.48xlarge TP2 candidate.
    table = {"policy": "drain", "aggregated": {"instance_type": "p5.48xlarge", "tp": 2, "ep": 1, "replicas": 8,
                                               "spot_fraction": 1.0, "standby": 0}}
    assert id_of(table) == "c49374671a99b1f8"


# ----------------------------------------------------------------- planning
SHAPES = {"B": {"0.1": {"pi_t": 0.1, "tau_t_s": 1800.0, "kappa": 10.0}}}


def _opts(out, **kw):
    kw.setdefault("shape_paths", SHAPES)
    return P.Options(root=ROOT, data_root=ROOT, out=out, coverage=[], **kw)


def test_plan_example_and_determinism(tmp_path):
    s1 = P.plan(EXAMPLE, _opts(tmp_path / "a"))
    s2 = P.plan(EXAMPLE, _opts(tmp_path / "b"))
    assert s1["n_candidates"] == 6 and s1["n_feasible"] == 3 and s1["n_runs"] == 6
    assert (tmp_path / "a/plan.jsonl").read_bytes() == (tmp_path / "b/plan.jsonl").read_bytes()
    for p in (tmp_path / "a/runs").iterdir():
        assert p.read_bytes() == (tmp_path / "b/runs" / p.name).read_bytes()
    before = {p.name: p.stat().st_mtime_ns for p in (tmp_path / "a/runs").iterdir()}
    P.plan(EXAMPLE, _opts(tmp_path / "a"))  # idempotent: unchanged files are not rewritten
    assert before == {p.name: p.stat().st_mtime_ns for p in (tmp_path / "a/runs").iterdir()}
    lines = [json.loads(l) for l in (tmp_path / "a/plan.jsonl").read_text().splitlines()]
    assert sorted((l["meta"]["rep"], l["split"]) for l in lines) == [(0, "selection")] * 3 + [(1, "heldout")] * 3
    for l in lines:
        assert l["planner_key"] == Path(l["toml"]).stem
        assert "measured_frac" in l["meta"] and l["meta"]["measured_frac"] is None  # coverage=[]: unknown
        assert l["meta"]["rep_seed"] == str(rep_seed(20261201, l["meta"]["rep"]))
    import pandas as pd

    cands = pd.read_parquet(tmp_path / "a/candidates.parquet")
    assert cands.feasible.sum() == 3 and (cands[~cands.feasible].reasons != "").all()


FAIL_SPEC = """
schema = "experiment.v2"
name = "lh"
model = "llama-3.1-8b"
provider = "providers/aws.toml"
[timing]
backend = "vllm"
precision = "bf16"
kv_block_size = 16
silicon_frac_min = 0.0
[workload]
file = "experiments/examples/data/mooncake-conversation-slice120.c131072.jsonl"
form = "request"
composition = { op = "replay" }
[windows]
t_warm_s = 7200
t_end_s = "auto"
[[slo]]
name = "L"
ttft = { a_s = 1.0 }
[timeouts]
q_min = 0.9
[search.aggregated]
instance_types = ["p5.48xlarge"]
tp = [1, 2]
replicas = [8, 16]
spot_fraction = [0.5, 1.0]
standby = [0]
policy = ["drain"]
[lifecycle]
boot_s = [120]
[network]
weight_source_per_client_gbps = [10]
[environment]
process = { name = "regime_compound_k2", fit = "FIT" }
h_per_instance_day = [0.001, 10]
shape = { path = "B", values = [0.1] }
victim = "fraction"
availability = "windowed"
discount = [0.6]
[runs]
modes = ["failure_free", "long_horizon", "event_conditioned"]
seed_base = 1
n_selection = 2
n_heldout = 2
long_horizon = { min_losses = 30, min_regime_cycles = 20 }
event_conditioned = { k = [1], t0_per_k = 4, h_rec_s = 3600 }
[budget]
cpu_hours = 1
reduction_rules = [{ fix = "tp", value = 1 }, { keep_first = "replicas", n = 1 }]
[robustness]
headline_cells = HEADS
alternatives = { victim = ["count"], refund = ["none"] }
"""


def _fail_spec(tmp_path, heads="[{ h_per_instance_day = 10 }]"):
    fit = {"schema": "env.fit.v2", "model": "regime_compound_k2", "h_estimate_per_instance_day": 1.0,
           "params": {"pi_T": 0.1, "kappa": 10.0, "tau_T_s": 1800.0,
                      "severity": {"C": {"mean": 0.1, "conc": 2.0}, "T": {"mean": 0.1, "conc": 2.0}}}}
    (tmp_path / "fit.json").write_text(json.dumps(fit))
    p = tmp_path / "lh.toml"
    p.write_text(FAIL_SPEC.replace("FIT", str(tmp_path / "fit.json")).replace("HEADS", heads))
    return p


def test_t_end_auto_robustness_and_unsupported_event_runs(tmp_path):
    spec = _fail_spec(tmp_path)
    s = P.plan(spec, _opts(tmp_path / "plan"))
    cells = {(c["axes"].get("environment.h_per_instance_day"), c["alt"]): c for c in s["cells"]}
    # Reference fleet = largest spot fleet: TP2 × 16 replicas → 4 instances, all spot.
    hi = cells[(10, "")]
    need = max(30 * 86400 / (10 * 4), 20 * 1800 / 0.1)  # cycle = τ_T + τ_C = τ_T / π_T
    assert hi["t_end_s"] == 7200 + math.ceil(need / 3600) * 3600
    assert hi["expected_losses"] >= 30 and hi["regime_cycles"] >= 20
    # analytic burstiness B (arch §12.3) per cell and in every failure run's meta (F2 axis)
    assert 0 < cells[(0.001, "")]["B"] < hi["B"] < 1
    lines0 = [json.loads(l) for l in (tmp_path / "plan/plan.jsonl").read_text().splitlines()]
    lh = [l for l in lines0 if l["mode"] == "long_horizon" and l["meta"]["cell"] == hi["key"]]
    assert lh and all(l["meta"]["B"] == hi["B"] for l in lh)
    lo = cells[(0.001, "")]
    assert lo["first_order_only"] and lo["t_end_s"] == 7200 + 86400
    assert {c["alt"] for c in s["cells"]} == {"", "victim=count", "refund=none"}
    lines = [json.loads(l) for l in (tmp_path / "plan/plan.jsonl").read_text().splitlines()]
    modes = {(l["mode"], l["status"]) for l in lines}
    assert ("event_conditioned", "planned") in modes and ("long_horizon", "planned") in modes
    assert not any(l["mode"] == "long_horizon" and l["meta"]["first_order_only"] for l in lines)
    lh = [l for l in lines if l["mode"] == "long_horizon"]
    ffk = {l["meta"]["cell"] for l in lines if l["mode"] == "failure_free"}
    assert all(l["meta"]["ff_cell"] in ffk for l in lh if not l["meta"]["robustness_alt"])
    # Failure-free runs are shared across cells with equal t_end (dedup by config key).
    assert len({l["planner_key"] for l in lines}) == len(lines)
    ec = [l for l in lines if l["mode"] == "event_conditioned"]
    # Event-conditioned pairs: shared by the two hazard cells (no robustness alternatives):
    # cands × t0 × arms.
    assert {l["split"] for l in ec} == {"selection", "heldout"} and len(ec) == 8 * 4 * 2
    assert {l["meta"]["cell"] for l in ec} == {l["meta"]["ec_cell"] for l in lh if not l["meta"]["robustness_alt"]}
    import tomllib

    by_pair = {}
    for l in ec:
        by_pair.setdefault(l["meta"]["pair"]["pair_id"], []).append(l)
    for pid, arms in by_pair.items():
        cfgs = {l["meta"]["pair"]["arm"]: tomllib.loads((tmp_path / "plan" / l["toml"]).read_text()) for l in arms}
        b, e = cfgs["base"], cfgs["event"]
        assert b["environment"]["process"] == {"name": "none"}
        pr = e["environment"]["process"]
        assert pr["name"] == "event_conditioned" and pr["k"] == 1
        meta = arms[0]["meta"]
        t0 = P.ec_t0(rep_seed(1, meta["rep"]), 1, pr["j"], 7200 + 3600, 7200 + 3600 + 120.0)
        assert pr["t0_s"] == t0
        for c in (b, e):  # cost window [t0 - H_refund, t0 + h_rec]
            assert (c["windows"]["t_warm_s"], c["windows"]["t_end_s"]) == (t0 - 3600, t0 + 3600)
        assert {k: v for k, v in b.items() if k not in ("environment", "pair")} == \
            {k: v for k, v in e.items() if k not in ("environment", "pair")}
        # run.v2 [pair] (→ manifest.pair): identical across arms except `arm`.
        assert b["pair"] == dict(e["pair"], arm="base") and e["pair"]["arm"] == "event"
        assert e["pair"] == {"pair_id": pid, "arm": "event", "k": 1, "t0_index": pr["j"], "t0_s": t0, "h_rec_s": 3600.0}
        assert "age_file" not in pr  # refstats off
    refund = [l for l in lh if l["meta"]["robustness_alt"] == "refund=none"][0]
    import tomllib

    cfg = tomllib.loads((tmp_path / "plan" / refund["toml"]).read_text())
    assert tomllib.loads(Path(cfg["provider"]).read_text())["billing"]["refund"] == {"kind": "none"}


def test_shape_path_needs_resolution(tmp_path):
    with pytest.raises(P.PlanError, match="shape path 'B'"):
        P.plan(_fail_spec(tmp_path), _opts(tmp_path / "plan", shape_paths={}))


def test_run_env_section_is_spotlab_core_form(tmp_path):
    P.plan(_fail_spec(tmp_path), _opts(tmp_path / "plan"))
    import tomllib

    lines = [json.loads(l) for l in (tmp_path / "plan/plan.jsonl").read_text().splitlines()]
    lh = next(l for l in lines if l["mode"] == "long_horizon" and not l["meta"]["robustness_alt"])
    env = tomllib.loads((tmp_path / "plan" / lh["toml"]).read_text())["environment"]
    assert env["shape"] == SHAPES["B"]["0.1"] and env["process"]["name"] == "regime_compound_k2"
    assert set(env) <= {"process", "h_per_instance_day", "shape", "victim", "availability", "discount",
                        "regime_chain", "rho", "per_type_hazard_ratio", "unavailable", "notice", "h_by_pool", "availability_window_start"}


def test_robustness_refused_without_headline_at_first_failure_plan(tmp_path):
    out = tmp_path / "plan"
    P.plan(_fail_spec(tmp_path, heads="[]"), _opts(out))
    s = P.plan(_fail_spec(tmp_path), _opts(out))  # headline added later: refused
    assert any("robustness runs refused" in w for w in s["warnings"])
    assert {c["alt"] for c in s["cells"]} == {""}


def test_reduction_rules_in_order(tmp_path):
    spec = P.load_spec(_fail_spec(tmp_path))
    cx = P.build_context(spec, _opts(tmp_path))
    cands = [c for c in P.enumerate_candidates(spec, cx) if c.feasible]
    assert len(cands) == 8
    kept, log = P.apply_reduction(cands, spec, spec["budget"]["reduction_rules"])
    assert {(c.roles["aggregated"].tp, c.roles["aggregated"].replicas) for c in kept} == {(1, 8)}
    assert len(kept) == 2 and len(log) == 2


def test_pd_ratio_pairs(tmp_path):
    text = (ROOT / "experiments/examples/ff_tiny.toml").read_text()
    pd_search = """[search]
pd_ratio = ["1:2"]
multi_instance = "none"
[search.prefill]
instance_types = ["p5.48xlarge"]
tp = [1, 2]
replicas = [8, 16]
spot_fraction = [1.0]
policy = ["drain"]
[search.decode]
instance_types = ["p5.48xlarge"]
tp = [1]
replicas = [8, 16]
spot_fraction = [0.0]
policy = ["drain"]
"""
    a = text.index("[search]")
    b = text.index("[lifecycle]")
    p = tmp_path / "pd.toml"
    p.write_text(text[:a] + pd_search + text[b:])
    spec = P.load_spec(p)
    cands = P.enumerate_candidates(spec, P.build_context(spec, _opts(tmp_path)))
    pairs = {(c.roles["prefill"].tp, c.roles["prefill"].replicas, c.roles["decode"].replicas) for c in cands}
    assert pairs == {(1, 8, 16), (2, 8, 16)}
    assert all(c.table["pd_ratio"] == "1:2" for c in cands)


def test_reduction_keeps_configs_of_remaining_runs(tmp_path):
    spec = _fail_spec(tmp_path)
    P.plan(spec, _opts(tmp_path / "a"))
    a = {p.name: p.read_bytes() for p in (tmp_path / "a/runs").iterdir()}
    P.plan(spec, _opts(tmp_path / "a"), reduction=[{"fix": "tp", "value": 1}])  # the runner re-plans in place
    b = {p.name: p.read_bytes() for p in (tmp_path / "a/runs").iterdir()}
    assert set(b) < set(a) and all(a[k] == v for k, v in b.items())


# ----------------------------------------------------------------- A: weight source
def _plan_cfgs(out):
    import tomllib

    lines = [json.loads(l) for l in (out / "plan.jsonl").read_text().splitlines()]
    return [(l, tomllib.loads((out / l["toml"]).read_text())) for l in lines]


def _spec_with(tmp_path, old, new, base=EXAMPLE, name="s.toml"):
    text = Path(base).read_text()
    assert old in text, old
    p = tmp_path / name
    p.write_text(text.replace(old, new))
    return p


def test_network_weight_source_section():
    ns = P.network_section
    assert ns({"deser_gbps": 40}) == {"deser_gbps": 40.0, "handoff_protocol": "auto",
                                      "weight_source": {"per_client_gbps": "catalog", "aggregate_gbps": "inf"}}
    # The removed alias is an error.
    with pytest.raises(P.PlanError, match="removed"):
        ns({"weight_source_gbps": 10})
    assert ns({"weight_source_per_client_gbps": 48, "weight_source_aggregate_gbps": 80})["weight_source"] == \
        {"per_client_gbps": 48.0, "aggregate_gbps": 80.0}
    assert ns({"weight_source": {"per_client_gbps": "catalog", "aggregate_gbps": 5}})["weight_source"]["aggregate_gbps"] == 5.0
    with pytest.raises(P.PlanError, match="not both"):
        ns({"weight_source": {"per_client_gbps": 10}, "weight_source_aggregate_gbps": 80})
    with pytest.raises(P.PlanError, match="aggregate"):
        ns({"weight_source_aggregate_gbps": "catalog"})
    with pytest.raises(P.PlanError, match="> 0"):
        ns({"weight_source_per_client_gbps": 0})


def test_weight_source_axes_in_plan(tmp_path):
    spec = _spec_with(tmp_path, "[network]", '[network]\nweight_source_per_client_gbps = ["catalog", 48]\n'
                                             'weight_source_aggregate_gbps = ["inf", 80]')
    s = P.plan(spec, _opts(tmp_path / "plan"))
    assert s["n_runs"] == 6 * 4
    seen = set()
    for l, cfg in _plan_cfgs(tmp_path / "plan"):
        ws = cfg["network"]["weight_source"]
        assert "weight_source_gbps" not in cfg["network"]
        assert ws["per_client_gbps"] == l["meta"]["axes"]["network.weight_source_per_client_gbps"]
        assert ws["aggregate_gbps"] == l["meta"]["axes"]["network.weight_source_aggregate_gbps"]
        seen.add((ws["per_client_gbps"], ws["aggregate_gbps"]))
    assert seen == {("catalog", "inf"), ("catalog", 80.0), (48.0, "inf"), (48.0, 80.0)}


def test_network_flow_sharing_section():
    ns = P.network_section
    n = ns({"sharing": "weighted", "class_weights": {"handoff": 3, "rec": 1}, "class_priority": {"rec": 0},
            "handoff_flow_cap": "protocol"})
    assert n["sharing"] == "weighted" and n["handoff_flow_cap"] == "protocol"
    assert n["class_weights"] == {"handoff": 3.0, "rec": 1.0} and isinstance(n["class_weights"]["rec"], float)
    assert n["class_priority"] == {"rec": 0}
    assert "sharing" not in ns({})  # driver default (max_min)
    with pytest.raises(P.PlanError, match="sharing"):
        ns({"sharing": "fair"})
    with pytest.raises(P.PlanError, match="classes"):
        ns({"class_weights": {"video": 1}})
    with pytest.raises(P.PlanError, match=">= 0"):
        ns({"class_weights": {"rec": -1}})
    with pytest.raises(P.PlanError, match="integer"):
        ns({"class_priority": {"rec": 1.5}})
    with pytest.raises(P.PlanError, match="handoff_flow_cap"):
        ns({"handoff_flow_cap": "rdma"})


def test_sharing_axis_in_plan(tmp_path):
    spec = _spec_with(tmp_path, "[network]", '[network]\nsharing = ["max_min", "strict_priority"]\n'
                                             'class_priority = { rec = 0, handoff = 1 }')
    s = P.plan(spec, _opts(tmp_path / "plan"))
    assert s["n_runs"] == 6 * 2  # 6 runs per cell in the fixture, x 2 sharing modes
    seen = set()
    for l, cfg in _plan_cfgs(tmp_path / "plan"):
        assert cfg["network"]["sharing"] == l["meta"]["axes"]["network.sharing"]
        assert cfg["network"]["class_priority"] == {"rec": 0, "handoff": 1}
        seen.add(cfg["network"]["sharing"])
    assert seen == {"max_min", "strict_priority"}


def test_handoff_protocol_axis(tmp_path):
    ns = P.network_section
    assert ns({})["handoff_protocol"] == "auto"
    assert ns({"handoff_protocol": "off"})["handoff_protocol"] == "off"
    with pytest.raises(P.PlanError, match="handoff_protocol"):
        ns({"handoff_protocol": "tcp"})
    # Default: every run carries "auto".
    s = P.plan(_spec_with(tmp_path, "[network]", "[network]"), _opts(tmp_path / "p0"))
    assert {cfg["network"]["handoff_protocol"] for _, cfg in _plan_cfgs(tmp_path / "p0")} == {"auto"}
    # Swept: one cell per value, recorded as an axis.
    spec = _spec_with(tmp_path, "[network]", '[network]\nhandoff_protocol = ["off", "auto"]', name="s2.toml")
    s2 = P.plan(spec, _opts(tmp_path / "p1"))
    assert s2["n_runs"] == 2 * s["n_runs"]
    for l, cfg in _plan_cfgs(tmp_path / "p1"):
        assert cfg["network"]["handoff_protocol"] == l["meta"]["axes"]["network.handoff_protocol"]


# ----------------------------------------------------------------- C: [pair] / B: refstats
def _fake_bin(tmp_path):
    from analysis.tests.test_estimators import fake_refstats_bin

    d = tmp_path / "bin"
    d.mkdir(exist_ok=True)
    return fake_refstats_bin(d)


def test_event_conditioned_refstats_age_files_and_pair(tmp_path):
    import tomllib

    exe = _fake_bin(tmp_path)
    spec = _fail_spec(tmp_path, heads="[]")
    out = tmp_path / "plan"
    s = P.plan(spec, _opts(out, refstats_bin=exe, refstats_horizon_s=86400.0 * 10))
    assert not any("refstats off" in w for w in s["warnings"])
    log = (exe.parent / "spotlab-refstats.log").read_text().splitlines()
    # One refstats run per (candidate fleet, hazard cell): 8 feasible candidates x 2 hazard cells.
    assert len(log) == len(set(log)) == 8 * 2
    assert set(s["refstats"]) == {c["key"] for c in s["cells"]}
    lines = [json.loads(l) for l in (out / "plan.jsonl").read_text().splitlines()]
    ec = [l for l in lines if l["mode"] == "event_conditioned"]
    # Event arms are per hazard cell (victim ages depend on the hazard); base arms have no
    # process and are shared across the 2 hazard cells: 8 cands x 4 pairs x (2 event + 1 base).
    assert len(ec) == 8 * 4 * (2 + 1)
    base = [l for l in ec if l["meta"]["pair"]["arm"] == "base"]
    assert {l["meta"]["cell"] for l in base} == {c["ec_base_cell"] for c in s["cells"]}
    evp = {l["meta"]["pair"]["pair_id"] for l in ec if l["meta"]["pair"]["arm"] == "event"}
    assert evp == {l["meta"]["pair"]["pair_id"] for l in base}
    for l in ec:
        cfg = tomllib.loads((out / l["toml"]).read_text())
        assert cfg["pair"]["arm"] == l["meta"]["pair"]["arm"] and cfg["pair"]["pair_id"] == l["meta"]["pair"]["pair_id"]
        pr = cfg["environment"]["process"]
        if l["meta"]["pair"]["arm"] == "event":
            cell = next(c for c in s["cells"] if c["ec_cell"] == l["meta"]["cell"])
            assert pr["age_file"] == s["refstats"][cell["key"]][l["meta"]["candidate_key"]]
            st = json.loads(Path(pr["age_file"]).read_text())
            assert st["schema"] == "refstats.v1" and st["horizon_s"] == 864000.0
            ref = tomllib.loads(Path(pr["age_file"]).with_suffix(".toml").read_text())
            assert ref["environment"]["process"]["name"] == "regime_compound_k2"
            wb = C.load_il_model(ROOT / REG["models"]["llama-3.1-8b"]["il_toml"]).weight_bytes
            assert st["replace_delay_s"] == P.replace_delay_s(ref, wb)
        else:
            assert pr == {"name": "none"}
    # Re-planning reuses the cached stats (no new binary calls) and is byte-identical.
    before = {p.name: p.read_bytes() for p in (out / "runs").iterdir()}
    P.plan(spec, _opts(out, refstats_bin=exe, refstats_horizon_s=86400.0 * 10))
    assert len((exe.parent / "spotlab-refstats.log").read_text().splitlines()) == 16
    assert before == {p.name: p.read_bytes() for p in (out / "runs").iterdir()}
    # The analysis report takes r_k from the plan's refstats.
    from analysis.estimators import rk_lookup

    f = rk_lookup(out, None, False)
    cell = s["cells"][0]
    cand = next(iter(s["refstats"][cell["key"]]))
    assert f(cand, cell) == {1: 1e-4, 2: 2e-5}


def test_robustness_alternatives_pair_with_baseline_failure_free(tmp_path):
    """Finding 4: alternative cells (victim=count changes the ff [environment]) point at the
    baseline's failure-free cell, which has runs."""
    s = P.plan(_fail_spec(tmp_path), _opts(tmp_path / "plan"))
    lines = [json.loads(l) for l in (tmp_path / "plan/plan.jsonl").read_text().splitlines()]
    ffk = {l["meta"]["cell"] for l in lines if l["mode"] == "failure_free"}
    alt = [l for l in lines if l["mode"] == "long_horizon" and l["meta"]["robustness_alt"]]
    assert {l["meta"]["robustness_alt"] for l in alt} == {"victim=count", "refund=none"}
    assert all(l["meta"]["ff_cell"] in ffk for l in alt)


def test_event_conditioned_default_k_covers_rate_mass(tmp_path):
    """Finding 6: without an explicit k, every k with ≥ 1% of Σ r_k is planned (fake refstats:
    r_1 = 1e-4, r_2 = 2e-5); an explicit k = [1] leaves 17% uncovered and warns."""
    exe = _fake_bin(tmp_path)
    spec = _fail_spec(tmp_path, heads="[]")
    s = P.plan(spec, _opts(tmp_path / "p1", refstats_bin=exe))
    assert any("uncovered cluster-rate share" in w for w in s["warnings"])
    spec.write_text(spec.read_text().replace("k = [1], ", ""))
    s = P.plan(spec, _opts(tmp_path / "p2", refstats_bin=exe))
    lines = [json.loads(l) for l in (tmp_path / "p2/plan.jsonl").read_text().splitlines()]
    assert {l["meta"]["pair"]["k"] for l in lines if l["mode"] == "event_conditioned"} == {1, 2}
    assert not any("uncovered" in w for w in s["warnings"])
    assert P.ec_k_set({"k_min_rate_share": 0.2}, Path(s["refstats"][s["cells"][0]["key"]].popitem()[1]))[0] == [1]
    assert P.ec_k_set({}, None) == ([1], "")


def test_refstats_failure_is_a_plan_error(tmp_path):
    exe = _fake_bin(tmp_path)
    spec = _fail_spec(tmp_path, heads="[]")
    spec.write_text(spec.read_text().replace('name = "lh"', 'name = "FAIL"'))
    with pytest.raises(P.PlanError, match="boom"):
        P.plan(spec, _opts(tmp_path / "plan", refstats_bin=exe))


def test_replace_delay():
    cfg = {"lifecycle": {"pending_s": 15.0, "boot_s": 120.0, "init_s": 35.0},
           "network": {"deser_gbps": 40.0, "weight_source": {"per_client_gbps": 80.0, "aggregate_gbps": "inf"}},
           "candidate": {"policy": "drain"}, "environment": {"notice": {"lead_s": 120.0}}, "provider": "x"}
    assert P.replace_delay_s(cfg, 16e9) == pytest.approx(15 + 120 + 16 * 8 / 40 + 35)
    cfg["network"]["weight_source"]["per_client_gbps"] = 16.0
    assert P.replace_delay_s(cfg, 16e9) == pytest.approx(15 + 120 + 8 + 35)
    cfg["candidate"]["replace_at"] = "notice"
    assert P.replace_delay_s(cfg, 16e9) == pytest.approx(15 + 120 + 8 + 35 - 120)
    # arch §8.9: a detection delay matters only with zero lead (the slot stays empty d longer)
    cfg["policy"] = {"name": "drain", "detect_s": 60.0}
    assert P.replace_delay_s(cfg, 16e9) == pytest.approx(15 + 120 + 8 + 35 - 120)
    cfg["environment"]["notice"]["lead_s"] = 0.0
    del cfg["candidate"]["replace_at"]
    assert P.replace_delay_s(cfg, 16e9) == pytest.approx(15 + 120 + 8 + 35 + 60)
    cfg["policy"]["detect_s"] = 0.0
    assert P.replace_delay_s(cfg, 16e9) == pytest.approx(15 + 120 + 8 + 35)


def test_refstats_key_separates_detect_s():
    from tools.planner.plan.run_config import refstats_key
    cfg = {"environment": {"x": 1}, "candidate": {"aggregated": {"replicas": 2}}, "pool_universe": [],
           "provider": "p", "zone": "z", "seed_base": 1, "rep": 0}
    k0 = refstats_key(cfg, 3600.0, 200.0)
    assert refstats_key(dict(cfg, policy={"name": "drain", "detect_s": 0.0}), 3600.0, 200.0) == k0
    assert refstats_key(dict(cfg, policy={"name": "drain", "detect_s": 60.0}), 3600.0, 200.0) != k0


def test_weight_load_mirrors_driver():
    """Per-GPU deser up to the host cap, k copies per instance; streaming = k fetches."""
    p5 = {"gpus": 8, "weight_source_gbps": 1000.0}
    two = {"gpus": 2, "weight_source_gbps": 1000.0}
    nw = {"deser_gbps": 40.0, "deser_gbps_per_gpu": 4.0, "weight_source": {"per_client_gbps": "catalog"}}
    B = 10e9  # 80 Gbit
    # One TP2 replica on a 2-GPU instance: D = 2 x 4 = 8 Gbps -> 10 s; 4 TP2 replicas on 8 GPUs:
    # D = 32 Gbps, 4 copies -> 10 s (each flow at D/4); TP8: D = min(40, 32) -> 2.5 s.
    assert P.weight_load_s(nw, {"tp": 2}, two, B) == pytest.approx(10.0)
    assert P.weight_load_s(nw, {"tp": 2}, p5, B) == pytest.approx(10.0)
    assert P.weight_load_s(nw, {"tp": 8}, p5, B) == pytest.approx(2.5)
    # per_instance sensitivity: every instance deserializes at the 40 Gbps host cap.
    assert P.weight_load_s(dict(nw, deser_scope="per_instance"), {"tp": 2}, two, B) == pytest.approx(2.0)
    # download_then_deser: one fetch (per-client 8 Gbps -> 10 s) then 4 copies at 32 Gbps.
    dd = dict(nw, loader="download_then_deser", weight_source={"per_client_gbps": 8.0})
    assert P.weight_load_s(dd, {"tp": 2}, p5, B) == pytest.approx(10.0 + 4 * 80 / 32)
    # Streaming with a binding per-client 8 Gbps: 4 fetches share it -> 4 x 10 s.
    st = dict(nw, weight_source={"per_client_gbps": 8.0})
    assert P.weight_load_s(st, {"tp": 2}, p5, B) == pytest.approx(40.0)
    # Defaults: auto per-GPU = 34.4 x 1.1/4.3 = 8.8 Gbps (1.1 GB/s).
    assert P.weight_load_s({"weight_source": {"per_client_gbps": 1000.0}}, {"tp": 1}, {"gpus": 1}, B) \
        == pytest.approx(80 / 8.8)


# ----------------------------------------------------------------- D: per-role engines
PD_SEARCH = """[search]
pd_ratio = ["1:1"]
multi_instance = "none"
[search.prefill]
instance_types = [PIT]
tp = [PTP]
replicas = [8]
spot_fraction = [1.0]
policy = ["drain"]
[search.decode]
instance_types = ["p5.48xlarge"]
tp = [1]
replicas = [8]
spot_fraction = [0.0]
policy = ["drain"]
"""


def _pd_spec(tmp_path, it='"p5.48xlarge"', tp=1, name="pd.toml"):
    text = EXAMPLE.read_text()
    a, b = text.index("[search]"), text.index("\n[lifecycle]") + 1
    p = tmp_path / name
    srch = PD_SEARCH.replace("PIT", it).replace("PTP", str(tp))
    rest = text[b:].replace('reduction_rules = [{ keep_first = "instance_types", n = 1 }]', "reduction_rules = []")
    p.write_text(text[:a] + srch + rest)
    return p


def test_pd_engine_per_role_tables(tmp_path):
    # Identical roles: one flat [engine].
    P.plan(_pd_spec(tmp_path), _opts(tmp_path / "same"))
    (_, cfg), *_ = _plan_cfgs(tmp_path / "same")
    assert cfg["engine"]["hardware"] == "auto" and "prefill" not in cfg["engine"] and "decode" not in cfg["engine"]
    # Prefill on TP2 (different KV capacity) → [engine.prefill] / [engine.decode].
    P.plan(_pd_spec(tmp_path, tp=2, name="pd2.toml"), _opts(tmp_path / "diff"))
    (_, cfg), *_ = _plan_cfgs(tmp_path / "diff")
    eng = cfg["engine"]
    assert set(eng["prefill"]) == {"hardware", "kv_blocks", "scheduler"} == set(eng["decode"])
    assert eng["prefill"]["kv_blocks"] != eng["decode"]["kv_blocks"]
    assert eng["kv_blocks"] == eng["prefill"]["kv_blocks"] and eng["prefill"]["hardware"] == "auto"
    # hardware = "auto" needs no IL hardware TOML per instance shape: a 1-GPU g7e (RTX PRO 6000)
    # prefill pool with H100 decode is feasible; with explicit (registry) hardware it is not.
    s = P.plan(_pd_spec(tmp_path, it='"g7e.2xlarge"', name="pd3.toml"), _opts(tmp_path / "g7e"))
    assert s["n_feasible"] == 1
    s = P.plan(_pd_spec(tmp_path, it='"g7e.2xlarge"', name="pd3.toml"), _opts(tmp_path / "g7e-reg", il_hardware="registry"))
    assert s["n_feasible"] == 0


def test_pd_router_overrides_reach_runs_without_reusing_calibration(tmp_path):
    spec = _pd_spec(tmp_path)
    P.plan(spec, _opts(tmp_path / "control"))
    (control, _), *_ = _plan_cfgs(tmp_path / "control")

    spec.write_text(spec.read_text() + (
        '\n[engine.router]\npolicy = "spotweave"\n'
        '\n[engine.decode_router]\npolicy = "least_loaded"\n'
    ))
    routed = tmp_path / "routed"
    routed.mkdir()
    (routed / "calibration.json").write_text('{"lambda_s": 0.01}')
    opts = _opts(routed)
    P.plan(spec, opts)
    (plan, run), *_ = _plan_cfgs(routed)
    assert run["engine"]["router"] == {"policy": "spotweave"}
    assert run["engine"]["decode_router"] == {"policy": "least_loaded"}
    assert plan["planner_key"] != control["planner_key"]
    assert opts.calibrated_rate is None


# ----------------------------------------------------------------- G: replace_at
def test_replace_at_candidate_dimension(tmp_path):
    spec = _spec_with(tmp_path, 'policy = ["drain"]', 'policy = ["drain", "overprovision_fallback"]\nreplace_at = ["kill", "notice"]')
    sp = P.load_spec(spec)
    cands = [c for c in P.enumerate_candidates(sp, P.build_context(sp, _opts(tmp_path))) if c.feasible]
    tables = sorted((c.table["policy"], c.table.get("replace_at", "")) for c in cands)
    assert tables == sorted([("drain", "kill"), ("drain", "notice"), ("overprovision_fallback", "")] * 3)
    kept, _ = P.apply_reduction(cands, sp, [{"fix": "replace_at", "value": "notice"}])
    assert {(c.table["policy"], c.table.get("replace_at")) for c in kept} == {("drain", "notice"), ("overprovision_fallback", None)}
    kept, _ = P.apply_reduction(cands, sp, [{"keep_first": "replace_at", "n": 1}])
    assert {c.table.get("replace_at") for c in kept} == {"kill", None}
    s = P.plan(spec, _opts(tmp_path / "plan"))
    assert s["n_runs"] == 9 * 2
    assert {cfg["candidate"].get("replace_at") for _, cfg in _plan_cfgs(tmp_path / "plan")} == {"kill", "notice", None}
    bad = _spec_with(tmp_path, 'policy = ["drain"]', 'policy = ["drain"]\nreplace_at = ["deadline"]', name="bad.toml")
    sb = P.load_spec(bad)
    with pytest.raises(P.PlanError, match="replace_at"):
        P.enumerate_candidates(sb, P.build_context(sb, _opts(tmp_path)))


# ----------------------------------------------------------------- E: lifecycle defaults
from tools.planner import defaults as DF  # noqa: E402

DEFAULTS = DF.load(ROOT / "experiments/defaults.toml")


def test_defaults_file_matches_lifecycle_constants():
    src = DF._default_constants()
    if not src.exists():
        pytest.skip("data/lifecycle/lifecycle_constants.json not available")
    assert (ROOT / "experiments/defaults.toml").read_text() == DF.dumps(DF.generate(json.loads(src.read_text()), REG))


def test_defaults_resolution():
    rng = DF.param_range(DEFAULTS, "lifecycle", "init_s", "llama-3.1-70b", "vllm")
    assert (rng["default"], rng["cold"], rng["low"], rng["high"]) == (60.0, 150.0, 40.0, 700.0)
    assert DF.param_range(DEFAULTS, "lifecycle", "init_s", "dsv4-flash-fp8", "vllm")["default"] == 200.0
    assert DF.param_range(DEFAULTS, "lifecycle", "init_s", "unknown-model", "vllm")["default"] == 60.0
    assert DF.param_range(DEFAULTS, "lifecycle", "boot_s", "x", "sglang")["default"] == 190.0
    spec = {"model": "llama-3.1-8b", "timing": {"backend": "vllm"},
            "lifecycle": {"init_s": ["sweep", 90, "cold"], "boot_s": "low", "standby_weights_resident": [True]},
            "network": {"deser_gbps": [40, "high"], "weight_source_per_client_gbps": ["untuned", "per_instance"]}}
    out = DF.apply(spec, DEFAULTS)
    lc, nw = out["lifecycle"], out["network"]
    assert lc["init_s"] == [25.0, 35.0, 180.0, 90] and lc["boot_s"] == [30.0] and lc["pending_s"] == [15.0]
    assert lc["promotion_latency_s"] == [5.0] and lc["standby_weights_resident"] == [True]
    assert nw["deser_gbps"] == [40, 200.0] and nw["weight_source_per_client_gbps"] == [4.0, "per_instance"]
    assert nw["weight_source_aggregate_gbps"] == ["inf"]
    with pytest.raises(ValueError, match="cold"):
        DF.apply({"model": "m", "lifecycle": {"boot_s": "cold"}}, DEFAULTS)
    assert DF.per_instance_gbps(DEFAULTS, ["p5.48xlarge"]) == 48.0
    assert DF.per_instance_gbps(DEFAULTS, ["p5.48xlarge", "g6e.4xlarge"]) == 16.8
    assert DF.per_instance_gbps(DEFAULTS, ["g6e.xlarge"]) == "catalog"


def test_examples_use_lifecycle_defaults(tmp_path):
    P.plan(EXAMPLE, _opts(tmp_path / "ff"))
    for _, cfg in _plan_cfgs(tmp_path / "ff"):
        assert cfg["lifecycle"] == {"pending_s": 15.0, "boot_s": 120.0, "init_s": 35.0, "promotion_latency_s": 5.0,
                                    "standby_weights_resident": True}
        assert cfg["network"] == {"deser_gbps": 34.4, "handoff_protocol": "auto", "weight_source": {"per_client_gbps": "catalog", "aggregate_gbps": "inf"}}
    lh = P.load_spec(ROOT / "experiments/examples/lh_tiny.toml")
    assert lh["lifecycle"]["init_s"] == [35.0] and lh["network"]["weight_source_per_client_gbps"] == ["per_instance"]
    cx = P.build_context(lh, _opts(tmp_path))
    cand = next(c for c in P.enumerate_candidates(lh, cx) if c.feasible)
    cell = P.expand_cells(dict(lh, environment={}), _opts(tmp_path))[0]
    cfg = P.run_config(lh, cand, cell, "failure_free", 0, [], _opts(tmp_path), 600.0)
    assert cfg["network"]["weight_source"] == {"per_client_gbps": 48.0, "aggregate_gbps": "inf"}


# ----------------------------------------------------------------- IL patch 8: migrate_all axes
def test_migrate_all_params_are_candidate_axes(tmp_path):
    spec = _spec_with(tmp_path, 'policy = ["drain"]',
                      'policy = ["drain", "migrate_all"]\n'
                      'max_concurrent_migrations_per_source = [1, "inf"]\n'
                      'migration_mode = ["stop_and_copy", "two_phase"]\np_finish = [0.5]')
    sp = P.load_spec(spec)
    cands = [c for c in P.enumerate_candidates(sp, P.build_context(sp, _opts(tmp_path))) if c.feasible]
    mig = [c for c in cands if c.table["policy"] == "migrate_all"]
    drain = [c for c in cands if c.table["policy"] == "drain"]
    assert drain and len(mig) == 4 * len(drain) and all("policy_params" not in c.table for c in drain)
    assert {(c.table["policy_params"]["max_concurrent_migrations_per_source"],
             c.table["policy_params"]["migration_mode"]) for c in mig} == \
        {(1, "stop_and_copy"), (1, "two_phase"), ("inf", "stop_and_copy"), ("inf", "two_phase")}
    assert len({c.key for c in mig}) == len(mig)
    kept, _ = P.apply_reduction(cands, sp, [{"fix": "migration_mode", "value": "two_phase"}])
    assert {c.table.get("policy_params", {}).get("migration_mode") for c in kept} == {"two_phase", None}
    P.plan(spec, _opts(tmp_path / "plan"))
    cfgs = [cfg for _, cfg in _plan_cfgs(tmp_path / "plan")]
    pol = [cfg["policy"] for cfg in cfgs if cfg["candidate"]["policy"] == "migrate_all"]
    assert pol and all(p["name"] == "migrate_all" and p["p_finish"] == 0.5 for p in pol)
    assert all("policy_params" not in cfg["candidate"] for cfg in cfgs)
    assert all("policy" not in cfg for cfg in cfgs if cfg["candidate"]["policy"] == "drain")
    bad = _spec_with(tmp_path, 'policy = ["drain"]', 'policy = ["migrate_all"]\nmigration_mode = ["live"]',
                     name="bad.toml")
    # The hybrid policies support max_concurrent_migrations_per_source = 1 only: they never take
    # the axis (each keeps the default 1), so no hybrid candidate carries another value.
    hy = _spec_with(tmp_path, 'policy = ["drain"]',
                    'policy = ["migrate_all", "jit_hybrid", "admission_hybrid", "oracle_admission"]\n'
                    'max_concurrent_migrations_per_source = [1, 2, "inf"]', name="hy.toml")
    sh = P.load_spec(hy)
    hc = [c for c in P.enumerate_candidates(sh, P.build_context(sh, _opts(tmp_path))) if c.feasible]
    by = {}
    for c in hc:
        by.setdefault(c.table["policy"], []).append(c)
    assert len(by["migrate_all"]) == 3 * len(by["jit_hybrid"]) > 0
    for pol in ("jit_hybrid", "admission_hybrid", "oracle_admission"):
        assert all("max_concurrent_migrations_per_source" not in c.table.get("policy_params", {}) for c in by[pol])
    sb = P.load_spec(bad)
    with pytest.raises(P.PlanError, match="migration_mode"):
        P.enumerate_candidates(sb, P.build_context(sb, _opts(tmp_path)))


# --------------------------------------- migration.md §4.3–4.4: jit / admission / oracle axes
def test_hybrid_migration_policies_take_only_their_params(tmp_path):
    spec = _spec_with(tmp_path, 'policy = ["drain"]',
                      'policy = ["migrate_all", "jit_hybrid", "admission_hybrid", "oracle_admission"]\n'
                      'replace_at = ["kill", "notice"]\n'
                      'replan_s = [1.0, inf]\nlambda = [0, "inf"]')  # inf and "inf" both accepted
    sp = P.load_spec(spec)
    cands = [c for c in P.enumerate_candidates(sp, P.build_context(sp, _opts(tmp_path))) if c.feasible]
    by = {p: [c for c in cands if c.table["policy"] == p] for p in P.MIGRATION_POLICIES}
    n = len(by["migrate_all"])
    assert n and all("policy_params" not in c.table for c in by["migrate_all"])  # reads neither axis
    assert all(c.table["replace_at"] in ("kill", "notice") for c in cands)
    assert len(by["jit_hybrid"]) == 2 * n  # replan_s only
    assert {c.table["policy_params"]["replan_s"] for c in by["jit_hybrid"]} == {1.0, "inf"}
    assert all("lambda" not in c.table["policy_params"] for c in by["jit_hybrid"])
    for p in ("admission_hybrid", "oracle_admission"):
        assert len(by[p]) == 4 * n
        assert {(c.table["policy_params"]["replan_s"], c.table["policy_params"]["lambda"]) for c in by[p]} == \
            {(1.0, 0.0), (1.0, "inf"), ("inf", 0.0), ("inf", "inf")}
    assert len({c.key for c in cands}) == len(cands)
    kept, _ = P.apply_reduction(cands, sp, [{"fix": "lambda", "value": 0.0}])
    assert {c.table.get("policy_params", {}).get("lambda") for c in kept} == {0.0, None}
    # Infinity as a TOML float (`value = inf`) matches the stored "inf" (review minor).
    for v in (float("inf"), "inf"):
        kept, _ = P.apply_reduction(cands, sp, [{"fix": "lambda", "value": v}])
        assert {c.table.get("policy_params", {}).get("lambda") for c in kept} == {"inf", None}, v
    P.plan(spec, _opts(tmp_path / "plan"))
    cfgs = [cfg for _, cfg in _plan_cfgs(tmp_path / "plan")]
    pol = [cfg["policy"] for cfg in cfgs if cfg["candidate"]["policy"] == "admission_hybrid"]
    assert pol and all(p["name"] == "admission_hybrid" and "lambda" in p and "replan_s" in p for p in pol)
    assert any(p["lambda"] == "inf" for p in pol)  # infinity travels as "inf" (finite keys)
    for bad_axis in ('replan_s = [0.0]', 'lambda = [-1.0]'):
        bad = _spec_with(tmp_path, 'policy = ["drain"]', f'policy = ["jit_hybrid"]\n{bad_axis}', name="bad.toml")
        sb = P.load_spec(bad)
        with pytest.raises(P.PlanError, match=bad_axis.split()[0]):
            P.enumerate_candidates(sb, P.build_context(sb, _opts(tmp_path)))


# ------------------------------------------- arch §8.9: router detection delay axis (detect_s)
def test_detect_s_axis_multiplies_legacy_policies_and_reaches_run_policy(tmp_path):
    spec = _spec_with(tmp_path, 'policy = ["drain"]',
                      'policy = ["drain", "replay"]\ndetect_s = [0, 5.0, 60.0]')
    sp = P.load_spec(spec)
    cands = [c for c in P.enumerate_candidates(sp, P.build_context(sp, _opts(tmp_path))) if c.feasible]
    by = {p: [c for c in cands if c.table["policy"] == p] for p in ("drain", "replay")}
    assert by["drain"] and len(by["drain"]) == len(by["replay"])
    det = lambda c: (c.table.get("policy_params") or {}).get("detect_s")
    for p in by:
        # zero is the run default: never written, so the d = 0 candidates carry no [policy]
        assert sorted(det(c) for c in by[p] if det(c) is not None) == sorted([5.0, 60.0] * (len(by[p]) // 3))
        assert all("policy_params" not in c.table for c in by[p] if det(c) is None)
    assert len({c.key for c in cands}) == len(cands)  # in the candidate identity
    # d = 0 candidates are the candidates of the same spec without the axis (same keys)
    plain = _spec_with(tmp_path, 'policy = ["drain"]', 'policy = ["drain", "replay"]', name="plain.toml")
    pp_ = P.load_spec(plain)
    plain_keys = {c.key for c in P.enumerate_candidates(pp_, P.build_context(pp_, _opts(tmp_path))) if c.feasible}
    assert {c.key for c in cands if det(c) is None} == plain_keys
    P.plan(spec, _opts(tmp_path / "plan"))
    cfgs = [cfg for _, cfg in _plan_cfgs(tmp_path / "plan")]
    assert {(cfg.get("policy") or {}).get("detect_s") for cfg in cfgs} == {None, 5.0, 60.0}
    assert all(cfg["policy"]["name"] == cfg["candidate"]["policy"] for cfg in cfgs if "policy" in cfg)
    # A scope entry naming detect_s = 5 does not select the d = 0 candidates (which omit it).
    d0 = next(c for c in cands if det(c) is None)
    assert S3.policy_matches({"policy": d0.table["policy"], "detect_s": 0.0}, d0.table)
    assert not S3.policy_matches({"policy": d0.table["policy"], "detect_s": 5.0}, d0.table)
    for bad_axis in ('detect_s = [-1.0]', 'detect_s = [inf]'):
        bad = _spec_with(tmp_path, 'policy = ["drain"]', f'policy = ["drain"]\n{bad_axis}', name="bad.toml")
        sb = P.load_spec(bad)
        with pytest.raises(P.PlanError, match="detect_s"):
            P.enumerate_candidates(sb, P.build_context(sb, _opts(tmp_path)))


# ----------------------------------------------------------------- splice copies = "auto"
def test_splice_copies_auto(tmp_path):
    assert P.splice_copies(120.0, 600.0, 3600.0) == 35
    assert P.splice_copies(3537.0, 3537.0, 0.0) == 1
    lh = P.load_spec(ROOT / "experiments/examples/lh_tiny.toml")
    assert lh["workload"]["composition"]["copies"] == "auto"
    cx = P.build_context(lh, _opts(tmp_path))
    cand = next(c for c in P.enumerate_candidates(lh, cx) if c.feasible)
    cell = P.expand_cells(dict(lh, environment={}), _opts(tmp_path))[0]
    for t_end in (600.0, 4000.0):
        cfg = P.run_config(lh, cand, cell, "failure_free", 0, [], _opts(tmp_path), t_end)
        # 120 s slice; covers t_end + the AWS refund horizon (3600 s)
        assert cfg["workload"]["composition"]["copies"] == P.splice_copies(120.0, t_end, 3600.0)


# ----------------------------------------------------------------- spot-free candidates
def test_spot_free_candidates_failure_free_only(tmp_path):
    spec = _fail_spec(tmp_path)
    txt = spec.read_text().replace("spot_fraction = [0.5, 1.0]", "spot_fraction = [0.0, 1.0]")
    txt = txt.replace('policy = ["drain"]', 'policy = ["drain", "replay"]')
    spec.write_text(txt)
    s = P.plan(spec, _opts(tmp_path / "plan"))
    # 4 fleets (tp x replicas) x spot {0, 1} x 2 policies = 16 feasible; per fleet the two
    # spot-free candidates collapse to one policy.
    assert sum("on_demand_duplicate" in r for r in s["reduction"]) == 4 and s["n_after_reduction"] == 12
    lines = [json.loads(l) for l in (tmp_path / "plan/plan.jsonl").read_text().splitlines()]
    cands = {c.candidate_key: c for c in __import__("pandas").read_parquet(tmp_path / "plan/candidates.parquet").itertuples()}
    for l in lines:
        free = cands[l["meta"]["candidate_key"]].aggregated_spot_fraction == 0.0
        assert not (free and l["mode"] in ("long_horizon", "event_conditioned"))
    assert any(cands[l["meta"]["candidate_key"]].aggregated_spot_fraction == 0.0 for l in lines if l["mode"] == "failure_free")


# ----------------------------------------------------------------- review fixes
def test_missing_aisim_spec_is_an_error(tmp_path):
    """A missing compiled spec must not silently fall back to roofline timing."""
    cov = _cov()
    t = next(iter(cov))
    t.spec_sha = "00112233aabbccdd"
    spec = P.load_spec(EXAMPLE)
    td = tmp_path / "specs"
    td.mkdir()
    o = _opts(tmp_path / "p", timing_dir=td, systems=tmp_path)
    cx = P.build_context(spec, o)
    cx.coverage = cov
    cand = next(c for c in P.enumerate_candidates(spec, cx)
                if c.feasible and c.roles["aggregated"].instance_type == "p5.48xlarge" and c.roles["aggregated"].tp == 1)
    with pytest.raises(P.PlanError, match="missing"):
        P.engine_section(spec, cand, o)
    (td / "00112233aabbccdd.bin").write_bytes(b"x")
    assert P.engine_section(spec, cand, o)["spec"] == str((td / "00112233aabbccdd.bin").resolve())
    with pytest.raises(P.PlanError, match="go together"):
        P.engine_section(spec, cand, _opts(tmp_path / "p", timing_dir=td))
    # Without AISim timing options the engine has no spec (roofline), as before.
    assert "spec" not in P.engine_section(spec, cand, _opts(tmp_path / "p"))


def test_mixed_prefill_default_is_shared():
    # Omitted [timing].mixed_prefill: the scheduler mixes (default true) and feasibility rejects
    # tuples without mixed-op coverage instead of failing at run time.
    assert P.mixed_prefill({}) is True and P.scheduler_section({}, 16)["mix_prefill_with_decode"] is True
    c = ctx(coverage=_cov(mixed=False), timing={"silicon_frac_min": 0.0})
    del c.timing["mixed_prefill"]
    assert "mixed_ops_unsupported" in reasons(check_role(rc(), c))
    c.timing["mixed_prefill"] = False
    assert "mixed_ops_unsupported" not in reasons(check_role(rc(), c))


def test_workload_must_cover_t_end_plus_session_tail(tmp_path):
    lh = P.load_spec(ROOT / "experiments/examples/lh_tiny.toml")
    cx = P.build_context(lh, _opts(tmp_path))
    cand = next(c for c in P.enumerate_candidates(lh, cx) if c.feasible)
    cell = P.expand_cells(dict(lh, environment={}), _opts(tmp_path))[0]
    lh["windows"]["t_sess_max_s"] = 7200
    cfg = P.run_config(lh, cand, cell, "failure_free", 0, [], _opts(tmp_path), 600.0)
    assert cfg["workload"]["composition"]["copies"] * 120.0 >= 600.0 + 7200.0  # tail = max(refund, t_sess_max)
    lh["workload"]["composition"]["copies"] = 10  # 1200 s < 600 + 7200
    with pytest.raises(P.PlanError, match="does not cover"):
        P.run_config(lh, cand, cell, "failure_free", 0, [], _opts(tmp_path), 600.0)

# ----------------------------------------------------------------- DP-attention (patch 2b)
def dpa_rc(tp, ep, replicas, it="p5.48xlarge"):
    return RoleChoice("aggregated", it, tp, ep, 1, replicas, 1.0, 0, True)


def test_dp_attention_candidates():
    moe = ctx("gpt-oss-120b", max_unit=1000)
    il = moe.model
    assert il.attn_weight_bytes > 0
    # Heads need not divide tp under DP-attention (attention is unsharded); EP | TP still holds.
    tp3 = check_role(dpa_rc(3, 3, 6), moe)
    assert not any(x.startswith("tp_not_divide_heads") for x in tp3.reasons)
    assert "tp_not_divide_heads:3∤64" in reasons(check_role(rc(tp=3, ep=3, replicas=6), moe))
    assert "ep_not_divide_tp:3∤4" in reasons(check_role(dpa_rc(4, 3, 2), moe))
    assert "tp_exceeds_gpus:16>8" in reasons(check_role(dpa_rc(16, 4, 1), moe))
    assert "dp_attention_needs_tp:1" in reasons(check_role(dpa_rc(1, 1, 8), moe))
    ok = check_role(dpa_rc(8, 8, 1), moe)
    assert ok.derived["fit_source"] == "il_toml_dp_attention"
    assert not any("hbm_fit" in x for x in ok.reasons), ok.reasons
    # tp ranks of whole-head KV; the weights add the attention copies on the other tp-1 ranks.
    hbm = PROVIDER["p5.48xlarge"].hbm_gib_per_gpu * C.GIB
    free = hbm * (1 - moe.workspace_frac) - (il.weight_bytes + 7 * il.attn_weight_bytes) / 8
    assert ok.derived["kv_tokens_per_replica"] == 8 * int(free / il.kv_bytes(1))
    # The table names dp_attention only when set: TP-attention candidate ids are unchanged.
    assert "dp_attention" not in rc(tp=8, ep=8, replicas=1).table()
    assert dpa_rc(8, 8, 1).table()["dp_attention"] is True
    # The search axis.
    s = {"instance_types": ["p5.48xlarge"], "tp": [8], "ep": [8], "replicas": [1]}
    assert [c.dp_attention for c in _role_choices("aggregated", dict(s, dp_attention=[False, True]), "moe")] \
        == [False, True]
    assert [c.dp_attention for c in _role_choices("aggregated", s, "moe")] == [False]


def test_dp_attention_spec_from_coverage_proxy():
    class Cov:
        source, spec_sha, usable, worker_types, mixed_supported = "pin", "abc", True, None, True
        fits, kv_tokens_per_replica = True, 10 ** 7

        def silicon_over(self, _):
            return 0.9, "x"

        def measured_frac(self, *_):
            return 1.0

    class Index:
        def find(self, *a, **k):
            return Cov()

    moe = ctx("gpt-oss-120b", max_unit=1000, coverage=Index())
    r = check_role(dpa_rc(8, 8, 1), moe)
    assert r.derived["spec_sha"] == "abc.adp8" and r.derived["coverage_proxy"] == "tp_attention"
    assert r.derived["fit_source"] == "il_toml_dp_attention"
    assert check_role(rc(tp=8, ep=8, replicas=1), moe).derived["spec_sha"] == "abc"


def test_event_conditioned_discount_config(tmp_path):
    spec = _fail_spec(tmp_path)
    spec.write_text(spec.read_text().replace(
        'modes = ["failure_free", "long_horizon", "event_conditioned"]',
        'modes = ["event_conditioned"]',
    ).replace('[environment]', '[environment]\npricing = {model = "discount"}'))
    out = tmp_path / "plan"
    P.plan(spec, _opts(out))
    arms = {}
    for line in (out / "plan.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert row["mode"] == "event_conditioned"
        arms.setdefault(row["meta"]["pair"]["arm"], out / row["toml"])
    assert arms.keys() == {"base", "event"}
    for path in arms.values():
        cfg = tomllib.loads(path.read_text())
        assert "pricing" not in cfg["environment"]
        assert "pricing" not in cfg
