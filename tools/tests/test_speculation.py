"""Planner `spec` axis (docs/design/specdec.md §4 "Planner")."""
import json
from pathlib import Path

import pytest

from tools.planner import catalog as C
from tools.planner import speculation as S
from tools.planner.feasibility import Context, RoleChoice, check_role
from tools.planner.plan.candidates import _id_table, _role_choices

ROOT = Path(__file__).resolve().parents[2]
PROVIDER = C.load_provider(ROOT / "providers/aws.toml")
REG = C.load_registry()
EAGLE_CFG = {"hidden_size": 4096, "intermediate_size": 14336, "num_attention_heads": 32,
             "num_key_value_heads": 8, "num_hidden_layers": 1, "vocab_size": 128256, "draft_vocab_size": 32000}


def ctx(model="llama-3.1-8b", coverage=None, speculation=None, draft=EAGLE_CFG):
    entry = REG["models"][model]
    il = C.load_il_model(ROOT / entry["il_toml"])
    tm = {"backend": "vllm", "backend_version": "0.32.0", "precision": "bf16", "kv_block_size": 16,
          "silicon_frac_min": 0.0, "mixed_prefill": True}
    wl = {"meta": {"max_context": il.max_seq_len}, "max_unit_tokens": 20000}
    return Context(ROOT, PROVIDER, il, entry, coverage, tm, wl, REG, speculation=speculation or {},
                   eagle3_draft_config=draft)


def rc(spec="off", role="aggregated"):
    return RoleChoice(role, "p5.48xlarge", 1, 1, 1, 8, 1.0, 0, False, spec=spec)


def cov(*specs):
    out = []
    for method, n in specs:
        out.append(C.CovTuple("llama3.1-8b", "h100_sxm", "vllm", "0.32.0", "checkpoint", 1, 1, 16, True,
                              ["aggregated", "prefill", "decode"], True, True, 80.0, 15.0, 400_000, 131072,
                              [("decode", 1, 131072, 0.95)], "test", f"sha-{method}-{n}",
                              nextn=n, spec_method=method))
    return C.CoverageIndex(out)


def test_parse_values():
    assert S.parse("off") is None
    assert S.parse("mtp-2") == ("mtp", 2)
    assert S.parse("eagle3-3") == ("eagle3", 3)
    for bad in ("mtp-0", "mtp-4", "medusa-2", "ngram"):
        with pytest.raises(ValueError):
            S.parse(bad)


def test_model_support_gating():
    llama = REG["models"]["llama-3.1-8b"]
    dsv4 = REG["models"]["dsv4-flash-fp8"]
    assert S.unsupported(llama, "mtp-1") == "spec_unsupported:mtp_no_heads"
    assert S.unsupported(llama, "eagle3-3") is None
    assert S.unsupported(llama, "ngram-3") is None
    assert S.unsupported(dsv4, "mtp-2") is None
    assert S.unsupported(dsv4, "eagle3-3") == "spec_unsupported:eagle3_not_llama"
    assert S.unsupported(REG["models"]["llama-3.1-70b"], "eagle3-3") == "spec_unsupported:eagle3_no_draft"


def test_coverage_gating_and_spec_sha():
    c = cov((None, 0), ("eagle3", 3))
    assert check_role(rc(), ctx(coverage=c)).ok
    r = check_role(rc("eagle3-3"), ctx(coverage=c))
    assert r.ok and r.derived["spec_sha"] == "sha-eagle3-3" and r.derived["spec"] == "eagle3-3"
    r = check_role(rc("ngram-3"), ctx(coverage=c))
    assert any(x.startswith("no_coverage_tuple") and x.endswith("/ngram-3") for x in r.reasons)
    assert "spec_unsupported:mtp_no_heads" in check_role(rc("mtp-1"), ctx(coverage=c)).reasons


def test_drafter_capacity_counted_and_ignored():
    c = cov((None, 0), ("eagle3", 3), ("ngram", 3))
    base = check_role(rc(), ctx(coverage=c)).derived["kv_tokens_per_replica"]
    e = check_role(rc("eagle3-3"), ctx(coverage=c)).derived
    assert e["drafter_kv"] == "counted" and e["kv_tokens_per_replica"] < base
    kv, w = S.drafter_bytes(None, "eagle3", EAGLE_CFG)
    assert kv == 1 * 2 * 8 * 128 * 2
    assert 0.75e9 < w < 0.95e9  # the 799 MB checkpoint (AISim eagle.py), bf16
    ig = check_role(rc("eagle3-3"), ctx(coverage=c, speculation={"drafter_kv": "ignored"})).derived
    assert ig["drafter_kv"] == "ignored" and ig["kv_tokens_per_replica"] == base
    ng = check_role(rc("ngram-3"), ctx(coverage=c)).derived
    assert ng["kv_tokens_per_replica"] == base


def test_role_table_and_acceptance():
    llama = REG["models"]["llama-3.1-8b"]
    t = S.role_table({}, llama, "eagle3-3")
    assert t == {"method": "eagle3", "nextn": 3, "acceptance": [0.85, 0.3, 0.0], "drafter_kv": "counted",
                 "draft_checkpoint": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B"}
    spec = {"speculation": {"acceptance": {"ngram": [0.5]}, "workload_class": "code",
                            "acceptance_by_class": {"code": {"ngram": [0.7, 0.6, 0.5]}}}}
    assert S.role_table(spec, llama, "ngram-2")["acceptance"] == [0.7, 0.6]
    assert S.role_table(spec, llama, "off") is None


def test_candidate_ids_unchanged_without_spec_and_distinct_with():
    a = _id_table({"policy": "drain", "aggregated": {"tp": 1}}, {"aggregated": rc()})
    b = _id_table({"policy": "drain", "aggregated": {"tp": 1}}, {"aggregated": rc("ngram-3")})
    assert a == {"policy": "drain", "aggregated": {"tp": 1}}
    assert b["spec"] == {"aggregated": "ngram-3"}
    choices = _role_choices("aggregated", {"instance_types": ["p5.48xlarge"], "replicas": [8],
                                             "spec": ["off", "ngram-3"]}, "dense")
    assert [c.spec for c in choices] == ["off", "ngram-3"]
    assert json.dumps(choices[0].table()) == json.dumps(choices[1].table())


def test_v3_shapes_carry_the_spec_axis():
    from tools.planner import search3 as S3
    a, b = RoleChoice("aggregated", "p5.48xlarge", 1, 1, 1, 0, 0.0, 0), \
        RoleChoice("aggregated", "p5.48xlarge", 1, 1, 1, 0, 0.0, 0, spec="ngram-3")
    assert "spec" not in a.shape_table() and b.shape_table()["spec"] == "ngram-3"
    assert S3.shape_key(a) != S3.shape_key(b)
    assert b.shape().spec == "ngram-3"


def test_ledger_candidate_columns_carry_role_spec():
    """Review M4: the ledger's candidate columns name each role's speculation, and the planner
    key of a spec candidate equals the Rust manifest's candidate_id rule (pinned values shared
    with spotlab driver::build::manifest tests)."""
    from analysis.ledger import candidate_columns
    from tools.planner.ids import id_of
    cand = {"policy": "drain", "aggregated": {"instance_type": "p5.48xlarge", "tp": 1, "replicas": 8,
                                              "spot_fraction": 1.0}}
    roles = {"aggregated": {"spec": {"method": "eagle3", "nextn": 3, "acceptance": [0.8, 0.5, 0.3]}}}
    assert candidate_columns(cand, roles)["aggregated_spec"] == "eagle3-3"
    assert candidate_columns(cand, {})["aggregated_spec"] == "off"
    assert "aggregated_spec" not in candidate_columns(cand)
    assert id_of(cand) == "895cd94d0623725c"
    rcs = {"aggregated": RoleChoice("aggregated", "p5.48xlarge", 1, 1, 1, 8, 1.0, 0, False, spec="eagle3-3")}
    assert id_of(_id_table(cand, rcs)) == "4b21406856afd1c5"
