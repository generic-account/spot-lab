"""Legacy (P = 1) gate inputs for the PP reference: il_roofline timing, explicit block
identities, the diagnostic legacy quirks, and the shared-input translation (no Rust needed)."""
import math

from tools.pp_reference import parse, run_spec
from tools.pp_reference import legacy_gate as L


def _spec(arrivals, *, cap=64, thr=0, blocks=1000, quirks=None, profile="slow"):
    d = {"case": "t", "pipeline": {"P": 1, "Q": 1},
         "budgets": {"max_num_batched_tokens": cap, "long_prefill_token_threshold": thr,
                     "max_num_seqs": 256},
         "kv": {"num_blocks": blocks, "block_size": 16}, "arrivals": arrivals}
    s = L._legacy_spec(d, profile)
    if quirks:
        s["legacy_quirks"] = {q: True for q in quirks}
    return s


def _reqs(spec):
    ref, _, _ = L.shared_inputs(spec)
    return {r["id"]: r for r in run_spec(parse(ref)).request_records()}


def test_il_roofline_closed_form_matches_the_legacy_roofline():
    st = L.roofline_stage_time("l40s_8b")
    bw, r = L.PROFILES["l40s_8b"]
    assert math.isclose(st["floor_s"], 16_060_000_000 / bw)
    assert math.isclose(st["per_token_s"], 2 * 8_030_000_000 / r)
    assert st["per_ctx_s"] == 131072 / bw
    # one 100-token prompt, then decodes at context 101, 102 (the smoke run's legacy numbers)
    out = _reqs(_spec([{"id": "a", "t": 0.0, "prompt": 100, "output": 3}], cap=2048, profile="l40s_8b"))["a"]
    assert math.isclose(out["ttft"], st["floor_s"] + st["per_ctx_s"] * 50, rel_tol=1e-12)
    assert math.isclose(out["itl"][0], st["floor_s"] + st["per_ctx_s"] * 101, rel_tol=1e-12)


def test_kv_block_identity_matches_legacy_expansion():
    # 512-token source blocks expand to 32 KV blocks each, keyed (source id, offset)
    ids = L.kv_block_identity([7, 9], 512, 600)
    assert len(ids) == 600 // 16 and ids[0] == [7, 0] and ids[31] == [7, 31] and ids[32] == [9, 0]


def test_explicit_block_hashes_share_a_prefix():
    a = {"id": "a", "t": 0.0, "prompt": 64, "output": 1, "prefix": {"id": "p", "len": 48}}
    b = dict(a, id="b", t=5.0)
    ref, _, _ = L.shared_inputs(_spec([a, b]))
    assert ref["arrivals"][0]["block_hashes"][:3] == ref["arrivals"][1]["block_hashes"][:3]
    assert ref["arrivals"][0]["block_hashes"][3] != ref["arrivals"][1]["block_hashes"][3]
    sim = run_spec(parse(ref))
    admit = [x for x in sim.sched_log if x["event"] == "admit" and x["req"] == "b"]
    assert admit[0]["cached"] == 48


def test_vllm_threshold_only_with_more_than_one_request_and_quirk_always():
    a = [{"id": "a", "t": 0.0, "prompt": 40, "output": 1}]
    lone = run_spec(parse(L.shared_inputs(_spec(a, thr=8))[0]))
    assert [e.count for b in lone.batches for e in b.entries] == [40]
    always = run_spec(parse(L.shared_inputs(_spec(a, thr=8, quirks=["threshold_always"]))[0]))
    assert [e.count for b in always.batches for e in b.entries] == [8, 8, 8, 8, 8]


def test_partial_prompt_block_publication_quirk():
    pre = {"id": "sys", "len": 64}
    arr = [{"id": "A", "t": 0.0, "prompt": 64, "output": 1, "prefix": pre},
           {"id": "B", "t": 0.0, "prompt": 64, "output": 1, "prefix": pre}]
    vllm = run_spec(parse(L.shared_inputs(_spec(arr, thr=10))[0]))
    assert [x["cached"] for x in vllm.sched_log if x["event"] == "admit"] == [0, 0]
    q = run_spec(parse(L.shared_inputs(_spec(arr, thr=10, quirks=["publish_partial_prompt_blocks"]))[0]))
    # A's 10-token first chunk publishes its (partial) block 0, which B then hits
    assert [x["cached"] for x in q.sched_log if x["event"] == "admit"] == [0, 16]


def test_prompt_hashes_only_quirk_drops_output_block_hits_after_preemption():
    arr = [{"id": "A", "t": 0.0, "prompt": 40, "output": 60}, {"id": "B", "t": 0.0, "prompt": 40, "output": 60}]
    for quirks, max_cached in ((None, 80), (["prompt_hashes_only"], 32)):
        sim = run_spec(parse(L.shared_inputs(_spec(arr, blocks=8, quirks=quirks))[0]))
        re = [x["cached"] for x in sim.sched_log if x["event"] == "admit"][2:]
        assert re and max(re) <= max_cached


def test_legacy_quirks_default_off():
    ref, _, _ = L.shared_inputs(_spec([{"id": "a", "t": 0.0, "prompt": 8, "output": 1}]))
    assert parse(ref).legacy_quirks == frozenset()


def test_legacy_toml_has_no_pp_keys(tmp_path):
    ref, lines, b_in = L.shared_inputs(_spec([{"id": "a", "t": 0.0, "prompt": 20, "output": 2}]))
    cfg = L.write_legacy_inputs(tmp_path, ref, lines, b_in).read_text()
    assert "pipeline" not in cfg and "multi_instance" not in cfg and "[roles" not in cfg
    assert 'hardware = "' in cfg and "spec =" not in cfg  # roofline: no AISim spec
    assert (tmp_path / "hw.toml").read_text().count("flops_fp8 = 1e30") == 1
