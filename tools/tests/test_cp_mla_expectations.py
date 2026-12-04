"""Check the S1-T1 fixture without importing vLLM or AISim."""
from pathlib import Path
import tomllib

import pytest


FIXTURE = Path(__file__).resolve().parents[1] / "validation/cp/mla_expectations.toml"
with FIXTURE.open("rb") as stream:
    EXPECTATIONS = tomllib.load(stream)


def _region(row, threshold):
    query, computed, prompt = row
    if not computed:
        return 3
    if query > threshold:
        return 2
    return int(computed < prompt)


@pytest.mark.parametrize("width", ["1", "2"])
@pytest.mark.parametrize("case", EXPECTATIONS["row_cases"], ids=lambda case: case["id"])
def test_partition(width, case):
    rules = EXPECTATIONS["partition"]
    threshold = rules["threshold_by_dcp"][width]
    assert threshold == 512
    assert rules["require_uniform"] is False
    assert rules["treat_short_extends_as_decodes"] is True

    rows = EXPECTATIONS["rows"]
    incoming = case["input"]
    regions = [_region(rows[name], threshold) for name in incoming]
    misplaced = [
        index
        for index, (actual, target) in enumerate(zip(regions, sorted(regions)))
        if actual != target
    ]
    reordered = incoming.copy()
    for dest, source in zip(misplaced, sorted(misplaced, key=regions.__getitem__)):
        reordered[dest] = incoming[source]
    assert reordered == case["reordered"]

    lengths = [rows[name][0] for name in reordered]
    boundary = next((i for i, length in enumerate(lengths) if length > threshold), len(lengths))
    assert (boundary, sum(lengths[:boundary])) == (case["mqa_rows"], case["mqa_tokens"])


def test_m4_cases_preserve_input_order_and_differ_in_split():
    cases = {case["id"]: case for case in EXPECTATIONS["row_cases"]}
    short_first = cases["m4_cold_short_first"]
    long_first = cases["m4_cold_long_first"]
    assert short_first["input"] == ["decode", "cold64", "cold1024"]
    assert long_first["input"] == ["decode", "cold1024", "cold64"]
    assert short_first["reordered"] == short_first["input"]
    assert long_first["reordered"] == long_first["input"]
    assert (short_first["mqa_rows"], long_first["mqa_rows"]) == (2, 1)


def test_decode_ops_and_stripes():
    decode = EXPECTATIONS["decode"]
    ops = {op["name"]: op for op in decode["ops"]}
    assert list(ops) == [
        "q_absorb", "q_all_gather", "flash_attn_varlen_func", "lse_all_gather",
        "lse_correct", "out_reduce_scatter", "v_up_proj",
    ]
    assert [name for name, op in ops.items() if op["dcp_only"]] == [
        "q_all_gather", "lse_all_gather", "lse_correct", "out_reduce_scatter",
    ]
    assert ops["q_all_gather"]["shape"] == ["N", "h*d", str(decode["query_dim"])]
    assert ops["out_reduce_scatter"]["shape"] == ops["lse_correct"]["shape"]
    assert ops["out_reduce_scatter"]["shape"] == ["N", "h*d", str(decode["value_dim"])]
    assert ops["out_reduce_scatter"]["vllm_dtype"] == EXPECTATIONS["backend"]["kv_dtype"]
    assert ops["out_reduce_scatter"]["aisim_dtype"] == "half"
    lse = ops["lse_all_gather"]
    assert lse["shape"] == ["d", "N", "h*d"]
    assert (lse["vllm_dtype"], lse["aisim_dtype"], lse["aisim_elements_per_value"]) == (
        "float32", "half", 2,
    )

    for stripe in decode["stripes"]:
        total = stripe["past"] + stripe["q"]
        for width, local in stripe["local_by_dcp"].items():
            width = int(width)
            assert local == [(total + width - 1 - rank) // width for rank in range(width)]


def test_module_inputs():
    context = EXPECTATIONS["context_module"]
    generation = EXPECTATIONS["generation_module"]
    assert context["lookup_heads"] == "h"
    assert context["lookup_length"] == "isl+prefix"
    assert context["prefix_correction"] and not context["prefix_axis"]
    assert generation["kernel_source"] == EXPECTATIONS["backend"]["decode"]
    assert generation["kv_cache_dtype"] == EXPECTATIONS["backend"]["kv_dtype"]
    assert generation["length_columns"] == ["isl", "step"]
    assert generation["smallest_seq_len"] == 2


@pytest.mark.parametrize("width", ["1", "2"])
@pytest.mark.parametrize("case", EXPECTATIONS["chunks"]["cases"], ids=lambda case: str(case["prefix"]))
def test_single_row_context_chunks(width, case):
    chunks = EXPECTATIONS["chunks"]
    workspace = chunks["workspace_rows"]
    budget = chunks["local_budget_by_dcp"][width]
    assert budget * int(width) == workspace == 65536

    count, tail = divmod(case["prefix"], workspace)
    logical = [workspace] * count + ([tail] if tail else [])
    assert case["logical_chunk_tokens"] == logical
    local = [(length + int(width) - 1) // int(width) for length in logical]
    assert max(local) <= budget
    assert case["local_rows_by_dcp"][width] == local
    assert case["kv_gathers_by_dcp"][width] == (len(logical) if int(width) > 1 else 0)


def test_expectations_have_source_lines():
    for section in ("backend", "partition", "decode", "context_module", "generation_module", "chunks"):
        assert EXPECTATIONS[section]["source"]
    for item in (*EXPECTATIONS["decode"]["ops"], *EXPECTATIONS["deviations"]):
        assert item["source"]
    assert len({item["id"] for item in EXPECTATIONS["deviations"]}) == len(EXPECTATIONS["deviations"])


def test_deviations_document_varlen_short_extends_and_prefix_axis():
    deviations = {entry["id"]: entry for entry in EXPECTATIONS["deviations"]}
    varlen = deviations["varlen_mqa_short_extend"]
    assert "flash_attn_varlen_func" in varlen["vllm"] and "q > 1" in varlen["vllm"]
    assert "q = 1 only" in varlen["aisim"]
    assert "prefix_axis = false" in deviations["mla_context_gather_aggregate"]["aisim"]
