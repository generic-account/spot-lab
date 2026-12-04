import json
import os
import subprocess
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

from tools.planner.catalog import load_il_model, load_registry
from tools.validation.cp import mla_memory as mm

ROOT = Path(__file__).resolve().parents[2]
KIMI = mm.KIMI_K25


def _catalog():
    return tomllib.loads((ROOT / "catalog/models/kimi-k2.5.toml").read_text())


def test_kimi_constants_match_catalog():
    cat = _catalog()
    mla = cat["layers"][0]
    assert (cat["hidden_dim"], cat["max_seq_len"]) == (KIMI.hidden, KIMI.max_model_len)
    assert (mla["count"], mla["latent_dim"], mla["rope_dim"], mla["heads"]) == (
        KIMI.layers, KIMI.kv_lora_rank, KIMI.qk_rope_head_dim, KIMI.heads)
    routed = cat["weights"][0]
    per_expert = 3 * KIMI.hidden * KIMI.moe_inter
    assert routed["resident_params"] == KIMI.n_routed * per_expert * KIMI.moe_layers
    assert routed["routing"]["routed_experts"] == KIMI.n_routed


def test_int4_expert_bytes_include_group_scales():
    # 44,040,192 params x (0.5 B + 2 B / 32) = 24,772,608 B
    assert mm.expert_bytes(KIMI, KIMI.moe_inter, "int4_g32") == 24_772_608
    assert mm.linear_bytes(4096, 7168, "int4_g32") == 4096 * 7168 // 2 + 2 * 4096 * 224


def test_whole_model_bytes_match_checkpoint():
    # tp = ep = 1 stores everything once; the checkpoint is 595,148,192,736 B.
    total = mm.weight_bytes_per_rank(KIMI, 1, 1)["total"]
    assert abs(total / 595_148_192_736 - 1) < 1e-4


@pytest.mark.parametrize("ep", [1, 2, 8])
def test_routed_experts_per_rank_independent_of_ep_split(ep):
    w = mm.weight_bytes_per_rank(KIMI, 8, ep)
    assert w["routed_experts"] == 60 * 48 * 24_772_608 == 71_345_111_040


def test_tp8_ep8_weights_itemized():
    w = mm.weight_bytes_per_rank(KIMI, 8, 8)
    assert w["total"] == 77_124_904_416
    assert w["attention_replicated"] == 61 * 2 * 7168 * (1536 + 576)
    assert w["attention_tp"] == 61 * 2 * (1536 * 64 * 192 + 512 * 64 * 256 + 64 * 128 * 7168) // 8
    assert w["embed_and_lm_head"] == 2 * 2 * 163840 * 7168 // 8
    assert 76.0e9 < w["total"] - w["vision"] < 76.3e9
    sharded = mm.weight_bytes_per_rank(KIMI, 8, 8, vision_replicated=False)
    assert w["total"] - sharded["total"] == 2 * KIMI.vision_params * 7 // 8


def test_kv_bytes_per_token_per_rank():
    assert mm.kv_bytes_per_stored_token(KIMI) == 61 * 576 * 2 == 70_272
    assert [mm.kv_bytes_per_token_per_rank(KIMI, d) for d in (1, 2, 4, 8)] == [
        70_272, 35_136, 17_568, 8_784]
    # DeepSeek-V3 shares the latent; AIC's FP8-KV figure (coverage.json) is 35,136.
    assert mm.kv_bytes_per_stored_token(replace(mm.DEEPSEEK_V3, kv_elem_bytes=1)) == 35_136


@pytest.fixture
def kimi_il_model():
    entry = load_registry()["models"]["kimi-k2.5"]
    assert entry["precision"]["int4-experts"] == "checkpoint"
    return load_il_model(ROOT / entry["il_toml"])


@pytest.mark.parametrize(("dcp", "expected"), [(1, 70_272), (2, 35_136)])
def test_kimi_il_kv_bytes_match_memory_audit(kimi_il_model, dcp, expected):
    assert kimi_il_model.mla_kv_bytes_per_stored_token == mm.kv_bytes_per_stored_token(KIMI)
    assert kimi_il_model.mla_kv_bytes_per_token_per_rank(dcp) == (
        mm.kv_bytes_per_token_per_rank(KIMI, dcp)
    ) == expected


def test_kimi_il_kv_bytes_match_aisim(kimi_il_model):
    # Set AISIM_PYTHON to the AISim venv's interpreter and point
    # AICONFIGURATOR_SYSTEMS_PATH at the pinned offline systems tree.
    python = os.environ.get("AISIM_PYTHON")
    systems = os.environ.get("AICONFIGURATOR_SYSTEMS_PATH")
    if not (python and systems):
        pytest.skip("set AISIM_PYTHON and AICONFIGURATOR_SYSTEMS_PATH for the AISim cross-check")
    output = subprocess.check_output(
        [python, "-I", "-c", """
import json
import sys

from aisim.capacity import estimate_num_gpu_blocks

kv_bytes = []
for dcp in (1, 2):
    diagnostics = {}
    estimate_num_gpu_blocks(
        backend_name="vllm", backend_version="0.32.0", system="h200_sxm",
        model_path="moonshotai/Kimi-K2.5", tp_size=8, moe_tp_size=1, moe_ep_size=8,
        dcp_size=dcp, block_size=16, max_num_batched_tokens=8192,
        systems_path=sys.argv[1], diagnostics=diagnostics,
    )
    kv_bytes.append(diagnostics["kv_size_per_token_bytes"])
print(json.dumps(kv_bytes))
""", systems],
        env={**os.environ, "AISIM_DATA_OFFLINE": "1"},
        text=True,
        timeout=30,
    )
    assert json.loads(output) == [
        kimi_il_model.mla_kv_bytes_per_token_per_rank(dcp) for dcp in (1, 2)
    ]


def test_workspace_rows_and_dcp_buffers():
    assert mm.chunked_workspace_rows(KIMI, dcp=1, max_num_seqs=256, block_size=64) == 65536
    ws = mm.dcp_workspace_bytes(KIMI, tp=8, dcp=8, block_size=64, max_num_seqs=256,
                                max_dcp_tokens=8192, multicast=True)
    assert ws["chunked_prefill_workspace"] == (65536 + 8192) * 1152
    assert ws["direct_q_gather"] == 8192 * 64 * 1152
    assert ws["direct_kv_gather"] == 2 * 65536 * 1152
    off = mm.dcp_workspace_bytes(KIMI, tp=8, dcp=8, block_size=64, max_num_seqs=256,
                                 max_dcp_tokens=8192, multicast=False)
    assert off["direct_q_gather"] == off["direct_kv_gather"] == 0


def test_capacity_blocks_and_tokens():
    caps = mm.report()["capacity"]
    by = {c["dcp"]: c for c in caps}
    assert by[1]["block_bytes"] == 64 * 70_272
    for d, c in by.items():
        assert c["b_sched"] == 64 * d
        assert c["tokens_per_replica"] == c["kv_blocks"] * 64 * d
        assert c["kv_blocks"] * c["block_bytes"] <= c["free_kv_bytes"] < (c["kv_blocks"] + 1) * c["block_bytes"]
    # Per-rank blocks shrink only by the DCP buffers; replica tokens scale ~x dcp.
    assert by[1]["kv_blocks"] >= by[2]["kv_blocks"] >= by[4]["kv_blocks"] >= by[8]["kv_blocks"]
    assert by[8]["kv_blocks"] > 0.98 * by[1]["kv_blocks"]
    # DCP1 already holds a 262,144-token request on p5en (the baseline is feasible).
    assert by[1]["max_len_requests"] >= 1
    assert by[2]["max_len_requests"] >= 2 * by[1]["max_len_requests"]


def test_layout_validation():
    with pytest.raises(ValueError):
        mm.kv_capacity(KIMI, tp=8, ep=8, dcp=3)
    with pytest.raises(ValueError):
        mm.weight_bytes_per_rank(KIMI, 8, 3)
