"""tools/kv_sizing.py against vLLM startup logs ("Available KV cache memory: X GiB").

Each case is one logged vLLM start (docs/design/ttft-kv-sizing.md, measurement table). ``fit``
marks the logs the reserve constants were fitted on (agreement there is by construction); the
others are independent checks. Tolerance 3% of the logged KV bytes.
"""

from pathlib import Path

import pytest

from tools import kv_sizing as K
from tools.planner.catalog import load_il_model

ROOT = Path(__file__).resolve().parents[2]
GIB = K.GIB
LLAMA8 = ROOT / "catalog/models/llama-3.1-8b-instruct.toml"
LLAMA70 = ROOT / "spotlab/configs/models/llama-3.1-70b.toml"
GPTOSS = ROOT / "catalog/models/gpt-oss-120b.toml"
V_LLAMA, V_GPTOSS = 128256, 201088

# (id, profile, total GiB, model TOML, model key, tp, logged weights GiB or None, util, max_num_seqs,
#  vocab, logged KV GiB, fit?)
CASES = [
    # vllm#42510 / #42593 (v0.14.1), H100 80GB HBM3, default util 0.9, max_num_seqs 1024.
    ("llama8b-h100-tp1-v0.14", K.VLLM_PRE_0_21, 79.19, LLAMA8, None, 1, None, 0.90, 1024, V_LLAMA, 51.39, True),
    # vllm#24230 (v0.10.1.1), H100 PCIe 80GB: same pool as the SXM part.
    ("llama8b-h100pcie-tp1-v0.10", K.VLLM_PRE_0_21, 79.19, LLAMA8, None, 1, None, 0.90, 1024, V_LLAMA, 51.37, False),
    # vllm#33756 (v0.15.0), gpt-oss-120b TP1 on a 141 GB part (H200 inferred), default util 0.9.
    ("gptoss-h200-tp1-v0.15", K.VLLM_PRE_0_21, 139.72, GPTOSS, "gpt-oss-120b", 1, None, 0.90, 1024, V_GPTOSS,
     53.94, True),
    # vllm#29095 (v0.11.0), H200 NVL TP2, util 0.92, --max-num-seqs 128.
    ("gptoss-h200nvl-tp2-v0.11", K.VLLM_PRE_0_21, 139.72, GPTOSS, "gpt-oss-120b", 2, None, 0.92, 128, V_GPTOSS,
     93.39, False),
    # vllm#19668 (v0.9.1), A100 80GB PCIe TP4, defaults (A100: max_num_seqs 256). Llama-3.3-70B has
    # the Llama-3.1-70B geometry. A100 total 79.15 GiB (assumed, as H100).
    ("llama70b-a100-tp4-v0.9", K.VLLM_PRE_0_21, 79.15, LLAMA70, None, 4, None, 0.90, 256, V_LLAMA, 37.57, False),
    # vllm#46933 (v0.23.1), H100 80GB HBM3 TP2, defaults (0.92, CUDA-graph estimate 0.60 GiB).
    ("gptoss-h100-tp2-v0.23", K.VLLM_0_32, 79.19, GPTOSS, "gpt-oss-120b", 2, None, 0.92, 1024, V_GPTOSS, 37.06,
     True),
]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_available_kv_matches_vllm_log(case):
    _id, prof, total, toml, key, tp, _w, util, seqs, vocab, logged, _fit = case
    m = load_il_model(toml)
    w = K.weights_bytes_per_rank(key, tp, m.load_bytes_per_rank(tp), prof)
    kv = K.available_kv_bytes(total_gib=total, weights_bytes=w, max_num_seqs=seqs, vocab=vocab, prof=prof,
                              gpu_memory_utilization=util)
    assert kv / GIB == pytest.approx(logged, rel=0.03)


def test_il_weights_match_logged_loads():
    """IL TOML load bytes vs "Model loading took" (dense BF16: within 1%)."""
    assert load_il_model(LLAMA8).load_bytes_per_rank(1) / GIB == pytest.approx(14.9889, rel=0.01)  # vllm#24230
    assert load_il_model(LLAMA70).load_bytes_per_rank(4) / GIB == pytest.approx(32.8894, rel=0.01)  # vllm#19668
    # gpt-oss: checkpoint bytes (65.25e9) incl. MXFP4 scales; vLLM loads ~6% more (logged table).
    assert load_il_model(GPTOSS).load_bytes_per_rank(1) == pytest.approx(65_248_815_744, rel=0.01)


def test_device_totals():
    assert K.device_total_gib("h200_sxm") == 139.72  # vllm#10702 total_gpu_memory
    assert K.device_total_gib("l40s", 48) == pytest.approx(48 * 139.72 / 141)
    with pytest.raises(KeyError):
        K.device_total_gib("unknown")


def test_kv_tokens_hybrid_counts_full_layers_only():
    m = load_il_model(GPTOSS)
    full = m.kv_bytes(1001) - m.kv_bytes(1000)  # per-token bytes beyond the window: 18 full layers
    assert full == 18 * 2 * 8 * 64 * 2
    win = m.kv_bytes(10**6) - 10**6 * full
    assert K.kv_tokens(1e9 + win, full, win) == int(1e9 // full)


def test_planner_sizes_kv_by_vllm_formula():
    """feasibility._vllm_kv_tokens: gpt-oss-120b H200 TP1 under the pre-0.21 profile gives the
    logged 53.94 GiB pool in full-attention tokens (36 KiB/token, windows held per sequence)."""
    from types import SimpleNamespace as NS

    from tools.planner import feasibility as F
    from tools.planner.catalog import load_registry

    reg = load_registry(ROOT / "tools/planner/registry.toml")
    rc, t, m = NS(tp=1, ep=1), NS(gpu="h200_sxm", hbm_gib_per_gpu=141), load_il_model(GPTOSS)
    ctx = NS(timing={"kv_sizing": "vllm_pre_0.21", "backend_version": "0.32.0"},
             model_entry=reg["models"]["gpt-oss-120b"], registry=reg)
    tok = F._vllm_kv_tokens(rc, ctx, t, m, "gpt-oss-120b")
    assert tok * 18 * 2 * 8 * 64 * 2 / GIB == pytest.approx(53.94, rel=0.01)
    ctx.timing["kv_sizing"] = "aisim"
    assert F._vllm_kv_tokens(rc, ctx, t, m, "gpt-oss-120b") is None
    ctx.timing["kv_sizing"] = "bogus"
    with pytest.raises(ValueError):
        F._vllm_kv_tokens(rc, ctx, t, m, "gpt-oss-120b")
