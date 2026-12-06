"""Candidate space for the SpotLab step-0 coverage report (arch.md §4.2 P3, §12.5).

Everything here is data: edit the lists to change the sweep. `coverage.py` reads it.
"""

from __future__ import annotations

# Backend versions that exist in the pinned AIC systems data (aiconfigurator 6cd6f968)
# for all four target GPUs. AISim's FPE support matrix lists these versions too.
BACKENDS = {
    "vllm": "0.24.0",
    "sglang": "0.5.14",
    "trtllm": "1.3.0rc20",
}

# AISim scheduler block sizes used in the compiled key. Every value divides both
# Mooncake's 512-token and AgentX's 64-token hash blocks (re-blocking is exact).
KV_BLOCK_SIZE = {"vllm": 16, "sglang": 16, "trtllm": 32}

TPS = [1, 2, 4, 8]

# GPU -> AWS instance shapes (GPUs per instance). Source: data/raw/awsdocs/ac.txt
# (AWS "Accelerated computing" instance spec page, captured in the main checkout).
GPUS = {
    "h100_sxm": {
        "hbm_gib": 80,
        "fabric": "NVLink (900 GB/s per GPU)",
        "aws": {"p5.4xlarge": 1, "p5.48xlarge": 8},
    },
    "h200_sxm": {
        "hbm_gib": 141,
        "fabric": "NVLink (900 GB/s per GPU)",
        "aws": {"p5e.48xlarge": 8, "p5en.48xlarge": 8},
    },
    "l40s": {
        "hbm_gib": 44,  # AWS lists 44 GiB usable; AIC system YAML uses 48.3 GB
        "fabric": "PCIe Gen4 (no NVLink)",
        "aws": {
            "g6e.xlarge": 1, "g6e.2xlarge": 1, "g6e.4xlarge": 1, "g6e.8xlarge": 1,
            "g6e.16xlarge": 1, "g6e.12xlarge": 4, "g6e.24xlarge": 4, "g6e.48xlarge": 8,
        },
    },
    "rtx_pro_6000_server": {
        "hbm_gib": 96,
        "fabric": "PCIe Gen5 (no NVLink)",
        "aws": {
            "g7e.2xlarge": 1, "g7e.4xlarge": 1, "g7e.8xlarge": 1,
            "g7e.12xlarge": 2, "g7e.24xlarge": 4, "g7e.48xlarge": 8,
        },
    },
}

# (label, hf_id, family, extra compile kwargs). Quantization is inferred by AISim from
# the HF config unless `gemm_quant_mode` / `moe_quant_mode` is given.
MODELS = [
    # dense
    ("llama3.1-8b", "meta-llama/Meta-Llama-3.1-8B", "dense", {}),
    ("llama3.1-70b", "meta-llama/Meta-Llama-3.1-70B", "dense", {}),
    ("llama3.1-70b-fp8", "nvidia/Llama-3.1-70B-Instruct-FP8", "dense", {}),  # ModelOpt fp8_static: GEMMs 'estimated'
    # Same model priced with dynamic/per-token FP8 GEMMs (measured tables exist for this mode)
    ("llama3.1-70b-fp8dyn", "meta-llama/Meta-Llama-3.1-70B", "dense", {"gemm_quant_mode": "fp8"}),
    ("llama3.1-8b-fp8dyn", "meta-llama/Meta-Llama-3.1-8B", "dense", {"gemm_quant_mode": "fp8"}),
    ("qwen3-32b", "Qwen/Qwen3-32B", "dense", {}),
    ("qwen3-32b-fp8", "Qwen/Qwen3-32B-FP8", "dense", {}),
    # long-context dense (262k native)
    ("qwen3.5-27b", "Qwen/Qwen3.5-27B", "dense-hybrid", {}),  # 3:1 Gated-DeltaNet : full attention
    ("qwen3-vl-32b", "Qwen/Qwen3-VL-32B-Instruct", "dense", {}),  # text path; full attention, 256k
    # large dense (§8.8)
    ("llama3.1-405b", "meta-llama/Meta-Llama-3.1-405B", "dense", {}),
    ("llama3.1-405b-fp8", "meta-llama/Meta-Llama-3.1-405B", "dense", {"gemm_quant_mode": "fp8"}),
    # MoE
    ("qwen3-30b-a3b", "Qwen/Qwen3-30B-A3B", "moe", {}),
    ("qwen3-30b-a3b-fp8", "Qwen/Qwen3-30B-A3B-FP8", "moe", {}),
    ("qwen3-235b-a22b-fp8", "Qwen/Qwen3-235B-A22B-FP8", "moe", {}),
    ("qwen3.5-35b-a3b", "Qwen/Qwen3.5-35B-A3B", "moe-hybrid", {}),
    ("qwen3.5-122b-a10b", "Qwen/Qwen3.5-122B-A10B", "moe-hybrid", {}),
    ("qwen3.5-397b-a17b", "Qwen/Qwen3.5-397B-A17B", "moe-hybrid", {}),
    ("gpt-oss-20b", "openai/gpt-oss-20b", "moe", {}),
    ("gpt-oss-120b", "openai/gpt-oss-120b", "moe", {}),
    ("deepseek-v3", "deepseek-ai/DeepSeek-V3", "moe-mla", {}),
    ("deepseek-v4-flash-fp8", "sgl-project/DeepSeek-V4-Flash-FP8", "moe-sparse", {}),
    ("kimi-k2.5", "moonshotai/Kimi-K2.5", "moe-mla", {}),
    ("minimax-m2.7", "MiniMaxAI/MiniMax-M2.7", "moe", {}),
    ("glm-5.2-fp8", "zai-org/GLM-5.2-FP8", "moe-mla", {}),
]

# Extra keys outside the regular sweep: §8.8 Llama-3.1-405B BF16 on 2 instances,
# SGLang PP2 disaggregated prefill (the only PP that AISim replay accepts).
EXTRA = [
    dict(label="llama3.1-405b", gpu=g, backend="sglang", tp=8, ep=1, pp=2, worker_types=["prefill"])
    for g in ("h100_sxm", "h200_sxm")
]

# Legacy (whole-model, PP1) keys of PP-stage checkpoints: the single-node baseline of a PP
# shape (docs/design/pp-big-models.md). Labels from PP_STAGE_MODELS; kept apart from EXTRA so the
# legacy sweep's candidate data (and its golden) is unchanged. Qwen3-235B-A22B BF16 on one
# p5.48xlarge, TP8 at EP1 / EP8: 4 KV heads over TP8, which vLLM replicates (two ranks per head);
# AISim's memory model holds one head per rank.
PP1_BASELINE = [
    dict(label="qwen3-235b-a22b", gpu="h100_sxm", backend="vllm", tp=8, ep=ep, pp=1,
         worker_types=["aggregated", "prefill", "decode"])
    for ep in (1, 8)
]

# Representative points (tokens). Prefill points use batch 1; decode points use
# run_static's generation phase at the given batch and context.
PREFILL_ISL = [2048, 16384, 65536, 131072, 262144]
DECODE_POINTS = [(1, 2048), (1, 131072), (32, 8192), (128, 2048), (64, 32768)]
MIXED_POINT = dict(ctx_tokens=2048, gen_tokens=32, isl=8192, osl=256)

# AgentX: main-turn median input (arch.md §12.1)
AGENTX_MAIN_TURN_MEDIAN = 254_080

# ----------------------------------------------------------------------------- PP stages
# PP-stage coverage (tools/coverage/pp_coverage.py; docs/design/pp.md §3.2, §7 "Feasibility"):
# AISim PP1 compute specs at a stage-local TP/EP whose whole model does not fit one instance.
# Kept apart from MODELS / EXTRA so the legacy sweep, its keys and coverage.json are unchanged.
# Labels reuse MODELS where the checkpoint is the same; PP_STAGE_MODELS adds checkpoints that
# only PP needs.
PP_STAGE_MODELS = [
    ("qwen3-235b-a22b", "Qwen/Qwen3-235B-A22B", "moe", {}),  # BF16 checkpoint
]

# (label, gpu, backend, tp, ep, purpose). ep = 1 for dense models.
PP_STAGE = [
    # Needed first: Llama-3.1-70B BF16 on 1-GPU L40S (g6e.2xlarge-class), PP >= 4. (L40S TP4
    # already has a usable legacy tuple: coverage.json, probe digest f182430c0ce2e09b.)
    ("llama3.1-70b", "l40s", "vllm", 1, 1, "pp_stage"),
    # pp.md §8 item 6 (community A100 point): Qwen3-32B PP2 (stage TP1) vs TP2. AISim's pinned
    # A100 tables are vLLM 0.14.0 only, so these carry backend_version 0.14.0.
    ("qwen3-32b", "a100_sxm", "vllm", 1, 1, "sanity_a100"),
    ("qwen3-32b", "a100_sxm", "vllm", 2, 1, "sanity_a100"),
    # Other large models on 1-GPU / 4-GPU instances (feasibility survey).
    ("llama3.1-70b-fp8dyn", "l40s", "vllm", 1, 1, "survey"),  # FP8 sensitivity, reported apart
    ("llama3.1-70b-fp8", "l40s", "vllm", 1, 1, "survey"),  # registry variant fp8 (ModelOpt static), apart
    ("llama3.1-405b", "l40s", "vllm", 1, 1, "survey"),
    ("llama3.1-405b", "l40s", "vllm", 4, 1, "survey"),
    ("llama3.1-405b", "rtx_pro_6000_server", "vllm", 1, 1, "survey"),
    ("llama3.1-405b", "h100_sxm", "vllm", 1, 1, "survey"),
    ("qwen3-235b-a22b", "l40s", "vllm", 1, 1, "survey"),
    ("qwen3-235b-a22b", "rtx_pro_6000_server", "vllm", 1, 1, "survey"),
    ("qwen3-235b-a22b", "h100_sxm", "vllm", 1, 1, "survey"),
    ("qwen3-235b-a22b-fp8", "l40s", "vllm", 1, 1, "survey"),
    ("qwen3-235b-a22b-fp8", "l40s", "vllm", 4, 1, "survey"),
    ("qwen3-235b-a22b-fp8", "l40s", "vllm", 4, 4, "survey"),
    ("qwen3.5-397b-a17b", "l40s", "vllm", 1, 1, "survey"),
    ("deepseek-v4-flash-fp8", "rtx_pro_6000_server", "vllm", 1, 1, "survey"),
    # Multi-GPU PP shapes, one 8-GPU stage per instance at TP = 8 (docs/design/pp-big-models.md):
    # Llama-3.1-405B BF16 on p5 / g6e.48xlarge / g7e.48xlarge, its FP8-dynamic sensitivity on
    # g6e.48xlarge (p5 TP8 FP8 has a usable legacy tuple), and Qwen3-235B-A22B BF16 with
    # stage-local EP = TP = 8 (pp.md §4) and EP disabled (EP = 1) on p5 / g6e.48xlarge.
    ("llama3.1-405b", "h100_sxm", "vllm", 8, 1, "pp_big"),
    ("llama3.1-405b", "l40s", "vllm", 8, 1, "pp_big"),
    ("llama3.1-405b", "rtx_pro_6000_server", "vllm", 8, 1, "pp_big"),
    ("llama3.1-405b-fp8", "l40s", "vllm", 8, 1, "pp_big"),
    ("qwen3-235b-a22b", "h100_sxm", "vllm", 8, 8, "pp_big"),
    ("qwen3-235b-a22b", "h100_sxm", "vllm", 8, 1, "pp_big"),
    ("qwen3-235b-a22b", "l40s", "vllm", 8, 8, "pp_big"),
    ("qwen3-235b-a22b", "l40s", "vllm", 8, 1, "pp_big"),
]
