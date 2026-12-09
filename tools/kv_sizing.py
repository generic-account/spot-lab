"""vLLM KV-cache sizing (docs/design/ttft-kv-sizing.md).

vLLM V1 sizes the KV pool once at startup (`Worker.determine_available_memory`,
vllm/v1/worker/gpu_worker.py; `memory_profiling`, vllm/utils/mem_utils.py):

    available_kv = ceil(total × gpu_memory_utilization)
                   − weights (as loaded)
                   − profile peak (dummy forward at max_num_batched_tokens + dummy sampler
                                   on max_num_seqs rows × vocab logits) − non-torch growth
                   − CUDA-graph estimate            (subtracted by default since v0.21.0)

`total` is `torch.cuda.mem_get_info()`'s total, not the marketing HBM size. The CUDA context
and NCCL communicators exist before the baseline snapshot, so they are not charged (they sit
in the 1 − utilization slack).

Two version regimes, because the defaults changed at v0.21.0 (util 0.90 → 0.92 together with
`VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1`) and the sampler's profile peak shrank:

- ``VLLM_PRE_0_21``: vLLM 0.10–0.20 (the era of most published benchmarks we compare against).
- ``VLLM_0_32``: the engine SpotLab models (default for the planner).

The non-KV profile reserve is ``base + sampler_bytes_per_logit × max_num_seqs × vocab``. Its
two constants per regime are fitted to vLLM startup logs (the measurement table in the design
doc; ``LOGGED`` below) and checked against the others in tools/tests/test_kv_sizing.py.

Weights: vLLM's "Model loading took X GiB" where logged (``LOADED_WEIGHT_GIB``), else the
IL model TOML's resident bytes per rank (tools/planner/catalog.ILModel, which counts MX/NV
block-scale bytes).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

GIB = 2**30

# torch.cuda.mem_get_info() total per GPU, GiB. H200 is logged ("total_gpu_memory=139.72GiB",
# vllm#10702); H100 80GB HBM3 is the commonly reported 79.19 GiB (nvidia-smi 81559 MiB less the
# driver reserve; not pinned to a log line, see the design doc). Other GPUs: nominal × the H200
# ratio (``device_total_gib``).
DEVICE_TOTAL_GIB = {
    "h100_sxm": 79.19, "h100": 79.19,
    "h200_sxm": 139.72, "h200": 139.72,
}
_NOMINAL_TO_TORCH = 139.72 / 141.0


def device_total_gib(gpu: str, nominal_gib: Optional[float] = None) -> float:
    """Usable device total (torch's view) of one GPU, GiB."""
    if gpu in DEVICE_TOTAL_GIB:
        return DEVICE_TOTAL_GIB[gpu]
    if nominal_gib is None:
        raise KeyError(f"no device total for GPU {gpu!r} and no nominal size")
    return float(nominal_gib) * _NOMINAL_TO_TORCH


@dataclass(frozen=True)
class VllmMemoryProfile:
    """Version-dependent defaults and fitted reserve constants."""
    name: str
    gpu_memory_utilization: float
    # Subtracted before the KV pool is allocated (0 before v0.21: graphs were captured after
    # KV allocation, inside the utilization slack).
    cudagraph_gib: float
    # Profile-peak reserve: base GiB + bytes per (max_num_seqs × vocab) logit of the sampler run.
    base_reserve_gib: float
    sampler_bytes_per_logit: float


# Fitted on vLLM 0.14.1 Llama-3.1-8B H100 TP1 (51.39 GiB KV) and vLLM 0.15.0 gpt-oss-120b
# TP1 141 GB (53.94 GiB KV); both max_num_seqs 1024 (the ≥70 GiB OpenAI-server default).
VLLM_PRE_0_21 = VllmMemoryProfile("vllm-0.10..0.20", 0.90, 0.0, 0.425, 36.5)
# util and CUDA-graph estimate from v0.32.0 source (cache.py default 0.92; envs.py
# VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS default 1); graph estimate and sampler constant
# from the one ≥0.21 log with a full breakdown (vLLM 0.23.1 gpt-oss-120b H100 TP2:
# "Estimated CUDA graph memory: 0.60 GiB", 37.06 GiB KV), base shared with the older regime.
VLLM_0_32 = VllmMemoryProfile("vllm-0.32", 0.92, 0.60, 0.425, 17.76)

PROFILES = {"vllm_0.32": VLLM_0_32, "vllm_pre_0.21": VLLM_PRE_0_21}

# "Model loading took X GiB" per rank, keyed (profile name, model, tp). gpt-oss-120b loads above
# its checkpoint on Hopper (MXFP4 triton-kernels layout) and the value moves between versions:
# TP1 65.97 GiB at v0.10.1, 64.38 at v0.14–0.16; TP2 34.38 at v0.10–0.11, 31.36 at v0.23.
LOADED_WEIGHT_GIB = {
    ("vllm-0.10..0.20", "gpt-oss-120b", 1): 64.38,  # vllm#33756, #33155 (v0.14–0.15)
    ("vllm-0.10..0.20", "gpt-oss-120b", 2): 34.3774,  # vllm#29095, EuroEval#1120 (v0.10–0.11)
    ("vllm-0.32", "gpt-oss-120b", 2): 31.36,  # vllm#46933 (v0.23.1)
}


def sampler_reserve_gib(prof: VllmMemoryProfile, max_num_seqs: int, vocab: int) -> float:
    return prof.sampler_bytes_per_logit * max_num_seqs * vocab / GIB


def available_kv_bytes(*, total_gib: float, weights_bytes: float, max_num_seqs: int, vocab: int,
                       prof: VllmMemoryProfile = VLLM_0_32,
                       gpu_memory_utilization: Optional[float] = None,
                       cudagraph_gib: Optional[float] = None) -> float:
    """Per-rank KV pool bytes vLLM allocates (may be ≤ 0: does not fit)."""
    util = prof.gpu_memory_utilization if gpu_memory_utilization is None else gpu_memory_utilization
    graph = prof.cudagraph_gib if cudagraph_gib is None else cudagraph_gib
    requested = math.ceil(total_gib * GIB * util)
    reserve = (prof.base_reserve_gib + graph) * GIB + sampler_reserve_gib(prof, max_num_seqs, vocab) * GIB
    return requested - weights_bytes - reserve


def weights_bytes_per_rank(model_key: Optional[str], tp: int, il_bytes_per_rank: float,
                           prof: VllmMemoryProfile = VLLM_0_32) -> float:
    """Loaded weight bytes per rank: the logged vLLM value of this regime when known, else the IL
    TOML bytes (resident parameters plus block-scale bytes, ``ILModel.load_bytes_per_rank``)."""
    g = LOADED_WEIGHT_GIB.get((prof.name, model_key, tp)) if model_key else None
    return g * GIB if g is not None else float(il_bytes_per_rank)


def kv_tokens(budget_bytes: float, bytes_per_token_full: float, window_bytes: float = 0.0) -> int:
    """Full-context tokens a pool of ``budget_bytes`` holds for one long sequence: the pool is
    shared by every layer group (vLLM hybrid allocator), sliding-window layers hold only their
    window (``window_bytes``), so capacity is counted in full-attention tokens, as SpotLab's KV
    manager counts blocks (src/kv_cache/manager.rs)."""
    if bytes_per_token_full <= 0:
        return 0
    return max(int((budget_bytes - window_bytes) // bytes_per_token_full), 0)
