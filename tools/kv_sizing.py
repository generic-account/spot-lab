"""vLLM KV-pool sizing (docs/design/ttft-kv-sizing.md). OPT-IN: the planner default is AISim's
estimate (`[timing].kv_sizing = "aisim"`); the bench harness applies a profile only to the
points that name one.

vLLM V1 sizes the KV pool once at startup (`Worker.determine_available_memory`,
vllm/v1/worker/gpu_worker.py; `memory_profiling`, vllm/utils/mem_utils.py):

    pool = ceil(total × gpu_memory_utilization)
           − (device memory consumed since the post-init snapshot: loaded weights, persistent
              buffers, lazily initialized communication workspaces)
           − (transient PyTorch peak of the profile run: a dummy forward at
              max_num_batched_tokens, then a dummy sampler over min(tokens, max_num_seqs) rows
              of full-vocabulary logits)
           − CUDA-graph estimate            (subtracted by default from v0.20.0)

`total` is torch's device total. The CUDA context and NCCL communicators exist before the
snapshot, so they come out of the 1 − utilization slack. vLLM then divides the pool into blocks
of `page × layers-per-group` bytes shared by every layer group (hybrid allocator): for a model
with sliding-window layers, one block id costs the full-attention group's bytes and sequences
additionally hold their window blocks. SpotLab's KV manager charges the same way
(src/kv_cache/manager.rs `blocks_for_context` = content + window/state blocks, used by
admission), so the pool here is converted to simulator blocks ONCE and nothing per-request is
subtracted.

What is source-derived and what is EMPIRICAL (fitted to startup logs; ``LOGS`` lists them):

- source: gpu_memory_utilization per version, whether the graph estimate is subtracted, the
  sampler row count min(max_num_batched_tokens, max_num_seqs), the pool/block arithmetic;
- empirical: ``base_reserve_gib`` (forward peak + post-snapshot non-torch growth, lumped; fitted
  at max_num_batched_tokens = 8192, TP ≤ 2), ``sampler_bytes_per_logit`` (the sampler warm-up
  peak per logit; V1 runner, top-k/top-p warm-up), ``cudagraph_gib`` (one model's estimate),
  logged loaded weights (``LOADED_WEIGHT_GIB``), and the H100 device total.

The reserve terms are exposed as sensitivity knobs (``Overrides``). A profile applies only to
supported tuples (``Profile.unsupported``); elsewhere callers fall back, with the reason.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

GIB = 2**30

# torch.cuda.mem_get_info() total per GPU, GiB. H200: "total_gpu_memory=139.72GiB" (vllm#10702).
# H100 80GB HBM3: 79.19 GiB is the commonly reported figure (nvidia-smi 81,559 MiB less the driver
# reserve); EMPIRICAL, not tied to a log line. GPUs absent here are unsupported.
DEVICE_TOTAL_GIB = {"h100_sxm": 79.19, "h200_sxm": 139.72}


@dataclass(frozen=True)
class Profile:
    """One vLLM version regime."""
    name: str
    versions: str
    gpu_memory_utilization: float  # source (vllm/config/cache.py)
    cudagraph_gib: float  # 0 = graphs captured after the KV pool (inside the slack)
    base_reserve_gib: float  # EMPIRICAL
    sampler_bytes_per_logit: float  # EMPIRICAL
    runner: str  # model runner the sampler constant was measured with
    max_batched_tokens_fitted: int = 8192
    max_tp: int = 8

    def unsupported(self, gpu: str, tp: int, max_num_batched_tokens: int) -> Optional[str]:
        """Why this profile does not apply to a tuple (None = it does)."""
        if gpu not in DEVICE_TOTAL_GIB:
            return f"no_device_total:{gpu}"
        if max_num_batched_tokens > self.max_batched_tokens_fitted:
            return f"max_num_batched_tokens>{self.max_batched_tokens_fitted}"
        if tp > self.max_tp:
            return f"tp>{self.max_tp}"
        return None


# vLLM 0.10–0.19 (util 0.90; CUDA graphs captured after the pool). base and sampler constant
# fitted to LOGS "llama8b-h100-tp1-v0.14" and "gptoss-tp1-v0.15".
VLLM_LE_0_19 = Profile("vllm_le_0.19", "0.10-0.19", 0.90, 0.0, 0.425, 36.5, "v1")
# vLLM 0.32 (util 0.92 and graph subtraction from source, as from v0.20.0). The sampler constant
# and graph term come from ONE v0.23 log ("gptoss-h100-tp2-v0.23": V1 runner, TP2, CPU-offload
# connector), with base carried over: no independent 0.32 validation.
VLLM_0_32 = Profile("vllm_0.32", "0.20-0.32", 0.92, 0.60, 0.425, 17.76, "v1")

PROFILES: Dict[str, Profile] = {p.name: p for p in (VLLM_LE_0_19, VLLM_0_32)}
NAMES = ("aisim",) + tuple(PROFILES)


def check_name(name: str) -> str:
    if name not in NAMES:
        raise ValueError(f"kv_sizing {name!r}: one of {list(NAMES)}")
    return name


@dataclass(frozen=True)
class Overrides:
    """Sensitivity knobs (`[timing]` kv_extra_reserve_gib, kv_cudagraph_gib,
    kv_sampler_bytes_per_logit); None keeps the profile's value."""
    extra_reserve_gib: float = 0.0
    cudagraph_gib: Optional[float] = None
    sampler_bytes_per_logit: Optional[float] = None

    @classmethod
    def from_timing(cls, tm: dict) -> "Overrides":
        """Raises ValueError unless each knob given is a finite, non-negative number."""
        def opt(k):
            v = tm.get(k)
            if v is None:
                return None
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise ValueError(f"{k} = {v!r}: a finite number >= 0")
            return float(v)
        extra = opt("kv_extra_reserve_gib")
        return cls(0.0 if extra is None else extra, opt("kv_cudagraph_gib"), opt("kv_sampler_bytes_per_logit"))


# "Model loading took X GiB" per rank, keyed (profile, model label, gpu, tp, ep). Logs on Hopper
# (SM90, same MXFP4 triton-kernels loader) cover both h100_sxm and h200_sxm; EP 1 only.
_HOPPER = ("h100_sxm", "h200_sxm")
LOADED_WEIGHT_GIB: Dict[Tuple[str, str, str, int, int], float] = {}
for _gpu in _HOPPER:
    LOADED_WEIGHT_GIB[("vllm_le_0.19", "gpt-oss-120b", _gpu, 1, 1)] = 64.38  # vllm#33756, #33155 (v0.14-0.15)
    LOADED_WEIGHT_GIB[("vllm_le_0.19", "gpt-oss-120b", _gpu, 2, 1)] = 34.3774  # vllm#29095, EuroEval#1120
    LOADED_WEIGHT_GIB[("vllm_0.32", "gpt-oss-120b", _gpu, 2, 1)] = 31.36  # vllm#46933 (v0.23.1)


@dataclass(frozen=True)
class Weights:
    bytes_per_rank: float
    source: str  # "logged" | "il_toml" | "aisim_coverage" | caller's label


def resolve_weights(prof: Profile, label: Optional[str], gpu: str, tp: int, ep: int,
                    fallback: Weights) -> Weights:
    """Logged vLLM load for exactly this (profile, label, gpu, tp, ep), else ``fallback``."""
    g = LOADED_WEIGHT_GIB.get((prof.name, label, gpu, tp, ep)) if label else None
    return Weights(g * GIB, "logged") if g is not None else fallback


@dataclass(frozen=True)
class Pool:
    """A sized KV pool (per rank) and its breakdown, for derived/plan metadata."""
    profile: str
    budget_bytes: float
    blocks: int  # simulator blocks of `block_size` tokens
    block_size: int
    bytes_per_block: float
    weights: Weights
    reserve_gib: Dict[str, float] = field(default_factory=dict)
    sampler_rows: int = 0

    @property
    def tokens(self) -> int:
        return self.blocks * self.block_size

    def meta(self) -> dict:
        return {"kv_sizing": self.profile, "kv_budget_gib_per_rank": round(self.budget_bytes / GIB, 3),
                "kv_weights_gib_per_rank": round(self.weights.bytes_per_rank / GIB, 3),
                "kv_weights_source": self.weights.source, "kv_sampler_rows": self.sampler_rows,
                **{f"kv_reserve_{k}_gib": round(v, 3) for k, v in self.reserve_gib.items()}}


def size_pool(prof: Profile, *, total_gib: float, weights: Weights, max_num_seqs: int,
              max_num_batched_tokens: int, vocab: int, full_bytes_per_token: float, block_size: int,
              overrides: Overrides = Overrides()) -> Pool:
    """Per-rank KV pool in simulator blocks: physical bytes, rounded down once.

    ``full_bytes_per_token`` is the per-rank bytes of one token in the layers that grow with
    context (the full-attention group); sliding windows and per-sequence state are charged per
    request by the simulator, not here."""
    rows = min(int(max_num_seqs), int(max_num_batched_tokens))
    c = prof.sampler_bytes_per_logit if overrides.sampler_bytes_per_logit is None else overrides.sampler_bytes_per_logit
    graph = prof.cudagraph_gib if overrides.cudagraph_gib is None else overrides.cudagraph_gib
    reserve = {"base": prof.base_reserve_gib, "sampler": c * rows * vocab / GIB, "cudagraph": graph,
               "extra": overrides.extra_reserve_gib}
    requested = math.ceil(total_gib * GIB * prof.gpu_memory_utilization)
    budget = requested - weights.bytes_per_rank - sum(reserve.values()) * GIB
    bpb = full_bytes_per_token * block_size
    blocks = int(budget // bpb) if budget > 0 and bpb > 0 else 0
    return Pool(prof.name, budget, blocks, block_size, bpb, weights, reserve, rows)
