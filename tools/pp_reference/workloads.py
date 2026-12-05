"""Workload generators for the §8.3 gate cases (pp.md §8.3 item 3, bullets).

    python -m tools.pp_reference.workloads --out DIR [--scale 1.0] [--seed 0] [--Q-plus-one]

writes one JSON spec per case. Every case shares one illustrative timing/link
setup (`base()`): a Llama-70B-class PP4 replica with an affine full-traversal
T(b) (weight-read floor + per-token + attention context term), the g6e.2xlarge
burst link (2.5 GB/s, ENA 100 us), two BF16 intermediate tensors of width 8192 and
FULL_AND_PIECEWISE dispatch with vLLM's default capture sizes. The numbers are
shared assumptions for an implementation-consistency gate, not calibrated timing.

Cases: staggered, bursty, mixed_chunks, sparse, saturated, link_bound
(x > P*tau), closed_loop, long_prompt (isolated prompts >= 262,144 tokens).
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

# vLLM default cudagraph capture sizes for max_cudagraph_capture_size = 512
CAPTURE_SIZES = [1, 2, 4] + list(range(8, 256, 8)) + list(range(256, 513, 16))


def base(P: int = 4, Q: int | None = None) -> dict:
    return {
        "case": "base",
        "pipeline": {"P": P, "Q": P if Q is None else Q},
        "budgets": {"max_num_batched_tokens": 2048, "max_num_scheduled_tokens": None,
                    "long_prefill_token_threshold": 0, "max_num_seqs": 256},
        # ~52k tokens of KV at 16-token blocks (pp.md §4 BF16 PP4 x g6e.2xl row)
        "kv": {"num_blocks": 3250, "block_size": 16, "prefix_caching": True},
        "stage_time": {"kind": "affine", "base": 0.16, "per_token": 8e-4,
                       "per_context_token": 1.5e-8, "per_seq": 0.0},
        "network": {"hop_latency_s": 100e-6, "link_rate_Bps": 2.5e9, "tensors": 2,
                    "hidden": 8192, "dtype_bytes": 2,
                    "cudagraph": {"mode": "full_and_piecewise", "capture_sizes": CAPTURE_SIZES}},
        "engine": {"loop": "spec"},
        "arrivals": [],
    }


def _req(i, t, prompt, output, prefix=None, **kw):
    a = {"id": f"r{i}", "t": round(t, 6), "prompt": int(prompt), "output": int(output)}
    if prefix:
        a["prefix"] = prefix
    a.update(kw)
    return a


def _n(k: int, scale: float) -> int:
    return max(2, int(round(k * scale)))


def staggered(scale=1.0, seed=0, **kw):
    rng = random.Random(seed)
    d = base(**kw)
    d["case"] = "staggered"
    t = 0.0
    for i in range(_n(120, scale)):
        t += rng.expovariate(1 / 1.5)
        d["arrivals"].append(_req(i, t, rng.randint(128, 3072), rng.randint(16, 192)))
    return d


def bursty(scale=1.0, seed=0, **kw):
    rng = random.Random(seed)
    d = base(**kw)
    d["case"] = "bursty"
    i = 0
    for burst in range(_n(8, scale)):
        t0 = burst * 40.0
        for _ in range(16):
            d["arrivals"].append(_req(i, t0 + rng.uniform(0, 0.05), rng.randint(256, 2048),
                                      rng.randint(32, 128),
                                      prefix={"id": "sys", "len": 256}))
            i += 1
    return d


def mixed_chunks(scale=1.0, seed=0, **kw):
    rng = random.Random(seed)
    d = base(**kw)
    d["case"] = "mixed_chunks"
    d["budgets"]["long_prefill_token_threshold"] = 512
    t = 0.0
    for i in range(_n(80, scale)):
        t += rng.expovariate(1 / 2.0)
        prompt = rng.choice([rng.randint(16, 200), rng.randint(500, 1500), rng.randint(3000, 9000)])
        d["arrivals"].append(_req(i, t, prompt, rng.randint(8, 128)))
    return d


def sparse(scale=1.0, seed=0, **kw):
    rng = random.Random(seed)
    d = base(**kw)
    d["case"] = "sparse"
    for i in range(_n(20, scale)):
        d["arrivals"].append(_req(i, i * 120.0, rng.randint(2048, 8192), rng.randint(4, 32)))
    return d


def saturated(scale=1.0, seed=0, **kw):
    rng = random.Random(seed)
    d = base(**kw)
    d["case"] = "saturated"
    for i in range(_n(160, scale)):
        d["arrivals"].append(_req(i, 0.0, rng.randint(64, 1024), rng.randint(64, 256)))
    return d


def link_bound(scale=1.0, seed=0, **kw):
    """x > P*tau = T(b) for every batch: a small, fast stage (T = 4 ms + 20 us/token)
    on a 5 MB/s link, where even a 1-row decode hop (32 KiB) takes ~6.7 ms."""
    rng = random.Random(seed)
    d = base(**kw)
    d["case"] = "link_bound"
    d["network"]["link_rate_Bps"] = 5e6
    d["stage_time"] = {"kind": "affine", "base": 0.004, "per_token": 2e-5,
                       "per_context_token": 1e-10, "per_seq": 0.0}
    t = 0.0
    for i in range(_n(40, scale)):
        t += rng.expovariate(1 / 3.0)
        d["arrivals"].append(_req(i, t, rng.randint(64, 512), rng.randint(16, 96)))
    return d


def closed_loop(scale=1.0, seed=0, **kw):
    d = base(**kw)
    d["case"] = "closed_loop"
    d["clients"] = {"count": 24, "requests_per_client": _n(6, scale), "prompt": 512,
                    "output": 128, "think_s": 0.5, "stagger_s": 0.05}
    return d


def long_prompt(scale=1.0, seed=0, **kw):
    """Isolated prompts at and above 262,144 tokens (pp.md §8.3)."""
    kw.setdefault("P", 2)
    d = base(**kw)
    d["case"] = "long_prompt"
    d["budgets"]["max_num_batched_tokens"] = 8192
    # ~570k tokens (pp.md §4 BF16 TP4 x PP2 row)
    d["kv"]["num_blocks"] = 35_625
    prompts = [262_144, 270_336, 300_000, 400_000][: max(2, min(4, _n(4, scale)))]
    for i, p in enumerate(prompts):
        d["arrivals"].append(_req(i, i * 20_000.0, p, 4))
    return d


CASES = {f.__name__: f for f in (staggered, bursty, mixed_chunks, sparse, saturated,
                                 link_bound, closed_loop, long_prompt)}


def all_cases(scale=1.0, seed=0, q_plus_one=False) -> list[dict]:
    out = []
    for name, f in CASES.items():
        d = f(scale=scale, seed=seed)
        if q_plus_one:  # pp.md §8.3: depth-only sensitivity, same eligibility
            d = copy.deepcopy(d)
            d["pipeline"]["Q"] = d["pipeline"]["P"] + 1
            d["case"] += "_q_plus_one"
        out.append(d)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.pp_reference.workloads")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--Q-plus-one", dest="q_plus_one", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for d in all_cases(a.scale, a.seed, a.q_plus_one):
        (out / f"{d['case']}.json").write_text(json.dumps(d, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
