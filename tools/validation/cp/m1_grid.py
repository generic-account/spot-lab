#!/usr/bin/env python3
"""Generate the CPU-only rev-8.1 Kimi p5en M1 grid."""

import argparse
import json
from dataclasses import asdict, dataclass
from math import lcm
from pathlib import Path

# Support both module imports and direct execution with python -I.
if __package__:
    from .mla_memory import Budget, KIMI_K25, kv_capacity
else:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from mla_memory import Budget, KIMI_K25, kv_capacity


KV_LENGTHS = (1024, 32768, 131072, 250 * 1024)
BATCHES = (1, 2, 4, 8, 16, 32)
WIDTHS = (1, 2)
B_PHYS = 16
MAX_NUM_SEQS = 33
TOKEN_BUDGET = 32768
W = 4
H_STEPS = 16
LAUNCH_ENV = {
    "VLLM_USE_DIRECT_DCP_Q_GATHER": "0",
    "VLLM_USE_DIRECT_DCP_KV_GATHER": "0",
}
REQUIRED_CLASSES = (
    "decode", "decode_batch_1", "ragged", "warm_one_chunk", "warm_two_chunks",
    "short_decode", "short_mha", "mixed", "mixed_decode_path",
    "mixed_decode_path_with_cold",
)


@dataclass(frozen=True)
class Limits:
    num_gpu_blocks: int
    b_sched: int
    max_model_len: int = KIMI_K25.max_model_len
    max_num_seqs: int = MAX_NUM_SEQS
    max_num_scheduled_tokens: int = TOKEN_BUDGET
    long_prefill_token_threshold: int = 0
    long_prefill_token_threshold_adaptive: bool = False

    @classmethod
    def from_dump(cls, config):
        cache = config["cache_config"]
        scheduler = config["scheduler_config"]
        return cls(
            cache["num_gpu_blocks"], cache["b_sched"],
            config["model_config"]["max_model_len"], scheduler["max_num_seqs"],
            scheduler["max_num_scheduled_tokens"],
            scheduler["long_prefill_token_threshold"],
            scheduler["long_prefill_token_threshold_adaptive"],
        )


def ceil_div(n, d):
    return (n + d - 1) // d


def feasibility(decode, prefills, limits, *, prefix_alignment, w=W, h_steps=H_STEPS):
    """Check fixed composition; prefill rows are (cached prefix, new tokens)."""
    decode_ends = [k + w + h_steps for k in decode]
    prefill_ends = [p + t for p, t in prefills]
    blocks = sum(ceil_div(length, limits.b_sched)
                 for length in decode_ends + prefill_ends)
    sequences = len(decode) + len(prefills)
    tokens = len(decode) + sum(t for _, t in prefills)
    threshold = limits.long_prefill_token_threshold if sequences > 1 else 0
    if threshold > 0 and limits.long_prefill_token_threshold_adaptive:
        threshold = max(threshold, limits.max_num_scheduled_tokens // sequences)
    checks = {
        "usable_blocks": blocks <= limits.num_gpu_blocks - 1,
        "max_num_seqs": sequences <= limits.max_num_seqs,
        "max_num_scheduled_tokens": tokens <= limits.max_num_scheduled_tokens,
        "long_prefill_token_threshold": threshold == 0 or all(t <= threshold for _, t in prefills),
        "max_model_len": (
            all(end <= limits.max_model_len for end in decode_ends)
            and all(end + 1 <= limits.max_model_len for end in prefill_ends)
        ),
        "warm_prefix_alignment": all(p % prefix_alignment == 0 for p, _ in prefills),
    }
    return {"blocks_required": blocks, "reasons": [key for key, ok in checks.items() if not ok]}


def stripe_sums(decode, dcp, steps):
    """MLA interleave-1 slowest-rank stripe sums, including the current token."""
    return [sum(ceil_div(k + step, dcp) for k in decode) for step in steps]


def check_equal_s(uniform, ragged, dcp, steps):
    if len(uniform) != len(ragged) or sum(uniform) != sum(ragged):
        raise ValueError("equal-S controls require equal batch size and total KV")
    steps = tuple(steps)
    reference = stripe_sums(uniform, dcp, steps)
    actual = stripe_sums(ragged, dcp, steps)
    if actual != reference:
        raise ValueError("ragged stripe sum differs from uniform control")
    return actual


def predicted_limits():
    budget = Budget(b_phys=B_PHYS, max_num_seqs=MAX_NUM_SEQS,
                    max_dcp_tokens=TOKEN_BUDGET, multicast=False)
    limits = {}
    for dcp in WIDTHS:
        capacity = kv_capacity(KIMI_K25, tp=8, ep=8, dcp=dcp, budget=budget)
        limits[dcp] = Limits(capacity["kv_blocks"], capacity["b_sched"])
    return limits


def max_batch(k, limits):
    length = k + W + H_STEPS
    if length > limits.max_model_len:
        return 0
    return max(0, min(
        limits.max_num_seqs, limits.max_num_scheduled_tokens,
        (limits.num_gpu_blocks - 1) // ceil_div(length, limits.b_sched),
    ))


def missing_classes(grid):
    shared = {tag for cell in grid["cells"] if cell["classification"] == "shared"
              for tag in cell["classes"]}
    return sorted(set(REQUIRED_CLASSES) - shared)


def build_grid(limits=None):
    if limits is None:
        limits = predicted_limits()
    alignment = lcm(*(limits[d].b_sched for d in WIDTHS))
    maxima = {str(k): {str(d): max_batch(k, limits[d]) for d in WIDTHS}
              for k in KV_LENGTHS}
    cells = []

    def add(kind, decode=(), prefills=(), *, classes=(), control=None):
        checks = {str(d): feasibility(decode, prefills, limits[d], prefix_alignment=alignment)
                  for d in WIDTHS}
        if control is not None:
            # A ragged timing cell requires both members of its control pair.
            for d in WIDTHS:
                if control["checks"][str(d)]["reasons"]:
                    checks[str(d)]["reasons"].append("uniform_control_infeasible")
        feasible = tuple(d for d, check in checks.items() if not check["reasons"])
        classification = {("1", "2"): "shared", ("1",): "dcp1_only",
                          ("2",): "dcp2_only", (): "infeasible"}[feasible]
        cell = dict(id=f"m1-{len(cells):03d}", kind=kind, decode=list(decode),
                    prefills=[list(row) for row in prefills], classes=list(classes),
                    classification=classification, checks=checks)
        if control is not None:
            cell["uniform_cell_id"] = control["id"]
            cell["measured_stripe_sums"] = {
                str(d): check_equal_s(control["decode"], decode, d, range(W, W + H_STEPS))
                for d in WIDTHS
            }
        cells.append(cell)
        return cell

    decode_cells = {}
    for k in KV_LENGTHS:
        batches = set(BATCHES) | set(maxima[str(k)].values())
        for b in sorted(batches - {0}):
            classes = ("decode", "decode_batch_1") if b == 1 else ("decode",)
            decode_cells[k, b] = add("decode", [k] * b, classes=classes)
        if k <= 131072:
            for b in sorted(({2} | set(maxima[str(k)].values())) - {0, 1}):
                # Shift one row in each direction by a width-aligned amount.
                delta = (k // 4) // lcm(*WIDTHS) * lcm(*WIDTHS)
                add("ragged", [k - delta, k + delta] + [k] * (b - 2), classes=("ragged",),
                    control=decode_cells[k, b])

    for t in (2048, 16384):
        add("cold", prefills=[(0, t)])
    if all(limits[d].max_num_scheduled_tokens >= 65536 for d in WIDTHS):
        add("cold", prefills=[(0, 65536)])
    for prefix, tag in ((32768, "warm_one_chunk"), (131072, "warm_two_chunks")):
        for t in (2048, 16384):
            add("warm", prefills=[(prefix, t)], classes=(tag,))
    for t in (64, 128, 512, 1024):
        tag = "short_decode" if t <= 512 else "short_mha"
        add("short_extend", prefills=[(131072, t)], classes=(tag,))

    # A fixed decode length keeps the three mixed compositions comparable.
    for b in sorted(b for (k, b), cell in decode_cells.items()
                    if k == 32768 and cell["classification"] == "shared"):
        decode = [32768] * b
        add("mixed", decode, [(0, 2048), (32768, 2048)], classes=("mixed",))
        add("mixed_decode_path", decode, [(131072, 128)], classes=("mixed_decode_path",))
        add("mixed_decode_path_with_cold", decode, [(131072, 128), (0, 2048)],
            classes=("mixed_decode_path_with_cold",))

    return {
        "schema": "m1_grid.v1", "instance_type": "p5en.48xlarge",
        "w": W, "h_steps": H_STEPS, "prefix_alignment": alignment,
        "launch_env": LAUNCH_ENV, "tuples": {str(d): asdict(limits[d]) for d in WIDTHS},
        "decode_max_batch": maxima, "cells": cells,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    grid = build_grid()
    args.output.write_text(json.dumps(grid, indent=2) + "\n")
    empty = missing_classes(grid)
    if empty:
        parser.exit(1, f"M1 grid has empty classes: {', '.join(empty)}\n")


if __name__ == "__main__":
    main()
