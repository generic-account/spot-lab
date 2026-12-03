#!/usr/bin/env python3
"""Generate the p5 M1 manifest from S1-K's per-rank pool block counts."""

import argparse
import json
from pathlib import Path

# Use binary token lengths, consistent with the checkpoint's 262,144-token limit.
KV_LENGTHS = (1024, 32768, 131072, 250 * 1024)
BATCHES = (1, 2, 4, 8, 16, 32)
COLD_LENGTHS = (2048, 16384, 65536)
WARM_PREFIXES = (32768, 131072)
WARM_LENGTHS = (2048, 16384)
B_PHYS = 16
MAX_MODEL_LEN = 262144
MAX_NUM_SEQS = 33  # One warm prefill plus 32 decodes.
CHUNK_SIZE = 8192
HEADROOM = 1


def build_grid(dcp1_blocks, dcp2_blocks):
    limits = {"headroom": HEADROOM, "max_model_len": MAX_MODEL_LEN,
              "max_num_seqs": MAX_NUM_SEQS, "max_num_batched_tokens": CHUNK_SIZE}
    limits.update(decode_kv_token_unit=1024, decode_kv_lengths=list(KV_LENGTHS),
                  reserved_null_blocks=1)
    tuples = {}
    for dcp, kv_blocks in ((1, dcp1_blocks), (2, dcp2_blocks)):
        if kv_blocks < 1:
            raise ValueError("KV block counts must include the reserved null block")
        usable_blocks = kv_blocks - 1
        tuples[str(dcp)] = {"kv_blocks": kv_blocks, "usable_blocks": usable_blocks,
                            "b_sched": B_PHYS * dcp}

    def cell(kind, *, k=0, batch=0, prefix=0, prefill=0):
        requests = [k + HEADROOM] * batch
        if prefill:
            requests.append(prefix + prefill + HEADROOM)
        checks = {}
        for dcp, capacity in tuples.items():
            span = capacity["b_sched"]
            needed = sum((length + span - 1) // span for length in requests)
            reasons = []
            if len(requests) > MAX_NUM_SEQS:
                reasons.append("max_num_seqs")
            if max(requests) > MAX_MODEL_LEN:
                reasons.append("max_model_len")
            if needed > capacity["usable_blocks"]:
                reasons.append("usable_blocks")
            checks[dcp] = {"blocks_required": needed, "reasons": reasons}
        feasible = [int(dcp) for dcp, check in checks.items() if not check["reasons"]]
        classification = {
            (1, 2): "shared", (1,): "dcp1_only", (2,): "dcp2_only", (): "infeasible",
        }[tuple(feasible)]
        return {"kind": kind, "decode_kv": k, "decode_batch": batch, "prefix": prefix,
                "prefill_tokens": prefill, "classification": classification, "checks": checks}

    decode = [cell("decode", k=k, batch=batch) for k in KV_LENGTHS for batch in BATCHES]
    prefill = [cell("cold", prefill=t) for t in COLD_LENGTHS]
    for prefix in WARM_PREFIXES:
        for length in WARM_LENGTHS:
            prefill.append(cell("warm", prefix=prefix, prefill=length))
            for batch in BATCHES:
                for k in reversed(KV_LENGTHS):
                    mixed = cell("mixed", k=k, batch=batch, prefix=prefix, prefill=length)
                    if mixed["classification"] == "shared":
                        prefill.append(mixed)
                        break

    # Maxima are capacity results even when they fall outside the timing grid.
    maxima = {}
    for k in KV_LENGTHS:
        length = k + HEADROOM
        maxima[str(k)] = {
            dcp: min(MAX_NUM_SEQS, capacity["usable_blocks"] //
                     ((length + capacity["b_sched"] - 1) // capacity["b_sched"]))
            if length <= MAX_MODEL_LEN else 0
            for dcp, capacity in tuples.items()
        }
    cells = decode + prefill
    shared_cells = sum(row["classification"] == "shared" for row in cells)
    seconds_per_cell = 40
    startup_minutes_per_tuple = 45
    session_overhead_minutes = 10
    return {
        "instance_type": "p5.48xlarge", "limits": limits, "tuples": tuples,
        "prefix_caching": {
            "enabled": True,
            "unique_random_prefix_per_request_except_intentional_warm_reuse": True,
            "prime_warm_prefix_before_measurement": True,
            "keep_warm_prefix_resident_for_mixed_cells": True,
        },
        "mixed_policy": "largest shared-feasible decode KV length per warm configuration and batch; omit if none fits",
        "runtime_estimate": {
            "shared_cells_per_tuple": shared_cells,
            "seconds_per_cell": seconds_per_cell,
            "startup_minutes_per_tuple": startup_minutes_per_tuple,
            "session_overhead_minutes": session_overhead_minutes,
            "session_minutes": round(2 * (startup_minutes_per_tuple
                                          + shared_cells * seconds_per_cell / 60)
                                     + session_overhead_minutes, 1),
        },
        "decode_max_batch": maxima, "cells": cells,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dcp1-blocks", type=int, required=True)
    parser.add_argument("--dcp2-blocks", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        grid = build_grid(args.dcp1_blocks, args.dcp2_blocks)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.write_text(json.dumps(grid, indent=2) + "\n")


if __name__ == "__main__":
    main()
