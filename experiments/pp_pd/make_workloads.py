"""Writes the PP P/D acceptance workload (docs/design/pp.md §6.7, package 4).

    python experiments/pp_pd/make_workloads.py

``lone8k``: ``N`` isolated requests (one every ``GAP_S``) of an 8k context, ``IN`` prompt and
``OUT`` output tokens (IN + OUT = 8192). Each request has its own blocks, so no prefix-cache
hits: every hand-off moves the full prompt's KV, and the lone-request closed forms apply (TTFT:
the PP2 prefill's chunks, the layer-sliced NIXL legs, the decoder's recomputed row; TPOT: the
PP1 decoder's single-request pass).

Deterministic; the outputs are committed next to this script (``data/``).
"""
import json
from pathlib import Path

BLOCK = 512
N, GAP_S, IN, OUT = 10, 60.0, 8064, 128


def main() -> None:
    out = Path(__file__).parent / "data" / "lone8k.c131072"
    out.parent.mkdir(parents=True, exist_ok=True)
    nb, lines = 0, []
    for i in range(N):
        k = -(-IN // BLOCK)
        lines.append(json.dumps({"id": f"{i:08d}", "arrival_s": i * GAP_S, "input_tokens": IN, "output_tokens": OUT,
                                 "blocks": list(range(nb, nb + k))}, separators=(",", ":")))
        nb += k
    out.with_name(out.name + ".jsonl").write_text("\n".join(lines) + "\n")
    meta = {
        "schema": "workload.request.v2",
        "source": f"synthetic: {N} isolated requests every {GAP_S:g} s, {IN} in / {OUT} out",
        "source_version": "experiments/pp_pd/make_workloads.py", "source_file": None,
        "adapter": "experiments/pp_pd/make_workloads.py", "block_size": BLOCK, "hash_scope": "global",
        "max_context": 131072, "context_policy": "filter_requests",
        "idle_gap_policy": {"name": "none", "g_idle_s": None}, "model_policy": "serve_all_as_experiment_model",
        "gap_definition": "none (open loop)", "dependency_inference": "none", "time_base": "trace",
        "counts": {"units_in": N, "units_out": N, "requests_in": N, "requests_out": N},
        "removed": {"requests_frac": 0.0, "tokens_frac": 0.0, "sessions_frac": 0.0, "gaps_split": 0,
                    "wall_time_removed_frac": 0.0, "by_model": {}},
        "duration_s": N * GAP_S,
    }
    out.with_name(out.name + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{N} requests -> {out}.jsonl")


if __name__ == "__main__":
    main()
