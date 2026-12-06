"""Writes the synthetic request workloads of the PP validation ladder (docs/design/pp-exp1.md §7).

    python experiments/pp_ladder/make_workloads.py

* ``lone``: one request at a time (every ``LONE_GAP_S``), 1,024 prompt tokens (one prefill chunk
  under every vLLM 0.32 token budget) and 128 output tokens. Each request has its own blocks, so
  no prefix-cache hits. The closed forms of a lone request apply (TTFT, TPOT).
* ``sat``: ``SAT_N`` requests released at t = 0 with 128 prompt and 512 output tokens, unique
  blocks: a decode-dominated saturated backlog for the steady-state throughput checks.
* ``sat4k``: the same with ``SAT_BIG_N`` requests, a backlog for 1,024-sequence batch tiers (p5,
  g7e.48xlarge; docs/design/pp-big-models.md), where ``sat`` would be admitted whole.

Each is written at ``max_context`` 131,072 (``*.c131072``) and 40,960 (``*.c40960``, for models whose
native context is 40,960, e.g. Qwen3-235B-A22B; docs/design/pp-big-models.md). Only the meta
``max_context`` differs. Deterministic; the outputs are committed next to this script (``data/``).
"""
import json
from pathlib import Path

BLOCK = 512
LONE_N, LONE_GAP_S, LONE_IN, LONE_OUT = 30, 60.0, 1024, 128
SAT_N, SAT_IN, SAT_OUT = 1000, 128, 512
SAT_BIG_N = 4096
CONTEXTS = (131072, 40960)


def _write(name: str, rows: list, duration_s: float, note: str, max_context: int = 131072) -> None:
    out = Path(__file__).parent / "data" / f"{name}.c{max_context}"
    out.parent.mkdir(parents=True, exist_ok=True)
    nb = 0
    lines = []
    for i, (t, n_in, n_out) in enumerate(rows):
        k = -(-n_in // BLOCK)
        lines.append(json.dumps({"id": f"{i:08d}", "arrival_s": t, "input_tokens": n_in, "output_tokens": n_out,
                                 "blocks": list(range(nb, nb + k))}, separators=(",", ":")))
        nb += k
    out.with_name(out.name + ".jsonl").write_text("\n".join(lines) + "\n")
    n = len(rows)
    meta = {
        "schema": "workload.request.v2", "source": f"synthetic: {note}",
        "source_version": "experiments/pp_ladder/make_workloads.py", "source_file": None,
        "adapter": "experiments/pp_ladder/make_workloads.py", "block_size": BLOCK, "hash_scope": "global",
        "max_context": max_context, "context_policy": "filter_requests",
        "idle_gap_policy": {"name": "none", "g_idle_s": None}, "model_policy": "serve_all_as_experiment_model",
        "gap_definition": "none (open loop)", "dependency_inference": "none", "time_base": "trace",
        "counts": {"units_in": n, "units_out": n, "requests_in": n, "requests_out": n},
        "removed": {"requests_frac": 0.0, "tokens_frac": 0.0, "sessions_frac": 0.0, "gaps_split": 0,
                    "wall_time_removed_frac": 0.0, "by_model": {}},
        "duration_s": duration_s,
    }
    out.with_name(out.name + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{n} requests -> {out}.jsonl")


def main() -> None:
    for c in CONTEXTS:
        _write("lone", [(i * LONE_GAP_S, LONE_IN, LONE_OUT) for i in range(LONE_N)], LONE_N * LONE_GAP_S,
               f"{LONE_N} isolated requests every {LONE_GAP_S:g} s, {LONE_IN} in / {LONE_OUT} out", c)
        _write("sat", [(0.0, SAT_IN, SAT_OUT) for _ in range(SAT_N)], 1.0,
               f"{SAT_N} requests at t = 0, {SAT_IN} in / {SAT_OUT} out", c)
        _write("sat4k", [(0.0, SAT_IN, SAT_OUT) for _ in range(SAT_BIG_N)], 1.0,
               f"{SAT_BIG_N} requests at t = 0, {SAT_IN} in / {SAT_OUT} out", c)


if __name__ == "__main__":
    main()
