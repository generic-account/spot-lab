#!/usr/bin/env python3
"""Prepare a failure-free AgentX (closed-loop session) consistency run.

    python -I tools/validation/agentx_prepare.py RUN_DIR

``RUN_DIR/params.json`` holds the ``ff_compare.py`` keys plus
``weka_trace`` (raw AgentX lines, AISim ``format: weka``, ``client: agentx``),
``session_workload`` (the same sessions as ``workload.session.v2``),
``provider``, ``instance_type`` and optional ``run_kv_blocks`` (the
``[engine].kv_blocks`` written to run.toml when spotlab-run's capacity
formula differs from ``spotlab-run --mode ff``'s; default ``kv_blocks``).

Writes ``aisim.yaml`` (AISim engine replay) and ``run.toml`` (``spotlab-run``,
mode failure_free, on-demand only, session replay, no timeouts).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ff_compare import load_params  # noqa: E402


def main() -> int:
    run = Path(sys.argv[1])
    p = load_params(run)
    kv = {
        "block_size": p["kv_block_size"],
        "prefix_caching": p["prefix_caching"],
        "capacity": {"type": "fixed", "blocks": p["kv_blocks"]},
    }
    kv.update(p.get("aisim_kv_cache_extra") or {})
    par = {"replicas": p["replicas"], "tensor": p["tp"]}
    par.update(p.get("aisim_moe") or {})
    aisim = {
        "engine": {
            "mode": "aggregated",
            "model": p["model_hf"],
            "hardware": p["aic_system"],
            "backend": p["backend"],
            "backend_version": p["backend_version"],
            "context_length": p["context_length"],
            "enable_chunked_prefill": p["chunked_prefill"],
            "workers": {
                "aggregated": {
                    "parallelism": par,
                    "scheduler": {
                        "max_batched_tokens": p["max_num_batched_tokens"],
                        "max_sequences": p["max_num_seqs"],
                        "async_scheduling": False,
                    },
                    "kv_cache": kv,
                }
            },
        },
        "traffic": {
            "source": {"type": "trace", "paths": [p["weka_trace"]], "format": "weka", "client": "agentx",
                       "block_size": p.get("trace_block_size", 64)},
            "load": {"type": "trace_timestamps", "speedup": 1.0},
        },
    }
    (run / "aisim.yaml").write_text(json.dumps(aisim, indent=2) + "\n")

    big = 1.0e9
    lines = [
        'schema = "run.v2"',
        'experiment = "ff-agentx"',
        'mode = "failure_free"',
        "rep = 0",
        "seed_base = 1",
        f'provider = "{p["provider"]}"',
        'zone = "us-east-1a"',
        "",
        "[engine]",
        f'model = "{p["il_model"]}"',
        f'hardware = "{p["il_hardware"]}"',
        f'kv_blocks = {p.get("run_kv_blocks", p["kv_blocks"])}',
        f'spec = "{p["spec"]}"',
        f'systems = "{p["systems"]}"',
        "[engine.scheduler]",
        f'max_num_batched_tokens = {p["max_num_batched_tokens"]}',
        f'max_num_seqs = {p["max_num_seqs"]}',
        'policy = "fcfs"',
        f'enable_chunked_prefill = {str(p["chunked_prefill"]).lower()}',
        "mix_prefill_with_decode = true",
        "long_prefill_token_threshold = 0",
        "max_num_partial_prefills = 1",
        f'block_size = {p["kv_block_size"]}',
        f'admission = "{p.get("il_admission", "full_sequence")}"',
        "[engine.router]",
        'policy = "round_robin"',
        "",
        "[workload]",
        f'file = "{p["session_workload"]}"',
        'form = "session"',
        'composition = { op = "replay" }',
        "",
        "[windows]",
        "t_warm_s = 0",
        f"t_end_s = {big}",
        f"t_sess_max_s = {big}",
        f"max_tail_s = {big}",
        "",
        "[[slo]]",
        'name = "loose"',
        "ttft = { a_s = 1.0e9, b_s_per_input_token = 0.0 }",
        "tpot_max_s = 1.0e9",
        "",
        "[timeouts]",
        f"t_abandon_s = {big}",
        f"t_gap_s = {big}",
        "",
        "[candidate]",
        'policy = "drain"',
        "[candidate.aggregated]",
        f'instance_type = "{p["instance_type"]}"',
        f'tp = {p["tp"]}',
        f'replicas = {p["replicas"]}',
        "spot_fraction = 0.0",
        "standby = 0",
        "",
        "[environment]",
        'process = { name = "none" }',
        'victim = "fraction"',
        'availability = "always"',
        "",
        "[runs]",
        'artifacts = { requests = "full", sessions = "full" }',
    ]
    (run / "run.toml").write_text("\n".join(lines) + "\n")
    print(f"wrote {run / 'aisim.yaml'} and {run / 'run.toml'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
