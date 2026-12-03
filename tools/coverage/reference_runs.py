#!/usr/bin/env python
"""Early AISim native-replay reference runs (SpotLab step 0, failure-free).

For each recommended tuple and workload this writes an AISim `predict` config,
runs `aisim predict --stack engine --capture-per-request`, and summarizes the
result. Outputs go to <out>/<tuple>/<workload>/ (config.yaml, stdout.log, out/{prediction.json,
requests.jsonl}) plus <out>/summary.{json,md}. These runs are the
consistency reference for the later IL+AISim pricer (arch.md §8.5).

    .venvs/aisim/bin/python tools/coverage/reference_runs.py \
        --out data/reference/aisim [--only TUPLE ...] [--workloads mooncake agentx]

The AgentX subset is built from the local AgentX corpus by `agentx_subset()`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.paths import data_root, repo_root

DATA = data_root() / "data"
MOONCAKE = DATA / "raw/mooncake/conversation_trace.jsonl"
AGENTX = DATA / "raw/review/agentx/traces.jsonl"
# Line indices (0-based) of complete AgentX plays: each finishes within ~1 h of
# recorded time, includes subagent requests where available, and needs
# <= 220k prompt+output tokens (fits a 262,144-token context).
AGENTX_LINES = [2, 10, 13, 19, 27, 46, 75, 79]

# Tuple -> engine block. Sizes are chosen so the replay is stable (no unbounded
# queue) on the 1-h Mooncake conversation trace (~3.4 req/s, ~41k input tok/s).
TUPLES = {
    # (a) dense baseline: Llama-3.1-70B BF16, 8 x TP4 on H100 (4 x p5.48xlarge). 4 replicas
    # (2 instances) overload on this trace: TTFT p50 38 s, see README.
    "llama3.1-70b_h100_vllm_tp4": {
        "model": "meta-llama/Meta-Llama-3.1-70B", "hardware": "h100_sxm", "backend": "vllm",
        "tensor": 4, "replicas": 8, "max_sequences": 256, "context_length": 131072,
    },
    # (b) MoE: gpt-oss-120b (MXFP4), 8 x TP1 on H100 (1 x p5.48xlarge)
    "gpt-oss-120b_h100_vllm_tp1": {
        "model": "openai/gpt-oss-120b", "hardware": "h100_sxm", "backend": "vllm",
        "tensor": 1, "replicas": 8, "max_sequences": 256, "context_length": 131072,
    },
    # (c) long context: Qwen3.5-27B (262k, hybrid attention), 8 x TP1 on H200 (1 x p5e.48xlarge)
    "qwen3.5-27b_h200_vllm_tp1": {
        "model": "Qwen/Qwen3.5-27B", "hardware": "h200_sxm", "backend": "vllm",
        "tensor": 1, "replicas": 8, "max_sequences": 128, "context_length": 262144,
    },
}
WORKLOAD_FOR = {  # which workloads each tuple runs
    "llama3.1-70b_h100_vllm_tp4": ["mooncake"],
    "gpt-oss-120b_h100_vllm_tp1": ["mooncake"],
    "qwen3.5-27b_h200_vllm_tp1": ["mooncake", "agentx"],
}


def agentx_subset(out_dir: Path) -> Path:
    path = out_dir / "workloads" / "agentx_subset8.jsonl"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    want = set(AGENTX_LINES)
    with AGENTX.open() as src, path.open("w") as dst:
        for i, line in enumerate(src):
            if i in want:
                dst.write(line)
            if i >= max(want):
                break
    meta = {"source": str(AGENTX), "dataset": "semianalysisai/cc-traces-weka-062126 (sha 23f152f6)",
            "line_indices": AGENTX_LINES, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (path.parent / "agentx_subset8.manifest.json").write_text(json.dumps(meta, indent=2))
    return path


def config_for(t: dict, workload: str, trace: Path) -> dict:
    worker = {
        "parallelism": {"replicas": t["replicas"], "tensor": t["tensor"]},
        "scheduler": {"max_batched_tokens": 8192, "max_sequences": t["max_sequences"]},
        "kv_cache": {"block_size": 16 if workload == "mooncake" else 64, "prefix_caching": True},
    }
    engine = {
        "mode": "aggregated", "model": t["model"], "hardware": t["hardware"], "backend": t["backend"],
        "backend_version": "current", "context_length": t["context_length"],
        "workers": {"aggregated": worker},
    }
    if workload == "mooncake":
        traffic = {"source": {"type": "trace", "format": "mooncake", "block_size": 512, "paths": [str(trace)]},
                   "load": {"type": "trace_timestamps", "speedup": 1.0}}
    else:
        traffic = {"source": {"type": "trace", "format": "weka", "block_size": 64, "paths": [str(trace)]},
                   "load": {"type": "trace_timestamps"}}
    return {"engine": engine, "traffic": traffic}


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(run_dir: Path, wall_s: float, rss_mb: float) -> dict:
    pred = json.loads((run_dir / "prediction.json").read_text())
    reqs = [json.loads(line) for line in (run_dir / "requests.jsonl").open()]
    status = {}
    for r in reqs:
        status[r.get("terminal_status", "?")] = status.get(r.get("terminal_status", "?"), 0) + 1
    done = [r for r in reqs if r.get("ttft_ms") is not None]
    out = {
        "requests": len(reqs), "terminal_status": status,
        "duration_s": round(pred.get("duration_ms", 0) / 1000, 1),
        "request_throughput_rps": pred.get("request_throughput_rps"),
        "input_throughput_tok_s": pred.get("input_throughput_tok_s"),
        "output_throughput_tok_s": pred.get("output_throughput_tok_s"),
        "prefix_cache_reused_ratio": pred.get("prefix_cache_reused_ratio"),
        "gpu_hours": pred.get("gpu_hours"),
        "sim_wall_time_s": round(pred.get("wall_time_ms", 0) / 1000, 2),
        "process_wall_s": round(wall_s, 1), "max_rss_mb": round(rss_mb, 0),
        "provenance": pred.get("prediction_provenance"),
    }
    for m in ("ttft", "itl", "e2e_latency"):
        for q in ("median", "p90", "p99", "mean"):
            out[f"{m}_{q}_ms"] = pred.get(f"{q}_{m}_ms")
    if done:
        out["ttft_p50_ms_from_requests"] = pct([r["ttft_ms"] for r in done], 0.5)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DATA / "reference/aisim"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--workloads", nargs="*", default=["mooncake", "agentx"])
    ap.add_argument("--aisim", default=str(repo_root() / ".venvs/aisim/bin/aisim"))
    ap.add_argument("--mooncake-limit", type=int, help="smoke test: replay only the first N Mooncake requests")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mooncake = MOONCAKE
    if args.mooncake_limit:
        mooncake = out / "workloads" / f"mooncake_head{args.mooncake_limit}.jsonl"
        mooncake.parent.mkdir(parents=True, exist_ok=True)
        with MOONCAKE.open() as src:
            mooncake.write_text("".join(next(src) for _ in range(args.mooncake_limit)))
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for name, t in TUPLES.items():
        if args.only and name not in args.only:
            continue
        for wl in WORKLOAD_FOR[name]:
            if wl not in args.workloads:
                continue
            trace = mooncake if wl == "mooncake" else agentx_subset(out)
            run_dir = out / name / wl
            run_dir.mkdir(parents=True, exist_ok=True)
            cfg = config_for(t, wl, trace)
            (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            cmd = [args.aisim, "predict", "--stack", "engine", "--config", str(run_dir / "config.yaml"),
                   "--output-dir", str(run_dir / "out"), "--capture-per-request"]
            shutil.rmtree(run_dir / "out", ignore_errors=True)
            t0 = time.time()
            with (run_dir / "stdout.log").open("w") as log:
                rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
            wall = time.time() - t0
            rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
            key = f"{name}/{wl}"
            if rc != 0 or not (run_dir / "out" / "prediction.json").exists():
                summary[key] = {"ok": False, "returncode": rc, "log_tail": (run_dir / "stdout.log").read_text()[-1500:]}
                print(f"{key}: FAILED rc={rc}", flush=True)
            else:
                summary[key] = {"ok": True, "tuple": t, "workload": wl, **summarize(run_dir / "out", wall, rss)}
                s = summary[key]
                print(f"{key}: ok {s['requests']} req, TTFT p50 {s['ttft_median_ms']:.0f} ms, "
                      f"ITL p50 {s['itl_median_ms']:.1f} ms, wall {wall:.0f}s", flush=True)
            summary_path.write_text(json.dumps(summary, indent=2))
    write_md(summary, out / "summary.md")


def write_md(summary: dict, path: Path):
    hdr = ("| run | req | status | TTFT p50/p90/p99 ms | ITL p50/p90/p99 ms | E2E p50/p90/p99 ms | in tok/s | "
           "out tok/s | prefix reuse | sim s | wall s | RSS MB |")
    lines = ["# AISim reference runs (failure-free)", "", hdr, "|" + "---|" * 12]

    def f(x, d=0):
        return "-" if x is None else f"{x:.{d}f}"

    for k, s in summary.items():
        if not s.get("ok"):
            lines.append(f"| {k} | FAILED rc={s.get('returncode')} |" + " |" * 10)
            continue
        lines.append(
            f"| {k} | {s['requests']} | {s['terminal_status']} | "
            f"{f(s['ttft_median_ms'])}/{f(s['ttft_p90_ms'])}/{f(s['ttft_p99_ms'])} | "
            f"{f(s['itl_median_ms'], 1)}/{f(s['itl_p90_ms'], 1)}/{f(s['itl_p99_ms'], 1)} | "
            f"{f(s['e2e_latency_median_ms'])}/{f(s['e2e_latency_p90_ms'])}/{f(s['e2e_latency_p99_ms'])} | "
            f"{f(s['input_throughput_tok_s'])} | {f(s['output_throughput_tok_s'])} | "
            f"{f(s['prefix_cache_reused_ratio'], 3)} | {f(s['duration_s'])} | {f(s['process_wall_s'])} | "
            f"{f(s['max_rss_mb'])} |")
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
