#!/usr/bin/env python3
"""Failure-free consistency check (arch.md §9): IL + AisimPricer (``spotlab-run --mode ff``)
vs AISim's native replay (``aisim predict --stack engine``) on the same
``workload.request.v2`` slice and pinned scheduler parameters.

One ``params.json`` drives both sides so every pinned knob is written once:

    {"model_hf": "Qwen/Qwen3-8B", "il_model": "spotlab/configs/models/qwen3-8b.toml",
     "aic_system": "h100_sxm", "il_hardware": "h100", "backend": "vllm",
     "backend_version": "0.24.0", "tp": 1, "replicas": 1,
     "max_num_batched_tokens": 8192, "max_num_seqs": 256, "chunked_prefill": true,
     "prefix_caching": true, "kv_block_size": 64, "kv_blocks": 5000,
     "context_length": 40960, "t_end_s": 1200.0,
     "workload": ".../mooncake-conversation.c40960.jsonl",
     "spec": ".../qwen3_8b_h100_vllm0.24.0_tp1_kv64.bin", "systems": ".../systems",
     "aisim_router": null, "il_router": null}

Relative input paths are rooted at the checkout, with ``data/`` paths rooted
at the configured data location.

SPOTLAB: patch 16 (spec). Optional ``"speculation": {"method": "mtp" | "eagle3" | "ngram",
"nextn": n, "acceptance": [a1..an], "seed": s, "draft_checkpoint": id, "draft_config": path}``
configures both sides: AISim's engine ``speculation`` block (MTP and EAGLE-3 take an expected
accepted count, so their acceptance must be of the form ``[1, .., 1, f, 0, ..]``, lowered by AISim
to exactly those conditional rates; ``disable_eagle_block_drop`` on), and IL's
``[roles.aggregated.spec]`` with ``drafter_kv = "ignored"`` (``kv_blocks`` is pinned) and the
keyed-draw ``seed``.

Subcommands (all take the run directory, which holds ``params.json``):

    prepare DIR   write trace.mooncake.jsonl (the slice), aisim.yaml, il.toml
    join DIR      join DIR/il and DIR/aisim per request -> validation.jsonl,
                  comparison.json, comparison.md

Running the two simulators is left to the caller (see report.md for commands).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.paths import data_root, repo_root  # noqa: E402


def load_params(run: Path) -> dict:
    params = json.loads((run / "params.json").read_text())
    repo = repo_root()
    data = data_root(repo)

    def resolve(value: str) -> str:
        path = Path(value)
        if path.is_absolute():
            return value
        return str((data if path.parts[:1] == ("data",) else repo) / path)

    for key in ("il_model", "provider", "workload", "session_workload", "weka_trace", "spec", "systems"):
        if params.get(key):
            params[key] = resolve(params[key])
    speculation = params.get("speculation")
    if speculation and speculation.get("draft_config"):
        speculation["draft_config"] = resolve(speculation["draft_config"])
    return params


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def workload_path(run: Path, p: dict) -> Path:
    """The workload both sides read: the source file, or with
    ``time_scale`` != 1 a copy whose arrivals are multiplied by it (a load
    change applied identically to both simulators). ``unique_blocks``: a copy whose prompt blocks
    are unique per request (no prefix reuse; specdec §4 non-binding pricing checks)."""
    if p.get("time_scale", 1.0) == 1.0 and not p.get("unique_blocks"):
        return Path(p["workload"])
    return run / "workload.scaled.jsonl"


def expected_from_rates(rates: list) -> float:
    """AISim lowers an expected accepted count e to rates [1]*floor(e) + [frac] + [0]*...; invert
    it for rates of that form (anything else is not expressible for MTP/EAGLE-3 replay)."""
    e = 0.0
    for i, a in enumerate(rates):
        if a == 1.0 and e == i:
            e += 1.0
        elif a == 0.0:
            continue
        elif e == i and all(x == 0.0 for x in rates[i + 1:]):
            e += a
        else:
            raise SystemExit(f"acceptance {rates} is not AISim-expressible for MTP/EAGLE-3 ([1,..,1,f,0,..])")
    return e


def aisim_speculation(s: dict) -> dict:
    method, n = s["method"], int(s["nextn"])
    rates = [float(x) for x in (list(s.get("acceptance") or [0.85, 0.3]) + [0.0] * n)[:n]]
    seed = int(s.get("seed", 42))
    if method == "ngram":
        return {"kind": "ngram", "num_speculative_tokens": n, "acceptance_rates": rates, "seed": seed}
    out = {"kind": method, "expected_accepted_tokens": expected_from_rates(rates), "seed": seed,
           "disable_eagle_block_drop": True}
    if method == "mtp":
        out["params"] = {"depth": n}
    elif method == "eagle3":
        out["params"] = {"num_speculative_tokens": n}
        out["draft_model_path"] = s["draft_checkpoint"]
        if s.get("draft_config"):
            out["draft_config"] = json.loads(Path(s["draft_config"]).read_text())
    else:
        raise SystemExit(f"speculation method {method!r}")
    return out


def prepare(run: Path) -> None:
    p = load_params(run)
    # Attention DP (IL patch 2b): AISim `attention_data` ranks of `tensor` = 1 GPU each, with
    # `kv_blocks` per rank; IL a dp_attention replica of tp = attention_dp ranks whose
    # `kv_blocks` is the replica total (split evenly over the ranks).
    adp = int(p.get("attention_dp", 1))
    if adp > 1 and p["tp"] != 1:
        raise SystemExit("attention_dp > 1 needs tp = 1 (IL DP-attention ranks are one GPU each)")
    reqs = read_jsonl(Path(p["workload"]))
    scale = p.get("time_scale", 1.0)
    if p.get("unique_blocks"):
        nxt = 0
        for r in reqs:
            r["blocks"] = list(range(nxt, nxt + len(r["blocks"])))
            nxt += len(r["blocks"])
    if scale != 1.0 or p.get("unique_blocks"):
        src = Path(p["workload"])
        meta = json.loads(src.with_name(src.name.removesuffix(".jsonl") + ".meta.json").read_text())
        meta["duration_s"] *= scale
        meta["time_scale"] = scale
        meta["unique_blocks"] = bool(p.get("unique_blocks"))
        meta["derived_from"] = str(src)
        for r in reqs:
            # Integer milliseconds, so the Mooncake copy for AISim is exact.
            r["arrival_s"] = round(r["arrival_s"] * scale * 1000) / 1000.0
        dst = workload_path(run, p)
        with dst.open("w") as f:
            for r in reqs:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        (run / "workload.scaled.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    t_end = p.get("t_end_s") or math.inf
    sliced = [r for r in reqs if r["arrival_s"] < t_end]
    # The slice is a prefix of the file, so AISim's request order (file
    # order) equals the request-form line index.
    with (run / "trace.mooncake.jsonl").open("w") as f:
        for r in sliced:
            ts = round(r["arrival_s"] * 1000)
            assert abs(ts / 1000.0 - r["arrival_s"]) < 1e-9, r["id"]
            f.write(json.dumps({"timestamp": ts, "input_length": r["input_tokens"],
                                "output_length": r["output_tokens"], "hash_ids": r["blocks"]}) + "\n")

    sched = {
        "max_batched_tokens": p["max_num_batched_tokens"],
        "max_sequences": p["max_num_seqs"],
        "async_scheduling": False,
    }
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
                    "parallelism": {"replicas": p["replicas"], "tensor": p["tp"], "attention_data": adp},
                    "scheduler": sched,
                    "kv_cache": {
                        "block_size": p["kv_block_size"],
                        "prefix_caching": p["prefix_caching"],
                        "capacity": {"type": "fixed", "blocks": p["kv_blocks"]},
                    },
                }
            },
        },
        "traffic": {
            "source": {"type": "trace", "paths": [str((run / "trace.mooncake.jsonl").resolve())],
                       "format": "mooncake", "block_size": 512},
            "load": {"type": "trace_timestamps", "speedup": 1.0},
        },
    }
    if p.get("aisim_router"):
        aisim["engine"]["router"] = p["aisim_router"]
    # Extra kv_cache keys, e.g. {"state_cache": {}} (DeepSeek-V4: vLLM's
    # per-request sliding-window rows and 3,915 B/token pool rows).
    aisim["engine"]["workers"]["aggregated"]["kv_cache"].update(p.get("aisim_kv_cache_extra") or {})
    if p.get("aisim_moe"):
        aisim["engine"]["workers"]["aggregated"]["parallelism"].update(p["aisim_moe"])
    spec = p.get("speculation")
    if spec:
        aisim["engine"]["speculation"] = aisim_speculation(spec)
    # JSON is valid YAML; AISim reads either.
    (run / "aisim.yaml").write_text(json.dumps(aisim, indent=2) + "\n")

    if not p["prefix_caching"]:
        raise SystemExit("IL always caches prefixes when blocks are given; prefix_caching=false unsupported here")
    il = [
        f'workload = "{workload_path(run, p).resolve()}"',
        f't_end_s = {float(p["t_end_s"])!r}' if p.get("t_end_s") else "",
        f'model = "{p["il_model"]}"',
        f'hardware = "{p["il_hardware"]}"',
        f'tp = {p["tp"] * adp}',
        "dp_attention = true" if adp > 1 else None,
        f'replicas = {p["replicas"]}',
        f'kv_blocks = {p["kv_blocks"] * adp}',
        f'spec = "{p["spec"]}"',
        f'systems = "{p["systems"]}"',
        "",
        "[scheduler]",
        f'max_num_batched_tokens = {p["max_num_batched_tokens"]}',
        f'max_num_seqs = {p["max_num_seqs"]}',
        'policy = "fcfs"',
        f'enable_chunked_prefill = {str(p["chunked_prefill"]).lower()}',
        "mix_prefill_with_decode = true",
        "long_prefill_token_threshold = 0",
        "max_num_partial_prefills = 1",
        f'block_size = {p["kv_block_size"]}',
        # SPOTLAB: IL's admission rule ("full_sequence", IL's default, or
        # "first_chunk"); omitted when params.json leaves it unset.
        f'admission = "{p["il_admission"]}"' if p.get("il_admission") else None,
    ]
    if spec:
        il.insert(il.index(""), f"seed = {int(spec.get('seed', 42))}")
    if p.get("il_router"):
        il += ["", "[router]"] + [f"{k} = {json.dumps(v)}" for k, v in p["il_router"].items()]
    if spec:
        n = int(spec["nextn"])
        rates = [float(x) for x in (list(spec.get("acceptance") or [0.85, 0.3]) + [0.0] * n)[:n]]
        il += ["", "[roles.aggregated.spec]", f'method = "{spec["method"]}"', f"nextn = {n}",
               f"acceptance = {json.dumps(rates)}", 'drafter_kv = "ignored"']
        if spec.get("draft_checkpoint"):
            il.append(f'draft_checkpoint = "{spec["draft_checkpoint"]}"')
    (run / "il.toml").write_text("\n".join(x for x in il if x is not None) + "\n")
    print(f"{len(sliced)} requests in slice (t_end={t_end})")


def quantiles(xs: list[float]) -> dict:
    xs = sorted(x for x in xs if x is not None and math.isfinite(x))
    if not xs:
        return {"n": 0}

    def q(f: float) -> float:
        pos = f * (len(xs) - 1)
        lo, hi = math.floor(pos), math.ceil(pos)
        return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)

    return {"n": len(xs), "mean": sum(xs) / len(xs), "p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": xs[-1]}


def aisim_requests(run: Path, n_lines: list[dict]) -> dict[int, dict]:
    """AISim per-request rows keyed by request-form line index."""
    rows = read_jsonl(run / "aisim" / "requests.jsonl")
    by_num = {int(r["session_id"].split("_")[-1]): r for r in rows}
    # AISim numbers trace requests request_<k>; detect the base (0 or 1)
    # and check it against lengths and arrival times.
    for base in (0, 1):
        ok = all(
            (k + base) in by_num
            and by_num[k + base]["input_length"] == r["input_tokens"]
            and by_num[k + base]["requested_output_length"] == r["output_tokens"]
            and abs(by_num[k + base]["arrival_time_ms"] - r["arrival_s"] * 1000) < 1e-6
            for k, r in enumerate(n_lines)
        )
        if ok:
            return {k: by_num[k + base] for k in range(len(n_lines))}
    raise SystemExit("cannot align AISim request ids with workload lines")


def join(run: Path) -> None:
    p = load_params(run)
    reqs = read_jsonl(workload_path(run, p))
    t_end = p.get("t_end_s") or math.inf
    lines = [r for r in reqs if r["arrival_s"] < t_end]
    il = {r["line"]: r for r in read_jsonl(run / "il" / "requests.jsonl")}
    ai = aisim_requests(run, lines)
    assert len(il) == len(lines), (len(il), len(lines))

    out = []
    for k, r in enumerate(lines):
        a, b = ai[k], il[k]
        if a.get("terminal_status") != "completed" or a["output_length"] != r["output_tokens"]:
            raise SystemExit(f"AISim request {k} not completed as requested: {a.get('terminal_status')}")
        a_tpot = a["itl_ms"] / 1000.0 if r["output_tokens"] > 1 else None
        out.append({
            "line": k, "id": r["id"], "arrival_s": r["arrival_s"], "input_tokens": r["input_tokens"],
            "output_tokens": r["output_tokens"],
            "aisim": {"ttft_s": a["ttft_ms"] / 1000.0, "e2e_s": a["e2e_latency_ms"] / 1000.0,
                      "tpot_s": a_tpot, "cached_tokens": a["reused_input_tokens"],
                      "first_admission_cached": a.get("first_admission_reused_input_tokens"),
                      "readmissions": a.get("readmission_count", 0)},
            "il": {"ttft_s": b["ttft_s"], "e2e_s": b["e2e_s"], "tpot_s": b["tpot_s"],
                   "cached_tokens": b["cached_tokens"], "preemptions": b["preemptions"],
                   "worker": b.get("worker")},
        })
    with (run / "validation.jsonl").open("w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")

    def side(name: str) -> dict:
        ttft = [o[name]["ttft_s"] for o in out]
        e2e = [o[name]["e2e_s"] for o in out]
        tpot = [o[name]["tpot_s"] for o in out]
        first = min(o["arrival_s"] for o in out)
        last = max(o["arrival_s"] + o[name]["e2e_s"] for o in out)
        inp = sum(o["input_tokens"] for o in out)
        outp = sum(o["output_tokens"] for o in out)
        cached = sum(o[name]["cached_tokens"] for o in out)
        return {"ttft_s": quantiles(ttft), "tpot_s": quantiles(tpot), "e2e_s": quantiles(e2e),
                "makespan_s": last - first, "output_tok_s": outp / (last - first),
                "input_tok_s": inp / (last - first), "prefix_hit_rate": cached / inp,
                "cached_tokens": cached}

    def rel(metric: str) -> dict:
        errs = [(o["il"][metric] - o["aisim"][metric]) / o["aisim"][metric]
                for o in out if o["aisim"][metric] and o["il"][metric] is not None]
        return {"signed": quantiles(errs), "abs": quantiles([abs(e) for e in errs])}

    cached_diff = [o["il"]["cached_tokens"] - o["aisim"]["cached_tokens"] for o in out]
    # Both sides report the cached prefix of the *last* admission; after a
    # preemption that includes the request's own recomputed blocks. Requests
    # never preempted on either side compare first-admission hits.
    clean = [o for o in out if o["il"]["preemptions"] == 0 and o["aisim"]["readmissions"] == 0]
    clean_in = sum(o["input_tokens"] for o in clean) or 1
    comp = {
        "requests": len(out),
        "aisim": side("aisim"),
        "il": side("il"),
        "rel_err": {m: rel(m) for m in ("ttft_s", "tpot_s", "e2e_s")},
        "cached_tokens_diff": quantiles(cached_diff),
        "cached_tokens_equal_frac": sum(d == 0 for d in cached_diff) / len(out),
        "unpreempted": {
            "requests": len(clean),
            "aisim_hit_rate": sum(o["aisim"]["cached_tokens"] for o in clean) / clean_in,
            "il_hit_rate": sum(o["il"]["cached_tokens"] for o in clean) / clean_in,
            "cached_equal_frac": sum(o["il"]["cached_tokens"] == o["aisim"]["cached_tokens"] for o in clean)
            / max(len(clean), 1),
        },
        "il_preempted_requests": sum(o["il"]["preemptions"] > 0 for o in out),
        "il_preemptions": sum(o["il"]["preemptions"] for o in out),
        "aisim_readmitted_requests": sum(o["aisim"]["readmissions"] > 0 for o in out),
        "aisim_readmissions": sum(o["aisim"]["readmissions"] for o in out),
        "aisim_first_admission_hit_rate": sum((o["aisim"]["first_admission_cached"] or 0) for o in out)
        / sum(o["input_tokens"] for o in out),
        # Share of requests whose TTFT and E2E agree within 1 us, and within 1e-4 relative
        # (specdec §4 exact checks).
        "exact_1us_frac": sum(abs(o["il"]["ttft_s"] - o["aisim"]["ttft_s"]) <= 1e-6
                              and abs(o["il"]["e2e_s"] - o["aisim"]["e2e_s"]) <= 1e-6 for o in out) / len(out),
        "exact_rel1e-4_frac": sum(abs(o["il"]["ttft_s"] - o["aisim"]["ttft_s"]) <= 1e-4 * o["aisim"]["ttft_s"]
                                  and abs(o["il"]["e2e_s"] - o["aisim"]["e2e_s"]) <= 1e-4 * o["aisim"]["e2e_s"]
                                  for o in out) / len(out),
    }
    for extra in ("summary.json",):
        f = run / "il" / extra
        if f.exists():
            comp["il_summary"] = json.loads(f.read_text())
    pred = run / "aisim" / "prediction.json"
    if pred.exists():
        d = json.loads(pred.read_text())
        comp["aisim_summary"] = {k: v for k, v in d.items() if not isinstance(v, (list, dict))}
    (run / "comparison.json").write_text(json.dumps(comp, indent=2) + "\n")
    (run / "comparison.md").write_text(table(comp))
    print(table(comp))


def table(c: dict) -> str:
    a, b = c["aisim"], c["il"]
    rows = ["| metric | AISim replay | IL + AisimPricer | delta |", "|---|---:|---:|---:|"]

    def row(label: str, x: float, y: float, scale: float = 1.0, fmt: str = "{:.4g}") -> None:
        d = (y - x) / x * 100 if x else float("nan")
        rows.append(f"| {label} | {fmt.format(x * scale)} | {fmt.format(y * scale)} | {d:+.2f}% |")

    for m, unit in (("ttft_s", "ms"), ("tpot_s", "ms"), ("e2e_s", "s")):
        scale = 1000.0 if unit == "ms" else 1.0
        for q in ("mean", "p50", "p90", "p99"):
            row(f"{m[:-2].upper()} {q} ({unit})", a[m][q], b[m][q], scale)
    row("output throughput (tok/s)", a["output_tok_s"], b["output_tok_s"])
    row("input throughput (tok/s)", a["input_tok_s"], b["input_tok_s"])
    row("prefix hit rate", a["prefix_hit_rate"], b["prefix_hit_rate"])
    row("makespan (s)", a["makespan_s"], b["makespan_s"])
    rows.append("")
    rows.append("Per-request relative error (IL - AISim) / AISim:")
    rows.append("")
    rows.append("| metric | mean | p50 | p90 | p99 | mean abs | p90 abs | p99 abs |")
    rows.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m, e in c["rel_err"].items():
        s, ab = e["signed"], e["abs"]
        rows.append(f"| {m[:-2].upper()} | {s['mean']:+.4f} | {s['p50']:+.4f} | {s['p90']:+.4f} | {s['p99']:+.4f} "
                    f"| {ab['mean']:.4f} | {ab['p90']:.4f} | {ab['p99']:.4f} |")
    rows.append("")
    rows.append(f"Cached tokens equal on {c['cached_tokens_equal_frac']:.1%} of requests; "
                f"IL - AISim cached tokens: mean {c['cached_tokens_diff']['mean']:+.1f}, "
                f"p50 {c['cached_tokens_diff']['p50']:+.0f}.")
    u = c["unpreempted"]
    rows.append("")
    rows.append(f"Preemptions: IL {c['il_preemptions']} on {c['il_preempted_requests']} requests; "
                f"AISim readmissions {c['aisim_readmissions']} on {c['aisim_readmitted_requests']} requests. "
                f"Never-preempted requests ({u['requests']}): hit rate AISim {u['aisim_hit_rate']:.4f}, "
                f"IL {u['il_hit_rate']:.4f}, equal cached tokens on {u['cached_equal_frac']:.1%}. "
                f"AISim first-admission hit rate (all): {c['aisim_first_admission_hit_rate']:.4f}.")
    return "\n".join(rows) + "\n"


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] not in ("prepare", "join"):
        print(__doc__)
        return 2
    run = Path(sys.argv[2])
    {"prepare": prepare, "join": join}[sys.argv[1]](run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
