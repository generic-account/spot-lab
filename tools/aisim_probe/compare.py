#!/usr/bin/env python3
"""Check that the Rust direct call (`aisim_probe eval`, i.e.
`Engine::forward_pass_time_ms`) reproduces AISim's own Python-side numbers
for the same single-rank FPM aggregates (arch.md §8.5 consistency claim).

References, per batch:

* ``canonical``: ``RustForwardPassPerfModel.best_available(config)
  .estimate_forward_pass_time_ms(fpm)`` -- the canonical estimator that AISim
  replay's ``AicTimingModel`` builds and prices group iterations with
  (``ForwardPassPerfModel::best_available``; native latency times the
  model's online correction factor, 1.0 when untuned). The config is built
  from the spec's sidecar (``compile_spec.py``), with
  ``estimation_mode="auto"`` as replay uses.
* ``phase``: ``AicEngine.from_spec(spec_bytes)`` phase-total helpers on the
  *same* spec bytes (``predict_prefill_latency_total`` for prefill-only,
  ``predict_decode_latency_total`` for decode-only), the per-phase path
  replay uses where iteration pricing is off.

Usage (in the AISim venv, with AICONFIGURATOR_SYSTEMS_PATH and
AISIM_DATA_OFFLINE=1 set):

    python compare.py --probe target/sim/aisim_probe --spec X.bin \
        [--systems <aic systems root>] [--random 300] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def probe_info(probe: str, spec: Path, systems: str) -> dict:
    out = subprocess.run([probe, "info", str(spec), systems], check=True, capture_output=True, text=True).stdout
    dispatch = re.search(r"^dispatch\s+(\S+)", out, re.M).group(1)
    width = re.search(r"verify_width:(\d+)", dispatch)
    return {
        "dispatch": dispatch,
        "verify_width": int(width.group(1)) if width else 1,
        "operations": dispatch.startswith("Operations"),
        "raw": out,
    }


def probe_eval(probe: str, spec: Path, systems: str, rows: list[list[int]]) -> list[dict]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(rows, f)
        path = f.name
    try:
        out = subprocess.run([probe, "eval", str(spec), systems, path], check=True, capture_output=True, text=True)
    finally:
        os.unlink(path)
    return json.loads(out.stdout)


def encode(info: dict, prefill: tuple[int, int, int] | None, decode: tuple[int, int] | None) -> list[int]:
    """IL step -> [np, pt, pkv, nd, dkv], AISim replay's rank_query encoding."""
    row = [0, 0, 0, 0, 0]
    if prefill:
        row[0:3] = list(prefill)
    if decode:
        b, ctx = decode  # ctx: integer mean context incl. the current token
        if info["operations"]:
            n = b * info["verify_width"]
            row[3:5] = [n, n * ctx]
        else:  # WholeModel: total past KV, excluding each current token
            row[3:5] = [b, b * ctx - b]
    return row


def batches(info: dict, n_random: int, seed: int) -> list[tuple[str, list[int]]]:
    out: list[tuple[str, list[int]]] = []
    for t in (1, 128, 512, 2048, 8192, 16384):
        out.append((f"prefill 1x{t}", encode(info, (1, t, 0), None)))
    out.append(("prefill 4x1024", encode(info, (4, 4096, 0), None)))
    out.append(("prefill chunk 2048 @6144", encode(info, (1, 2048, 6144), None)))
    for b in (1, 8, 32, 64, 128, 256, 512):
        for ctx in (128, 2048, 8192, 32768):
            out.append((f"decode B={b} ctx={ctx}", encode(info, None, (b, ctx))))
    for chunk, b, ctx in ((512, 32, 2048), (2048, 64, 2048), (2048, 128, 4096), (8192, 16, 1024), (256, 255, 3000)):
        out.append((f"mixed {chunk}+B{b}@{ctx}", encode(info, (1, chunk, 0), (b, ctx))))
    rng = random.Random(seed)
    for i in range(n_random):
        kind = rng.choice(("prefill", "decode", "mixed"))
        prefill = None
        decode = None
        if kind in ("prefill", "mixed"):
            np_ = rng.randint(1, 4)
            prefill = (np_, rng.randint(np_, 8192), rng.choice((0, rng.randint(0, 16384))))
        if kind in ("decode", "mixed"):
            decode = (rng.randint(1, 256), rng.randint(2, 16384))
        out.append((f"random#{i} {kind}", encode(info, prefill, decode)))
    return out


def fpm(row: list[int]) -> dict:
    np_, pt, pkv, nd, dkv = row
    return {
        "scheduled_requests": {
            "num_prefill_requests": np_,
            "sum_prefill_tokens": pt,
            "sum_prefill_kv_tokens": pkv,
            "num_decode_requests": nd,
            "sum_decode_kv_tokens": dkv,
        }
    }


def canonical_model(meta: dict, systems: str, mode: str):
    from aisim_core.sdk.rust_engine_step import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    cfg = ForwardPassPerfModelConfig(
        model=meta["model"],
        system=meta["system"],
        backend=meta["backend"],
        worker_type="aggregated",
        backend_version=meta["backend_version"],
        tp=meta["tp"],
        moe_tp_size=meta.get("moe_tp"),
        moe_ep_size=meta.get("moe_ep"),
        nextn=meta.get("nextn", 0),
        kv_block_size=meta.get("kv_block_size"),
        estimation_mode=mode,
        systems_paths=(systems,),
    )
    return RustForwardPassPerfModel.best_available(cfg)


def try_call(fn, *args):
    try:
        value = fn(*args)
        return None if value is None else float(value)
    except Exception as e:  # noqa: BLE001 - recorded per batch
        return f"{type(e).__name__}: {e}".splitlines()[0][:160]


def diff_stats(pairs: list[tuple[float, float]]) -> dict:
    if not pairs:
        return {"n": 0}
    abs_d = [abs(a - b) for a, b in pairs]
    rel_d = [abs(a - b) / abs(b) if b else (0.0 if a == b else math.inf) for a, b in pairs]
    return {
        "n": len(pairs),
        "exact": sum(1 for a, b in pairs if a == b),
        "max_abs_ms": max(abs_d),
        "max_rel": max(rel_d),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", required=True, help="path to the built aisim_probe binary")
    ap.add_argument("--spec", type=Path, required=True, help="spec from compile_spec.py (sidecar .json next to it)")
    ap.add_argument("--systems", default=os.environ.get("AICONFIGURATOR_SYSTEMS_PATH"))
    ap.add_argument("--mode", default="auto", help="canonical estimation_mode (replay default: auto)")
    ap.add_argument("--random", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--json", type=Path, help="write per-batch results here")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    from aisim_core import AicEngine

    meta = json.loads(args.spec.with_suffix(args.spec.suffix + ".json").read_text())
    info = probe_info(args.probe, args.spec, args.systems)
    rows = batches(info, args.random, args.seed)
    rust = probe_eval(args.probe, args.spec, args.systems, [r for _, r in rows])

    model = canonical_model(meta, args.systems, args.mode)
    provenance = {}
    try:
        diag = model.diagnostics()
        prov = diag.get("provenance") or {}
        provenance = {
            "source": diag.get("source"),
            "selected_estimation_mode": prov.get("selected_estimation_mode"),
            "correction_ready_buckets": diag.get("correction_ready_buckets"),
        }
    except Exception:  # noqa: BLE001
        pass
    engine = AicEngine.from_spec(args.spec.read_bytes(), args.systems)

    results = []
    for (name, row), r in zip(rows, rust):
        rec = {"name": name, "fpm": row, "rust": r.get("ms", r.get("err"))}
        rec["canonical"] = try_call(model.estimate_forward_pass_time_ms, fpm(row))
        np_, pt, pkv, nd, dkv = row
        if nd == 0:
            rec["phase"] = try_call(engine.predict_prefill_latency_total, np_, pt, pkv)
        elif pt == 0:
            rec["phase"] = try_call(engine.predict_decode_latency_total, nd, dkv)
        results.append(rec)

    def pairs(ref: str, kinds: tuple[str, ...] = ("prefill", "decode", "mixed")):
        return [
            (x["rust"], x[ref])
            for x in results
            if isinstance(x["rust"], float) and isinstance(x.get(ref), float) and any(k in x["name"] for k in kinds)
        ]

    rust_errs = [x for x in results if not isinstance(x["rust"], float)]
    mismatch_kind = [
        x
        for x in results
        if isinstance(x["rust"], float) != isinstance(x.get("canonical"), float)
    ]
    summary = {
        "spec": str(args.spec),
        "tuple": {k: meta.get(k) for k in ("model", "system", "backend", "backend_version", "tp", "moe_tp", "moe_ep", "nextn")},
        "dispatch": info["dispatch"],
        "canonical_mode": args.mode,
        "canonical_provenance": provenance,
        "correction_factor": {
            "min": try_call(model.get_min_correction_factor),
            "max": try_call(model.get_max_correction_factor),
            "avg": try_call(model.get_avg_correction_factor),
        },
        "batches": len(results),
        "rust_errors": len(rust_errs),
        "rust_error_examples": sorted({str(x["rust"])[:160] for x in rust_errs})[:3],
        "ok_err_disagreements": len(mismatch_kind),
        "rust_vs_canonical": {k: diff_stats(pairs("canonical", (k,))) for k in ("prefill", "decode", "mixed")},
        "rust_vs_canonical_all": diff_stats(pairs("canonical")),
        "rust_vs_phase": diff_stats(pairs("phase")),
    }
    print(json.dumps(summary, indent=2))
    if args.verbose:
        for x in results:
            print(json.dumps(x))
    if args.json:
        args.json.write_text(json.dumps({"summary": summary, "results": results}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
