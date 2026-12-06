#!/usr/bin/env python3
"""Price every pass of a run through the pinned AISim model (analysis/pp_trace.py, the pass replay).

Reads the run's per-pass tables (``spotlab-run --passes``; schemas §6.7.9) and writes
``<run_dir>/pp_passes.priced.json`` with ``T_ms`` per pass, in report order: the full pp = 1
traversal ``T`` of the run's (model, system, TP, EP[, GEMM quant]) tuple, taken from the T(b) table
the tables index names for the run's engine spec (``experiments/pp_big/tables.json``). Each pass is
encoded as ``AisimPricer::encode`` builds its ForwardPassMetrics (spotlab/src/pricer.rs): prefill
requests, new tokens and prefix KV tokens as totals; decode rows (verify width 1) at the integer
mean context including the current token. Distinct compositions are priced once.

    AISIM_DATA_CACHE=$PWD/data/vendor/aisim_data_cache AISIM_DATA_OFFLINE=1 \\
    AISIM_OP_LATENCY_LOCAL=$AISIM_DATA_CACHE/ai-dynamo__aisim-data/c231f32bf3510fcd1addfe613d14619a79a4c24e \\
    .venvs/aisim/bin/python experiments/pp_ladder/aisim_price_passes.py --tables experiments/pp_big/tables.json \\
        --systems data/vendor/aisim_data_cache/systems/local-1532e7b8a25266a9-7874681bc00f RUN_DIR [RUN_DIR ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.pp_trace import PRICED, load_run  # noqa: E402


def fpm(n_prefill: int, prefill_tokens: int, prefill_kv: int, n_decode: int, decode_ctx_sum: int) -> dict:
    s = {}
    if n_prefill > 0 and prefill_tokens > 0:
        s.update(num_prefill_requests=n_prefill, sum_prefill_tokens=prefill_tokens, sum_prefill_kv_tokens=prefill_kv)
    if n_decode > 0:
        mean = decode_ctx_sum // n_decode
        if mean == 0:
            raise ValueError("mean decode context must include the current token")
        s.update(num_decode_requests=n_decode, sum_decode_kv_tokens=n_decode * mean)
    if not s:
        raise ValueError("an empty pass")
    return {"scheduled_requests": s}


def price_run(run_dir: Path, tables: dict, systems: str) -> dict:
    from aisim_core import RustForwardPassPerfModel

    cfg = tomllib.loads((run_dir / "run.toml").read_text())
    sha = Path(str(cfg["engine"]["spec"])).stem[:16]
    if sha not in tables["tables"]:
        raise KeyError(f"{run_dir}: no T(b) table for engine spec {sha} in the tables index")
    tb = json.loads((Path(tables["_dir"]) / tables["tables"][sha]).read_text())
    mc = dict(tb["tuple"], worker_type="aggregated", estimation_mode="op_level", attention_dp=1,
              systems_paths=[str(Path(systems).resolve())])
    m = RustForwardPassPerfModel.best_available(json.dumps(mc))
    df = load_run(run_dir)["passes"]
    keys = list(zip(df["n_prefill"], df["prefill_tokens"], df["prefill_kv"], df["n_decode"], df["decode_ctx_sum"]))
    cache: dict = {}
    t0 = time.time()
    out = []
    for k in keys:
        k = tuple(int(v) for v in k)
        if k not in cache:
            cache[k] = float(m.estimate_forward_pass_time_ms(json.dumps(fpm(*k))))
        out.append(cache[k])
    doc = {"schema": "pp_passes.priced.v1", "spec": sha, "tuple": tb["tuple"], "pass": [int(s) for s in df["pass"]],
           "T_ms": out, "distinct": len(cache),
           "source": "RustForwardPassPerfModel.best_available(tuple of the run's T(b) table); "
                     "AisimPricer::encode composition"}
    (run_dir / PRICED).write_text(json.dumps(doc) + "\n")
    print(f"{run_dir}: {len(out)} passes, {len(cache)} distinct, {time.time() - t0:.1f}s", file=sys.stderr)
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", required=True, help="tables index (experiments/pp_big/tables.json)")
    ap.add_argument("--systems", required=True)
    ap.add_argument("run_dirs", nargs="+", type=Path)
    a = ap.parse_args()
    tables = json.loads(Path(a.tables).read_text())
    tables["_dir"] = str(Path(a.tables).parent)
    for d in a.run_dirs:
        price_run(d, tables, a.systems)


if __name__ == "__main__":
    main()
