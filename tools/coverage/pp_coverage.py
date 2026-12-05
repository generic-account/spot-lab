#!/usr/bin/env python
"""PP-stage coverage (docs/design/pp.md §3.2, §7 "Feasibility", §9 "Large-model coverage").

PP timing prices each batch from the AISim **pp = 1** compute spec at the stage-local TP/EP and
splits it T(b)/P over the stages. For a model that does not fit one instance, the legacy sweep
(`coverage.py`) stops at AISim's whole-model memory check and never compiles that spec. This
driver evaluates the targets in `candidates.PP_STAGE` with `coverage.evaluate(..., pp_stage=True)`:

* the whole-model memory check still runs and is recorded (`memory.fits`, `memory.reason`), but
  does not gate compilation (`memory.gate = "relaxed_pp_stage"`). AISim's memory model is re-run
  at pp_size = 1, 2, ... to record the smallest P with a KV budget (`pp_stage_memory`,
  informational; the planner uses its own §4 stage layout);
* every other check is unchanged: AISim's compile validation (SILICON, then HYBRID), every probe
  point priced (`usable`), mixed-step support, the measured-grid envelope and per-op provenance,
  from which the planner derives `measured_frac` as for legacy tuples;
* records carry `coverage_scope = "pp_stage"` and `pp_only` (true when the whole model does not
  fit). The key is the PP1 tuple's key (pp = 1): pp.md §3.2 prices with that artifact.

With `--specs DIR` each usable record's runtime spec is compiled by
`tools/aisim_probe/compile_spec.py` (`pp_stage=True`, the probe's database mode) into
`DIR/<label>_<gpu>_<backend>_tp<tp>[_ep<ep>]_kv<b>.bin` plus the `<sha16>.bin` name the planner
looks up (a copy, not a symlink), and the probe digest is checked against the spec's SHA-256.
Staging is a separate pass over the parts files after evaluation, so a rerun with `--specs`
stages rows that an earlier run evaluated without it.

Outputs are separate from the legacy ones: `<out>/parts-pp-<mode>/<gpu>.jsonl` (resumable) and
`<out>/pp_coverage.json` (schema `timing.coverage.v2`, readable by
`tools.planner.catalog.load_coverage`). Load it into a PP-only coverage index; do not merge it
into the legacy `coverage.json` lookup.

    AISIM_DATA_OFFLINE=1 AISIM_OP_LATENCY_LOCAL=... \\
      .venvs/aisim/bin/python tools/coverage/pp_coverage.py --out data/coverage --specs data/timing/specs
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import io
import json
import logging
import resource
import shutil
import sys
import time
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# By package path: a bare `import coverage` could resolve to the PyPI package of that name.
from tools.coverage import coverage as COV  # noqa: E402
from tools.coverage.records import SCHEMA, coverage_entry  # noqa: E402

C = COV.C  # the candidates module coverage.py itself reads

SCOPE = "pp_stage"
OUTPUT = "pp_coverage.json"
WORKERS = ["aggregated", "prefill", "decode"]


def models() -> dict:
    return {m[0]: m for m in list(C.MODELS) + list(C.PP_STAGE_MODELS)}


def targets(labels=None, gpus=None) -> list:
    """(label, hf_id, family, extra, gpu, backend, tp, ep, purpose) of the PP-stage targets."""
    by = models()
    out = []
    for label, gpu, backend, tp, ep, purpose in C.PP_STAGE:
        if (labels and label not in labels) or (gpus and gpu not in gpus):
            continue
        _, hf_id, family, extra = by[label]
        out.append((label, hf_id, family, extra, gpu, backend, tp, ep, purpose))
    return out


def part_key(rec: dict) -> tuple:
    return (rec["label"], rec["gpu"], rec["backend"], rec["tp"], rec["ep"] or 1)


def spec_name(rec: dict) -> str:
    ep = f"_ep{rec['ep']}" if rec.get("ep") else ""
    return (f"{rec['label'].replace('-', '_')}_{rec['gpu']}_{rec['backend']}_tp{rec['tp']}{ep}"
            f"_kv{rec['kv_block_size']}.bin")


def stage_spec(rec: dict, extra: dict, specs: Path, compile_fn=None) -> dict:
    """Compile the runtime spec of a usable record and check it against the probe digest."""
    if compile_fn is None:
        from tools.aisim_probe.compile_spec import compile_spec as compile_fn
    moe = rec.get("ep") is not None
    spec, meta = compile_fn(
        rec["model"], rec["gpu"], rec["backend"], backend_version=rec["backend_version"], tp=rec["tp"],
        moe_tp=(rec["tp"] // rec["ep"]) if moe else None, moe_ep=rec["ep"] if moe else None,
        kv_block_size=rec["kv_block_size"], systems_path=COV.systems_path(),
        gemm_quant_mode=extra.get("gemm_quant_mode"), database_mode=rec["compile"]["database_mode"],
        pp_stage=True,
    )
    digest = rec["compile"]["probe_sha256_16"]
    if meta["spec_sha256"][:16] != digest:
        return {"ok": False, "error": f"spec sha {meta['spec_sha256'][:16]} != probe {digest}"}
    specs.mkdir(parents=True, exist_ok=True)
    name = spec_name(rec)
    (specs / name).write_bytes(spec)
    (specs / (name + ".json")).write_text(json.dumps(meta, indent=2) + "\n")
    shutil.copyfile(specs / name, specs / f"{digest}.bin")
    return {"ok": True, "file": name, "alias": f"{digest}.bin", "spec_sha256": meta["spec_sha256"]}


def run(out: Path, labels=None, gpus=None, specs: Path | None = None, evaluate=None, compile_fn=None) -> list:
    evaluate = evaluate or COV.evaluate
    parts = out / f"parts-pp-{COV.DATA_MODE}"
    parts.mkdir(parents=True, exist_ok=True)
    cap = COV._Capture()
    logging.getLogger().addHandler(cap)
    logging.getLogger().setLevel(logging.WARNING)
    todo = targets(labels, gpus)
    for i, (label, hf_id, family, extra, gpu, backend, tp, ep, purpose) in enumerate(todo):
        path = parts / f"{gpu}.jsonl"
        done = ({part_key(json.loads(line)) for line in path.read_text().splitlines() if line.strip()}
                if path.exists() else set())
        if (label, gpu, backend, tp, ep) in done:
            continue
        t0 = time.time()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rec = evaluate(label, hf_id, family, extra, gpu, backend, tp, ep, 1, list(WORKERS),
                           cap=cap, pp_stage=True)
            rec["pp_purpose"] = purpose
        rec["eval_wall_s"] = round(time.time() - t0, 2)
        rec["rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        with path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        status = ("usable" if rec.get("usable")
                  else "compiled" if (rec.get("compile") or {}).get("ok") else "FAIL")
        print(f"{i + 1}/{len(todo)} {label} {gpu} {backend} tp{tp} ep{ep}: {status} "
              f"(whole-model fit {rec['memory']['fits']}) {rec['eval_wall_s']}s", flush=True)
    if specs is not None:
        stage_all(out, specs, {(t[0], t[4], t[5], t[6], t[7] or 1) for t in todo}, compile_fn)
    return write_report(out)


def staged(rec: dict, specs: Path) -> bool:
    """The record's runtime spec and its <sha16>.bin alias are on disk and match the probe digest."""
    digest = rec["compile"]["probe_sha256_16"]
    alias, name = specs / f"{digest}.bin", specs / spec_name(rec)
    return ((rec.get("runtime_spec") or {}).get("ok") is True and alias.is_file() and name.is_file()
            and (specs / (name.name + ".json")).is_file()
            and hashlib.sha256(alias.read_bytes()).hexdigest()[:16] == digest)


def stage_all(out: Path, specs: Path, keys: set, compile_fn=None) -> int:
    """Stage the runtime spec of every usable part row in ``keys`` that is not staged yet.

    Runs over the parts files independently of evaluation, so a resumed run (rows evaluated
    earlier, possibly without ``--specs``) still writes every alias ``pp_coverage.json``
    advertises. A parts file is rewritten (atomically) only when one of its rows changed."""
    by = models()
    n = 0
    for path in sorted((out / f"parts-pp-{COV.DATA_MODE}").glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        changed = False
        for rec in rows:
            if not rec.get("usable") or part_key(rec) not in keys or staged(rec, specs):
                continue
            try:
                rec["runtime_spec"] = stage_spec(rec, by[rec["label"]][3], specs, compile_fn)
            except Exception as e:  # noqa: BLE001
                rec["runtime_spec"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
            changed = True
            n += 1
            print(f"staged {part_key(rec)}: {rec['runtime_spec']}", flush=True)
        if changed:
            tmp = path.with_suffix(".jsonl.tmp")
            tmp.write_text("".join(json.dumps(rec) + "\n" for rec in rows))
            tmp.replace(path)
    return n


def load_parts(out: Path) -> list:
    rows = []
    for f in sorted((out / f"parts-pp-{COV.DATA_MODE}").glob("*.jsonl")):
        rows += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    return rows


def write_report(out: Path) -> list:
    rows = load_parts(out)
    for row in rows:
        if row.get("coverage_scope") != SCOPE:
            raise ValueError(f"{part_key(row)}: not a PP-stage record")
    doc = {
        "schema": SCHEMA,
        "scope": SCOPE,
        "meta": {
            "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "data_source": COV.DATA_MODE,
            "note": "AISim PP1 compute specs at stage-local TP/EP for PP roles only (docs/design/pp.md "
                    "§3.2): the whole-model memory check is recorded, not applied. Load into a PP-only "
                    "coverage index, never into the legacy coverage.json lookup.",
        },
        "entries": [coverage_entry(row) for row in rows],
    }
    (out / OUTPUT).write_text(json.dumps(doc, indent=1))
    print(f"wrote {out / OUTPUT} ({len(rows)} entries)")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/coverage")
    ap.add_argument("--specs", type=Path, help="also compile and stage runtime specs into this directory")
    ap.add_argument("--models", nargs="*", help="labels (default: every PP_STAGE target)")
    ap.add_argument("--gpus", nargs="*")
    ap.add_argument("--report-only", action="store_true", help="rebuild pp_coverage.json from the parts")
    args = ap.parse_args()
    out = Path(args.out)
    if args.report_only:
        write_report(out)
    else:
        run(out, args.models, args.gpus, args.specs)


if __name__ == "__main__":
    main()
