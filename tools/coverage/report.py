#!/usr/bin/env python
"""Merge coverage parts into coverage.json and render coverage.md.

    python tools/coverage/report.py --out data/coverage

Reads <out>/parts-pin/*.jsonl (primary: AISim-pinned aisim-data) and, when present,
<out>/parts-aic/*.jsonl (secondary: aiconfigurator 6cd6f968 repo data). The hand-written
sections (recommendations, validation, reference runs, discrepancies) come from
tools/coverage/coverage_notes.md and are appended verbatim.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
GPU_ORDER = ["h100_sxm", "h200_sxm", "l40s", "rtx_pro_6000_server", "b200_sxm"]


def load(out: Path, mode: str):
    rows = []
    for f in sorted((out / f"parts-{mode}").glob("*.jsonl")):
        rows += [json.loads(line) for line in f.open()]
    return rows


def flatten(rows):
    """One entry per arch.md §4.2 key, i.e. per worker_type."""
    entries = []
    for r in rows:
        wts = r.get("worker_types") or ["aggregated", "prefill", "decode"]
        for wt in wts:
            e = {
                "key": {
                    "model": r["model"], "gpu": r["gpu"], "backend": r["backend"],
                    "backend_version": r["backend_version"], "precision": r["precision"],
                    "tp": r["tp"], "ep": r["ep"], "pp": r["pp"], "kv_block_size": r["kv_block_size"],
                    "worker_type": wt, "database_mode": (r.get("compile") or {}).get("database_mode"),
                    "nextn": 0,
                },
                "label": r["label"], "family": r["family"], "data_source": r.get("data_source"),
                "fits_memory": r["memory"]["fits"],
                "compiles": bool((r.get("compile") or {}).get("ok")),
                "usable": bool(r.get("usable")),
                "dispatch_kind": None,
                "mixed_ops_supported": (r.get("mixed") or {}).get("supported"),
                "provenance": (r.get("provenance") or {}).get(
                    {"aggregated": "aggregated", "prefill": "prefill", "decode": "decode"}[wt]),
                "spec_sha256": (r.get("compile") or {}).get("spec_sha256"),
            }
            entries.append(e)
    return entries


def pctf(d, k):
    return f"{100 * d.get(k, 0):.0f}" if d else "-"


def min_tp_table(rows):
    """For each (model, gpu, backend): smallest usable TP (EP=TP preferred for MoE)."""
    best = {}
    for r in rows:
        if r["pp"] != 1 or not r.get("usable"):
            continue
        k = (r["label"], r["gpu"], r["backend"])
        rank = (r["tp"], -(r["ep"] or 1))
        if k not in best or rank < best[k][0]:
            best[k] = (rank, r)
    return {k: v[1] for k, v in best.items()}


def status_cell(rows_for):
    """Short status for a (model, gpu, backend) cell."""
    usable = [r for r in rows_for if r.get("usable") and r["pp"] == 1]
    if usable:
        r = min(usable, key=lambda r: (r["tp"], -(r["ep"] or 1)))
        p = r["provenance"]
        sil_p = p["prefill"].get("silicon", 0)
        sil_d = p["decode"].get("silicon", 0)
        meas_p = sil_p + p["prefill"].get("empirical", 0) + p["prefill"].get("mixed", 0)
        meas_d = sil_d + p["decode"].get("empirical", 0) + p["decode"].get("mixed", 0)
        mode = "" if r["compile"]["database_mode"] == "SILICON" else " H"
        ep = f"e{r['ep']}" if r["ep"] and r["ep"] > 1 else ""
        return f"tp{r['tp']}{ep}{mode} {100 * sil_p:.0f}/{100 * sil_d:.0f} ({100 * meas_p:.0f}/{100 * meas_d:.0f})"
    if any(r["memory"]["fits"] and r.get("compile", {}).get("ok") for r in rows_for):
        return "query-fail"
    if any(r["memory"]["fits"] for r in rows_for):
        return "compile-fail"
    return "no-fit"


def render(rows, aic_rows, notes: str, meta: dict) -> str:
    L = []
    w = L.append
    w("# SpotLab step-0 coverage report (P3)")
    w("")
    w(f"Generated {meta['generated']} by `tools/coverage/coverage.py` + `report.py`. "
      f"AISim {meta['aisim']} (pinned commit 8d4c500a), op data: {meta['data']}.")
    w("")
    n = collections.Counter()
    for r in rows:
        n["candidates"] += 1
        n["fit"] += r["memory"]["fits"]
        n["compiled"] += bool(r.get("compile", {}).get("ok"))
        n["usable"] += bool(r.get("usable"))
        n["hybrid"] += bool(r.get("usable") and r["compile"]["database_mode"] == "HYBRID")
    w(f"Candidates evaluated: **{n['candidates']}** (model x GPU x backend x TP x EP [+PP]); "
      f"fit in HBM: {n['fit']}; compile: {n['compiled']}; **usable (all probe points priced): {n['usable']}** "
      f"(of which {n['hybrid']} only in HYBRID mode). Each usable spec yields three keys "
      f"(worker_type aggregated/prefill/decode; the op-level spec is identical, provenance differs by phase).")
    w("")
    w("## How to read the tables")
    w("")
    w("- Cell = smallest usable TP (`e<k>` = EP size; ` H` = needed database_mode HYBRID), then "
      "**silicon %** of latency for prefill/decode at probe points inside the measured grid, then in "
      "parentheses the **measured %** (silicon + empirical + mixed; AISim maps silicon/empirical to "
      "'measured', sol/estimated to 'modeled'). `no-fit` = weights + runtime leave no KV at TP<=8; "
      "`compile-fail` / `query-fail` = AISim refuses or a probe hits a data hole (see coverage.json `point_errors`).")
    w("- Probe points: prefill b=1 at ISL 2k/16k/64k/128k/256k (<= model max); decode (b,ctx) = (1,2k), (1,128k), "
      "(32,8k), (128,2k), (64,32k); mixed step 2048 prefill tokens + 32 decodes at ISL 8k.")
    w("- `empirical` ops are elementwise/norm/embedding costs from AISim's calibrated empirical model; `mixed` is a "
      "name-folded op whose rows come from several sources (typically context attention: silicon rows plus "
      "empirical prefix/chunk correction). Analytical (SOL) share is < 1% everywhere it appears.")
    w("")
    for title, sel in (("Dense models", lambda f: f.startswith("dense")), ("MoE models", lambda f: f.startswith("moe"))):
        w(f"## {title}: smallest usable TP, silicon % prefill/decode (measured %)")
        w("")
        gpus = [g for g in GPU_ORDER if any(r["gpu"] == g for r in rows)]
        backends = ["vllm", "sglang", "trtllm"]
        w("| model | " + " | ".join(f"{g} {b}" for g in gpus for b in backends) + " |")
        w("|---|" + "---|" * (len(gpus) * len(backends)))
        labels = []
        for r in rows:
            if sel(r["family"]) and r["label"] not in labels:
                labels.append(r["label"])
        for lab in labels:
            cells = []
            for g in gpus:
                for b in backends:
                    cells.append(status_cell([r for r in rows if r["label"] == lab and r["gpu"] == g and r["backend"] == b]))
            w(f"| {lab} | " + " | ".join(cells) + " |")
        w("")
    # grid ranges
    w("## Measured (silicon) grid envelope per GPU/backend")
    w("")
    w("Read from the op-latency parquet tables of the tuple's per-rank shape (exact shape where present). "
      "Beyond these limits AISim keeps the op's source label but the value is extrapolated (context attention "
      "scales ~quadratically past 16k, decode attention ~linearly past the measured KV).")
    w("")
    w("| gpu | backend | version | prefill ctx max (b=1) | prefill tokens/step max | decode KV max at b=1/16/64/256 | GEMM m max | MoE tokens max |")
    w("|---|---|---|---|---|---|---|---|")
    seen = set()
    for r in rows:
        k = (r["gpu"], r["backend"])
        if k in seen or not r.get("silicon_grid") or r["label"] != "llama3.1-8b" or r["tp"] != 1:
            continue
        seen.add(k)
        env = r["silicon_grid"]
        kv = env.get("gen_attn_max_kv_by_batch") or {}
        moe_r = next((x for x in rows if x["gpu"] == r["gpu"] and x["backend"] == r["backend"]
                      and x.get("silicon_grid", {}).get("moe_max_tokens")), None)
        w(f"| {r['gpu']} | {r['backend']} | {r['backend_version']} | {env.get('ctx_attn_max_isl_b1')} | "
          f"{env.get('ctx_attn_max_tokens')} | {kv.get('1')}/{kv.get('16')}/{kv.get('64')}/{kv.get('256')} | "
          f"{env.get('gemm_max_m_tokens')} | {moe_r['silicon_grid']['moe_max_tokens'] if moe_r else '-'} |")
    w("")
    # load times
    w("## Compile / load cost")
    w("")
    by = collections.defaultdict(list)
    for r in rows:
        c = r.get("compile") or {}
        if c.get("ok"):
            by[(r["gpu"], r["backend"])].append(c)
    w("| gpu | backend | first compile s (incl. parquet load) | median compile s (cached) | first query s | py call us mixed / decode |")
    w("|---|---|---|---|---|---|")
    for (g, b), cs in sorted(by.items(), key=lambda x: (GPU_ORDER.index(x[0][0]), x[0][1])):
        comp = sorted(c["compile_s"] for c in cs)
        fq = max((c.get("first_query_s") or 0) for c in cs)
        mixed = [r["mixed"] for r in rows if r["gpu"] == g and r["backend"] == b and (r.get("mixed") or {}).get("supported")]
        mu = sorted(m["py_call_us_mixed"] for m in mixed)
        du = sorted(m["py_call_us_decode"] for m in mixed)
        w(f"| {g} | {b} | {max(comp):.2f} | {comp[len(comp) // 2]:.3f} | {fq:.2f} | "
          f"{mu[len(mu) // 2] if mu else '-'} / {du[len(du) // 2] if du else '-'} |")
    w("")
    if aic_rows:
        w("## Secondary data source: aiconfigurator 6cd6f968 repo tables")
        w("")
        a = collections.Counter()
        for r in aic_rows:
            a["n"] += 1
            a["usable"] += bool(r.get("usable"))
            a["compiled"] += bool(r.get("compile", {}).get("ok"))
        aic_labels = {r["label"] for r in aic_rows}
        pin_ok = {(r["label"], r["gpu"], r["backend"], r["tp"], r["ep"], r["pp"]) for r in rows
                  if r.get("usable") and r["label"] in aic_labels and r["gpu"] != "b200_sxm"}
        aic_ok = {(r["label"], r["gpu"], r["backend"], r["tp"], r["ep"], r["pp"]) for r in aic_rows if r.get("usable")}
        w(f"Same sweep against the AIC git tables (99 MB, older backend versions vllm 0.24.0 / sglang 0.5.14 / "
          f"trtllm 1.3.0rc20; the fp8dyn labels and b200 were not run there): {a['usable']} usable of {a['compiled']} compiled. "
          f"Usable with pinned data but not AIC repo data: {len(pin_ok - aic_ok)}; the reverse: {len(aic_ok - pin_ok)}.")
        lost = collections.Counter(k[0] + " / " + k[2] for k in (pin_ok - aic_ok))
        if lost:
            w("")
            w("Largest gaps when using the AIC repo tables: " + ", ".join(f"{k} ({v})" for k, v in lost.most_common(10)) + ".")
        w("")
    w(notes)
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/coverage")
    args = ap.parse_args()
    out = Path(args.out)
    rows = load(out, "pin")
    aic_rows = load(out, "aic")
    if not rows:
        rows, aic_rows = aic_rows, []
    import aisim

    meta = {
        "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "aisim": getattr(aisim, "__version__", "0.15.0"),
        "data": "ai-dynamo/aisim-data@c231f32b (AISim's shipped pin)" if rows and rows[0].get("data_source") == "pin"
        else "aiconfigurator@6cd6f968 systems tables",
    }
    doc = {
        "schema": "spotlab.coverage/1",
        "meta": meta,
        "key_fields": ["model", "gpu", "backend", "backend_version", "precision", "tp", "ep", "pp",
                       "kv_block_size", "worker_type", "database_mode", "nextn"],
        "notes": {
            "dispatch_kind": "null: needs a Rust accessor on the compiled spec (arch.md §4.2); filled by a later Rust step",
            "provenance": "latency-weighted share by AISim per-op source at in-grid probe points; categories "
                          "silicon / empirical / mixed / analytical(sol, estimated)",
        },
        "entries": flatten(rows),
        "tuples": rows,
        "secondary_aic_repo_data": {"tuples": aic_rows} if aic_rows else None,
    }
    (out / "coverage.json").write_text(json.dumps(doc, indent=1))
    notes = (HERE / "coverage_notes.md").read_text() if (HERE / "coverage_notes.md").exists() else ""
    (out / "coverage.md").write_text(render(rows, aic_rows, notes, meta))
    print(f"wrote {out / 'coverage.json'} ({len(doc['entries'])} keys) and {out / 'coverage.md'}")


if __name__ == "__main__":
    main()
