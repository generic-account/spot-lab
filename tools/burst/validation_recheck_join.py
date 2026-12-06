#!/usr/bin/env python3
"""Join the outputs of tools/burst/validation_recheck.sh and compare with the recorded numbers.

    python -I tools/burst/validation_recheck_join.py RESULTS STAGE DATA_DIR OUT

RESULTS  where il.tar.gz (and aisim.tar.gz) were extracted: RESULTS/data/validation/...
STAGE    the staging dir of validation_recheck_stage.py (params, workloads, cases.tsv)
DATA_DIR the recorded data/ (data/validation/**/comparison.json, aisim/, benchmarks/results.json)
OUT      scratch dir for the joins; OUT/recheck.json holds every number

Each case is joined twice with the unchanged harness (ff_compare.py join / agentx_join.py /
bench.py collect): new IL vs the *recorded* AISim replay, and new IL vs the *new* AISim replay
(when present). The recorded comparison is read as stored. Deltas are (IL - AISim) / AISim in
percent; bench errors are (SpotLab - published) / published in percent.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VAL = REPO / "tools/validation"


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def pct(il: float, ai: float) -> float | None:
    return (il - ai) / ai * 100.0 if ai else None


def metrics(kind: str, c: dict) -> dict:
    """The compared aggregates of one comparison.json, in percent."""
    if kind == "ff":
        m = {f"{k}_{q}": pct(c["il"][f"{k}_s"][q], c["aisim"][f"{k}_s"][q])
             for k in ("ttft", "tpot", "e2e") for q in ("mean", "p99")}
        m["out_tok_s"] = pct(c["il"]["output_tok_s"], c["aisim"]["output_tok_s"])
        m["exact"] = c["exact_1us_frac"] * 100.0 if "exact_1us_frac" in c else None  # absent in early records
        m["hit_il"], m["hit_aisim"] = c["il"]["prefix_hit_rate"] * 100, c["aisim"]["prefix_hit_rate"] * 100
        m["preempt_il"], m["preempt_aisim"] = c.get("il_preemptions"), c.get("aisim_readmissions")
    else:
        m = {f"{k}_{q}": c[f"{k}_s"]["delta_pct"][q] for k in ("ttft", "tpot", "e2e") for q in ("mean", "p99")}
        m["out_tok_s"] = None
        m["exact"] = c["exact_frac"] * 100.0
        m["hit_il"], m["hit_aisim"] = c["prefix_hit_rate"]["il"] * 100, c["prefix_hit_rate"]["aisim"] * 100
        m["preempt_il"] = c["preemptions"]["il_preemptions"]
        m["preempt_aisim"] = c["preemptions"]["aisim_readmissions"]
        m["unmatched"] = c.get("unmatched")
    return m


def aisim_moved(old: Path, new: Path) -> dict:
    """New vs recorded AISim replay, per request (same request ids)."""
    a = {r["session_id"]: r for r in jsonl(old / "requests.jsonl")}
    b = {r["session_id"]: r for r in jsonl(new / "requests.jsonl")}
    if a.keys() != b.keys():
        return {"same_ids": False, "n_old": len(a), "n_new": len(b)}
    worst = {}
    for key in ("ttft_ms", "e2e_latency_ms"):
        worst[key] = max((abs(b[i][key] - a[i][key]) / a[i][key] for i in a if a[i].get(key)), default=0.0)
    return {"same_ids": True, "n": len(a), "max_rel_ttft": worst["ttft_ms"], "max_rel_e2e": worst["e2e_latency_ms"],
            "identical": all(v < 1e-9 for v in worst.values())}


def link_case(dst: Path, stage_case: Path, il: Path, aisim: Path) -> None:
    dst.mkdir(parents=True)
    for f in stage_case.iterdir():
        (dst / f.name).symlink_to(f)
    (dst / "il").symlink_to(il)
    (dst / "aisim").symlink_to(aisim)


def main() -> int:
    results, stage, data, out = (Path(a).resolve() for a in sys.argv[1:5])
    if out.exists():
        shutil.rmtree(out)
    env = dict(os.environ, SPOTLAB_DATA_ROOT=str(stage), SPOTLAB_ROOT=str(REPO))
    cases = [line.split("\t") for line in (stage / "cases.tsv").read_text().splitlines()]
    report: dict = {"consistency": {}, "bench": {}}

    for kind, rel in cases:
        if "/benchmarks/" in rel:
            continue
        name = rel.removeprefix("data/validation/")
        row: dict = {"kind": kind}
        recorded = data / "validation" / name
        row["recorded"] = metrics(kind, json.loads((recorded / "comparison.json").read_text()))
        il, new_ai = results / rel / "il", results / rel / "aisim"
        if not (il / "summary.json").is_file():
            log = results / rel / "il.stderr.log"
            row["error"] = "no IL output: " + (log.read_text()[-400:] if log.is_file() else "not run")
            report["consistency"][name] = row
            continue
        refs = {"vs_recorded_aisim": recorded / "aisim"}
        if (new_ai / "requests.jsonl").is_file():
            refs["vs_new_aisim"] = new_ai
            row["aisim_moved"] = aisim_moved(recorded / "aisim", new_ai)
        for ref, aisim in refs.items():
            dst = out / ref / name
            link_case(dst, stage / rel, il, aisim)
            tool = ["agentx_join.py", str(dst)] if kind == "session" else ["ff_compare.py", "join", str(dst)]
            r = subprocess.run([sys.executable, "-I", str(VAL / tool[0]), *tool[1:]], env=env,
                               capture_output=True, text=True)
            if r.returncode != 0:
                row[ref] = {"error": (r.stderr or r.stdout)[-400:]}
            else:
                row[ref] = metrics(kind, json.loads((dst / "comparison.json").read_text()))
        report["consistency"][name] = row

    # Benchmarks: bench.py collect over a data root whose runs point at the new outputs.
    old = {p["id"]: p for p in json.loads((data / "validation/benchmarks/results.json").read_text())["points"]}
    report["bench"] = {i: {"published": p["published"], "metric": p["metric"], "class": p["class"],
                           "source": p["source"]["name"], "recorded": p["rel_err"] and p["rel_err"] * 100,
                           "recorded_aisim": p["rel_err_aisim"] and p["rel_err_aisim"] * 100} for i, p in old.items()}
    for ref in ("vs_recorded_aisim", "vs_new_aisim"):
        root = out / f"bench_{ref}"
        for kind, rel in cases:
            if "/benchmarks/" not in rel:
                continue
            aisim = (results / rel / "aisim") if ref == "vs_new_aisim" else (data / rel.removeprefix("data/") / "aisim")
            if ref == "vs_new_aisim" and not (aisim / "requests.jsonl").is_file():
                break
            link_case(root / rel, stage / rel, results / rel / "il", aisim)
        else:
            subprocess.run([sys.executable, "-I", str(VAL / "bench/bench.py"), "collect"], check=True,
                           env=dict(env, SPOTLAB_DATA_ROOT=str(root)), stdout=subprocess.DEVNULL)
            for p in json.loads((root / "data/validation/benchmarks/results.json").read_text())["points"]:
                report["bench"][p["id"]][ref] = {
                    "spotlab": p["rel_err"] and p["rel_err"] * 100,
                    "aisim": p["rel_err_aisim"] and p["rel_err_aisim"] * 100}
    (out / "recheck.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {out / 'recheck.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
