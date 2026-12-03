"""Run outputs v1 overhead benchmark (docs/design/outputs.md §5 "How to measure", WP B).

Runs each config with the pre-change binary (``legacy``: no ``--outputs`` flag) and with the new
binary at each output level, ``--reps`` times, in rotating order (so slow drift on the worker
spreads over every variant), one run at a time. Reports per variant the median ``wall_s``
(timing.json), peak RSS (timing.json ``peak_rss_kib``, VmHWM), ``outputs_write_s`` and output
bytes, and the paired median ratio / delta versus ``legacy``.

Acceptance (outputs.md §5): at ``standard``, median wall ratio <= 1.05 and peak RSS <= +50 MB
versus legacy. ``full`` is reported too. Also checks that every variant's simulation results
equal legacy's (``instances.jsonl`` bytes; ``summary.json`` minus the outputs-v1 keys).

    python -m tools.bench.outputs_overhead --config tools/bench/f1f2_v3_p5_tp4x6_h30.toml \\
        --bin-legacy bench-bin/spotlab-run-legacy --bin-new bench-bin/spotlab-run --out OUT

On burst: ``bash tools/burst/task.sh bench [args]`` (docs/burst.md). Config paths recorded on a
burst worker (``/content/burst/src``, ``/content/burst-data/spotlab-inputs``) are relocated to
this checkout (``--relocate OLD=NEW`` adds more).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

REPO = Path(__file__).resolve().parents[2]
LEVELS = ("legacy", "minimal", "standard", "full")
# summary.json keys added by outputs v1 (tools/common/outputs_schema.py SUMMARY_V1_KEYS).
SUMMARY_V1_KEYS = ("slo_fail", "session_slo_fail", "hist_by", "occupancy", "router")
ACCEPT_WALL_RATIO = 1.05
ACCEPT_RSS_MB = 50.0


def default_relocations() -> List[tuple]:
    data = (REPO / "data").resolve()
    return [("/content/burst-data/spotlab-inputs", str(data)), ("/content/burst/src", str(REPO))]


def relocate(text: str, pairs: List[tuple]) -> str:
    for old, new in sorted(pairs, key=lambda p: -len(p[0])):
        text = text.replace(f'"{old}/', f'"{new}/').replace(f'"{old}"', f'"{new}"')
    return text


def dir_bytes(d: Path) -> int:
    return sum(p.stat().st_size for p in d.rglob("*") if p.is_file())


def run_one(bin_path: Path, level: str, cfg: Path, out: Path) -> dict:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cmd = [str(bin_path)] + ([] if level == "legacy" else ["--outputs", level]) + [str(cfg), str(out)]
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    _, err = p.communicate()
    outer = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed ({p.returncode}): {err.decode()[-2000:]}")
    t = json.loads((out / "timing.json").read_text())
    o = out / "outputs.json"
    files = json.loads(o.read_text())["files"] if o.exists() else {}
    return {
        "wall_s": t["wall_s"],
        "outer_wall_s": outer,
        "sim_s": t.get("sim_s"),
        "peak_rss_mb": (t.get("peak_rss_kib") or 0) / 1024.0,
        "outputs_write_s": t.get("outputs_write_s"),
        "outputs_bytes": sum(f["bytes"] for f in files.values()) + (o.stat().st_size if o.exists() else 0),
        "files": {k: [v["rows"], v["bytes"]] for k, v in files.items()},
        "dir_bytes": dir_bytes(out),
    }


def core(out: Path) -> tuple:
    s = json.loads((out / "summary.json").read_text())
    for k in SUMMARY_V1_KEYS:
        s.pop(k, None)
    return (out / "instances.jsonl").read_bytes(), json.dumps(s, sort_keys=True)


def bench_config(cfg_src: Path, args, pairs, out: Path) -> dict:
    name = cfg_src.stem
    cfg = out / "configs" / f"{name}.toml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(relocate(cfg_src.read_text(), pairs))
    bins = {"legacy": Path(args.bin_legacy).resolve(), "new": Path(args.bin_new).resolve()}
    levels = list(args.levels)
    res: Dict[str, List[dict]] = {lv: [] for lv in levels}
    ref = None
    identical = {lv: True for lv in levels}
    for rep in range(args.reps):
        order = levels[rep % len(levels):] + levels[:rep % len(levels)]
        for lv in order:
            d = out / "runs" / name / lv / f"rep{rep}"
            r = run_one(bins["legacy" if lv == "legacy" else "new"], lv, cfg, d)
            c = core(d)
            if ref is None and lv == "legacy":
                ref = c
            r["core"] = c
            res[lv].append(r)
            print(f"[{name}] rep {rep} {lv:8s} wall {r['wall_s']:8.2f} s  rss {r['peak_rss_mb']:8.1f} MB  "
                  f"out {r['outputs_bytes'] / 1e6:8.2f} MB", flush=True)
            if not args.keep_runs and rep > 0:
                shutil.rmtree(d)
    # Simulation results equal legacy's (core files, summary minus the v1 keys).
    ref = res["legacy"][0]["core"] if "legacy" in res else None
    for lv in levels:
        for r in res[lv]:
            if ref is not None and r.pop("core") != ref:
                identical[lv] = False
    summary = {}
    for lv in levels:
        rs = res[lv]
        row = {
            "n": len(rs),
            "wall_s_median": statistics.median(r["wall_s"] for r in rs),
            "wall_s_all": [round(r["wall_s"], 3) for r in rs],
            "peak_rss_mb_median": statistics.median(r["peak_rss_mb"] for r in rs),
            "outputs_write_s_median": (statistics.median(r["outputs_write_s"] for r in rs)
                                       if rs[0]["outputs_write_s"] is not None else None),
            "outputs_bytes": rs[0]["outputs_bytes"],
            "files": rs[0]["files"],
            "dir_bytes": rs[0]["dir_bytes"],
            "sim_s": rs[0]["sim_s"],
            "sim_identical_to_legacy": identical[lv],
        }
        if "legacy" in res and lv != "legacy":
            base = res["legacy"]
            row["wall_ratio_paired_median"] = statistics.median(
                r["wall_s"] / b["wall_s"] for r, b in zip(rs, base))
            row["wall_ratio_of_medians"] = row["wall_s_median"] / summary["legacy"]["wall_s_median"]
            row["rss_delta_mb_paired_median"] = statistics.median(
                r["peak_rss_mb"] - b["peak_rss_mb"] for r, b in zip(rs, base))
        summary[lv] = row
    st = summary.get("standard", {})
    accept = None
    if "wall_ratio_paired_median" in st:
        accept = (st["wall_ratio_paired_median"] <= ACCEPT_WALL_RATIO
                  and st["rss_delta_mb_paired_median"] <= ACCEPT_RSS_MB
                  and all(identical.values()))
    return {"config": str(cfg_src), "variants": summary, "accept_standard": accept}


def table(results: List[dict]) -> str:
    lines = ["| config | variant | wall s (median) | ratio vs legacy | peak RSS MB | Δ RSS MB | "
             "outputs_write_s | output MB | sim identical |",
             "|---|---|---|---|---|---|---|---|---|"]
    for res in results:
        for lv, r in res["variants"].items():
            ratio = r.get("wall_ratio_paired_median")
            drss = r.get("rss_delta_mb_paired_median")
            ow = r["outputs_write_s_median"]
            lines.append(
                f"| {Path(res['config']).stem} | {lv} | {r['wall_s_median']:.2f} | "
                f"{'' if ratio is None else f'{ratio:.4f}'} | {r['peak_rss_mb_median']:.1f} | "
                f"{'' if drss is None else f'{drss:+.1f}'} | {'' if ow is None else f'{ow:.3f}'} | "
                f"{r['outputs_bytes'] / 1e6:.2f} | {r['sim_identical_to_legacy']} |")
        lines.append(f"\nAccept ({Path(res['config']).stem}, standard: ratio ≤ {ACCEPT_WALL_RATIO}, "
                     f"Δ RSS ≤ +{ACCEPT_RSS_MB:.0f} MB, identical sims): **{res['accept_standard']}**\n")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", action="append", required=True, help="run.toml (repeatable)")
    ap.add_argument("--bin-legacy", required=True, help="pre-change spotlab-run (no --outputs)")
    ap.add_argument("--bin-new", required=True, help="spotlab-run with --outputs")
    ap.add_argument("--levels", type=lambda s: s.split(","), default=list(LEVELS))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--relocate", action="append", default=[], metavar="OLD=NEW")
    ap.add_argument("--keep-runs", action="store_true", help="keep every rep's run dir (default: rep 0)")
    args = ap.parse_args(argv)
    bad = [lv for lv in args.levels if lv not in LEVELS]
    if bad:
        ap.error(f"unknown levels {bad}")
    for b in (args.bin_legacy, args.bin_new):
        # Shipped untracked to burst workers, which do not keep the exec bit.
        if not os.access(b, os.X_OK):
            os.chmod(b, os.stat(b).st_mode | 0o755)
    pairs = default_relocations() + [tuple(x.split("=", 1)) for x in args.relocate]
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    meta = {"cpus": os.cpu_count(), "bin_legacy": args.bin_legacy, "bin_new": args.bin_new,
            "reps": args.reps, "levels": args.levels}
    results = [bench_config(Path(c).resolve(), args, pairs, out) for c in args.config]
    (out / "results.json").write_text(json.dumps({"meta": meta, "results": results}, indent=1) + "\n")
    t = table(results)
    (out / "table.md").write_text(t + "\n")
    print(t)
    return 0


if __name__ == "__main__":
    sys.exit(main())
