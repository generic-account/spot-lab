#!/usr/bin/env python3
"""Join an AgentX failure-free run: AISim weka replay (RUN/aisim) vs
``spotlab-run`` (RUN/il, ``requests.jsonl.zst``).

    python -I tools/validation/agentx_join.py RUN

Requests are matched by (input_tokens, output_tokens), ties broken by
arrival order on each side (AISim's request ids are hashed play/stream keys;
the lengths of an AgentX request are near-unique). Writes
``RUN/comparison.{json,md}`` and ``RUN/validation.jsonl``.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ff_compare import quantiles  # noqa: E402


def main() -> int:
    run = Path(sys.argv[1])
    ai = [json.loads(x) for x in (run / "aisim" / "requests.jsonl").read_text().splitlines() if x.strip()]
    raw = subprocess.run(["zstd", "-dc", str(run / "il" / "requests.jsonl.zst")], capture_output=True,
                         text=True, check=True).stdout
    il = [json.loads(x) for x in raw.splitlines() if x.strip()]
    bad = [r for r in ai if r.get("terminal_status") != "completed"]
    if bad:
        raise SystemExit(f"{len(bad)} AISim requests not completed")
    a_by = defaultdict(list)
    for r in ai:
        a_by[(r["input_length"], r["requested_output_length"])].append(r)
    i_by = defaultdict(list)
    for r in il:
        # Output requested = delivered in a failure-free run.
        i_by[(r["input_tokens"], r["output_tokens_delivered"])].append(r)
    rows, unmatched = [], 0
    for k, xs in a_by.items():
        ys = i_by.get(k, [])
        if len(xs) != len(ys):
            unmatched += abs(len(xs) - len(ys))
        xs = sorted(xs, key=lambda r: r["arrival_time_ms"])
        ys = sorted(ys, key=lambda r: r["release_s"])
        for a, b in zip(xs, ys):
            out = k[1]
            a_tpot = a["itl_ms"] / 1000.0 if out > 1 and a["itl_ms"] is not None else None
            cached_il = (b.get("cached_tokens_per_attempt") or [0])[-1]
            rows.append({
                "input_tokens": k[0], "output_tokens": out,
                "arrival_s": {"aisim": a["arrival_time_ms"] / 1000.0, "il": b["release_s"]},
                "ttft_s": {"aisim": a["ttft_ms"] / 1000.0, "il": b["ttft_s"]},
                "tpot_s": {"aisim": a_tpot, "il": b["tpot_s"]},
                "e2e_s": {"aisim": a["e2e_latency_ms"] / 1000.0, "il": b["e2e_s"]},
                "cached": {"aisim": a["reused_input_tokens"], "il": cached_il},
                "preempted": {"aisim": a["readmission_count"], "il": max(0, b.get("attempts", 1) - 1)},
                "il_id": b["id"],
            })
    with (run / "validation.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    def side(m, s):
        return [r[m][s] for r in rows if r[m][s] is not None]

    res = {"matched": len(rows), "aisim_requests": len(ai), "il_requests": len(il), "unmatched": unmatched}
    for m in ("ttft_s", "tpot_s", "e2e_s", "arrival_s"):
        qa, qi = quantiles(side(m, "aisim")), quantiles(side(m, "il"))
        res[m] = {"aisim": qa, "il": qi,
                  "delta_pct": {q: (qi[q] - qa[q]) / qa[q] * 100 if qa.get(q) else None
                                for q in ("mean", "p50", "p90", "p99")}}
        errs = [abs(r[m]["il"] - r[m]["aisim"]) / r[m]["aisim"] for r in rows
                if r[m]["aisim"] and r[m]["il"] is not None and r[m]["aisim"] > 0]
        res[m]["abs_rel_err"] = quantiles(errs)
    exact = sum(1 for r in rows if abs(r["ttft_s"]["il"] - r["ttft_s"]["aisim"]) < 1e-6
                and abs(r["e2e_s"]["il"] - r["e2e_s"]["aisim"]) < 1e-6)
    res["exact_frac"] = exact / max(len(rows), 1)
    ca, ci = sum(side("cached", "aisim")), sum(side("cached", "il"))
    tot = sum(r["input_tokens"] for r in rows)
    res["prefix_hit_rate"] = {"aisim": ca / tot, "il": ci / tot}
    res["cached_identical_frac"] = sum(1 for r in rows if r["cached"]["aisim"] == r["cached"]["il"]) / max(len(rows), 1)
    res["preemptions"] = {"aisim_readmissions": sum(side("preempted", "aisim")),
                          "il_preemptions": sum(side("preempted", "il"))}
    makespan = {s: max(r["arrival_s"][s] + r["e2e_s"][s] for r in rows) for s in ("aisim", "il")}
    res["makespan_s"] = makespan
    (run / "comparison.json").write_text(json.dumps(res, indent=1) + "\n")
    md = [f"# {run.name}", "", f"matched {len(rows)} / AISim {len(ai)} / IL {len(il)} (unmatched {unmatched})", "",
          "| Metric | AISim mean / p50 / p90 / p99 | IL mean / p50 / p90 / p99 | delta % mean / p50 / p90 / p99 |",
          "|---|---|---|---|"]
    for m in ("ttft_s", "tpot_s", "e2e_s"):
        qa, qi, d = res[m]["aisim"], res[m]["il"], res[m]["delta_pct"]
        f = lambda q: " / ".join(f"{q.get(k, math.nan):.4g}" for k in ("mean", "p50", "p90", "p99"))  # noqa: E731
        md.append(f"| {m} | {f(qa)} | {f(qi)} | " + " / ".join(
            "n/a" if d[k] is None else f"{d[k]:+.2f}" for k in ("mean", "p50", "p90", "p99")) + " |")
    md += ["", f"exact (TTFT and E2E within 1 us): {res['exact_frac']:.1%}",
           f"prefix hit rate AISim / IL: {res['prefix_hit_rate']['aisim']:.4f} / {res['prefix_hit_rate']['il']:.4f}",
           f"cached tokens identical: {res['cached_identical_frac']:.1%}",
           f"preemptions AISim readmissions / IL: {res['preemptions']['aisim_readmissions']} / "
           f"{res['preemptions']['il_preemptions']}",
           f"makespan AISim / IL: {makespan['aisim']:.1f} / {makespan['il']:.1f} s",
           f"abs rel err TTFT p50/p99: {res['ttft_s']['abs_rel_err'].get('p50', 0):.4f} / "
           f"{res['ttft_s']['abs_rel_err'].get('p99', 0):.4f}; E2E p50/p99: "
           f"{res['e2e_s']['abs_rel_err'].get('p50', 0):.4f} / {res['e2e_s']['abs_rel_err'].get('p99', 0):.4f}"]
    (run / "comparison.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
