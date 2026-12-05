"""§8.3 workload gate: compare a simulator event trace against the reference.

    python -m tools.pp_reference.compare REF SIM [--sim-format reference|spotlab]
                                         [--events] [--json OUT]

REF and SIM are pp_trace.v1 JSONL files, or directories whose `*.jsonl` files are
paired by file name. The gate (pp.md §8.3) per workload case:

* TTFT (non-long prompts) and inter-token intervals: absolute relative error
  |sim - ref| / ref, paired per request (TTFT) or per (request, token index) (ITL),
  must be <= 10 % at p50 and <= 25 % at p95 (DECISIONS.md D16);
* long-prompt TTFT (prompt >= meta.long_prompt_tokens) is its own stratum with the
  same thresholds;
* throughput and occupancy are reported alongside, not gated;
* with --events, deterministic event equality: submitted entries/offsets, hop
  starts/finishes, wire bytes and retirements, batch by batch (for §8.3 fixtures).

Exit status 1 when any gated stratum fails.

Adapter point: `ADAPTERS[name](records) -> records` converts a foreign trace into
pp_trace.v1 records (README.md "Trace schema"). `spotlab` is the slot for the Rust
side; it currently passes through records that already follow pp_trace.v1.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from .invariants import check as check_invariants
from .sim import summarize

P50_MAX, P95_MAX = 0.10, 0.25
EVENT_TOL = 1e-9


# ---- loading / adapters -------------------------------------------------------
def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def adapt_reference(records: list[dict]) -> list[dict]:
    return records


def adapt_spotlab(records: list[dict]) -> list[dict]:
    """ADAPTER POINT for the Rust simulator's PP trace.

    Map the simulator's per-batch and per-request records onto pp_trace.v1 here
    (field list in README.md). Until the Rust emitter exists, records that already
    carry `type` in {meta,batch,request} pass through unchanged; anything else is
    rejected so a format drift cannot silently pass the gate."""
    known = {"meta", "batch", "request", "sched", "summary"}
    bad = {r.get("type") for r in records} - known
    if bad:
        raise ValueError(f"spotlab adapter: unmapped record types {sorted(map(str, bad))}; "
                         "extend adapt_spotlab()")
    return records


ADAPTERS = {"reference": adapt_reference, "spotlab": adapt_spotlab}


class Trace:
    def __init__(self, records: list[dict]):
        self.records = records
        self.meta = next((r for r in records if r["type"] == "meta"), {})
        self.batches = sorted((r for r in records if r["type"] == "batch"), key=lambda b: b["seq"])
        self.requests = {r["id"]: r for r in records if r["type"] == "request"}
        P = self.meta.get("P", 1)
        self.summary = summarize(self.batches, list(self.requests.values()), P)

    @property
    def case(self) -> str:
        return self.meta.get("case", "unnamed")


def load_trace(path, fmt: str = "reference") -> Trace:
    return Trace(ADAPTERS[fmt](read_jsonl(path)))


# ---- statistics -----------------------------------------------------------------
def quantile(xs: list[float], q: float) -> float:
    """Linear-interpolated quantile (numpy 'linear')."""
    if not xs:
        return float("nan")
    s = sorted(xs)
    pos = q * (len(s) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def rel_err(sim: float, ref: float) -> float:
    if ref == 0:
        return 0.0 if sim == 0 else float("inf")
    return abs(sim - ref) / abs(ref)


def _stratum(pairs: list[tuple[float, float]], unmatched: int) -> dict:
    errs = [rel_err(s, r) for r, s in pairs]
    refs = [r for r, _ in pairs]
    sims = [s for _, s in pairs]
    out = {"n": len(pairs), "unmatched": unmatched}
    if not pairs:
        out.update(applicable=False, passed=True)
        return out
    p50, p95 = quantile(errs, 0.5), quantile(errs, 0.95)
    out.update(
        applicable=True, err_p50=p50, err_p95=p95,
        passed=(p50 <= P50_MAX and p95 <= P95_MAX and unmatched == 0),
        ref_p50=quantile(refs, 0.5), sim_p50=quantile(sims, 0.5),
        ref_p95=quantile(refs, 0.95), sim_p95=quantile(sims, 0.95),
        quantile_err_p50=rel_err(quantile(sims, 0.5), quantile(refs, 0.5)),
        quantile_err_p95=rel_err(quantile(sims, 0.95), quantile(refs, 0.95)),
    )
    return out


def gate(ref: Trace, sim: Trace) -> dict:
    long_tok = ref.meta.get("long_prompt_tokens", 262_144)
    ttft, ttft_long, itl = [], [], []
    miss = {"ttft": 0, "ttft_long": 0, "itl": 0}
    for rid, r in ref.requests.items():
        s = sim.requests.get(rid)
        long = r["prompt"] >= long_tok
        key = "ttft_long" if long else "ttft"
        if r.get("ttft") is not None:
            if s is None or s.get("ttft") is None:
                miss[key] += 1
            else:
                (ttft_long if long else ttft).append((r["ttft"], s["ttft"]))
        r_itl = r.get("itl") or []
        s_itl = (s.get("itl") or []) if s else []
        itl.extend(zip(r_itl, s_itl))
        miss["itl"] += abs(len(r_itl) - len(s_itl))
    strata = {"ttft": _stratum(ttft, miss["ttft"]),
              "ttft_long": _stratum(ttft_long, miss["ttft_long"]),
              "itl": _stratum(itl, miss["itl"])}
    rs, ss = ref.summary, sim.summary
    side = {}
    for k in ("output_throughput_tok_s", "scheduled_throughput_tok_s", "mean_fifo_depth", "makespan"):
        if k in rs and k in ss:
            side[k] = {"ref": rs[k], "sim": ss[k], "rel_err": rel_err(ss[k], rs[k])}
    for k in ("stage_busy_frac", "hop_busy_frac"):
        if k in rs and k in ss:
            side[k] = {"ref": rs[k], "sim": ss[k]}
    return {"case": ref.case, "passed": all(v["passed"] for v in strata.values()),
            "strata": strata, "throughput_occupancy": side}


# ---- deterministic event comparison ----------------------------------------------
def _entry_key(e: dict) -> tuple:
    return (e["req"], e.get("attempt", 0), e["start"], e["count"])


def compare_events(ref: Trace, sim: Trace, tol: float = EVENT_TOL) -> dict:
    """Batch-by-batch equality of submitted entries, hop timing, wire bytes and
    retirement. Returns {"equal": bool, "mismatches": [...] (first 20)}."""
    mism = []
    if len(ref.batches) != len(sim.batches):
        mism.append(f"batch count {len(ref.batches)} vs {len(sim.batches)}")

    def close(a, b):
        return (a is None and b is None) or (
            a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(a)))

    for rb, sb in zip(ref.batches, sim.batches):
        k = rb["seq"]
        if sorted(map(_entry_key, rb["entries"])) != sorted(map(_entry_key, sb["entries"])):
            mism.append(f"batch {k}: entries {rb['entries']} vs {sb['entries']}")
        if not close(rb["submit_t"], sb["submit_t"]):
            mism.append(f"batch {k}: submit_t {rb['submit_t']} vs {sb['submit_t']}")
        if not close(rb["retire_t"], sb["retire_t"]):
            mism.append(f"batch {k}: retire_t {rb['retire_t']} vs {sb['retire_t']}")
        rh = {h["boundary"]: h for h in rb.get("hops", [])}
        sh = {h["boundary"]: h for h in sb.get("hops", [])}
        if set(rh) != set(sh):
            mism.append(f"batch {k}: hop boundaries {sorted(rh)} vs {sorted(sh)}")
        for i in sorted(set(rh) & set(sh)):
            for f in ("start", "end"):
                if not close(rh[i][f], sh[i][f]):
                    mism.append(f"batch {k} hop {i}: {f} {rh[i][f]} vs {sh[i][f]}")
            if rh[i]["wire_bytes"] != sh[i]["wire_bytes"]:
                mism.append(f"batch {k} hop {i}: wire_bytes {rh[i]['wire_bytes']} vs {sh[i]['wire_bytes']}")
    return {"equal": not mism, "mismatches": mism[:20], "num_mismatches": len(mism)}


# ---- CLI ---------------------------------------------------------------------------
def _pairs(ref: Path, sim: Path) -> list[tuple[Path, Path]]:
    if ref.is_dir() != sim.is_dir():
        raise SystemExit("REF and SIM must both be files or both be directories")
    if not ref.is_dir():
        return [(ref, sim)]
    out = []
    for r in sorted(ref.glob("*.jsonl")):
        s = sim / r.name
        if not s.exists():
            raise SystemExit(f"missing simulator trace for {r.name}")
        out.append((r, s))
    return out


def _fmt(st: dict) -> str:
    if not st.get("applicable"):
        return f"n/a (n={st['n']}, unmatched={st['unmatched']})"
    mark = "PASS" if st["passed"] else "FAIL"
    return (f"{mark} n={st['n']} err p50={st['err_p50']:.4f} p95={st['err_p95']:.4f} "
            f"(ref p50={st['ref_p50']:.4g} sim p50={st['sim_p50']:.4g}; unmatched={st['unmatched']})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.pp_reference.compare", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("sim")
    ap.add_argument("--sim-format", default="reference", choices=sorted(ADAPTERS))
    ap.add_argument("--events", action="store_true", help="also require batch-level event equality")
    ap.add_argument("--invariants", action="store_true", help="also run structural checks on SIM")
    ap.add_argument("--json", help="write the full report as JSON here")
    args = ap.parse_args(argv)
    report, ok = [], True
    for rp, sp in _pairs(Path(args.ref), Path(args.sim)):
        ref, sim = load_trace(rp), load_trace(sp, args.sim_format)
        g = gate(ref, sim)
        if args.events:
            g["events"] = compare_events(ref, sim)
            g["passed"] = g["passed"] and g["events"]["equal"]
        if args.invariants:
            g["invariant_violations"] = check_invariants(sim.records)[:20]
            g["passed"] = g["passed"] and not g["invariant_violations"]
        ok = ok and g["passed"]
        report.append(g)
        print(f"[{g['case']}] {'PASS' if g['passed'] else 'FAIL'}  ({rp.name})")
        for name in ("ttft", "ttft_long", "itl"):
            print(f"  {name:9s} {_fmt(g['strata'][name])}")
        for k, v in g["throughput_occupancy"].items():
            if "rel_err" in v:
                print(f"  {k}: ref={v['ref']:.4g} sim={v['sim']:.4g} rel_err={v['rel_err']:.4f}")
        if "events" in g:
            ev = g["events"]
            print(f"  events: {'equal' if ev['equal'] else f'{ev['num_mismatches']} mismatches'}")
            for m in ev["mismatches"][:5]:
                print(f"    {m}")
        for v in g.get("invariant_violations", [])[:5]:
            print(f"  invariant: {v}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
