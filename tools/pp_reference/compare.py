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


def adapt_reference(records: list[dict], spec: dict | None = None) -> list[dict]:
    return records


def adapt_spotlab(records: list[dict], spec: dict | None = None) -> list[dict]:
    """Map the Rust simulator's `SPOTLAB_PP_TRACE` JSONL onto pp_trace.v1.

    Rust records carry `kind` (`batch` | `request` | `meta`):

    * batch: `seq`, `submit`, `tau`, `entries` as `[request, attempt, start, positions]`,
      `hops[{boundary, start, end, wire_bytes}]`, `retire` (null if dropped), plus `pool` and
      `worker_id`; optionally `compute` (per-stage [start, end]).
    * request: `request_id`, `arrival`, `token_times`, `ttft`, `itl`; optionally `prompt` and
      `output_target`.
    * meta (optional): `P`, `Q`, `budgets`.
    * handoff (P/D runs with full outputs): per-leg hand-off bytes, compared by the P/D gate
      (``gate_run.run_pd_case``); not part of pp_trace.v1, so dropped here.

    Fields the trace does not carry are taken from `spec` (the shared reference spec the gate
    driver wrote for both sides) and listed in `meta.missing_fields`, so a report shows what was
    derived rather than observed:

    * `scheduled_tokens` = sum of entry positions (always derivable);
    * `compute` (absent): stage s > 0 starts at its inbound hop end (the receiver computes as
      soon as the hop lands, §3.2), stage 0 ends at its outbound hop start at the latest; each
      lasts `tau`. Only durations feed occupancy, and those are exact;
    * request `prompt`/`output_target`/`status` from the spec's arrivals; without a spec,
      `prompt` is null and `status` is `finished` when tokens were committed;
    * `seq` is renumbered 0.. in Rust submission order (the reference counts real batches only,
      as Rust does).

    Records that already carry `type` (pp_trace.v1) pass through unchanged. Anything else is
    rejected so a format drift cannot silently pass the gate."""
    known_v1 = {"meta", "batch", "request", "sched", "summary"}
    if all("type" in r for r in records):
        bad = {r.get("type") for r in records} - known_v1
        if bad:
            raise ValueError(f"spotlab adapter: unmapped record types {sorted(map(str, bad))}")
        return records
    records = [r for r in records if r.get("kind") != "handoff"]
    bad = {r.get("kind") for r in records if "type" not in r} - {"batch", "request", "meta"}
    if bad:
        raise ValueError(f"spotlab adapter: unmapped record kinds {sorted(map(str, bad))}; "
                         "extend adapt_spotlab()")
    spec = spec or {}
    missing: set[str] = set()

    def rid_of(x: str) -> str:
        # Rust runtime ids are "<copy or draw index>/<workload id>" (spotlab::workload)
        head, sep, tail = x.partition("/")
        return tail if sep and head.isdigit() else x

    rmeta = next((r for r in records if r.get("kind") == "meta"), {})
    P = rmeta.get("P", spec.get("pipeline", {}).get("P"))
    Q = rmeta.get("Q", spec.get("pipeline", {}).get("Q", P))
    if "P" not in rmeta:
        missing.add("meta.P")
    if "Q" not in rmeta:
        missing.add("meta.Q")
    budgets = rmeta.get("budgets")
    if budgets is None:
        missing.add("meta.budgets")
        budgets = spec.get("budgets", {})
    workers = {(r.get("pool"), r.get("worker_id")) for r in records if r.get("kind") == "batch"}
    if len(workers) > 1:
        raise ValueError(f"spotlab adapter: {len(workers)} PP workers in one trace; the gate "
                         "compares one replica")
    meta = {"type": "meta", "schema": "pp_trace.v1", "source": "spotlab",
            "case": spec.get("case", rmeta.get("case", "unnamed")), "P": P, "Q": Q,
            **({"runner": rmeta["runner"]} if rmeta.get("runner") else {}),
            "long_prompt_tokens": spec.get("long_prompt_tokens",
                                           rmeta.get("long_prompt_tokens", 262_144)),
            "budgets": budgets}
    out: list[dict] = [meta]
    batches = sorted((r for r in records if r.get("kind") == "batch"), key=lambda b: b["seq"])
    rates = []
    kseq = {b["seq"]: k for k, b in enumerate(batches)}  # Rust seq -> trace index (ring_dep)
    for k, b in enumerate(batches):
        # Rust `attempt` is the 1-based submission (replay) attempt; pp_trace.v1 counts from 0.
        # Neither is the preemption epoch.
        entries = [{"req": rid_of(e[0]), "attempt": e[1] - 1, "start": e[2], "count": e[3]}
                   for e in b["entries"]]
        hops = []
        for h in sorted(b.get("hops", []), key=lambda h: h["boundary"]):
            hh = {"boundary": h["boundary"], "start": h["start"], "end": h["end"],
                  "wire_bytes": h["wire_bytes"]}
            if h["end"] is not None:
                hh["duration"] = h["end"] - h["start"]
                lam = spec.get("network", {}).get("hop_latency_s")
                if lam is not None and hh["duration"] > lam and h["wire_bytes"]:
                    rates.append(h["wire_bytes"] / (hh["duration"] - lam))
            hops.append(hh)
        tau = b["tau"]
        stage_tau = b.get("stage_tau")  # per-stage timing only
        if "compute" in b:
            compute = [list(c) if c is not None else [None, None] for c in b["compute"]]
        else:
            missing.add("batch.compute")
            by = {h["boundary"]: h for h in hops}
            compute = []
            for s in range(P or 0):
                if s == 0:
                    end = by[0]["start"] if 0 in by and P > 1 else b.get("retire")
                    # stage 0 may finish before its hop starts (receiver busy): duration only
                    t0 = stage_tau[0] if stage_tau else tau
                    compute.append([None if end is None else end - t0, end])
                else:
                    st = by.get(s - 1, {}).get("end")
                    ts = stage_tau[s] if stage_tau else tau
                    compute.append([st, None if st is None else st + ts])
        out.append({"type": "batch", "seq": k, "rust_seq": b["seq"], "submit_t": b["submit"],
                    "entries": entries, "scheduled_tokens": sum(e["count"] for e in entries),
                    "tau": tau, **({"stage_tau": stage_tau} if stage_tau else {}),
                    # async V2 (pp.md §3.3 A8, DECISIONS.md D32): scheduler step, ring wait
                    **({} if b.get("step") is None else
                       {"step": b["step"], "ring_dep": None if b.get("ring_dep") is None
                        else kseq[b["ring_dep"]]}),
                    "compute": compute, "hops": hops, "retire_t": b.get("retire")})
    if rates:
        meta["observed_link_rate_Bps"] = {"min": min(rates), "max": max(rates)}
    arr = {a["id"]: a for a in spec.get("arrivals", [])}
    # A8: under async V2 a request also finishes at max_model_len (vLLM check_stop)
    mml = (spec.get("budgets") or {}).get("max_model_len") \
        if (spec.get("pipeline") or {}).get("runner") == "async_v2" else None
    for r in records:
        if r.get("kind") != "request":
            continue
        rid = rid_of(r["request_id"])
        tt = list(r.get("token_times") or [])
        a = arr.get(rid, {})
        prompt = r.get("prompt", a.get("prompt"))
        target = r.get("output_target", a.get("output"))
        if "prompt" not in r:
            missing.add("request.prompt")
        if "output_target" not in r:
            missing.add("request.output_target")
        if "status" in r:
            status = r["status"]
        else:
            missing.add("request.status")
            capped = mml is not None and prompt is not None and tt and prompt + len(tt) >= mml
            status = "finished" if tt and (target is None or len(tt) >= target or capped) else (
                "cancelled" if tt or a.get("timeout_s") is not None else "unfinished")
        out.append({"type": "request", "id": rid, "arrival": r["arrival"], "prompt": prompt,
                    "output_target": target, "status": status, "token_times": tt,
                    "ttft": (tt[0] - r["arrival"]) if tt else None,
                    "itl": [q - p for p, q in zip(tt, tt[1:])],
                    "preemptions": r.get("preemptions", 0)})
    meta["missing_fields"] = sorted(missing)
    return out


ADAPTERS = {"reference": adapt_reference, "spotlab": adapt_spotlab}


class Trace:
    def __init__(self, records: list[dict]):
        self.records = records
        self.meta = next((r for r in records if r["type"] == "meta"), {})
        self.batches = sorted((r for r in records if r["type"] == "batch"), key=lambda b: b["seq"])
        self.requests = {r["id"]: r for r in records if r["type"] == "request"}
        P = self.meta.get("P", 1)
        # batches dropped before retirement (retire_t null) carry no retirement edge
        done = [b for b in self.batches if b.get("retire_t") is not None]
        self.summary = summarize(done, list(self.requests.values()), P)
        self.dropped_batches = len(self.batches) - len(done)

    @property
    def case(self) -> str:
        return self.meta.get("case", "unnamed")


def load_trace(path, fmt: str = "reference", spec: dict | None = None) -> Trace:
    recs = read_jsonl(path)
    return Trace(adapt_spotlab(recs, spec) if fmt == "spotlab" else ADAPTERS[fmt](recs))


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
        # nothing paired: passes only if nothing was missing on the simulator side
        out.update(applicable=False, passed=unmatched == 0)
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
    # completion: every reference request (whatever its outcome) must appear in the simulator
    # with the same arrival, the same number of committed tokens (zero included: a cancelled or
    # rejected request that gains a token fails) and the same terminal status. A missing record
    # fails even when the request has no TTFT/ITL. When the simulator trace carries no status
    # (the adapter derives it), only finished vs not finished is compared.
    status_observed = "request.status" not in (sim.meta.get("missing_fields") or [])
    incomplete = []
    for rid, r in ref.requests.items():
        s = sim.requests.get(rid)
        n_ref = len(r.get("token_times") or [])
        if s is None:
            incomplete.append({"id": rid, "why": "missing", "ref_tokens": n_ref,
                               "ref_status": r.get("status")})
            continue
        n_sim = len(s.get("token_times") or [])
        why = []
        if n_sim != n_ref:
            why.append(f"tokens {n_ref} vs {n_sim}")
        if abs(r["arrival"] - s["arrival"]) > EVENT_TOL * max(1.0, abs(r["arrival"])):
            why.append(f"arrival {r['arrival']} vs {s['arrival']}")
        rs_, ss_ = r.get("status"), s.get("status")
        same = rs_ == ss_ if status_observed else (rs_ == "finished") == (ss_ == "finished")
        if not same:
            why.append(f"status {rs_} vs {ss_}")
        if why:
            incomplete.append({"id": rid, "why": "; ".join(why)})
    extra = sorted(set(sim.requests) - set(ref.requests))
    strata["completion"] = {"n": len(ref.requests), "unmatched": len(incomplete) + len(extra),
                            "applicable": True, "passed": not incomplete and not extra,
                            "status_observed": status_observed,
                            "incomplete": incomplete[:20], "unknown_sim_requests": extra[:20]}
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
    retirement, plus per-stage compute [start, end] when the simulator trace records it
    (derived compute intervals are not evidence and are skipped; `compute_compared` says
    which). Returns {"equal": bool, "mismatches": [...] (first 20), ...}."""
    mism = []
    compute_observed = "batch.compute" not in (sim.meta.get("missing_fields") or [])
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
        for f in ("step", "ring_dep"):  # async V2 only (absent under sync on both sides)
            if rb.get(f) != sb.get(f):
                mism.append(f"batch {k}: {f} {rb.get(f)} vs {sb.get(f)}")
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
        if compute_observed:
            rc, sc = rb.get("compute") or [], sb.get("compute") or []
            if len(rc) != len(sc):
                mism.append(f"batch {k}: compute stages {len(rc)} vs {len(sc)}")
            for st, (a, b) in enumerate(zip(rc, sc)):
                for j, f in enumerate(("start", "end")):
                    if not close(a[j], b[j]):
                        mism.append(f"batch {k} stage {st}: compute {f} {a[j]} vs {b[j]}")
    return {"equal": not mism, "mismatches": mism[:20], "num_mismatches": len(mism),
            "compute_compared": compute_observed}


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
    ap.add_argument("--spec", help="shared spec JSON (fills fields the spotlab trace lacks)")
    args = ap.parse_args(argv)
    report, ok = [], True
    for rp, sp in _pairs(Path(args.ref), Path(args.sim)):
        spec = json.loads(Path(args.spec).read_text()) if args.spec else None
        ref, sim = load_trace(rp), load_trace(sp, args.sim_format, spec)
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
        comp = g["strata"]["completion"]
        if not comp["passed"]:
            print(f"  completion FAIL incomplete={comp['incomplete'][:5]} "
                  f"unknown={comp['unknown_sim_requests'][:5]}")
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
