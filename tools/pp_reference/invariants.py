"""Structural checks on a pp_trace.v1 record list (reference or adapted simulator).

These are source-independent: they check §3.2 rules from the trace alone, so they
can run on the Rust trace too. Returns a list of violation strings (empty = OK).
"""
from __future__ import annotations

EPS = 1e-9


def check(records: list[dict]) -> list[str]:
    meta = next(r for r in records if r["type"] == "meta")
    P, Q = meta["P"], meta["Q"]
    asynch = meta.get("runner") == "async_v2"  # pp.md §3.3 A8 (DECISIONS.md D32)
    bud = meta.get("budgets", {})
    cap = min(bud.get("max_num_batched_tokens", 1 << 62), bud.get("max_num_scheduled_tokens", 1 << 62))
    batches = sorted((r for r in records if r["type"] == "batch"), key=lambda b: b["seq"])
    reqs = {r["id"]: r for r in records if r["type"] == "request"}
    errs: list[str] = []

    # FIFO depth, budgets, retirement order
    last_retire = -float("inf")
    for k, b in enumerate(batches):
        inflight = sum(1 for o in batches[:k] if o["retire_t"] > b["submit_t"] + EPS)
        if inflight >= Q:
            errs.append(f"batch {b['seq']}: submitted with {inflight} in flight (Q={Q})")
        if b["scheduled_tokens"] > cap:
            errs.append(f"batch {b['seq']}: {b['scheduled_tokens']} tokens > cap {cap}")
        if len({e["req"] for e in b["entries"]}) != len(b["entries"]):
            errs.append(f"batch {b['seq']}: request appears twice")
        if b["retire_t"] + EPS < last_retire:
            errs.append(f"batch {b['seq']}: retired out of order")
        last_retire = b["retire_t"]

    # stage serialisation and both hop fences
    if batches and batches[0].get("compute"):
        free_at = [-float("inf")] * P  # when each stage worker last became free
        for b in batches:
            c, hops = b["compute"], {h["boundary"]: h for h in b["hops"]}
            if c[0][0] + EPS < max(free_at[0], b["submit_t"]):
                errs.append(f"batch {b['seq']}: stage 0 starts before it is free")
            for s in range(P):
                tau = b["stage_tau"][s] if b.get("stage_tau") else b["tau"]
                if abs((c[s][1] - c[s][0]) - tau) > 1e-6 * max(1.0, tau):
                    errs.append(f"batch {b['seq']} stage {s}: compute != tau")
            for i in range(P - 1):
                h = hops.get(i)
                if h is None:
                    errs.append(f"batch {b['seq']}: missing hop {i}")
                    continue
                ready_rcv = free_at[i + 1]
                if h["start"] + EPS < c[i][1] or h["start"] + EPS < ready_rcv:
                    errs.append(f"batch {b['seq']} hop {i}: starts before both endpoints ready")
                if abs(c[i + 1][0] - h["end"]) > EPS:
                    errs.append(f"batch {b['seq']} stage {i+1}: compute not at hop end")
                if h.get("duration") is not None and abs(h["end"] - h["start"] - h["duration"]) > 1e-9:
                    errs.append(f"batch {b['seq']} hop {i}: end-start != duration")
            for s in range(P - 1):
                free_at[s] = hops[s]["end"] if s in hops else c[s][1]
            free_at[P - 1] = c[P - 1][1]
            if abs(b["retire_t"] - c[P - 1][1]) > EPS:
                errs.append(f"batch {b['seq']}: retire != last-stage completion")

    # per-request offsets and the sampled-token dependency
    by_req: dict[str, list] = {}
    for b in batches:
        for e in b["entries"]:
            by_req.setdefault(e["req"], []).append((b, e))
    for rid, items in by_req.items():
        r = reqs.get(rid)
        tokens = r["token_times"] if r else []
        for k, (b, e) in enumerate(items):
            # sampled-token dependency: every scheduled position must be known
            # (prompt or a token already delivered) when the batch is submitted; async V2
            # may run one placeholder position ahead per earlier entry still in flight
            if r is not None:
                known = r["prompt"] + sum(1 for t in tokens if t <= b["submit_t"] + EPS)
                if asynch:
                    known += sum(1 for b0, _ in items[:k] if b0["retire_t"] > b["submit_t"] + EPS)
                if e["start"] + e["count"] > known:
                    errs.append(f"{rid}: positions up to {e['start'] + e['count']} scheduled at "
                                f"{b['submit_t']} with only {known} known")
        for (b0, e0), (b1, e1) in zip(items, items[1:]):
            end0 = e0["start"] + e0["count"]
            if e1["start"] > end0:
                errs.append(f"{rid}: gap between offsets {e0['start']}+{e0['count']} and {e1['start']}")
            elif e1["start"] < end0 and not (r and r.get("preemptions", 0) > 0):
                # restarting below the frontier is only legal after a preemption
                errs.append(f"{rid}: offset {e1['start']} repeats positions without a preemption")
        if asynch:  # A8 decode cadence: a request's decodes are at least P steps apart
            dec = [b["step"] for b, e in items if e["count"] == 1 and r and e["start"] >= r["prompt"]]
            if any(q - p < P for p, q in zip(dec, dec[1:])):
                errs.append(f"{rid}: decodes closer than P = {P} steps ({dec[:8]})")
        if (r and r["status"] == "finished" and len(tokens) != r["output_target"]
                and not (r.get("length_capped") and len(tokens) < r["output_target"])):
            errs.append(f"{rid}: finished with {len(tokens)} != {r['output_target']} tokens")
        if r and any(b - a < -EPS for a, b in zip(tokens, tokens[1:])):
            errs.append(f"{rid}: token times not monotone")
    return errs
