"""Stage-event reference model for PP (docs/design/pp.md §3.2, §8.3 item 3).

Independent of the Rust implementation: one scheduler, one logical KV space, a
bounded FIFO of at most Q submitted batches, and P serial stage workers. Each
worker runs `[recv b] compute b [send b]` per batch in submission order; a hop on
boundary i starts only when stage i has finished computing that batch *and*
stage i+1 is ready to receive it (both endpoint fences). Batches retire in
submission order at final-stage completion. Interpretation choices are recorded
in DECISIONS.md (tags D1..).

Timestamp phases (pp.md §6.2): complete (compute/hop completions, retirements),
settle (timeouts, then arrivals), start (batch formation, stage computes, hops),
repeated until no zero-duration completion remains at the timestamp.
"""
from __future__ import annotations

import heapq
import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from .kv import KVManager
from .spec import Arrival, Spec

SCHEMA = "pp_trace.v1"

# event priorities within one timestamp
_COMPLETE, _TIMEOUT, _ARRIVAL = 0, 1, 2


@dataclass(eq=False)
class Req:
    id: str
    arrival: float
    prompt: int
    max_out: int
    prefix_id: str | None = None
    prefix_len: int = 0
    timeout_at: float | None = None
    client: int | None = None
    attempt: int = 0
    state: str = "new"  # waiting | running | finished | cancelled | rejected
    out_times: list = field(default_factory=list)
    scheduled: int = 0  # scheduled frontier (vLLM num_computed_tokens)
    committed: int = 0  # committed frontier (advanced at retirement)
    blocks: list = field(default_factory=list)
    published: int = 0  # blocks [0, published) carry a published hash
    inflight: int = 0  # outstanding batch entries (pins)
    preemptions: int = 0
    admitted_at: list = field(default_factory=list)
    cached_at_admit: list = field(default_factory=list)

    @property
    def known(self) -> int:
        """vLLM request.num_tokens: prompt plus committed output."""
        return self.prompt + len(self.out_times)

    def block_hash(self, i: int, bs: int):
        if self.prefix_id is not None and (i + 1) * bs <= self.prefix_len:
            return ("p", self.prefix_id, i)
        return ("r", self.id, i)


@dataclass(eq=False)
class Entry:
    req: Req
    attempt: int
    start: int
    count: int
    kind: str
    new_blocks: int
    pinned_blocks: int

    def to_json(self) -> dict:
        return {"req": self.req.id, "attempt": self.attempt, "start": self.start,
                "count": self.count, "kind": self.kind, "new_blocks": self.new_blocks,
                "pinned_blocks": self.pinned_blocks}


@dataclass(eq=False)
class Batch:
    seq: int
    submit_t: float
    entries: list
    T: float
    tau: float
    rows: int
    graph: str
    wire_bytes: int
    compute: list
    hops: list
    retire_t: float | None = None

    @property
    def scheduled_tokens(self) -> int:
        return sum(e.count for e in self.entries)

    def to_json(self) -> dict:
        return {"type": "batch", "seq": self.seq, "submit_t": self.submit_t,
                "entries": [e.to_json() for e in self.entries],
                "scheduled_tokens": self.scheduled_tokens, "rows": self.rows,
                "graph": self.graph, "T": self.T, "tau": self.tau,
                "compute": self.compute, "hops": self.hops, "retire_t": self.retire_t}


@dataclass
class Stage:
    state: str = "idle"  # idle | compute | send_wait | hop
    nxt: int = 0  # index of the next batch this stage processes


def dispatch_rows(spec_net, entries) -> tuple[int, str]:
    """Transmitted rows from the pinned CUDA-graph dispatch (pp.md §2.5, §3.2)."""
    n = sum(e.count for e in entries)
    mode = spec_net.graph_mode
    if mode == "eager":
        return n, "eager"
    uniform = all(e.count == 1 for e in entries)  # uniform_decode_query_len = 1
    full_ok = uniform and mode in ("full_and_piecewise", "full_decode_only")
    pw_ok = mode in ("full_and_piecewise", "piecewise")
    if full_ok or pw_ok:
        for c in spec_net.capture_sizes:
            if c >= n:
                return c, "full" if full_ok else "piecewise"
    return n, "eager"


def wire_bytes(spec_net, rows: int) -> int:
    """Bytes on the wire per boundary, summed over TP rank slices (pp.md §3.2)."""
    return spec_net.tensors * rows * spec_net.hidden * spec_net.dtype_bytes


class Sim:
    def __init__(self, spec: Spec):
        self.spec = spec
        self.kv = KVManager(spec.num_blocks, spec.block_size, spec.prefix_caching)
        self.P, self.Q = spec.P, spec.Q
        self.stages = [Stage() for _ in range(self.P)]
        self.batches: list[Batch] = []
        self.fifo: deque[Batch] = deque()
        self.running: list[Req] = []
        self.waiting: deque[Req] = deque()
        self.reqs: dict[str, Req] = {}
        self.heap: list = []
        self._seq = 0
        self.dirty = True
        self.blocked = False  # engine.loop = block_on_head
        self.sched_log: list[dict] = []
        self.depth_log: list[tuple[float, int]] = []
        self.now = 0.0
        self._client_left: dict[int, int] = {}

    # ---- event queue -----------------------------------------------------
    def _push(self, t: float, prio: int, kind: str, payload) -> None:
        self._seq += 1
        heapq.heappush(self.heap, (t, prio, self._seq, kind, payload))

    def _log(self, event: str, req: Req | None = None, **kw) -> None:
        rec = {"type": "sched", "t": self.now, "event": event}
        if req is not None:
            rec["req"] = req.id
        rec.update(kw)
        self.sched_log.append(rec)

    # ---- request lifecycle -----------------------------------------------
    def _arrive(self, a: Arrival, client: int | None = None) -> None:
        r = Req(a.id, a.t, a.prompt, a.output, a.prefix_id, a.prefix_len,
                None if a.timeout_s is None else a.t + a.timeout_s, client)
        self.reqs[r.id] = r
        total = r.prompt + r.max_out
        mml = self.spec.max_model_len
        if (mml is not None and total > mml) or self.kv.blocks_for(total) > self.kv.num_blocks:
            r.state = "rejected"
            self._log("reject", r)
            self._client_next(r)
            return
        r.state = "waiting"
        self.waiting.append(r)
        if r.timeout_at is not None:
            self._push(r.timeout_at, _TIMEOUT, "timeout", r)
        self.dirty = True

    def _client_next(self, r: Req) -> None:
        c = r.client
        if c is None or self._client_left.get(c, 0) <= 0:
            return
        cl = self.spec.clients
        k = cl.requests_per_client - self._client_left[c]
        self._client_left[c] -= 1
        a = Arrival(f"c{c}_{k}", self.now + cl.think_s, cl.prompt, cl.output,
                    cl.prefix_id, cl.prefix_len)
        self._push(a.t, _ARRIVAL, "arrival", (a, c))

    def _release_blocks(self, r: Req) -> None:
        if r.blocks:
            self.kv.release(r.blocks)
            r.blocks = []
        r.published = 0

    def _cancel(self, r: Req) -> None:
        if r.state not in ("waiting", "running"):
            return
        if r.state == "waiting":
            self.waiting.remove(r)
            self._release_blocks(r)  # a waiting request holds none; defensive
        else:
            self.running.remove(r)
            if r.inflight == 0:
                self._release_blocks(r)
        r.state = "cancelled"
        self._log("cancel", r, inflight=r.inflight)
        self.dirty = True
        self._client_next(r)

    def _preempt(self, r: Req) -> None:
        self.running.remove(r)
        self._release_blocks(r)
        r.scheduled = r.committed = 0
        r.preemptions += 1
        r.state = "waiting"
        self.waiting.appendleft(r)
        self._log("preempt", r, committed_output=len(r.out_times))

    # ---- batch formation (pp.md §3.2 budgets / eligibility / KV pressure) --
    def form_batch(self) -> list[Entry]:
        sp = self.spec
        kv = self.kv
        in_budget = sp.max_num_batched_tokens
        sc_budget = sp.max_num_scheduled_tokens
        thr = sp.long_prefill_token_threshold
        thr_on = thr > 0 and len(self.running) + len(self.waiting) > 1
        picks: list[tuple[Req, int, int, int]] = []  # (req, start, count, new_blocks)
        selected: set[int] = set()
        preempted = stalled = False

        def clip(n: int) -> int:
            n = min(n, in_budget, sc_budget)
            return min(n, thr) if thr_on else n

        i = 0
        while i < len(self.running) and min(in_budget, sc_budget) > 0:
            r = self.running[i]
            elig = r.known - r.scheduled
            if elig <= 0:
                i += 1
                continue
            n = clip(elig)
            need = kv.blocks_for(r.scheduled + n) - len(r.blocks)
            while need > kv.num_free:
                tail = self.running[-1]
                if tail.inflight > 0 or id(tail) in selected:
                    stalled = True
                    self._log("stall", r, need=need, free=kv.num_free, tail=tail.id)
                    break
                self._preempt(tail)
                preempted = True
                if tail is r:
                    break
            if stalled:
                break
            if r.state != "running":  # preempted itself
                continue
            new = kv.allocate(need) if need > 0 else []
            r.blocks.extend(new)
            picks.append((r, r.scheduled, n, len(new)))
            selected.add(id(r))
            r.scheduled += n
            in_budget -= n
            sc_budget -= n
            i += 1

        if not preempted and not stalled:
            while self.waiting and min(in_budget, sc_budget) > 0:
                if len(self.running) >= sp.max_num_seqs:
                    break
                r = self.waiting[0]
                bs = kv.block_size
                hashes = [r.block_hash(j, bs) for j in range(r.known // bs)]
                hit = kv.lookup(hashes)
                cached = (min(len(hit) * bs, r.known - 1) // bs) * bs
                hit = hit[: cached // bs]
                n = clip(r.known - cached)
                chunk_end = cached + n
                gate = max(chunk_end, r.known)  # admission = "full_sequence"
                need_gate = kv.blocks_for(gate) - len(hit)
                avail = kv.num_free - kv.hits_in_free_queue(hit)
                if need_gate > avail:
                    break
                self.waiting.popleft()
                kv.touch(hit)
                new = kv.allocate(kv.blocks_for(chunk_end) - len(hit))
                r.blocks = list(hit) + new
                r.published = len(hit)
                r.scheduled = r.committed = cached
                r.state = "running"
                r.admitted_at.append(self.now)
                r.cached_at_admit.append(cached)
                self.running.append(r)
                self._log("admit", r, cached=cached)
                picks.append((r, cached, n, len(new)))
                r.scheduled += n
                in_budget -= n
                sc_budget -= n

        entries = []
        for r, start, n, new in picks:
            kind = "decode" if n == 1 and start >= r.prompt else "prefill"
            entries.append(Entry(r, r.attempt, start, n, kind, new,
                                 pinned_blocks=kv.blocks_for(start + n)))
        return entries

    def _submit(self, entries: list[Entry]) -> None:
        sp = self.spec
        for e in entries:
            e.req.inflight += 1
        T, tau = sp.stage.stage_time(entries, self.P)
        rows, graph = dispatch_rows(sp.net, entries)
        b = Batch(len(self.batches), self.now, entries, T, tau, rows, graph,
                  wire_bytes(sp.net, rows) if self.P > 1 else 0,
                  [[None, None] for _ in range(self.P)], [])
        self.batches.append(b)
        self.fifo.append(b)
        self.depth_log.append((self.now, len(self.fifo)))

    # ---- retirement ---------------------------------------------------------
    def _retire(self, b: Batch) -> None:
        assert self.fifo and self.fifo[0] is b, "retirement out of submission order"
        self.fifo.popleft()
        b.retire_t = self.now
        self.depth_log.append((self.now, len(self.fifo)))
        bs = self.kv.block_size
        for e in b.entries:
            r = e.req
            r.inflight -= 1
            if r.state != "running" or e.attempt != r.attempt:
                # cancelled / superseded: keep physical timing, publish nothing,
                # release pins; free blocks after the last reference
                if r.inflight == 0 and r.state != "running":
                    self._release_blocks(r)
                continue
            end = e.start + e.count
            assert end > r.committed or end == r.committed == 0, (r.id, end, r.committed)
            r.committed = end
            full = r.committed // bs
            while r.published < full:
                self.kv.publish(r.blocks[r.published], r.block_hash(r.published, bs))
                r.published += 1
            if end == r.known:  # last known position computed: one token sampled
                r.out_times.append(self.now)
                if len(r.out_times) >= r.max_out:
                    r.state = "finished"
                    self.running.remove(r)
                    self._release_blocks(r)
                    self._log("finish", r)
                    self._client_next(r)
        self.dirty = True
        self.blocked = False

    # ---- stage machinery -----------------------------------------------------
    def _hop_time(self, b: Batch) -> tuple[float, float | None]:
        net = self.spec.net
        r = net.rate_at(self.now)
        x = net.hop_latency_s + (0.0 if r is None else b.wire_bytes / r)
        return x, r

    def _on_compute_done(self, s: int, k: int) -> None:
        b = self.batches[k]
        b.compute[s][1] = self.now
        st = self.stages[s]
        if s == self.P - 1:
            st.state = "idle"
            st.nxt += 1
            self._retire(b)
        else:
            st.state = "send_wait"

    def _on_hop_done(self, i: int, k: int) -> None:
        b = self.batches[k]
        b.hops[i]["end"] = self.now
        snd, rcv = self.stages[i], self.stages[i + 1]
        snd.state = "idle"
        snd.nxt += 1
        rcv.state = "compute"
        b.compute[i + 1][0] = self.now
        self._push(self.now + b.tau, _COMPLETE, "compute", (i + 1, k))

    def _stage_starts(self) -> bool:
        changed = False
        s0 = self.stages[0]
        if s0.state == "idle" and s0.nxt < len(self.batches):
            b = self.batches[s0.nxt]
            s0.state = "compute"
            b.compute[0][0] = self.now
            self._push(self.now + b.tau, _COMPLETE, "compute", (0, s0.nxt))
            changed = True
        for i in range(self.P - 1):
            snd, rcv = self.stages[i], self.stages[i + 1]
            if snd.state == "send_wait" and rcv.state == "idle" and rcv.nxt == snd.nxt:
                b = self.batches[snd.nxt]
                x, rate = self._hop_time(b)
                snd.state = rcv.state = "hop"
                assert len(b.hops) == i
                b.hops.append({"boundary": i, "start": self.now, "end": None,
                               "wire_bytes": b.wire_bytes, "rate_Bps": rate, "duration": x})
                self._push(self.now + x, _COMPLETE, "hop", (i, snd.nxt))
                changed = True
        return changed

    def _starts(self) -> bool:
        progressed = False
        while True:
            changed = False
            can_form = self.dirty and not (self.spec.engine_loop == "block_on_head" and self.blocked)
            if can_form:
                self.dirty = False
                while len(self.fifo) < self.Q:
                    entries = self.form_batch()
                    if not entries:
                        if self.fifo:
                            self.blocked = True
                        break
                    self._submit(entries)
                    changed = True
                if len(self.fifo) >= self.Q:
                    self.blocked = True
            if self._stage_starts():
                changed = True
            if not changed:
                return progressed
            progressed = True

    # ---- driver ------------------------------------------------------------------
    def run(self) -> "Sim":
        sp = self.spec
        for a in sp.arrivals:
            self._push(a.t, _ARRIVAL, "arrival", (a, None))
        if sp.clients is not None:
            cl = sp.clients
            for c in range(cl.count):
                self._client_left[c] = cl.requests_per_client - 1
                a = Arrival(f"c{c}_0", cl.start_t + c * cl.stagger_s, cl.prompt, cl.output,
                            cl.prefix_id, cl.prefix_len)
                self._push(a.t, _ARRIVAL, "arrival", (a, c))
        while self.heap:
            t = self.heap[0][0]
            self.now = t
            while self.heap and self.heap[0][0] == t:
                # complete
                while self.heap and self.heap[0][0] == t and self.heap[0][1] == _COMPLETE:
                    _, _, _, kind, p = heapq.heappop(self.heap)
                    if kind == "compute":
                        self._on_compute_done(*p)
                    else:
                        self._on_hop_done(*p)
                # settle: timeouts then arrivals
                while self.heap and self.heap[0][0] == t and self.heap[0][1] != _COMPLETE:
                    _, _, _, kind, p = heapq.heappop(self.heap)
                    if kind == "timeout":
                        self._cancel(p)
                    else:
                        self._arrive(*p)
                # start
                self._starts()
        assert not self.fifo, "batches left in flight"
        for r in self.reqs.values():
            assert r.inflight == 0
        return self

    # ---- outputs ------------------------------------------------------------------
    def request_records(self) -> list[dict]:
        out = []
        for r in self.reqs.values():
            tt = r.out_times
            out.append({
                "type": "request", "id": r.id, "arrival": r.arrival, "prompt": r.prompt,
                "output_target": r.max_out, "status": r.state, "token_times": list(tt),
                "ttft": (tt[0] - r.arrival) if tt else None,
                "itl": [b - a for a, b in zip(tt, tt[1:])], "preemptions": r.preemptions,
                "long_prompt": r.prompt >= self.spec.long_prompt_tokens,
            })
        return out

    def summary(self) -> dict:
        return summarize(self.batches_json(), self.request_records(), self.P)

    def batches_json(self) -> list[dict]:
        return [b.to_json() for b in self.batches]

    def records(self) -> list[dict]:
        sp = self.spec
        meta = {"type": "meta", "schema": SCHEMA, "source": "reference", "case": sp.case,
                "P": sp.P, "Q": sp.Q, "engine_loop": sp.engine_loop,
                "long_prompt_tokens": sp.long_prompt_tokens,
                "budgets": {"max_num_batched_tokens": sp.max_num_batched_tokens,
                            "max_num_scheduled_tokens": sp.max_num_scheduled_tokens,
                            "long_prefill_token_threshold": sp.long_prefill_token_threshold,
                            "max_num_seqs": sp.max_num_seqs},
                "kv": {"num_blocks": sp.num_blocks, "block_size": sp.block_size},
                "network": {"hop_latency_s": sp.net.hop_latency_s,
                            "link_rate_Bps": sp.net.link_rate_Bps,
                            "graph_mode": sp.net.graph_mode}}
        reqs = self.request_records()
        bj = self.batches_json()
        return [meta, *bj, *reqs, *self.sched_log, {"type": "summary", **summarize(bj, reqs, sp.P)}]

    def write(self, path: str | Path) -> None:
        with Path(path).open("w") as f:
            for rec in self.records():
                f.write(json.dumps(rec) + "\n")


def summarize(batches: list[dict], reqs: list[dict], P: int) -> dict:
    """Throughput and occupancy from batch and request records (either source)."""
    if not batches:
        return {"num_batches": 0}
    t0 = min([r["arrival"] for r in reqs] + [b["submit_t"] for b in batches])
    t1 = max(b["retire_t"] for b in batches)
    span = t1 - t0
    out_tok = sum(len(r["token_times"]) for r in reqs)
    sched_tok = sum(b["scheduled_tokens"] for b in batches)
    # time-weighted FIFO depth from submit/retire edges
    edges = sorted([(b["submit_t"], 1) for b in batches] + [(b["retire_t"], -1) for b in batches],
                   key=lambda e: (e[0], e[1]))
    depth = area = 0.0
    last = t0
    for t, d in edges:
        area += depth * (t - last)
        depth += d
        last = t
    busy = [0.0] * P
    hop_busy = [0.0] * max(P - 1, 0)
    for b in batches:
        for s, (a, e) in enumerate(b.get("compute") or []):
            if a is not None and e is not None:
                busy[s] += e - a
        for h in b.get("hops") or []:
            hop_busy[h["boundary"]] += h["end"] - h["start"]
    nz = span if span > 0 else float("nan")
    return {
        "num_batches": len(batches), "t_start": t0, "t_end": t1, "makespan": span,
        "output_tokens": out_tok, "scheduled_tokens": sched_tok,
        "output_throughput_tok_s": out_tok / nz, "scheduled_throughput_tok_s": sched_tok / nz,
        "mean_fifo_depth": area / nz,
        "stage_busy_frac": [x / nz for x in busy],
        "hop_busy_frac": [x / nz for x in hop_busy],
        "finished": sum(1 for r in reqs if r["status"] == "finished"),
        "cancelled": sum(1 for r in reqs if r["status"] == "cancelled"),
        "rejected": sum(1 for r in reqs if r["status"] == "rejected"),
        "preemptions": sum(r.get("preemptions", 0) for r in reqs),
    }


def run_spec(spec: Spec) -> Sim:
    return Sim(spec).run()
