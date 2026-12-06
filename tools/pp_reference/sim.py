"""Stage-event reference model for PP (docs/design/pp.md §3.2 as amended by §3.3,
§8.3 item 3).

Independent of the Rust implementation: one scheduler, one logical KV space, a
bounded FIFO of at most Q queue entries, and P serial stage workers. Each worker
runs `[recv b] compute b [send b]` per batch in submission order; a hop on
boundary i starts only when stage i has finished computing that batch *and*
stage i+1 is ready to receive it (both endpoint fences). Batches retire in
submission order at final-stage completion. Interpretation choices are recorded
in DECISIONS.md (tags D1..).

Engine loop (§3.3 A1, default `engine.loop = "vllm"`): `step_with_batch_queue`
schedules whenever the queue has room; an empty schedule is a zero-duration queue
entry that occupies a slot; when the queue is full or the schedule was empty, the
engine blocks on the oldest entry, and arrivals wait for that retirement.

Async V2 runner (§3.3 A8, `pipeline.runner = "async_v2"`, DECISIONS.md D32): every
`schedule()` call is a numbered step. A request that samples gets one output placeholder
(one more schedulable position) and may not be scheduled again by the running pass
for P steps. The length cap (max_tokens: the trace length under `async_stop =
"max_tokens"`, else max_model_len - prompt) always applies: a request whose decode in
flight yields the cap-th token is skipped, and positions are clipped at max_model_len - 1;
a request stops once prompt + output reaches max_model_len (vLLM check_stop; both runners,
D22), and a prompt of max_model_len or more is refused (both runners); an earlier stop (EOS: the trace length) wastes the
decode already formed. After any
schedule the loop schedules again while the queue has room and the step executed or
requests remain; a finish or abort adds one cleanup step. A live sampled token of a
running request publishes its full blocks up to scheduled - placeholders. Stage 0
starts the batch of step T only after the latest step S <= T - P retired whose batch had
a needed sampling row (not a final prefill reaching the cap) of a request still live at
the end of formation S + P - 1.

Timestamp phases (pp.md §6.2): complete (compute/hop completions, retirements),
settle (timeouts, then arrivals), start (engine loop, stage computes, hops),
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


class _Empty:
    """A zero-duration queue entry from an empty schedule (§3.3 A1)."""
    __slots__ = ("t",)

    def __init__(self, t: float):
        self.t = t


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
    committed: int = 0  # committed frontier (advanced at live retirement)
    blocks: list = field(default_factory=list)
    published: int = 0  # blocks [0, published) carry a published hash
    inflight: int = 0  # outstanding batch entries (live or stale)
    gen: int = 0  # bumped at each preemption; older entries are stale
    stale: int = 0  # stale entries still in flight (vLLM num_stale_output_tokens > 0)
    preemptions: int = 0
    hashes: list | None = None  # explicit full-prompt-block identities (D29)
    placeholders: int = 0  # A8: sampled tokens still in flight (vLLM num_output_placeholders)
    eligible_step: int = 0  # A8: the running pass skips the request before this step
    length_capped: bool = False  # A8: stopped at max_model_len before its trace length
    prefill_len: int = 0  # A8: known tokens at the last (re)admission (vLLM prefill_len)

    @property
    def known(self) -> int:
        """vLLM request.num_tokens: prompt plus output delivered so far."""
        return self.prompt + len(self.out_times)

    def block_hash(self, i: int, bs: int):
        if self.hashes is not None and i < len(self.hashes):
            return ("h", self.hashes[i])
        if self.prefix_id is not None and (i + 1) * bs <= self.prefix_len:
            return ("p", self.prefix_id, i)
        return ("r", self.id, i)


@dataclass(eq=False)
class Entry:
    req: Req
    attempt: int
    gen: int
    start: int
    count: int
    kind: str
    new_blocks: int
    samples: bool  # computes the last known position, so it samples a token
    stale: bool = False  # set at retirement
    needed: bool = True  # A8 ring mask: a sampling row whose token a later step needs

    def to_json(self) -> dict:
        return {"req": self.req.id, "attempt": self.attempt, "start": self.start,
                "count": self.count, "kind": self.kind, "new_blocks": self.new_blocks,
                "samples": self.samples, "stale": self.stale}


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
    stage_tau: list | None = None  # per-stage times (None: every stage takes tau)
    step: int | None = None  # A8: scheduler step that formed it (async only)
    waits_for: "Batch | None" = None  # A8: unretired batch stage 0 waits for (the ring)
    ring_live: bool = False  # A8: sampled a live request as of the end of step + P - 1

    def tau_at(self, s: int) -> float:
        return self.tau if self.stage_tau is None else self.stage_tau[s]

    @property
    def scheduled_tokens(self) -> int:
        return sum(e.count for e in self.entries)

    def to_json(self) -> dict:
        return {"type": "batch", "seq": self.seq, "submit_t": self.submit_t,
                "entries": [e.to_json() for e in self.entries],
                "scheduled_tokens": self.scheduled_tokens, "rows": self.rows,
                "graph": self.graph, "T": self.T, "tau": self.tau,
                **({} if self.stage_tau is None else {"stage_tau": self.stage_tau}),
                **({} if self.step is None else
                   {"step": self.step,
                    "ring_dep": None if self.waits_for is None else self.waits_for.seq}),
                "compute": self.compute, "hops": self.hops, "retire_t": self.retire_t}


@dataclass
class Stage:
    state: str = "idle"  # idle | hop | recv_done | compute | send_wait
    nxt: int = 0  # index of the next batch this stage processes


def dispatch_rows(net, entries) -> tuple[int, str]:
    """Transmitted rows from the pinned CUDA-graph dispatch (pp.md §2.5, §3.3).

    FULL only for uniform decode (every entry 1 token, qlen = 1) with a FULL key:
    padded size <= max_num_seqs * qlen. Otherwise PIECEWISE up to the max capture
    size; eager (scheduled rows) above it or when no mode applies."""
    n = sum(e.count for e in entries)
    mode = net.graph_mode
    if mode == "eager" or n > net.max_capture_size:
        return n, "eager"
    pad = next((c for c in net.capture_sizes if c >= n), None)
    if pad is None:
        return n, "eager"
    uniform = all(e.count == 1 for e in entries)
    if uniform and mode in ("full_and_piecewise", "full_decode_only") and pad <= net.max_num_seqs:
        return pad, "full"
    if mode in ("full_and_piecewise", "piecewise"):
        return pad, "piecewise"
    return n, "eager"


def wire_bytes(net, rows: int) -> int:
    """Bytes on the wire per boundary, summed over TP rank slices (pp.md §3.2)."""
    return net.tensors * rows * net.hidden * net.dtype_bytes


class Sim:
    def __init__(self, spec: Spec):
        self.spec = spec
        self.kv = KVManager(spec.num_blocks, spec.block_size, spec.prefix_caching)
        self.P, self.Q = spec.P, spec.Q
        self.stages = [Stage() for _ in range(self.P)]
        self.batches: list[Batch] = []
        self.fifo: deque = deque()  # Batch or _Empty
        self.running: list[Req] = []
        self.waiting: deque[Req] = deque()
        self.reqs: dict[str, Req] = {}
        self.heap: list = []
        self._seq = 0
        self.dirty = True  # refill_on_events loop only
        self.blocked = False
        self.sched_log: list[dict] = []
        self.publish_log: list[tuple[float, object]] = []
        self.now = 0.0
        self._client_left: dict[int, int] = {}
        self.asynch = spec.runner == "async_v2"
        self.step = 0  # A8: vLLM scheduler current_step (counted under async only)
        self.by_step: dict[int, Batch] = {}
        self.pending_free = False  # A8: finished/aborted ids not yet sent in a step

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
        r.hashes = a.block_hashes
        self.reqs[r.id] = r
        total = r.prompt + r.max_out
        mml = self.spec.max_model_len
        if mml is not None:
            # vLLM refuses a prompt of max_model_len or more and length-caps the rest, under
            # either runner (D22 revised; pp.md §9 "Length stop at max_model_len"): the stop
            # bounds the positions at max_model_len - 1 (the async clip), as Rust admits
            bad = r.prompt >= mml or self.kv.blocks_for(min(total, mml - 1)) > self.kv.num_blocks
        else:
            bad = self.kv.blocks_for(total) > self.kv.num_blocks
        if bad:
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

    def _finish(self, r: Req, state: str) -> None:
        if r.state == "running":
            self.running.remove(r)
        elif r.state == "waiting":
            self.waiting.remove(r)
        self._release_blocks(r)
        r.state = state
        self.dirty = True
        self.pending_free = True  # A8: the next schedule carries its id

    def _cancel(self, r: Req) -> None:
        """§3.3 A5: blocks freed at cancel; in-flight entries keep their timing
        and their outputs are ignored."""
        if r.state not in ("waiting", "running"):
            return
        self._finish(r, "cancelled")
        self._log("cancel", r, inflight=r.inflight, free_after=self.kv.num_free)
        self._client_next(r)

    def _preempt(self, r: Req) -> None:
        """§3.3 A3: free blocks now; in-flight entries become stale."""
        self.running.remove(r)
        self._release_blocks(r)
        r.scheduled = r.committed = 0
        r.gen += 1
        r.stale = r.inflight
        r.preemptions += 1
        r.placeholders = 0  # A8: zeroed; eligible_step is kept
        r.state = "waiting"
        self.waiting.appendleft(r)
        self._log("preempt", r, stale_inflight=r.stale, delivered_output=len(r.out_times))

    def _publish_scheduled(self, r: Req) -> None:
        """§3.3 A4: cache full blocks up to min(computed + scheduled, num_tokens)."""
        bs = self.kv.block_size
        full = min(r.scheduled, r.known) // bs
        q = self.spec.legacy_quirks
        if "publish_partial_prompt_blocks" in q:  # D30: allocated prompt blocks, full or not
            full = -(-min(r.scheduled, r.known) // bs)
        if "prompt_hashes_only" in q:  # D30: no output-block hashes
            full = min(full, -(-r.prompt // bs))
        full = min(full, len(r.blocks))
        while r.published < full:
            h = r.block_hash(r.published, bs)
            if self.kv.publish(r.blocks[r.published], h):
                self.publish_log.append((self.now, h))
            r.published += 1

    # ---- batch formation (pp.md §3.2 budgets / eligibility, §3.3 A2-A4) ----
    def form_batch(self) -> list[Entry]:
        sp = self.spec
        kv = self.kv
        in_budget = sp.max_num_batched_tokens
        sc_budget = sp.max_num_scheduled_tokens
        thr = sp.long_prefill_token_threshold
        thr_on = thr > 0 and (len(self.running) + len(self.waiting) > 1
                              or "threshold_always" in sp.legacy_quirks)
        picks: list[tuple[Req, int, int, int, bool]] = []
        preempted = False

        def clip(n: int, prefill: bool = True) -> int:
            n = min(n, in_budget, sc_budget)
            return min(n, thr) if thr_on and prefill else n

        i = 0
        while i < len(self.running) and min(in_budget, sc_budget) > 0:
            r = self.running[i]
            if self.asynch:
                if (r.placeholders > 0
                        and r.scheduled + 2 - r.placeholders >= r.prompt + self._cap(r)):
                    i += 1  # A8: the decode in flight yields the cap-th token
                    continue
                if self.step < r.eligible_step:
                    i += 1  # A8: one decode every P steps
                    continue
            elig = r.known + r.placeholders - r.scheduled
            if self.asynch and sp.max_model_len is not None:
                elig = min(elig, sp.max_model_len - r.scheduled - 1)  # A8: max_model_len clip
            if elig <= 0:  # A2: work in flight -> skip, not a stall
                i += 1
                continue
            # D30 threshold_always: legacy clips prefill only (computed < known); vLLM clips any
            n = clip(elig, "threshold_always" not in sp.legacy_quirks or r.scheduled < r.known - 1)
            need = kv.blocks_for(r.scheduled + n) - len(r.blocks)
            victim_self = False
            while need > kv.num_free:
                tail = self.running[-1]  # A3: FCFS tail, in-flight work or not
                self._preempt(tail)
                preempted = True
                if tail is r:
                    victim_self = True
                    break
            if victim_self:  # A3: the request being grown was the victim
                break
            new = kv.allocate(need) if need > 0 else []
            r.blocks.extend(new)
            samples = r.scheduled + n == r.known + r.placeholders
            picks.append((r, r.scheduled, n, len(new), samples))
            r.scheduled += n
            self._publish_scheduled(r)
            in_budget -= n
            sc_budget -= n
            i += 1

        if not preempted:  # A3: any preemption skips the waiting pass
            j = 0
            while j < len(self.waiting) and min(in_budget, sc_budget) > 0:
                if len(self.running) >= sp.max_num_seqs:
                    break
                r = self.waiting[j]
                if r.stale > 0:  # A3: re-admission waits for stale output to drain
                    j += 1
                    continue
                bs = kv.block_size
                hashes = [r.block_hash(k, bs) for k in range(r.known // bs)]
                hit = kv.lookup(hashes)
                cap = r.prompt - 1 if "hit_cap_prompt" in sp.legacy_quirks else r.known - 1
                cached = (min(len(hit) * bs, cap) // bs) * bs
                hit = hit[: cached // bs]
                n = clip(r.known - cached)
                chunk_end = cached + n
                # admission = "full_sequence": the request's known total tokens
                # (vLLM request.num_tokens) must fit, less its hits
                need_gate = kv.blocks_for(r.known) - len(hit)
                avail = kv.num_free - kv.hits_in_free_queue(hit)
                if need_gate > avail:
                    break  # first KV-gate failure ends the waiting pass
                del self.waiting[j]
                kv.touch(hit)
                new = kv.allocate(kv.blocks_for(chunk_end) - len(hit))
                r.blocks = list(hit) + new
                r.published = len(hit)
                r.scheduled = r.committed = cached
                r.prefill_len = r.known
                r.state = "running"
                self.running.append(r)
                self._log("admit", r, cached=cached)
                samples = chunk_end == r.known
                picks.append((r, cached, n, len(new), samples))
                r.scheduled = chunk_end
                self._publish_scheduled(r)
                in_budget -= n
                sc_budget -= n

        entries = []
        for r, start, n, new, samples in picks:
            kind = "decode" if n == 1 and start >= r.prompt else "prefill"
            # A8 ring mask: a final prefill row whose one token reaches the cap is not needed
            needed = samples and not (self.asynch and start < r.prefill_len
                                      and r.prefill_len + 1 >= r.prompt + self._cap(r))
            entries.append(Entry(r, r.attempt, r.gen, start, n, kind, new, samples, needed=needed))
        return entries

    def _cap(self, r: Req) -> float:
        """A8: the request's output length cap (vLLM max_tokens): the trace length under
        `async_stop = "max_tokens"`, else vLLM's default max_model_len - prompt; never
        above max_model_len - prompt."""
        mml = self.spec.max_model_len
        room = float("inf") if mml is None else mml - r.prompt
        return min(r.max_out, room) if self.spec.async_stop == "max_tokens" else room

    def _submit(self, entries: list[Entry]) -> None:
        sp = self.spec
        for e in entries:
            e.req.inflight += 1
        assert len(self.fifo) < self.Q, "queue entry pushed onto a full FIFO"
        T, tau, taus = sp.stage_times(entries)
        rows, graph = dispatch_rows(sp.net, entries)
        b = Batch(len(self.batches), self.now, entries, T, tau, rows, graph,
                  wire_bytes(sp.net, rows) if self.P > 1 else 0,
                  [[None, None] for _ in range(self.P)], [], stage_tau=taus)
        self.batches.append(b)
        self.fifo.append(b)
        if self.asynch:
            b.step = self.step
            self.by_step[b.step] = b
            # A8: every step consumed its ring slot, zero-row ones included, so stage 0
            # waits for the latest live unretired batch of a step <= T - P (in flight only)
            live = [x for x in self.fifo if isinstance(x, Batch) and x is not b
                    and x.step <= b.step - self.P and x.ring_live and x.retire_t is None]
            if live:
                b.waits_for = max(live, key=lambda x: x.step)
            for e in entries:
                if e.samples:  # not a non-final prefill chunk
                    e.req.placeholders += 1
                    e.req.eligible_step = self.step + self.P

    def _ring_check(self) -> None:
        """A8: at the end of step s, decide whether step s + 1 waits for step s + 1 - P:
        it does when that batch sampled a request whose attempt is still live."""
        b = self.by_step.get(self.step + 1 - self.P)
        if b is not None and b.retire_t is None:
            b.ring_live = any(e.needed and e.req.state == "running" and e.gen == e.req.gen
                              for e in b.entries)

    # ---- retirement ---------------------------------------------------------
    def _retire(self, b: Batch) -> None:
        while self.fifo and isinstance(self.fifo[0], _Empty):
            self.fifo.popleft()
        assert self.fifo and self.fifo[0] is b, "retirement out of submission order"
        self.fifo.popleft()
        b.retire_t = self.now
        self.by_step.pop(b.step, None)  # A8: only in-flight steps are looked up
        for e in b.entries:
            r = e.req
            r.inflight -= 1
            if r.state in ("cancelled", "finished", "rejected"):
                continue  # A5: output ignored
            if e.gen != r.gen:
                # A3: stale output drains; a sampled token is still delivered
                e.stale = True
                r.stale -= 1
                if e.samples:
                    self._deliver(r)
                continue
            r.committed = e.start + e.count
            if e.samples:
                if self.asynch:
                    assert r.placeholders > 0, r.id
                    r.placeholders -= 1
                    if r.state == "running":
                        self._publish_upto(r, r.scheduled - r.placeholders)
                self._deliver(r)
        self.dirty = True
        self.blocked = False

    def _publish_upto(self, r: Req, n: int) -> None:
        """A8: output-arrival caching: publish the full blocks of the first n positions."""
        bs = self.kv.block_size
        full = min(n // bs, len(r.blocks))
        while r.published < full:
            h = r.block_hash(r.published, bs)
            if self.kv.publish(r.blocks[r.published], h):
                self.publish_log.append((self.now, h))
            r.published += 1

    def _deliver(self, r: Req) -> None:
        r.out_times.append(self.now)
        mml = self.spec.max_model_len
        if len(r.out_times) >= r.max_out or (mml is not None and r.prompt + len(r.out_times) >= mml):
            # vLLM check_stop also ends a request at max_model_len (LENGTH_CAPPED), either runner
            r.length_capped = len(r.out_times) < r.max_out
            self._finish(r, "finished")
            self._log("finish", r)
            self._client_next(r)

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
        # §6.2: a completion only makes the receiver's compute eligible; the compute
        # starts in the start phase, after timeouts and arrivals at this timestamp
        # settle (with tau = 0 it would otherwise retire and commit before a tied
        # cancellation).
        assert rcv.nxt == k
        rcv.state = "recv_done"

    def _stage_starts(self) -> bool:
        changed = False
        s0 = self.stages[0]
        if (s0.state == "idle" and s0.nxt < len(self.batches)
                and (self.batches[s0.nxt].waits_for is None
                     or self.batches[s0.nxt].waits_for.retire_t is not None)):
            b = self.batches[s0.nxt]
            s0.state = "compute"
            b.compute[0][0] = self.now
            self._push(self.now + b.tau_at(0), _COMPLETE, "compute", (0, s0.nxt))
            changed = True
        for s in range(1, self.P):
            st = self.stages[s]
            if st.state == "recv_done":
                b = self.batches[st.nxt]
                st.state = "compute"
                b.compute[s][0] = self.now
                self._push(self.now + b.tau_at(s), _COMPLETE, "compute", (s, st.nxt))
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

    def _engine_vllm(self) -> bool:
        """One pass of `EngineCore.step_with_batch_queue` until it blocks or idles
        (§3.3 A1)."""
        changed = False
        while not self.blocked:
            if self.running or self.waiting:  # scheduler.has_requests()
                entries = self.form_batch()
                if entries:
                    self._submit(entries)
                    changed = True
                    head_done = isinstance(self.fifo[0], _Empty)
                    if len(self.fifo) < self.Q and not head_done:
                        continue  # schedule again without blocking
                elif not any(isinstance(x, Batch) for x in self.fifo):
                    # nothing in flight and nothing schedulable: only an external
                    # event can change that (vLLM busy-spins here)
                    self.fifo.clear()
                    return changed
                else:
                    assert len(self.fifo) < self.Q
                    self.fifo.append(_Empty(self.now))
                    self._log("empty_slot", depth=len(self.fifo))
            elif not self.fifo:
                return changed  # idle
            # block on (pop) the oldest queue entry
            if isinstance(self.fifo[0], _Empty):
                self.fifo.popleft()  # zero-duration: done immediately
                continue
            self.blocked = True
        return changed

    def _engine_async(self) -> bool:
        """A8: `step_with_batch_queue` with async scheduling. Every schedule is a step;
        after one the loop schedules again while the queue has room and the step ran a
        batch or requests remain, else it blocks on (pops) the oldest entry."""
        changed = False
        while not self.blocked:
            if self.running or self.waiting or self.pending_free:
                self.step += 1
                self.pending_free = False  # A8: this step carries the finished ids
                entries = self.form_batch()
                if entries:
                    self._submit(entries)
                    changed = True
                elif (not any(isinstance(x, Batch) for x in self.fifo)
                      and not any(self.step < r.eligible_step for r in self.running)):
                    self.fifo.clear()  # only an external event can change this
                    return changed
                else:
                    self.fifo.append(_Empty(self.now))
                    self._log("empty_slot", depth=len(self.fifo), step=self.step)
                self._ring_check()
                if len(self.fifo) < self.Q and (entries or self.running or self.waiting):
                    continue
            elif not self.fifo:
                return changed
            if isinstance(self.fifo[0], _Empty):
                self.fifo.popleft()
                continue
            self.blocked = True
        return changed

    def _engine_refill(self) -> bool:
        """Pre-amendment pp.md §3.2 loop: refill on arrivals, retirements and KV
        release, never blocking; kept as a sensitivity (DECISIONS.md D7)."""
        if not self.dirty:
            return False
        self.dirty = False
        changed = False
        while len(self.fifo) < self.Q:
            entries = self.form_batch()
            if not entries:
                break
            self._submit(entries)
            changed = True
        return changed

    def _starts(self) -> None:
        engine = (self._engine_async if self.asynch else
                  self._engine_vllm if self.spec.engine_loop == "vllm" else self._engine_refill)
        while True:
            changed = engine()
            if self._stage_starts():
                changed = True
            if not changed:
                return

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
        assert not any(isinstance(x, Batch) for x in self.fifo), "batches left in flight"
        for r in self.reqs.values():
            assert r.inflight == 0 and r.stale == 0, r.id
            assert r.state in ("finished", "cancelled", "rejected"), (r.id, r.state)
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
                **({"length_capped": True} if r.length_capped else {}),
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
                **({"runner": sp.runner, "async_stop": sp.async_stop} if self.asynch else {}),
                "long_prompt_tokens": sp.long_prompt_tokens,
                "budgets": {"max_num_batched_tokens": sp.max_num_batched_tokens,
                            "max_num_scheduled_tokens": sp.max_num_scheduled_tokens,
                            "long_prefill_token_threshold": sp.long_prefill_token_threshold,
                            "max_num_seqs": sp.max_num_seqs},
                "kv": {"num_blocks": sp.num_blocks, "block_size": sp.block_size},
                "network": {"hop_latency_s": sp.net.hop_latency_s,
                            "link_rate_Bps": sp.net.link_rate_Bps,
                            "graph_mode": sp.net.graph_mode,
                            "max_capture_size": sp.net.max_capture_size}}
        reqs = self.request_records()
        bj = self.batches_json()
        return [meta, *bj, *reqs, *self.sched_log, {"type": "summary", **summarize(bj, reqs, sp.P)}]

    def write(self, path: str | Path) -> None:
        with Path(path).open("w") as f:
            for rec in self.records():
                f.write(json.dumps(rec) + "\n")


def summarize(batches: list[dict], reqs: list[dict], P: int) -> dict:
    """Throughput and occupancy from batch and request records (either source).
    FIFO depth counts submitted (non-empty) batches."""
    if not batches:
        return {"num_batches": 0}
    t0 = min([r["arrival"] for r in reqs] + [b["submit_t"] for b in batches])
    t1 = max(b["retire_t"] for b in batches)
    span = t1 - t0
    out_tok = sum(len(r["token_times"]) for r in reqs)
    sched_tok = sum(b["scheduled_tokens"] for b in batches)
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
