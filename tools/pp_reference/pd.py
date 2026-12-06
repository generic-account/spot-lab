"""Independent P/D hand-off model (docs/design/pp.md §6.7, PP package 4).

A PP prefill replica hands each finished prompt to a PP1 decoder over NIXL (vLLM 0.32):

* **Legs.** Every prefill stage sends the KV of the layers it owns to the decoder member owning
  them, one leg per (source member, destination member) pair whose layer ranges intersect. The
  bytes of layers ``[a, b)`` of a transfer of ``B`` bytes over ``L`` layers are
  ``floor(B·b/L) − floor(B·a/L)``, so legs sum to ``B`` exactly (the contract in
  docs/schemas.md).
* **Prefix skip.** Blocks the decoder already holds when the hand-off starts are not sent:
  ``B = (prompt blocks − resident prompt blocks) × KV bytes per block``. As vLLM's local prefix
  hit stops at ``num_tokens − 1``, block-aligned, at most ``(prompt − 1) // block_size`` leading
  blocks are skipped: a fully resident block-aligned prompt still sends its last block.
* **Network.** Legs are fluid flows. Each crosses its source node's NIC egress and the decoder
  node's NIC ingress (each a capacity resource) and is capped at the per-flow hand-off cap.
  Rates are max-min fair (progressive filling) and are recomputed at every start and completion.
  PP activation hops do not take graph capacity (their rate is held outside the flow graph), so
  hand-off legs only share with each other.
* **Timing.** A hand-off starts when the prefill retires the request's last chunk and lands when
  its last leg completes. The decoder then recomputes the last prompt row and samples it: the
  first token is that pass's result, so TTFT > landing.

This module does not import the simulator; it is checked against spotlab-run by the P/D gate
fixtures in ``gate_run.py`` (``pd_fixtures``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

EPS = 1e-12


def layer_ranges(counts: list[int]) -> list[tuple[int, int]]:
    out, a = [], 0
    for n in counts:
        out.append((a, a + n))
        a += n
    return out


def leg_plan(src_layers: list[int], dst_layers: list[int], total_bytes: int) -> list[tuple[int, int, int, int]]:
    """(source member, destination member, layers, bytes) per intersecting layer range."""
    L = sum(src_layers)
    if L != sum(dst_layers) or L <= 0:
        raise ValueError(f"layer counts {src_layers} and {dst_layers} differ")
    out = []
    for i, (a0, b0) in enumerate(layer_ranges(src_layers)):
        for j, (a1, b1) in enumerate(layer_ranges(dst_layers)):
            a, b = max(a0, a1), min(b0, b1)
            if a < b:
                out.append((i, j, b - a, total_bytes * b // L - total_bytes * a // L))
    return out


@dataclass
class Leg:
    key: str
    handoff: str
    resources: tuple
    cap: float | None
    left: float
    rate: float = 0.0


def maxmin(legs: list[Leg], capacity: dict) -> None:
    """Progressive filling: set ``leg.rate`` for every leg (resources and per-leg caps)."""
    for g in legs:
        g.rate = 0.0
    active = list(legs)
    room = {r: capacity[r] for g in legs for r in g.resources}
    while active:
        share = math.inf
        for r, c in room.items():
            n = sum(1 for g in active if r in g.resources)
            if n:
                share = min(share, c / n)
        for g in active:
            if g.cap is not None:
                share = min(share, g.cap - g.rate)
        if not math.isfinite(share):
            raise ValueError("unbounded leg")
        for g in active:
            g.rate += share
            for r in g.resources:
                room[r] -= share
        active = [g for g in active
                  if not (g.cap is not None and g.rate >= g.cap * (1 - 1e-12))
                  and not any(room[r] <= 1e-12 * capacity[r] for r in g.resources)]


@dataclass
class Handoff:
    id: str
    start: float
    bytes: int
    legs: list[tuple[int, int, int, int]] = field(default_factory=list)
    land: float | None = None


def simulate(handoffs: list[Handoff], src_nodes: list[str], dst_nodes: list[str], tx: float, rx: float,
             flow_cap: float | None) -> None:
    """Fluid max-min run of every hand-off's legs; sets ``Handoff.land`` (the last leg)."""
    pending = sorted(handoffs, key=lambda h: h.start)
    capacity = {}
    for n in src_nodes:
        capacity[("tx", n)] = tx
    for n in dst_nodes:
        capacity[("rx", n)] = rx
    live: list[Leg] = []
    left: dict[str, int] = {}
    t = 0.0
    while pending or live:
        t_next = pending[0].start if pending else math.inf
        maxmin(live, capacity)
        t_done = min((t + g.left / g.rate for g in live if g.rate > 0), default=math.inf)
        if t_next <= t_done:
            dt = t_next - t
            h = pending.pop(0)
            for g in live:
                g.left -= g.rate * dt
            t = t_next
            n = 0
            for i, j, _layers, b in h.legs:
                if b > 0:
                    live.append(Leg(f"{h.id}@{i}>{j}", h.id, (("tx", src_nodes[i]), ("rx", dst_nodes[j])),
                                    flow_cap, float(b)))
                    n += 1
            if n == 0:
                h.land = t
            left[h.id] = n
            continue
        dt = t_done - t
        for g in live:
            g.left -= g.rate * dt
        t = t_done
        done = [g for g in live if g.left <= max(1e-6, 1e-12 * t)]
        live = [g for g in live if g not in done]
        for g in done:
            left[g.handoff] -= 1
            if left[g.handoff] == 0:
                next(h for h in handoffs if h.id == g.handoff).land = t


def run_pd(requests: list[dict], retire: dict, block_bytes: int, src_layers: list[int], dst_layers: list[int],
           block_size: int, src_nodes: list[str], dst_nodes: list[str], tx: float, rx: float,
           flow_cap: float | None) -> list[Handoff]:
    """Plan and run the hand-offs of ``requests`` (each ``id``, ``prompt``, ``blocks``: prompt block
    ids in order). A hand-off starts at ``retire[id]``. Its bytes skip the longest run of leading
    full prompt blocks resident on the decoder at that time: blocks of hand-offs that landed
    strictly earlier (the fixtures size the decoder KV so nothing is evicted; only full blocks
    are hashed, so a partial last block is always sent). Residency depends on earlier landings,
    so hand-offs are added in start order and the network re-run each time (a later start
    cannot move an earlier hand-off's landing that precedes it)."""
    by_id = {r["id"]: r for r in requests}
    order = sorted(requests, key=lambda r: (retire[r["id"]], r["id"]))
    planned: list[Handoff] = []
    for r in order:
        start = retire[r["id"]]
        probe = [Handoff(h.id, h.start, h.bytes, h.legs) for h in planned]
        simulate(probe, src_nodes, dst_nodes, tx, rx, flow_cap)
        resident: set = set()
        for p in probe:
            if p.land is not None and p.land < start:
                q = by_id[p.id]
                resident |= set(q["blocks"][: q["prompt"] // block_size])
        hit = 0
        for b in r["blocks"][: (r["prompt"] - 1) // block_size]:
            if b not in resident:
                break
            hit += 1
        nbytes = (math.ceil(r["prompt"] / block_size) - hit) * block_bytes
        planned.append(Handoff(r["id"], start, nbytes, leg_plan(src_layers, dst_layers, nbytes)))
    simulate(planned, src_nodes, dst_nodes, tx, rx, flow_cap)
    return planned
