"""Independent reference model of SpotLab's spot economics and recovery path.

Written from the documents only (docs/schemas.md §2.1, §3, §6.3, §6.5, §6.7.3, §7 `Timeline`/`Bill`;
arch.md §5.3, §6.2, §8.4, §12.4; docs/design/availability.md §3.4-3.6; providers/aws.toml). It does
not import `analysis/`, `tools/planner` or any simulator code.

Scope (enough for scripted scenarios whose answers are hand-computable):

* Fleet: one aggregated role, one instance type, one zone. Replicas per instance k = gpus / tp;
  instances = replicas / k; spot instances = round_half_away(spot_fraction x instances); ids are
  assigned active spot, active on-demand, standby, then launches in time order.
* Eviction process: scripted pool events {t_s, pool, severity fraction 1.0, unavailable_s}. Every
  exposed (alive, running, not yet noticed) instance of the pool is a victim: noticed at t_s, killed at
  t_s + lead (schemas §2.1).
* Policies: `drain`, `replay` (replace_at kill | notice) and `overprovision_fallback` (standby
  promotion at the notice, replenishment at the kill, on-demand fallback when spot is refused).
* Startup: pending (unbilled) -> boot (const) -> weight load (bytes / per-flow rate, no
  contention) -> init (const) -> ready (arch §8.4).
* Billing (AWS, `aws_linux_v1`): per-second from `running`, 60 s minimum charged when the instance
  ends inside the costed window, every in-window charge refunded when the provider kills the
  instance at age < 3600 s (also after the window), spot price = on-demand x (1 - discount),
  noticed time takes precedence over other categories, promotion latency billed as standby.
* Requests: which in-flight requests are re-routed, fail (and are replayed) or finish in place,
  given each request's placement and timing in the failure-free run of the same fleet.
* Detection delay (`[policy] detect_s` = d, arch §8.9): a zero-lead kill at t ends the instance
  (billing, refund age) at t, but the policy reacts (replacement, standby promotion) at t + d.
  Requests in flight on the victim fail at t; requests the router sends to the dead replica in
  (t, t + d) fail at t + d. Which those are is predictable from the failure-free placement only
  under a round-robin router (the routable set and the routing sequence are unchanged until t + d).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

INF = float("inf")


def round_half_away(x: float) -> int:
    return int(math.floor(abs(x) + 0.5)) * (1 if x >= 0 else -1)


# --------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------


@dataclass
class Terms:
    """Provider terms (providers/aws.toml [billing], [notice]; arch §12.4)."""

    od_per_hour: float
    discount: float
    granularity_s: float = 1.0
    minimum_s: float = 60.0
    refund_horizon_s: Optional[float] = 3600.0  # None = no refund
    lead_s: float = 120.0

    def price_per_s(self, market: str) -> float:
        p = self.od_per_hour / 3600.0
        return p * (1.0 - self.discount) if market == "spot" else p


@dataclass
class Startup:
    pending_s: float
    boot_s: float
    init_s: float
    promotion_latency_s: float
    weight_load_s: float  # one replica copy per flow, all k flows in parallel, no contention
    standby_weights_resident: bool = True


@dataclass
class Fleet:
    instance_type: str
    zone: str
    gpus: int
    tp: int
    replicas: int
    spot_fraction: float
    standby: int = 0
    standby_market: str = "spot"

    @property
    def k(self) -> int:
        return self.gpus // self.tp

    @property
    def n_instances(self) -> int:
        return self.replicas // self.k

    @property
    def n_spot(self) -> int:
        return round_half_away(self.spot_fraction * self.n_instances)

    def pool(self, market: str) -> str:
        return f"{self.instance_type}|{self.zone}|{market}"


@dataclass
class PoolEvent:
    event_id: int
    t_s: float
    pool: str
    unavailable_s: Optional[float] = None
    lead_s: Optional[float] = None  # None = terms.lead_s
    # Realized victim ids (trace runs with fractional severity, whose keyed U draws belong to the
    # environment model, not to the recovery path). None = every exposed instance (fraction 1.0).
    victims: Optional[list] = None


@dataclass
class Policy:
    name: str  # drain | replay | overprovision_fallback
    replace_at: str = "kill"  # kill | notice
    od_fallback: bool = True
    detect_s: float = 0.0  # [policy] detect_s (arch §8.9)


@dataclass
class Scenario:
    name: str
    fleet: Fleet
    terms: Terms
    startup: Startup
    policy: Policy
    events: list
    t_warm: float
    t_end: float
    router: str = "kv_aware"


# --------------------------------------------------------------------------------------------
# Lifecycle
# --------------------------------------------------------------------------------------------


@dataclass
class Instance:
    id: int
    market: str
    standby: bool
    launched_s: float
    running_s: float
    ready_s: float  # weights loaded and initialized (active: joins serving; standby: idle)
    purpose: str = "initial"
    promoted_s: Optional[float] = None
    noticed_s: Optional[float] = None
    deadline_s: Optional[float] = None
    workers_killed_s: Optional[float] = None
    ended_s: Optional[float] = None
    end_kind: str = "censored"  # provider_kill | user_terminate | censored
    cause_event_id: Optional[int] = None
    cause_instance: Optional[int] = None
    detected_s: Optional[float] = None  # deferred zero-lead kill: when the policy hears of it

    @property
    def serving_from(self) -> Optional[float]:
        """Time the instance's replicas join serving (None = never)."""
        if not self.standby:
            return self.ready_s
        if self.promoted_s is None:
            return None
        return self.promoted_s + self._promotion_latency

    _promotion_latency: float = 0.0

    def alive_at(self, t: float) -> bool:
        return self.launched_s <= t and (self.ended_s is None or t < self.ended_s)

    def phase_intervals(self):
        """Billing intervals [(a, b, category)] from running to the end (inf when censored)."""
        end = INF if self.ended_s is None else self.ended_s
        pts = []
        if self.running_s < self.ready_s:
            pts.append((self.running_s, self.ready_s, "startup"))
        if self.standby:
            sb_end = INF if self.promoted_s is None else self.promoted_s + self._promotion_latency
            pts.append((self.ready_s, sb_end, "standby"))
            pts.append((sb_end, INF, "serving"))
        else:
            pts.append((self.ready_s, INF, "serving"))
        if self.workers_killed_s is not None:
            # WorkersKilled -> idle (from the kill_workers time on)
            cut = []
            for a, b, c in pts:
                if b <= self.workers_killed_s:
                    cut.append((a, b, c))
                elif a >= self.workers_killed_s:
                    continue
                else:
                    cut.append((a, self.workers_killed_s, c))
            cut.append((self.workers_killed_s, INF, "idle"))
            pts = cut
        if self.noticed_s is not None:
            # any time after the notice -> noticed (precedence)
            cut = []
            for a, b, c in pts:
                if b <= self.noticed_s:
                    cut.append((a, b, c))
                elif a >= self.noticed_s:
                    continue
                else:
                    cut.append((a, self.noticed_s, c))
            cut.append((max(self.noticed_s, self.running_s), INF, "noticed"))
            pts = cut
        out = []
        for a, b, c in pts:
            a2, b2 = max(a, self.running_s), min(b, end)
            if b2 > a2:
                out.append((a2, b2, c))
        return out


class Simulation:
    """Event-ordered replay of the scenario's instance lifecycle (no request engine)."""

    def __init__(self, sc: Scenario):
        self.sc = sc
        self.insts: list = []
        self.launch_log: list = []  # (t, id, market, purpose, cause_instance)
        self.refusals: list = []  # (t, pool, until)
        self.windows: dict = {}  # pool -> list[(start, end)] spot unavailability windows
        self.not_exposed: list = []  # realized victims the reference does not consider exposed

    # ---- launches ----
    def _new(self, t: float, market: str, standby: bool, purpose: str, cause_ev=None, cause_inst=None,
             warm=False) -> Instance:
        st = self.sc.startup
        if warm:
            h = self.sc.terms.refund_horizon_s or 0.0
            running = -(h + 1.0)
            inst = Instance(len(self.insts), market, standby, running, running, running, purpose)
        else:
            running = t + st.pending_s
            load = st.weight_load_s if (not standby or st.standby_weights_resident) else 0.0
            ready = running + st.boot_s + load + st.init_s
            inst = Instance(len(self.insts), market, standby, t, running, ready, purpose,
                            cause_event_id=cause_ev, cause_instance=cause_inst)
        inst._promotion_latency = st.promotion_latency_s
        self.insts.append(inst)
        if not warm:
            self.launch_log.append((t, inst.id, market, purpose, cause_inst))
        return inst

    def spot_available(self, t: float) -> bool:
        pool = self.sc.fleet.pool("spot")
        return not any(a <= t < b for a, b in self.windows.get(pool, []))

    def run(self):
        f, pol = self.sc.fleet, self.sc.policy
        n_spot = f.n_spot
        for i in range(f.n_instances):
            self._new(0.0, "spot" if i < n_spot else "on_demand", False, "initial", warm=True)
        for _ in range(f.standby):
            self._new(0.0, f.standby_market, True, "standby", warm=True)

        # Each event: notice at t_s, kill at t_s + lead. Process in time order; kills and notices
        # interleave, so build a queue.
        queue = []  # (t, order, kind, payload)
        for ev in self.sc.events:
            queue.append((ev.t_s, 0, "event", ev))
        seq = 0
        while queue:
            queue.sort(key=lambda x: (x[0], x[1]))
            t, _, kind, payload = queue.pop(0)
            if kind == "event":
                ev = payload
                lead = self.sc.terms.lead_s if ev.lead_s is None else ev.lead_s
                if ev.unavailable_s is not None:
                    # window opens at t_s and ends unavailable_s after the kill (schemas §2.1, avail §3.6)
                    self.windows.setdefault(ev.pool, []).append((ev.t_s, ev.t_s + lead + ev.unavailable_s))
                # exposure starts at `running` (arch §5.2); noticed instances are not re-selected
                exposed = [i for i in self.insts
                           if f.pool(i.market) == ev.pool and i.alive_at(t) and i.running_s <= t
                           and i.noticed_s is None]
                if ev.victims is None:
                    victims = exposed
                else:
                    ids = {i.id for i in exposed}
                    for vid in ev.victims:
                        if vid not in ids:
                            self.not_exposed.append((t, ev.event_id, vid))
                    victims = [self.insts[v] for v in ev.victims if v < len(self.insts)]
                for v in victims:
                    v.noticed_s, v.deadline_s, v.cause_event_id = t, t + lead, ev.event_id
                    seq += 1
                    queue.append((t + lead, 1, "kill", (v, ev)))
                if lead > 0:  # zero-lead victims get on_kill only (arch §8.2 step 5)
                    for v in victims:
                        self._on_notice(t, v, ev)
            elif kind == "kill":
                v, ev = payload
                v.ended_s, v.end_kind = t, "provider_kill"
                d = self.sc.policy.detect_s
                if d > 0 and v.deadline_s == v.noticed_s:
                    # arch §8.9: billing ends now; the policy hears of it at detection, which is
                    # processed before pool events at its time (§8.2 step 1b).
                    v.detected_s = t + d
                    queue.append((t + d, -1, "detect", (v, ev)))
                else:
                    self._on_kill(t, v, ev)
            elif kind == "detect":
                v, ev = payload
                self._on_kill(t, v, ev)
        return self

    # ---- policy reactions ----
    def _replacement(self, t, v, ev, standby=False, purpose="replacement"):
        market = v.market
        if market == "spot" and not self.spot_available(t):
            self.refusals.append((t, self.sc.fleet.pool("spot")))
            if self.sc.policy.name == "overprovision_fallback" and self.sc.policy.od_fallback and not standby:
                return self._new(t, "on_demand", False, "fallback", ev.event_id, v.id)
            return None  # drain/replay: retry later (not modelled; avoided in scripted cases)
        return self._new(t, market, standby, purpose, ev.event_id, v.id)

    def _ready_standby(self, t):
        for s in self.insts:
            if s.standby and s.promoted_s is None and s.noticed_s is None and s.alive_at(t) and s.ready_s <= t:
                return s
        return None

    def _on_notice(self, t, v, ev):
        pol = self.sc.policy
        if pol.name == "replay":
            v.workers_killed_s = t
        if pol.name == "overprovision_fallback":
            if v.standby and v.promoted_s is None:
                return
            sb = self._ready_standby(t)
            if sb is not None:
                sb.promoted_s = t
                v._obligation = "promoted"
                return
            if pol.replace_at == "notice":
                self._replacement(t, v, ev)
                v._obligation = "satisfied"
            else:
                v._obligation = "open"
            return
        if pol.replace_at == "notice":
            self._replacement(t, v, ev)

    def _on_kill(self, t, v, ev):
        pol = self.sc.policy
        if pol.name == "overprovision_fallback":
            if v.standby and v.promoted_s is None:
                self._replacement(t, v, ev, standby=True, purpose="standby")
                return
            ob = getattr(v, "_obligation", None)
            if ob == "promoted":
                self._replacement(t, v, ev, standby=True, purpose="standby")  # replenish
            elif ob == "satisfied":
                pass
            else:
                sb = self._ready_standby(t)
                if sb is not None:
                    sb.promoted_s = t
                    self._replacement(t, v, ev, standby=True, purpose="standby")
                else:
                    self._replacement(t, v, ev)
            return
        if pol.replace_at == "kill" or v.noticed_s is None:
            self._replacement(t, v, ev)


# --------------------------------------------------------------------------------------------
# Billing (aws_linux_v1 as documented)
# --------------------------------------------------------------------------------------------

CATS = ("serving", "idle", "standby", "startup", "noticed")


def bill(inst: Instance, terms: Terms, t_warm: float, t_end: float) -> dict:
    p = terms.price_per_s(inst.market)
    b = {c: 0.0 for c in CATS}
    b.update(refunded=0.0, transfer=0.0)
    for a, c_end, cat in inst.phase_intervals():
        lo, hi = max(a, t_warm), min(c_end, t_end)
        if hi > lo:
            b[cat] += (hi - lo) * p
    if inst.ended_s is not None and t_warm <= inst.ended_s < t_end:
        life = inst.ended_s - inst.running_s
        g = terms.granularity_s
        billed = max(terms.minimum_s, math.ceil(life / g - 1e-12) * g if g > 0 else life)
        if billed > life:
            b["startup"] += (billed - life) * p
    gross = sum(b[c] for c in CATS)
    if (inst.end_kind == "provider_kill" and terms.refund_horizon_s is not None
            and inst.ended_s is not None and inst.ended_s - inst.running_s < terms.refund_horizon_s):
        b["refunded"] = gross
    b["total"] = gross - b["refunded"] + b["transfer"]
    return b


def fleet_bill(insts, terms, t_warm, t_end) -> dict:
    tot = {c: 0.0 for c in CATS + ("refunded", "transfer", "total")}
    for i in insts:
        for k, v in bill(i, terms, t_warm, t_end).items():
            tot[k] += v
    return tot


# --------------------------------------------------------------------------------------------
# Downtime / degraded time (replica level)
# --------------------------------------------------------------------------------------------


def serving_intervals(inst: Instance, healthy: bool):
    """[(a, b, replicas)] when the instance's replicas serve. `healthy` excludes noticed time."""
    s = inst.serving_from
    if s is None:
        return []
    if inst.noticed_s is not None and inst.noticed_s <= s:
        return []  # noticed before it joins: never joins (review finding D2)
    e = INF
    if inst.ended_s is not None:
        e = inst.ended_s
    if inst.workers_killed_s is not None:
        e = min(e, inst.workers_killed_s)
    if healthy and inst.noticed_s is not None:
        e = min(e, inst.noticed_s)
    if inst.ended_s is not None and inst.ended_s <= s:
        return []
    return [(s, e)] if e > s else []


def availability(insts, k: int, target_replicas: int, t_warm: float, t_end: float, healthy: bool) -> dict:
    pts = {t_warm, t_end}
    ivs = []
    for i in insts:
        for a, b in serving_intervals(i, healthy):
            a, b = max(a, t_warm), min(b, t_end)
            if b > a:
                ivs.append((a, b))
                pts.update((a, b))
    pts = sorted(p for p in pts if t_warm <= p <= t_end)
    replica_s = degraded = down = 0.0
    for lo, hi in zip(pts, pts[1:]):
        mid = 0.5 * (lo + hi)
        n = k * sum(1 for a, b in ivs if a <= mid < b)
        replica_s += n * (hi - lo)
        if n < target_replicas:
            degraded += hi - lo
        if n == 0:
            down += hi - lo
    return {"replica_s": replica_s, "degraded_s": degraded, "down_s": down}


# --------------------------------------------------------------------------------------------
# Request fates
# --------------------------------------------------------------------------------------------


@dataclass
class FFRequest:
    """One request of the failure-free run (placement and timing)."""

    rid: str
    instance: int
    release_s: float
    first_sched_s: Optional[float]  # absolute
    done_s: Optional[float]  # absolute completion


def request_fates(ff: list, insts, policy: Policy, router: str = "kv_aware") -> dict:
    """Predicted fate per request touched by a notice.

    * at the notice, requests queued (not yet scheduled) on the victim are re-routed (`reroute`);
    * replay: running requests fail at the notice (`recomputed_at_notice`), then are replayed;
    * drain: running requests continue; those not done by the kill fail (`recomputed_at_kill`).
      Their failure-free completion time is used: after the notice the victim admits nothing new,
      so a request with FF completion <= deadline surely completes (`in_place`); one with FF
      completion > deadline is predicted to fail (`recomputed_at_kill`, marked `approx` when the
      notice lead is positive, since it may speed up once the victim's queue is re-routed).
    * zero lead: every running request fails at the kill (`recomputed_at_kill`).

    * detection delay d > 0 (arch §8.9), zero lead: requests released in (t, t + d) that the
      failure-free run placed on the victim are routed to the dead replica and fail at t + d
      (`recomputed_at_kill`); exact under round robin, `approx` under load-aware routers.

    Only victims among the failure-free fleet positions are considered (later replacements are
    assumed to receive no failure-free work; scripted scenarios keep it that way, except that a
    long detection delay can leave a replacement with backlog at a later kill: s8 at d = 60 has 2
    requests failing at the replacement's kill at 700 s that this function does not predict).
    """
    fates = {}
    for v in insts:
        if v.noticed_s is None or v.purpose != "initial":
            continue
        tn, tk = v.noticed_s, v.deadline_s
        for r in ff:
            # arch §8.2: the notice / kill (steps 2-5) comes before arrivals at the same t (step 7)
            if r.instance != v.id or r.release_s >= tn:
                continue
            if r.done_s is not None and r.done_s <= tn:
                continue
            if r.first_sched_s is None or r.first_sched_s > tn:
                fates[r.rid] = ("reroute", False)
            elif policy.name == "replay" and not v.standby:
                fates[r.rid] = ("recomputed_at_notice", False)
            elif tk == tn:
                fates[r.rid] = ("recomputed_at_kill", False)
            elif r.done_s is not None and r.done_s <= tk:
                fates[r.rid] = ("in_place", False)
            else:
                fates[r.rid] = ("recomputed_at_kill", True)
        if policy.detect_s > 0 and tk == tn:
            for r in ff:
                if r.instance == v.id and tn <= r.release_s < tn + policy.detect_s:
                    fates[r.rid] = ("recomputed_at_kill", router != "round_robin")
    return fates


def detection_window_rids(ff: list, insts, policy: Policy) -> set:
    """Requests released inside a zero-lead victim's detection window [t, t + d), wherever the
    failure-free run placed them. Under a load-aware router any of them may be routed to the dead
    replica (its signal looks idle-ish), so their fates are not predictable one by one."""
    out = set()
    if policy.detect_s <= 0:
        return out
    for v in insts:
        if v.noticed_s is None or v.purpose != "initial" or v.noticed_s != v.deadline_s:
            continue
        t = v.deadline_s
        out.update(r.rid for r in ff if t <= r.release_s < t + policy.detect_s)
    return out


def failure_times(ff: list, insts, policy: Policy, router: str = "kv_aware") -> dict:
    """Predicted first failure per request on a zero-lead victim: {rid: (t, exact, victim id)}.

    In flight (released before the kill, not done by it): the kill time, exact for every router
    (routing is identical to the failure-free run until the kill). Released in [t_k, t_d) and
    routed to the dead replica (d > 0; the kill is applied before arrivals at t_k, the detection
    before arrivals at t_d): the detection time, exact under round robin only.
    """
    out = {}
    for v in insts:
        if v.noticed_s is None or v.purpose != "initial" or v.deadline_s != v.noticed_s:
            continue
        tk = v.deadline_s
        td = tk + policy.detect_s
        for r in ff:
            if r.instance != v.id:
                continue
            if r.release_s < tk and not (r.done_s is not None and r.done_s <= tk):
                out[r.rid] = (tk, True, v.id)
            elif policy.detect_s > 0 and tk <= r.release_s < td:
                out[r.rid] = (td, router == "round_robin", v.id)
    return out
