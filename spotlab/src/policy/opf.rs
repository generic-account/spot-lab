//! `overprovision_fallback`: overprovision-fallback recovery and rebalance
//! (availability.md §3.5.1–3.5.3), on the replica-keyed callbacks.
//!
//! **Obligations.** Every interrupted active spot-lineage instance (a *victim*) gets exactly one
//! obligation, keyed by the instance, created at its first notice or loss. Its recovery is one
//! replacement instance that takes over every member slot the victim held: the one slot of a
//! width-`W` replica, or the single slot of each of the `k` width-1 replicas packed on it. The
//! replacement is
//! * a ready warm standby, promoted into the slot(s) (`SlotTarget::PromoteStandby`; the other
//!   packed replicas keep a reservation on it), at the notice or at the loss. A serving replica
//!   replaced make-before-break is superseded only once the plan is applied (`on_action`); a
//!   rejected promotion (a standby that died before its loss was detected) reopens its victims,
//!   which are repaired as if no standby were available;
//! * otherwise, at the loss (or at the notice with `replace_at = "notice"`), a launch of the
//!   victim's lineage market; a refused spot launch falls back to on-demand (`od_fallback`), and
//!   a launch refused in every allowed market is retried at the earliest `until` (also for a
//!   slot of a replica already rebuilding on its other, accepted launches).
//!
//! A replica that loses one member keeps its surviving members (`SlotTarget::Use`): capacity is
//! counted in replicas and member slots, never whole instances. A noticed member of a replica
//! that already stopped is replaced at once rather than waiting for its own loss. When the
//! victim dies after promotion, a spot standby is launched in its place (`standby_weights_resident`).
//! A lost unassigned standby is replenished like for like.
//!
//! **Rebalance** (`rebalance = "spothedge"`): each accepted on-demand fallback `o` of a spot
//! lineage is probed after `rebalance_cooldown_s + rebalance_probe_s`. A probe is deferred while
//! the role has a replica deficit or a refused recovery (`probe_deferrals.deficit`), or while
//! `max(1, ⌈rebalance_budget_frac · target⌉)` rebalances of the role are in flight
//! (`probe_deferrals.budget`). Otherwise it pre-spins a spot standby `r`. When `r` has booted,
//! the commit stages `o`'s slots onto `r` and drains every replica on `o`; `o` is terminated once
//! they have all drained, or after `rebalance_drain_timeout_s` (their workers are killed and the
//! requests replayed). A notice or loss of `r` before the commit abandons the pre-spin; one of
//! `o` itself is handled as in availability.md §3.5.3 R8 (`r` is adopted as `o`'s recovery).
//!
//! Role targets (`set_role_targets`) count replicas.

use std::collections::{BTreeMap, BTreeSet};

use super::api::{
    ActionId, ActionOutcome, Ctx, Cutover, ExecutionKey, InstanceId, LaunchPurpose, LaunchRequest, LifecycleState, Market,
    NoteReason, Plan, PlanScope, PolicyNote, ProbeDeferrals, RebalanceTransition, RecoveryOutcome,
    RecoveryPhase, RecoveryPolicy, ReplicaId, ReplicaLost, ReplicaPlan, ReplicaState,
    ReplicaTarget, ReplicaView, Role, SlotOccupancy, SlotTarget, Time,
};
use super::repair::{accepted, available, member_request, noticed_alive, resubmit_lost, retry_time, victims};
use crate::policy::tags::TagAlloc;
use crate::policy::{OpfParams, Rebalance, ReplaceAt};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// `replace_at = "kill"`, noticed, no ready standby: waits for the victim's loss.
    Open,
    Promoted { sb: InstanceId },
    Satisfied { by: InstanceId },
    Retry { tag: u64 },
}

#[derive(Clone, Debug)]
struct Obligation {
    state: State,
    role: Role,
    instance_type: String,
    lineage: Market,
    /// The victim is lost; the entry stays until its replacement's replicas are ready.
    dead: bool,
}

impl Obligation {
    fn successor(&self) -> Option<InstanceId> {
        match self.state {
            State::Promoted { sb } => Some(sb),
            State::Satisfied { by } => Some(by),
            State::Open | State::Retry { .. } => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum FbState {
    Serving { tag: u64 },
    Prespin { r: InstanceId },
    Draining { tag: u64 },
}

struct Fallback {
    role: Role,
    state: FbState,
}

#[derive(Debug)]
enum Timer {
    StandbyRetry(LaunchRequest),
    Recovery(InstanceId),
    Probe(InstanceId),
    DrainTimeout(InstanceId),
    /// A slot with no known victim whose launch was refused.
    Replica(ReplicaId),
}

/// Why a plan is being made: which noticed members may be replaced now.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// The notice of this instance.
    Notice(InstanceId),
    /// A loss, a drain or a standby becoming ready.
    Loss,
    /// The recovery timer of this victim (launch only, no standby check).
    Retry(InstanceId),
}

impl Mode {
    fn phase(self) -> RecoveryPhase {
        match self {
            Mode::Notice(_) => RecoveryPhase::Notice,
            Mode::Loss => RecoveryPhase::Kill,
            Mode::Retry(_) => RecoveryPhase::Retry,
        }
    }
}

enum Subject {
    Victim(InstanceId, Market),
    Orphan(ReplicaId),
}

enum Pick {
    Target(SlotTarget),
    /// Waits for a launch made earlier in this round for the same victim (packed replicas).
    Pending,
}

/// An issued plan whose outcome OPF waits for: a make-before-break plan (`new`) supersedes
/// `replica` only once applied, and a rejected promotion of `standbys` is undone and the
/// slots repaired as if no standby were available (a standby that died undetected still looks
/// ready through the controller view).
struct Staged {
    replica: ReplicaId,
    new: bool,
    standbys: Vec<InstanceId>,
    mode: Mode,
}

/// Per plan round: standbys promoted and victims launched for, so packed replicas share them.
#[derive(Default)]
struct Round {
    promoting: BTreeSet<InstanceId>,
    launching: BTreeSet<InstanceId>,
}

/// Per `plan` call: on-demand fallback state across its rounds.
#[derive(Default)]
struct Call {
    od: BTreeSet<InstanceId>,
    spot_until: BTreeMap<InstanceId, Time>,
    exhausted: BTreeSet<InstanceId>,
    orphans: BTreeSet<(ReplicaId, usize)>,
}

fn recovery(ctx: &mut dyn Ctx, victim: InstanceId, phase: RecoveryPhase, outcome: RecoveryOutcome) {
    ctx.note(PolicyNote::Recovery { victim, phase, outcome });
}

fn rebalance(
    ctx: &mut dyn Ctx,
    od: InstanceId,
    spot: Option<InstanceId>,
    transition: RebalanceTransition,
    reason: NoteReason,
) {
    ctx.note(PolicyNote::Rebalance { od, spot, transition, reason });
}

/// Interrupted (noticed or ended), and how.
fn interruption(ctx: &dyn Ctx, id: InstanceId) -> Option<(RecoveryPhase, NoteReason)> {
    match ctx.instance(id) {
        None => Some((RecoveryPhase::Kill, NoteReason::Kill)),
        Some(v) if matches!(v.state, LifecycleState::Ended | LifecycleState::Stopped) => {
            Some((RecoveryPhase::Kill, NoteReason::Kill))
        }
        Some(v) if v.notice_deadline.is_some() => Some((RecoveryPhase::Notice, NoteReason::Notice)),
        Some(_) => None,
    }
}

fn occupant(s: &SlotOccupancy) -> Option<InstanceId> {
    match s {
        SlotOccupancy::Attached(m) => Some(m.instance),
        SlotOccupancy::PendingLaunch(id) => Some(*id),
        SlotOccupancy::Vacant => None,
    }
}

/// The slot as it is: keep an attached member or a reservation.
fn hold(s: &SlotOccupancy) -> SlotTarget {
    match s {
        SlotOccupancy::Attached(m) => SlotTarget::Use(m.instance),
        SlotOccupancy::PendingLaunch(id) => SlotTarget::KeepReservation(*id),
        SlotOccupancy::Vacant => SlotTarget::Vacant,
    }
}

/// A promotion and a kept reservation of the same instance are the same outcome.
fn norm(t: &SlotTarget) -> SlotTarget {
    match t {
        SlotTarget::PromoteStandby(s) => SlotTarget::KeepReservation(*s),
        t => t.clone(),
    }
}

/// Promotes ready standbys, replaces lost member slots, and optionally moves temporary
/// on-demand fallback capacity back to spot.
pub struct OverprovisionFallback {
    weights_resident: bool,
    replace_at: ReplaceAt,
    params: OpfParams,
    /// Market lineage of instances this policy launched (an on-demand fallback is spot lineage).
    lineage: BTreeMap<InstanceId, Market>,
    obligations: BTreeMap<InstanceId, Obligation>,
    /// Vacant slot → the victim whose replacement fills it.
    seats: BTreeMap<(ReplicaId, usize), InstanceId>,
    fb: BTreeMap<InstanceId, Fallback>,
    /// Pre-spun rebalance standby → its fallback.
    owner: BTreeMap<InstanceId, InstanceId>,
    /// Committed fallback → the spot instance taking over its slots.
    swap: BTreeMap<InstanceId, InstanceId>,
    dismissed: BTreeSet<InstanceId>,
    /// Instances whose notice was handled (k notice calls for a packed instance).
    noticed: BTreeSet<InstanceId>,
    /// Instances whose loss was handled (k loss calls for a packed instance).
    dead: BTreeSet<InstanceId>,
    retrying: BTreeSet<ReplicaId>,
    /// Serving replicas replaced make-before-break by a promoted standby: they drain and
    /// retire, and are never repaired.
    superseded: BTreeSet<ReplicaId>,
    /// Plans awaiting their `on_action` outcome.
    staged: BTreeMap<ActionId, Staged>,
    /// Standbys whose promotion was rejected: never picked again (until their loss).
    refused: BTreeSet<InstanceId>,
    targets: BTreeMap<Role, u32>,
    deferrals: BTreeMap<Role, ProbeDeferrals>,
    timers: TagAlloc<Timer>,
}

impl OverprovisionFallback {
    pub fn new(weights_resident: bool, replace_at: ReplaceAt, params: OpfParams) -> Self {
        OverprovisionFallback {
            weights_resident,
            replace_at,
            params,
            lineage: BTreeMap::new(),
            obligations: BTreeMap::new(),
            seats: BTreeMap::new(),
            fb: BTreeMap::new(),
            owner: BTreeMap::new(),
            swap: BTreeMap::new(),
            dismissed: BTreeSet::new(),
            noticed: BTreeSet::new(),
            dead: BTreeSet::new(),
            retrying: BTreeSet::new(),
            superseded: BTreeSet::new(),
            staged: BTreeMap::new(),
            refused: BTreeSet::new(),
            targets: BTreeMap::new(),
            deferrals: BTreeMap::new(),
            timers: TagAlloc::new(),
        }
    }

    /// No recovery is pending: no open, retrying or promoted obligation, no vacant seat awaiting
    /// a victim's replacement, no replica retry, no pre-spin owned or dismissed, no rebalance
    /// cutover in flight (plus the replica state).
    #[cfg(test)]
    pub(crate) fn assert_no_recovery_bookkeeping(&self) {
        assert!(self.obligations.is_empty(), "obligations: {:?}", self.obligations.keys().collect::<Vec<_>>());
        assert!(self.dismissed.is_empty(), "dismissed: {:?}", self.dismissed);
        assert!(self.owner.is_empty(), "owned pre-spins: {:?}", self.owner);
        assert!(self.seats.is_empty(), "seats: {:?}", self.seats);
        assert!(self.swap.is_empty(), "swaps: {:?}", self.swap);
        assert!(self.retrying.is_empty(), "replica retries: {:?}", self.retrying);
    }

    fn spothedge(&self) -> bool {
        self.params.rebalance == Rebalance::Spothedge
    }

    /// Every timer goes through here: it must lie strictly in the future.
    fn arm(&mut self, ctx: &mut dyn Ctx, t: Time, timer: Timer) -> Option<u64> {
        if !t.is_finite() || t <= ctx.now() {
            ctx.fail(format!("OPF {timer:?} timer at {t} must be finite and later than {}", ctx.now()));
            return None;
        }
        Some(self.timers.arm(ctx, t, timer))
    }

    fn successor(&self, x: InstanceId) -> Option<InstanceId> {
        self.obligations.get(&x).and_then(Obligation::successor).or_else(|| self.swap.get(&x).copied())
    }

    fn is_successor(&self, s: InstanceId) -> bool {
        self.obligations.values().any(|o| o.successor() == Some(s)) || self.swap.values().any(|r| *r == s)
    }

    /// The instance that now stands for `x`: follows replacements of replacements.
    fn chase(&self, mut x: InstanceId) -> InstanceId {
        for _ in 0..64 {
            match self.successor(x) {
                Some(s) if s != x => x = s,
                _ => break,
            }
        }
        x
    }

    /// Current executions whose slots `x` (or a victim `x` replaces) holds or will fill.
    fn related_keys(&self, ctx: &dyn Ctx, x: InstanceId) -> Vec<ExecutionKey> {
        let mut out = Vec::new();
        let mut todo = vec![x];
        let mut seen = BTreeSet::new();
        while let Some(y) = todo.pop() {
            if !seen.insert(y) {
                continue;
            }
            out.extend(ctx.instance_replicas(y));
            for ((r, _), v) in &self.seats {
                if *v == y {
                    out.extend(ctx.replica(*r).map(|view| view.key));
                }
            }
            todo.extend(self.obligations.iter().filter(|(_, o)| o.successor() == Some(y)).map(|(v, _)| *v));
            todo.extend(self.swap.iter().filter(|(_, r)| **r == y).map(|(o, _)| *o));
        }
        out.sort();
        out.dedup();
        out
    }

    fn pick_standby(&self, ctx: &dyn Ctx, role: Role, instance_type: &str, round: &Round) -> Option<InstanceId> {
        ctx.instances()
            .into_iter()
            .find(|s| {
                s.standby
                    && s.state == LifecycleState::Standby
                    && s.notice_deadline.is_none()
                    && s.draining_since.is_none()
                    && s.slot.key_ns.role() == role
                    && s.slot.pool.instance_type == instance_type
                    && !self.owner.contains_key(&s.id)
                    && !self.refused.contains(&s.id)
                    && !round.promoting.contains(&s.id)
                    && !self.is_successor(s.id)
            })
            .map(|s| s.id)
    }

    fn launch_standby(&mut self, ctx: &mut dyn Ctx, req: LaunchRequest) {
        match accepted(&ctx.launch_standby(req.clone())) {
            Ok(sb) => {
                self.lineage.insert(sb, Market::Spot);
            }
            Err(until) => {
                let at = retry_time(ctx.now(), until);
                self.arm(ctx, at, Timer::StandbyRetry(req));
            }
        }
    }

    fn replenish_standby(&mut self, ctx: &mut dyn Ctx, role: Role, instance_type: String) {
        let req = LaunchRequest {
            role,
            instance_type,
            market: Market::Spot,
            standby: true,
            weights_resident: self.weights_resident,
            purpose: LaunchPurpose::Standby,
        };
        self.launch_standby(ctx, req);
    }

    fn new_obligation(&self, ctx: &dyn Ctx, x: InstanceId, view: Option<&ReplicaView>) -> Option<Obligation> {
        let (role, instance_type, market) = match ctx.instance(x) {
            Some(v) => (v.slot.key_ns.role(), v.slot.pool.instance_type.clone(), v.market),
            None => {
                let view = view?;
                (view.role, view.instance_type.clone(), view.market)
            }
        };
        Some(Obligation {
            state: State::Open,
            role,
            instance_type,
            lineage: self.lineage.get(&x).copied().unwrap_or(market),
            dead: false,
        })
    }

    /// The target for a slot taken over by successor `s`; `None` while `s` is a booting standby.
    fn successor_target(&self, ctx: &dyn Ctx, s: InstanceId, round: &mut Round) -> Option<SlotTarget> {
        if round.promoting.contains(&s) {
            return Some(SlotTarget::KeepReservation(s));
        }
        let v = ctx.instance(s)?;
        if !v.standby {
            Some(SlotTarget::KeepReservation(s))
        } else if v.state == LifecycleState::Standby {
            round.promoting.insert(s);
            Some(SlotTarget::PromoteStandby(s))
        } else {
            None
        }
    }

    /// Who each slot of `view` belongs to: its occupant, or for a vacant slot the victim it
    /// lost (its seat, else one of this loss's victims that was a member).
    fn occupants(&self, view: &ReplicaView, fresh: &[InstanceId]) -> Vec<Option<InstanceId>> {
        let in_slots: BTreeSet<InstanceId> = view.slots.iter().filter_map(occupant).collect();
        let members: BTreeSet<InstanceId> = view.members.iter().map(|m| m.instance).collect();
        let mut pool: Vec<InstanceId> =
            fresh.iter().copied().filter(|x| !in_slots.contains(x) && members.contains(x)).collect();
        if pool.is_empty() && view.slots.len() == 1 {
            pool.extend(fresh.iter().copied().find(|x| !in_slots.contains(x)));
        }
        let mut pool = pool.into_iter();
        let replica = view.key.replica;
        view.slots
            .iter()
            .enumerate()
            .map(|(i, s)| occupant(s).or_else(|| self.seats.get(&(replica, i)).copied()).or_else(|| pool.next()))
            .collect()
    }

    /// What a slot gets when `x`, standing for its occupant `x0`, is not replaced now.
    fn keep(&self, ctx: &dyn Ctx, x: InstanceId, x0: InstanceId, occ: &SlotOccupancy, round: &mut Round) -> SlotTarget {
        if x == x0 {
            hold(occ)
        } else {
            self.successor_target(ctx, x, round).unwrap_or_else(|| hold(occ))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pick(
        &mut self,
        ctx: &mut dyn Ctx,
        view: &ReplicaView,
        i: usize,
        x0: Option<InstanceId>,
        mode: Mode,
        round: &mut Round,
        call: &mut Call,
        subjects: &mut Vec<(usize, Subject)>,
    ) -> Pick {
        let occ = &view.slots[i];
        let replica = view.key.replica;
        let Some(x0) = x0 else {
            // A slot with no known victim: a plain like-for-like launch.
            if !call.orphans.insert((replica, i)) {
                return Pick::Target(SlotTarget::Vacant);
            }
            subjects.push((i, Subject::Orphan(replica)));
            return Pick::Target(SlotTarget::Launch(member_request(view)));
        };
        if *occ == SlotOccupancy::Vacant {
            self.seats.insert((replica, i), x0);
        }
        let x = self.chase(x0);
        let serving = view.state == ReplicaState::Serving;
        if available(ctx, x) {
            if x != x0 {
                // A successor takes x0's slot: if the driver later vacates it (a startup notice
                // on the successor), the seat still names x0.
                self.seats.insert((replica, i), x0);
            }
            return Pick::Target(self.keep(ctx, x, x0, occ, round));
        }
        let alive = noticed_alive(ctx, x);
        let now_ok = match mode {
            Mode::Notice(s) => x == s,
            Mode::Retry(s) => x == s || !serving,
            Mode::Loss => !serving,
        };
        if alive && !now_ok {
            return Pick::Target(self.keep(ctx, x, x0, occ, round));
        }
        if round.launching.contains(&x) {
            return Pick::Pending;
        }
        if call.exhausted.contains(&x) {
            return Pick::Target(SlotTarget::Vacant);
        }
        if !self.obligations.contains_key(&x) {
            match self.new_obligation(ctx, x, Some(view)) {
                Some(ob) => {
                    self.obligations.insert(x, ob);
                }
                None => return Pick::Target(SlotTarget::Vacant),
            }
        }
        let ob = self.obligations[&x].clone();
        let retrying = mode == Mode::Retry(x);
        if matches!(ob.state, State::Retry { .. }) && !retrying {
            return Pick::Target(if serving { hold(occ) } else { SlotTarget::Vacant });
        }
        if !retrying && ob.lineage == Market::Spot {
            if let Some(sb) = self.pick_standby(ctx, ob.role, &ob.instance_type, round) {
                round.promoting.insert(sb);
                self.obligations.get_mut(&x).unwrap().state = State::Promoted { sb };
                recovery(ctx, x, mode.phase(), RecoveryOutcome::Promoted { standby: sb });
                if !alive {
                    self.replenish_standby(ctx, ob.role, ob.instance_type.clone());
                }
                return Pick::Target(SlotTarget::PromoteStandby(sb));
            }
        }
        if matches!(mode, Mode::Notice(_)) && self.replace_at == ReplaceAt::Kill {
            return Pick::Target(hold(occ));
        }
        // A stopped (drained) replica's noticed member that is still alive is replaced at its
        // loss under `replace_at = "kill"`, as legacy OPF: the loss names this replica again.
        // A replica stopped by a peer's loss (another slot vacant) replaces it at once.
        let others_held = view.slots.iter().enumerate().all(|(j, s)| j == i || occupant(s).is_some());
        if alive && !serving && others_held && mode == Mode::Loss && self.replace_at == ReplaceAt::Kill {
            return Pick::Pending;
        }
        let od = call.od.contains(&x);
        let market = if od { Market::OnDemand } else { ob.lineage };
        // The slot is replaced: a refused launch leaves it vacant, and the seat keeps naming x0
        // (so a later plan sees the pending Retry rather than an unknown vacancy).
        self.seats.insert((replica, i), x0);
        round.launching.insert(x);
        subjects.push((i, Subject::Victim(x, market)));
        Pick::Target(SlotTarget::Launch(LaunchRequest {
            role: ob.role,
            instance_type: ob.instance_type,
            market,
            standby: false,
            weights_resident: false,
            purpose: if od { LaunchPurpose::Fallback } else { LaunchPurpose::Replacement },
        }))
    }

    /// Plans the executions `keys`: survivors stay, reservations and successors are kept, and
    /// each victim gets one replacement shared by every slot it held. A refused spot launch is
    /// retried on demand in a follow-up plan; packed replicas that wait on a launch made in this
    /// call keep a reservation on it in the next one.
    fn plan(&mut self, ctx: &mut dyn Ctx, keys: &[ExecutionKey], mode: Mode, fresh: &[InstanceId]) {
        let mut keys = keys.to_vec();
        keys.sort();
        keys.dedup();
        let mut call = Call::default();
        let mut last: BTreeMap<ReplicaId, Vec<SlotTarget>> = BTreeMap::new();
        for _ in 0..4 {
            let mut round = Round::default();
            // One plan per replica (a single-scope plan names exactly one).
            let mut plans: Vec<(Plan, Vec<(usize, Subject)>, ReplicaId)> = Vec::new();
            for &key in &keys {
                if self.superseded.contains(&key.replica)
                    || self.staged.values().any(|s| s.new && s.replica == key.replica)
                {
                    continue;
                }
                let Some(view) = ctx.replica(key.replica) else { continue };
                // Serving (staged at a notice) or orphaned (awaiting repair); a replica being
                // rebuilt already has its plan, unless this call made it (an on-demand
                // follow-up for a refused spot slot) or this is the retry of a slot its plan
                // left vacant (a refused launch of a partially filled replica).
                let rebuilding = view.state == ReplicaState::Reconfiguring
                    && !last.contains_key(&key.replica)
                    && !self.retries_vacant_seat(&view, mode);
                if view.key != key || rebuilding {
                    continue;
                }
                let occ = self.occupants(&view, fresh);
                let mut slots = Vec::with_capacity(occ.len());
                let mut subj = Vec::new();
                let mut pending = false;
                for (i, x0) in occ.into_iter().enumerate() {
                    match self.pick(ctx, &view, i, x0, mode, &mut round, &mut call, &mut subj) {
                        Pick::Target(t) => slots.push(t),
                        Pick::Pending => {
                            pending = true;
                            slots.push(SlotTarget::Vacant);
                        }
                    }
                }
                if pending {
                    continue;
                }
                let normed: Vec<SlotTarget> = slots.iter().map(norm).collect();
                let include = match last.get(&key.replica) {
                    Some(prev) => *prev != normed,
                    None => {
                        view.state != ReplicaState::Serving
                            || slots.iter().zip(&view.slots).any(|(t, s)| *t != hold(s))
                    }
                };
                if !include {
                    continue;
                }
                let target = match self.make_before_break(ctx, &view, &slots, &round) {
                    Some(sb) => {
                        // Make-before-break: the standby serves as a new replica now; the
                        // noticed one drains and retires (never repaired).
                        slots = vec![SlotTarget::PromoteStandby(sb)];
                        ReplicaTarget::New
                    }
                    None => ReplicaTarget::Existing(view.key),
                };
                let rp = ReplicaPlan { target, layout: view.layout, slots };
                let plan = Plan { role: view.role, scope: PlanScope::Single, cutover: Cutover::WhenStopped, replicas: vec![rp] };
                plans.push((plan, subj, key.replica));
            }
            if plans.is_empty() {
                break;
            }
            let mut issued = false;
            for (plan, subj, replica) in plans {
                let new = plan.replicas[0].target == ReplicaTarget::New;
                let standbys: Vec<InstanceId> = plan.replicas[0]
                    .slots
                    .iter()
                    .filter_map(|t| match t {
                        SlotTarget::PromoteStandby(s) => Some(*s),
                        SlotTarget::KeepReservation(s) if round.promoting.contains(s) => Some(*s),
                        _ => None,
                    })
                    .collect();
                let Ok(ticket) = ctx.reconfigure(plan.clone()) else { continue };
                issued = true;
                if new || !standbys.is_empty() {
                    self.staged.insert(ticket.id, Staged { replica, new, standbys, mode });
                }
                if new {
                    // Superseded once applied (`on_action`); skipped by later rounds meanwhile.
                    continue;
                }
                let mut eff: Vec<SlotTarget> = plan.replicas[0]
                    .slots
                    .iter()
                    .map(|t| if matches!(t, SlotTarget::Launch(_)) { SlotTarget::Vacant } else { norm(t) })
                    .collect();
                for ((si, subject), (_, _, outcome)) in subj.into_iter().zip(&ticket.launches) {
                    let result = accepted(outcome);
                    if let Ok(id) = result {
                        eff[si] = SlotTarget::KeepReservation(id);
                    }
                    self.launched(ctx, subject, result, mode, &mut call);
                }
                last.insert(replica, eff);
            }
            if !issued {
                break;
            }
        }
    }

    /// The recovery timer of the victim that a vacant slot of `view` waits for: the retry
    /// re-plans that slot even though the replica is already being rebuilt (its other slots
    /// were filled by the plan whose launch for this one was refused).
    fn retries_vacant_seat(&self, view: &ReplicaView, mode: Mode) -> bool {
        let Mode::Retry(x) = mode else { return false };
        view.slots.iter().enumerate().any(|(i, s)| {
            *s == SlotOccupancy::Vacant && self.seats.get(&(view.key.replica, i)).is_some_and(|v| self.chase(*v) == x)
        })
    }

    /// A staged promotion was rejected (the standby is not available, e.g. it died before its
    /// loss was detected): the victims it was to replace are open again and their slots are
    /// repaired as if no standby were available. The noticed replica is not superseded.
    fn promotion_rejected(&mut self, ctx: &mut dyn Ctx, st: Staged) {
        let mut victims = Vec::new();
        for &sb in &st.standbys {
            self.refused.insert(sb);
            let mine: Vec<InstanceId> = self
                .obligations
                .iter()
                .filter(|(_, o)| o.state == State::Promoted { sb })
                .map(|(x, _)| *x)
                .collect();
            for &x in &mine {
                self.obligations.get_mut(&x).unwrap().state = State::Open;
            }
            // A dead victim's promotion already replenished the standby: its own loss must not
            // replenish it again.
            if mine.iter().any(|&x| self.obligations[&x].dead || !noticed_alive(ctx, x)) {
                self.dismissed.insert(sb);
            }
            victims.extend(mine);
        }
        if victims.is_empty() {
            return;
        }
        let mut keys: Vec<ExecutionKey> = victims.iter().flat_map(|&x| self.related_keys(ctx, x)).collect();
        keys.extend(ctx.replica(st.replica).map(|v| v.key));
        // A notice-time plan is redone at the notice while the noticed victim is alive, else
        // as at a loss.
        let mode = match st.mode {
            Mode::Notice(s) if noticed_alive(ctx, s) => st.mode,
            Mode::Notice(_) => Mode::Loss,
            m => m,
        };
        self.plan(ctx, &keys, mode, &[]);
        if matches!(mode, Mode::Notice(_)) {
            for x in victims {
                if self.obligations.get(&x).is_some_and(|o| o.state == State::Open) {
                    recovery(ctx, x, RecoveryPhase::Notice, RecoveryOutcome::Open);
                }
            }
        }
    }

    /// The standby a serving width-1 replica on a noticed instance moves to, when its only
    /// slot is promoted (or shares a standby promoted in this round): the standby serves as a
    /// new replica at once rather than as a cutover of the noticed one. (A rebalance swap off
    /// a healthy fallback stays a drain-then-cutover of the same replica.)
    fn make_before_break(&self, ctx: &dyn Ctx, view: &ReplicaView, slots: &[SlotTarget], round: &Round) -> Option<InstanceId> {
        if view.state != ReplicaState::Serving || slots.len() != 1 || view.slots.len() != 1 {
            return None;
        }
        if !occupant(&view.slots[0]).is_some_and(|x0| noticed_alive(ctx, x0)) {
            return None;
        }
        match slots[0] {
            SlotTarget::PromoteStandby(sb) => Some(sb),
            SlotTarget::KeepReservation(sb) if round.promoting.contains(&sb) => Some(sb),
            _ => None,
        }
    }

    /// `replica` was replaced by a new one: it is left to drain and retire.
    fn supersede(&mut self, replica: ReplicaId) {
        self.superseded.insert(replica);
        self.seats.retain(|(r, _), _| *r != replica);
        self.retrying.remove(&replica);
    }

    /// The outcome of one launch made by `plan`.
    fn launched(&mut self, ctx: &mut dyn Ctx, subject: Subject, result: Result<InstanceId, Time>, mode: Mode, call: &mut Call) {
        let now = ctx.now();
        match subject {
            Subject::Orphan(r) => {
                if let Err(until) = result {
                    if self.retrying.insert(r) {
                        self.arm(ctx, retry_time(now, until), Timer::Replica(r));
                    }
                }
            }
            Subject::Victim(x, market) => {
                let Some(ob) = self.obligations.get(&x).cloned() else { return };
                match result {
                    Ok(id) => {
                        self.obligations.get_mut(&x).unwrap().state = State::Satisfied { by: id };
                        self.lineage.insert(id, ob.lineage);
                        recovery(ctx, x, mode.phase(), RecoveryOutcome::Launched { inst: id, market });
                        if ob.lineage == Market::Spot && market == Market::OnDemand && self.spothedge() {
                            let t = now + self.params.rebalance_cooldown_s + self.params.rebalance_probe_s;
                            if let Some(tag) = self.arm(ctx, t, Timer::Probe(id)) {
                                self.fb.insert(id, Fallback { role: ob.role, state: FbState::Serving { tag } });
                                rebalance(ctx, id, None, RebalanceTransition::FallbackCreated, NoteReason::Refused);
                            }
                        }
                    }
                    Err(until) => {
                        if market == Market::Spot && ob.lineage == Market::Spot && self.params.od_fallback && call.od.insert(x) {
                            call.spot_until.insert(x, until);
                            return;
                        }
                        let until = call.spot_until.get(&x).map_or(until, |s| s.min(until));
                        let at = retry_time(now, until);
                        call.exhausted.insert(x);
                        if let Some(tag) = self.arm(ctx, at, Timer::Recovery(x)) {
                            self.obligations.get_mut(&x).unwrap().state = State::Retry { tag };
                            recovery(ctx, x, mode.phase(), RecoveryOutcome::Retry { at });
                        }
                    }
                }
            }
        }
    }

    /// A lost instance, once (a packed instance is reported once per replica). Returns other
    /// executions to plan (those a lost successor was to fill).
    fn victim_lost(&mut self, ctx: &mut dyn Ctx, x: InstanceId, unassigned: bool, retired: bool) -> Vec<ExecutionKey> {
        self.noticed.remove(&x);
        self.refused.remove(&x);
        if self.dismissed.remove(&x) {
            self.lineage.remove(&x);
            return Vec::new();
        }
        if let Some(&o) = self.owner.get(&x) {
            self.abandon(ctx, o, x, NoteReason::Kill, true, true);
            return Vec::new();
        }
        if self.interrupt_fallback(ctx, x, RecoveryPhase::Kill, NoteReason::Kill) || self.swap.contains_key(&x) {
            return Vec::new();
        }
        let view = ctx.instance(x);
        if unassigned && view.as_ref().is_some_and(|v| v.standby) && !self.is_successor(x) && !self.obligations.contains_key(&x) {
            let v = view.unwrap();
            self.lineage.remove(&x);
            self.replenish_standby(ctx, v.slot.key_ns.role(), v.slot.pool.instance_type.clone());
            return Vec::new();
        }
        if !self.obligations.contains_key(&x) {
            let Some(ob) = self.new_obligation(ctx, x, None) else { return Vec::new() };
            self.obligations.insert(x, ob);
        }
        self.lineage.remove(&x);
        let ob = self.obligations.get_mut(&x).unwrap();
        ob.dead = true;
        let ob = ob.clone();
        if matches!(ob.state, State::Promoted { .. }) {
            self.replenish_standby(ctx, ob.role, ob.instance_type.clone());
        }
        if !unassigned && !retired {
            return Vec::new();
        }
        let mut keys = self.related_keys(ctx, x);
        keys.retain(|k| !self.superseded.contains(&k.replica));
        if !unassigned {
            // The loss of a retired (superseded) replica's member: nothing left to repair.
            if keys.is_empty() && !matches!(ob.state, State::Retry { .. }) {
                self.obligations.remove(&x);
            }
            return Vec::new();
        }
        if keys.is_empty() && !matches!(ob.state, State::Retry { .. }) {
            self.obligations.remove(&x);
        }
        keys
    }

    // ---- rebalance (availability.md §3.5.3) ----

    fn rearm_probe(&mut self, ctx: &mut dyn Ctx, o: InstanceId) {
        let at = ctx.now() + self.params.rebalance_probe_s;
        if let Some(tag) = self.arm(ctx, at, Timer::Probe(o)) {
            if let Some(f) = self.fb.get_mut(&o) {
                f.state = FbState::Serving { tag };
            }
        }
    }

    /// A slot is covered when the instance standing for it is alive, unnoticed and not
    /// draining.
    fn slot_covered(&self, ctx: &dyn Ctx, s: &SlotOccupancy) -> bool {
        occupant(s).map(|x0| self.chase(x0)).is_some_and(|x| {
            available(ctx, x)
                && !self.owner.contains_key(&x)
                && ctx.instance(x).is_some_and(|v| v.draining_since.is_none())
        })
    }

    /// Fewer fully covered replicas than the role's target.
    fn has_deficit(&self, ctx: &dyn Ctx, role: Role, target: u32) -> bool {
        let covered = ctx
            .role_replicas(role)
            .iter()
            .filter(|v| v.state != ReplicaState::Orphaned && !v.slots.is_empty())
            .filter(|v| v.slots.iter().all(|s| self.slot_covered(ctx, s)))
            .count();
        covered < target as usize
    }

    fn probe(&mut self, ctx: &mut dyn Ctx, o: InstanceId, role: Role) {
        let target = self.targets.get(&role).copied().unwrap_or(0);
        if self.has_deficit(ctx, role, target)
            || self.obligations.values().any(|ob| ob.role == role && matches!(ob.state, State::Retry { .. }))
        {
            self.deferrals.entry(role).or_default().deficit += 1;
            self.rearm_probe(ctx, o);
            return;
        }
        let budget = ((self.params.rebalance_budget_frac * f64::from(target)).ceil() as usize).max(1);
        let busy = self.fb.values().filter(|f| f.role == role && !matches!(f.state, FbState::Serving { .. })).count();
        if busy >= budget {
            self.deferrals.entry(role).or_default().budget += 1;
            self.rearm_probe(ctx, o);
            return;
        }
        let Some(v) = ctx.instance(o) else { return };
        let req = LaunchRequest {
            role: v.slot.key_ns.role(),
            instance_type: v.slot.pool.instance_type.clone(),
            market: Market::Spot,
            standby: true,
            weights_resident: true,
            purpose: LaunchPurpose::Rebalance,
        };
        match accepted(&ctx.launch_standby(req)) {
            Ok(r) => {
                self.lineage.insert(r, Market::Spot);
                self.owner.insert(r, o);
                self.fb.get_mut(&o).unwrap().state = FbState::Prespin { r };
                rebalance(ctx, o, Some(r), RebalanceTransition::PrespinStarted, NoteReason::None);
            }
            Err(_) => self.rearm_probe(ctx, o),
        }
    }

    fn abandon(&mut self, ctx: &mut dyn Ctx, o: InstanceId, r: InstanceId, reason: NoteReason, kill_callback: bool, rearm: bool) {
        self.owner.remove(&r);
        if !kill_callback {
            self.dismissed.insert(r);
        }
        self.lineage.remove(&r);
        if rearm {
            self.rearm_probe(ctx, o);
        }
        rebalance(ctx, o, Some(r), RebalanceTransition::Abandoned, reason);
    }

    /// `r` becomes `o`'s recovery: it is promoted into `o`'s slots once booted.
    fn adopt(&mut self, ctx: &mut dyn Ctx, o: InstanceId, r: InstanceId, phase: RecoveryPhase, reason: NoteReason) {
        self.owner.remove(&r);
        let role = self.fb.remove(&o).map(|f| f.role);
        if let Some(mut ob) = self.new_obligation(ctx, o, None) {
            ob.state = State::Satisfied { by: r };
            ob.dead = phase == RecoveryPhase::Kill;
            if let Some(role) = role {
                ob.role = role;
            }
            self.obligations.insert(o, ob);
        }
        rebalance(ctx, o, Some(r), RebalanceTransition::AdoptedAsRecovery, reason);
        recovery(ctx, o, phase, RecoveryOutcome::Adopted { inst: r });
    }

    /// R8. Returns true when the interruption of fallback `o` needs no ordinary recovery.
    fn interrupt_fallback(&mut self, ctx: &mut dyn Ctx, o: InstanceId, phase: RecoveryPhase, reason: NoteReason) -> bool {
        let Some(f) = self.fb.get(&o) else { return false };
        match f.state {
            FbState::Draining { .. } => {
                self.fb.remove(&o);
                if phase == RecoveryPhase::Notice {
                    self.dismissed.insert(o);
                }
                self.lineage.remove(&o);
                rebalance(ctx, o, None, RebalanceTransition::DrainInterrupted, reason);
                return true;
            }
            FbState::Prespin { r } => {
                if let Some((_, r_reason)) = interruption(ctx, r) {
                    self.abandon(ctx, o, r, r_reason, false, false);
                } else {
                    self.adopt(ctx, o, r, phase, reason);
                    return true;
                }
            }
            FbState::Serving { .. } => {}
        }
        self.fb.remove(&o);
        rebalance(ctx, o, None, RebalanceTransition::FallbackInterrupted, reason);
        false
    }

    /// R4 at `r`'s readiness.
    fn commit(&mut self, ctx: &mut dyn Ctx, o: InstanceId, r: InstanceId) {
        if let Some((_, reason)) = interruption(ctx, r) {
            self.abandon(ctx, o, r, reason, false, true);
            return;
        }
        if let Some((phase, reason)) = interruption(ctx, o) {
            self.adopt(ctx, o, r, phase, reason);
            let keys = self.related_keys(ctx, o);
            self.plan(ctx, &keys, Mode::Loss, &[]);
            return;
        }
        self.owner.remove(&r);
        self.swap.insert(o, r);
        let keys = ctx.instance_replicas(o);
        self.plan(ctx, &keys, Mode::Loss, &[]);
        let serving: Vec<ExecutionKey> = keys
            .iter()
            .copied()
            .filter(|k| ctx.replica(k.replica).is_some_and(|v| v.key == *k && v.state == ReplicaState::Serving))
            .collect();
        if serving.is_empty() {
            ctx.terminate(o);
            self.fb.remove(&o);
            self.lineage.remove(&o);
            rebalance(ctx, o, Some(r), RebalanceTransition::CommittedOdTerminated, NoteReason::None);
            return;
        }
        for k in serving {
            ctx.drain_replica(k);
        }
        let t = ctx.now() + self.params.rebalance_drain_timeout_s;
        if let Some(tag) = self.arm(ctx, t, Timer::DrainTimeout(o)) {
            self.fb.get_mut(&o).unwrap().state = FbState::Draining { tag };
            rebalance(ctx, o, Some(r), RebalanceTransition::Committed, NoteReason::None);
        }
    }

    /// Drops finished rebalance swaps `o -> r`: `o` no longer serves (no fallback state, gone
    /// or off every replica) and `r` either serves or is itself under its own recovery.
    fn settle_swaps(&mut self, ctx: &dyn Ctx) {
        let done: Vec<InstanceId> = self
            .swap
            .iter()
            .filter(|(o, r)| {
                !self.fb.contains_key(*o)
                    && (self.dead.contains(*o) || ctx.instance_replicas(**o).is_empty())
                    && (self.obligations.contains_key(*r)
                        || ctx.instance(**r).is_some_and(|v| v.state == LifecycleState::Serving))
            })
            .map(|(o, _)| *o)
            .collect();
        for o in done {
            self.swap.remove(&o);
        }
    }

    fn end_drain(&mut self, ctx: &mut dyn Ctx, o: InstanceId, transition: RebalanceTransition) {
        if transition == RebalanceTransition::DrainTimeout {
            for k in ctx.instance_replicas(o) {
                if ctx.replica(k.replica).is_some_and(|v| v.key == k && v.state == ReplicaState::Serving) {
                    ctx.kill_workers(k);
                }
            }
        }
        ctx.terminate(o);
        self.fb.remove(&o);
        self.lineage.remove(&o);
        rebalance(ctx, o, None, transition, NoteReason::None);
    }
}

impl RecoveryPolicy for OverprovisionFallback {
    fn name(&self) -> &'static str {
        "overprovision_fallback"
    }

    fn set_role_targets(&mut self, targets: &BTreeMap<Role, u32>) {
        self.targets.clone_from(targets);
    }

    fn probe_deferrals(&self, role: Role) -> ProbeDeferrals {
        self.deferrals.get(&role).copied().unwrap_or_default()
    }

    fn on_member_notice(&mut self, ctx: &mut dyn Ctx, _execution: Option<ExecutionKey>, inst: InstanceId, _deadline: Time) {
        if !self.noticed.insert(inst) {
            return;
        }
        let Some(v) = ctx.instance(inst) else { return };
        if self.dismissed.contains(&inst) {
            return;
        }
        if let Some(&o) = self.owner.get(&inst) {
            self.abandon(ctx, o, inst, NoteReason::Notice, false, true);
            return;
        }
        if v.standby && !self.is_successor(inst) {
            return;
        }
        if self.interrupt_fallback(ctx, inst, RecoveryPhase::Notice, NoteReason::Notice) {
            let keys = self.related_keys(ctx, inst);
            self.plan(ctx, &keys, Mode::Notice(inst), &[]);
            return;
        }
        if self.obligations.contains_key(&inst) {
            return;
        }
        let Some(ob) = self.new_obligation(ctx, inst, None) else { return };
        self.obligations.insert(inst, ob);
        let keys = self.related_keys(ctx, inst);
        self.plan(ctx, &keys, Mode::Notice(inst), &[]);
        if self.obligations.get(&inst).is_some_and(|o| o.state == State::Open) {
            recovery(ctx, inst, RecoveryPhase::Notice, RecoveryOutcome::Open);
        }
    }

    fn on_replica_lost(&mut self, ctx: &mut dyn Ctx, lost: &ReplicaLost) {
        resubmit_lost(ctx, lost);
        let fresh = victims(lost);
        let unassigned = lost.failed_execution.is_none();
        let retired = lost.failed_execution.is_some_and(|k| self.superseded.contains(&k.replica));
        let mut keys = Vec::new();
        for &x in &fresh {
            if self.dead.insert(x) {
                keys.extend(self.victim_lost(ctx, x, unassigned, retired));
            }
        }
        keys.extend(lost.expected_repair);
        self.plan(ctx, &keys, Mode::Loss, &fresh);
        self.settle_swaps(ctx);
    }

    fn on_replica_ready(&mut self, ctx: &mut dyn Ctx, execution: Option<ExecutionKey>, standby: Option<InstanceId>) {
        if let Some(key) = execution {
            let Some(view) = ctx.replica(key.replica) else { return };
            let here: BTreeSet<InstanceId> = view.slots.iter().filter_map(occupant).collect();
            // Done: a dead victim whose replacement (or the replacement of a lost replacement)
            // now serves here.
            let done: Vec<InstanceId> = self
                .obligations
                .iter()
                .filter(|(_, o)| o.dead && o.successor().is_some_and(|s| here.contains(&s) || here.contains(&self.chase(s))))
                .map(|(x, _)| *x)
                .collect();
            for x in done {
                self.obligations.remove(&x);
            }
            self.seats.retain(|(r, _), _| *r != key.replica);
            self.retrying.remove(&key.replica);
            self.settle_swaps(ctx);
            return;
        }
        let Some(s) = standby else { return };
        if let Some(&o) = self.owner.get(&s) {
            self.commit(ctx, o, s);
            return;
        }
        // A standby adopted as a recovery while it booted: promote it now.
        let keys = self.related_keys(ctx, s);
        if !keys.is_empty() {
            self.plan(ctx, &keys, Mode::Loss, &[]);
        }
    }

    fn on_action(&mut self, ctx: &mut dyn Ctx, id: ActionId, outcome: &ActionOutcome) {
        let Some(st) = self.staged.remove(&id) else { return };
        match outcome {
            ActionOutcome::Applied { .. } => {
                if st.new {
                    self.supersede(st.replica);
                    // Not orphaned once it stops: it retires (summary.replicas).
                    ctx.retire_replica(st.replica);
                }
            }
            ActionOutcome::Rejected(_) => self.promotion_rejected(ctx, st),
        }
    }

    fn on_replica_drained(&mut self, ctx: &mut dyn Ctx, execution: ExecutionKey) {
        self.plan(ctx, &[execution], Mode::Loss, &[]);
        let done: Vec<InstanceId> = self
            .fb
            .iter()
            .filter(|(o, f)| matches!(f.state, FbState::Draining { .. }) && ctx.instance_replicas(**o).is_empty())
            .map(|(o, _)| *o)
            .collect();
        for o in done {
            self.end_drain(ctx, o, RebalanceTransition::Drained);
        }
    }

    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        match self.timers.take(tag) {
            Some(Timer::StandbyRetry(req)) => self.launch_standby(ctx, req),
            Some(Timer::Recovery(x))
                if self.obligations.get(&x).is_some_and(|o| o.state == State::Retry { tag }) =>
            {
                let keys = self.related_keys(ctx, x);
                self.plan(ctx, &keys, Mode::Retry(x), &[]);
            }
            Some(Timer::Probe(o)) => {
                if let Some(f) = self.fb.get(&o) {
                    if matches!(f.state, FbState::Serving { tag: t } if t == tag) {
                        let role = f.role;
                        self.probe(ctx, o, role);
                    }
                }
            }
            Some(Timer::DrainTimeout(o))
                if self.fb.get(&o).is_some_and(|f| matches!(f.state, FbState::Draining { tag: t } if t == tag)) =>
            {
                self.end_drain(ctx, o, RebalanceTransition::DrainTimeout)
            }
            Some(Timer::Replica(r)) => {
                self.retrying.remove(&r);
                if let Some(view) = ctx.replica(r) {
                    if view.state == ReplicaState::Orphaned {
                        self.plan(ctx, &[view.key], Mode::Loss, &[]);
                    }
                }
            }
            _ => {}
        }
    }
}
