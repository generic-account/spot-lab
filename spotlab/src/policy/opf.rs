//! Overprovision-fallback recovery and rebalance (availability.md §3.5.1–3.5.3).

use std::collections::{BTreeMap, BTreeSet};

use spotlab_core::{
    InstanceId, InstanceView, LaunchOutcome, LaunchPurpose, LaunchRequest, LifecycleState,
    Market, NoteReason, PolicyNote, ProbeDeferrals, RebalanceTransition, RecoveryOutcome,
    RecoveryPhase, RequestId, Role, Time,
};
use spotlab_core::legacy::{Ctx, RecoveryPolicy};

use super::{replacement_of, OpfParams, Rebalance, ReplaceAt, RETRY_S};

#[derive(Clone, Copy)]
enum Obligation {
    Open,
    Promoted { sb: InstanceId },
    Satisfied { by: InstanceId },
    Retry { gen: u64 },
}

#[derive(Clone, Copy)]
enum FallbackState {
    Serving { gen: u64 },
    Prespin { r: InstanceId },
    Draining { gen: u64 },
}

struct Fallback {
    role: Role,
    state: FallbackState,
}

#[derive(Debug)]
enum Timer {
    StandbyRetry(LaunchRequest),
    Recovery(InstanceId),
    Probe(InstanceId),
    DrainTimeout(InstanceId),
}

/// The unique timer tag also serves as its generation. A state transition fences its old tag
/// even if the timer is already queued in the driver.
#[derive(Default)]
struct TagAlloc {
    next: u64,
    pending: BTreeMap<u64, Timer>,
}

impl TagAlloc {
    fn arm(&mut self, ctx: &mut dyn Ctx, t: Time, timer: Timer) -> Option<u64> {
        if !t.is_finite() || t <= ctx.now() {
            ctx.fail(format!(
                "OPF {timer:?} timer at {t} must be finite and later than {}",
                ctx.now()
            ));
            return None;
        }
        let tag = self.next;
        self.next = self.next.checked_add(1).expect("OPF timer tags exhausted");
        self.pending.insert(tag, timer);
        ctx.set_timer(t, tag);
        Some(tag)
    }
}

fn retry_time(now: Time, until: Time) -> Time {
    if until.is_finite() && until > now {
        until
    } else {
        now + RETRY_S
    }
}

fn accepted(outcome: LaunchOutcome) -> Result<InstanceId, Time> {
    match outcome {
        LaunchOutcome::Launched(id) | LaunchOutcome::Scheduled { id, .. } => Ok(id),
        LaunchOutcome::Unavailable { until } => Err(until),
    }
}

fn recovery(ctx: &mut dyn Ctx, victim: InstanceId, phase: RecoveryPhase, outcome: RecoveryOutcome) {
    ctx.note(PolicyNote::Recovery {
        victim,
        phase,
        outcome,
    });
}

fn rebalance(
    ctx: &mut dyn Ctx,
    od: InstanceId,
    spot: Option<InstanceId>,
    transition: RebalanceTransition,
    reason: NoteReason,
) {
    ctx.note(PolicyNote::Rebalance {
        od,
        spot,
        transition,
        reason,
    });
}

fn interruption(v: &InstanceView) -> Option<(RecoveryPhase, NoteReason)> {
    if v.state == LifecycleState::Ended {
        Some((RecoveryPhase::Kill, NoteReason::Kill))
    } else if v.notice_deadline.is_some() {
        Some((RecoveryPhase::Notice, NoteReason::Notice))
    } else {
        None
    }
}

/// Promotes ready standbys, replaces lost active capacity, and optionally moves temporary
/// on-demand fallback capacity back to spot.
pub struct OverprovisionFallback {
    weights_resident: bool,
    replace_at: ReplaceAt,
    params: OpfParams,
    lineage: BTreeMap<InstanceId, Market>,
    obligations: BTreeMap<InstanceId, Obligation>,
    fb: BTreeMap<InstanceId, Fallback>,
    owner: BTreeMap<InstanceId, InstanceId>,
    dismissed: BTreeSet<InstanceId>,
    targets: BTreeMap<Role, u32>,
    deferrals: BTreeMap<Role, ProbeDeferrals>,
    timers: TagAlloc,
}

impl OverprovisionFallback {
    pub fn new(weights_resident: bool) -> Self {
        Self::with_params(weights_resident, ReplaceAt::default(), OpfParams::default())
    }

    pub fn with_params(weights_resident: bool, replace_at: ReplaceAt, params: OpfParams) -> Self {
        Self {
            weights_resident,
            replace_at,
            params,
            lineage: BTreeMap::new(),
            obligations: BTreeMap::new(),
            fb: BTreeMap::new(),
            owner: BTreeMap::new(),
            dismissed: BTreeSet::new(),
            targets: BTreeMap::new(),
            deferrals: BTreeMap::new(),
            timers: TagAlloc::default(),
        }
    }

    #[cfg(test)]
    pub(crate) fn assert_no_recovery_bookkeeping(&self) {
        assert!(self.obligations.is_empty());
        assert!(self.dismissed.is_empty());
        assert!(self.owner.is_empty());
    }

    fn lineage(&self, v: &InstanceView) -> Market {
        self.lineage.get(&v.id).copied().unwrap_or(v.market)
    }

    fn pick_standby(&self, ctx: &dyn Ctx, v: &InstanceView) -> Option<InstanceId> {
        if self.lineage(v) != Market::Spot {
            return None;
        }
        ctx.instances()
            .into_iter()
            .find(|s| {
                s.standby
                    && s.state == LifecycleState::Standby
                    && s.notice_deadline.is_none()
                    && s.draining_since.is_none()
                    && s.slot.key_ns.role() == v.slot.key_ns.role()
                    && s.slot.pool.instance_type == v.slot.pool.instance_type
            })
            .map(|s| s.id)
    }

    fn launch_standby(&mut self, ctx: &mut dyn Ctx, req: LaunchRequest) {
        match accepted(ctx.launch(req.clone())) {
            Ok(sb) => {
                self.lineage.insert(sb, Market::Spot);
            }
            Err(until) => {
                let at = retry_time(ctx.now(), until);
                self.timers.arm(ctx, at, Timer::StandbyRetry(req));
            }
        }
    }

    fn replenish_standby(&mut self, ctx: &mut dyn Ctx, v: &InstanceView) {
        self.launch_standby(
            ctx,
            LaunchRequest {
                market: Market::Spot,
                ..replacement_of(v, true, self.weights_resident)
            },
        );
    }

    fn start_active(&mut self, ctx: &mut dyn Ctx, v: &InstanceView, phase: RecoveryPhase) {
        let lineage = self.lineage(v);
        let req = LaunchRequest {
            market: lineage,
            ..replacement_of(v, false, false)
        };
        let mut market = lineage;
        let mut result = accepted(ctx.launch(req.clone()));
        if let Err(until) = result {
            if lineage == Market::Spot && self.params.od_fallback {
                market = Market::OnDemand;
                result = accepted(ctx.launch(LaunchRequest {
                    market,
                    purpose: LaunchPurpose::Fallback,
                    ..req
                }))
                .map_err(|od_until| until.min(od_until));
            }
        }
        match result {
            Ok(inst) => {
                self.lineage.insert(inst, lineage);
                self.fulfil(v, inst);
                recovery(ctx, v.id, phase, RecoveryOutcome::Launched { inst, market });
                if lineage == Market::Spot && market == Market::OnDemand && self.wants_drained() {
                    let t = ctx.now()
                        + self.params.rebalance_cooldown_s
                        + self.params.rebalance_probe_s;
                    if let Some(gen) = self.timers.arm(ctx, t, Timer::Probe(inst)) {
                        self.fb.insert(
                            inst,
                            Fallback {
                                role: v.slot.key_ns.role(),
                                state: FallbackState::Serving { gen },
                            },
                        );
                        rebalance(
                            ctx,
                            inst,
                            None,
                            RebalanceTransition::FallbackCreated,
                            NoteReason::Refused,
                        );
                    }
                }
            }
            Err(until) => {
                let at = retry_time(ctx.now(), until);
                if let Some(gen) = self.timers.arm(ctx, at, Timer::Recovery(v.id)) {
                    self.obligations.insert(v.id, Obligation::Retry { gen });
                    recovery(ctx, v.id, phase, RecoveryOutcome::Retry { at });
                }
            }
        }
    }

    fn fulfil(&mut self, v: &InstanceView, by: InstanceId) {
        if v.state == LifecycleState::Ended {
            self.obligations.remove(&v.id);
            self.lineage.remove(&v.id);
        } else {
            self.obligations.insert(v.id, Obligation::Satisfied { by });
        }
    }

    fn rearm_probe(&mut self, ctx: &mut dyn Ctx, o: InstanceId) {
        let at = ctx.now() + self.params.rebalance_probe_s;
        if let Some(gen) = self.timers.arm(ctx, at, Timer::Probe(o)) {
            self.fb.get_mut(&o).unwrap().state = FallbackState::Serving { gen };
        }
    }

    fn has_deficit(&self, ctx: &dyn Ctx, role: Role, target: u32) -> bool {
        let active = ctx
            .instances()
            .into_iter()
            .filter(|i| {
                i.slot.key_ns.role() == role
                    && !i.standby
                    && i.notice_deadline.is_none()
                    && i.draining_since.is_none()
                    && !self.owner.contains_key(&i.id)
                    && matches!(
                        i.state,
                        LifecycleState::Pending
                            | LifecycleState::Booting
                            | LifecycleState::LoadingWeights
                            | LifecycleState::Initializing
                            | LifecycleState::Serving
                            | LifecycleState::Standby
                    )
            })
            .count();
        active < target as usize
    }

    fn probe(&mut self, ctx: &mut dyn Ctx, o: InstanceId, role: Role) {
        let target = self.targets.get(&role).copied().unwrap_or(0);
        if self.has_deficit(ctx, role, target)
            || self.obligations.iter().any(|(&v, state)| {
                matches!(state, Obligation::Retry { .. })
                    && ctx
                        .instance(v)
                        .is_some_and(|i| i.slot.key_ns.role() == role)
            })
        {
            self.deferrals.entry(role).or_default().deficit += 1;
            self.rearm_probe(ctx, o);
            return;
        }

        let budget =
            ((self.params.rebalance_budget_frac * f64::from(target)).ceil() as usize).max(1);
        let busy = self
            .fb
            .values()
            .filter(|f| f.role == role && !matches!(f.state, FallbackState::Serving { .. }))
            .count();
        if busy >= budget {
            self.deferrals.entry(role).or_default().budget += 1;
            self.rearm_probe(ctx, o);
            return;
        }

        let Some(v) = ctx.instance(o) else { return };
        let req = LaunchRequest {
            market: Market::Spot,
            purpose: LaunchPurpose::Rebalance,
            ..replacement_of(&v, false, false)
        };
        if let Ok(r) = accepted(ctx.launch(req)) {
            self.lineage.insert(r, Market::Spot);
            self.owner.insert(r, o);
            self.fb.get_mut(&o).unwrap().state = FallbackState::Prespin { r };
            rebalance(
                ctx,
                o,
                Some(r),
                RebalanceTransition::PrespinStarted,
                NoteReason::None,
            );
        } else {
            self.rearm_probe(ctx, o);
        }
    }

    fn abandon(
        &mut self,
        ctx: &mut dyn Ctx,
        o: InstanceId,
        r: InstanceId,
        reason: NoteReason,
        kill_callback: bool,
        rearm: bool,
    ) {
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

    fn adopt(
        &mut self,
        ctx: &mut dyn Ctx,
        o: InstanceId,
        r: InstanceId,
        phase: RecoveryPhase,
        reason: NoteReason,
        kill_callback_pending: bool,
    ) {
        self.owner.remove(&r);
        self.fb.remove(&o);
        if kill_callback_pending {
            self.obligations.insert(o, Obligation::Satisfied { by: r });
        } else {
            self.lineage.remove(&o);
        }
        rebalance(
            ctx,
            o,
            Some(r),
            RebalanceTransition::AdoptedAsRecovery,
            reason,
        );
        recovery(ctx, o, phase, RecoveryOutcome::Adopted { inst: r });
    }

    /// Returns true when R8 consumed the interruption and no ordinary recovery is needed.
    fn interrupt_fallback(
        &mut self,
        ctx: &mut dyn Ctx,
        o: InstanceId,
        phase: RecoveryPhase,
        reason: NoteReason,
    ) -> bool {
        let Some(f) = self.fb.get(&o) else {
            return false;
        };
        match f.state {
            FallbackState::Draining { .. } => {
                self.fb.remove(&o);
                if phase == RecoveryPhase::Notice {
                    self.dismissed.insert(o);
                }
                self.lineage.remove(&o);
                rebalance(ctx, o, None, RebalanceTransition::DrainInterrupted, reason);
                return true;
            }
            FallbackState::Prespin { r } => {
                if let Some((_, r_reason)) = ctx.instance(r).as_ref().and_then(interruption) {
                    // R3 followed immediately by removal of the fallback. There is no probe
                    // to re-arm and r's step-5 callback has not yet arrived.
                    self.abandon(ctx, o, r, r_reason, false, false);
                } else {
                    self.adopt(ctx, o, r, phase, reason, phase == RecoveryPhase::Notice);
                    return true;
                }
            }
            FallbackState::Serving { .. } => {}
        }
        self.fb.remove(&o);
        rebalance(
            ctx,
            o,
            None,
            RebalanceTransition::FallbackInterrupted,
            reason,
        );
        false
    }

    fn end_drain(&mut self, ctx: &mut dyn Ctx, o: InstanceId, transition: RebalanceTransition) {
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

    fn wants_drained(&self) -> bool {
        self.params.rebalance == Rebalance::Spothedge
    }

    fn set_role_targets(&mut self, targets: &BTreeMap<Role, u32>) {
        self.targets.clone_from(targets);
    }

    fn probe_deferrals(&self, role: Role) -> ProbeDeferrals {
        self.deferrals.get(&role).copied().unwrap_or_default()
    }

    fn on_notice(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, _deadline: Time) {
        let phase = RecoveryPhase::Notice;
        let Some(v) = ctx.instance(inst) else { return };
        if self.dismissed.contains(&inst) || v.standby {
            return;
        }
        if let Some(&o) = self.owner.get(&inst) {
            self.abandon(ctx, o, inst, NoteReason::Notice, false, true);
            return;
        }
        if self.interrupt_fallback(ctx, inst, phase, NoteReason::Notice)
            || self.obligations.contains_key(&inst)
        {
            return;
        }
        if let Some(sb) = self.pick_standby(ctx, &v) {
            ctx.promote_standby(sb);
            self.obligations.insert(inst, Obligation::Promoted { sb });
            recovery(ctx, inst, phase, RecoveryOutcome::Promoted { standby: sb });
        } else if self.replace_at == ReplaceAt::Notice {
            self.start_active(ctx, &v, phase);
        } else {
            self.obligations.insert(inst, Obligation::Open);
            recovery(ctx, inst, phase, RecoveryOutcome::Open);
        }
    }

    fn on_kill(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, _f: &[RequestId], _lz: bool) {
        let phase = RecoveryPhase::Kill;
        let Some(v) = ctx.instance(inst) else { return };
        if self.dismissed.remove(&inst) {
            return;
        }
        if let Some(&o) = self.owner.get(&inst) {
            self.abandon(ctx, o, inst, NoteReason::Kill, true, true);
            return;
        }
        if self.interrupt_fallback(ctx, inst, phase, NoteReason::Kill) {
            return;
        }
        match self.obligations.get(&inst).copied() {
            Some(Obligation::Retry { .. }) => return,
            Some(Obligation::Promoted { sb }) => {
                debug_assert_ne!(sb, inst);
                self.replenish_standby(ctx, &v);
            }
            Some(Obligation::Satisfied { by }) => {
                debug_assert_ne!(by, inst);
            }
            Some(Obligation::Open) | None => {
                if v.standby {
                    self.replenish_standby(ctx, &v);
                } else if let Some(sb) = self.pick_standby(ctx, &v) {
                    ctx.promote_standby(sb);
                    recovery(ctx, inst, phase, RecoveryOutcome::Promoted { standby: sb });
                    self.replenish_standby(ctx, &v);
                } else {
                    self.start_active(ctx, &v, phase);
                    return;
                }
            }
        }
        self.obligations.remove(&inst);
        self.lineage.remove(&inst);
    }

    fn on_ready(&mut self, ctx: &mut dyn Ctx, r: InstanceId) {
        let Some(&o) = self.owner.get(&r) else { return };
        if let Some((_, reason)) = ctx.instance(r).as_ref().and_then(interruption) {
            self.abandon(ctx, o, r, reason, false, true);
            return;
        }
        let v = ctx.instance(o).expect("fallback instance exists");
        if let Some((phase, reason)) = interruption(&v) {
            self.adopt(ctx, o, r, phase, reason, true);
            return;
        }
        self.owner.remove(&r);
        if v.state == LifecycleState::Serving {
            ctx.drain(o);
            let t = ctx.now() + self.params.rebalance_drain_timeout_s;
            if let Some(gen) = self.timers.arm(ctx, t, Timer::DrainTimeout(o)) {
                self.fb.get_mut(&o).unwrap().state = FallbackState::Draining { gen };
                rebalance(
                    ctx,
                    o,
                    Some(r),
                    RebalanceTransition::Committed,
                    NoteReason::None,
                );
            }
        } else {
            ctx.terminate(o);
            self.fb.remove(&o);
            self.lineage.remove(&o);
            rebalance(
                ctx,
                o,
                Some(r),
                RebalanceTransition::CommittedOdTerminated,
                NoteReason::None,
            );
        }
    }

    fn on_drained(&mut self, ctx: &mut dyn Ctx, o: InstanceId) {
        if self
            .fb
            .get(&o)
            .is_some_and(|f| matches!(f.state, FallbackState::Draining { .. }))
        {
            self.end_drain(ctx, o, RebalanceTransition::Drained);
        }
    }

    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        match self.timers.pending.remove(&tag) {
            Some(Timer::StandbyRetry(req)) => self.launch_standby(ctx, req),
            Some(Timer::Recovery(v)) if matches!(self.obligations.get(&v), Some(Obligation::Retry { gen }) if *gen == tag) => {
                if let Some(v) = ctx.instance(v) {
                    self.start_active(ctx, &v, RecoveryPhase::Retry);
                }
            }
            Some(Timer::Probe(o)) => {
                if let Some(f) = self.fb.get(&o) {
                    if matches!(f.state, FallbackState::Serving { gen } if gen == tag) {
                        self.probe(ctx, o, f.role);
                    }
                }
            }
            Some(Timer::DrainTimeout(o))
                if self.fb.get(&o).is_some_and(
                    |f| matches!(f.state, FallbackState::Draining { gen } if gen == tag),
                ) =>
            {
                self.end_drain(ctx, o, RebalanceTransition::DrainTimeout)
            }
            _ => {}
        }
    }
}
