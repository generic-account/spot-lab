//! `pp_shrink_restart`: restart smaller on survivors (docs/design/pp.md §6.5).
//!
//! A stock-vLLM external-controller option compared with the `vllm_restart` baseline: when a
//! PP replica loses members, start a new engine at `P' < P` on the surviving members (weights
//! reload, KV is lost, the role serves mixed shapes for a while) and later restart it at the
//! planned `P` once replacements are booted. It is not SpotServe and is never labelled so.
//!
//! Decisions (pp.md §9 "Restart smaller on survivors"):
//! - **Replacements** are nonresident PP standbys owned by the replica, launched at the loss
//!   (or at the notice with `replace_at = "notice"`). The narrower engine cannot absorb them,
//!   so they boot and wait, billed, until the restore.
//! - **Shrink or wait.** A replica shrinks to its survivor count `S` when a prevalidated layout
//!   of width `S` exists and its replacements are not booted within `pp_shrink_grace_s` of the
//!   first evaluation of the outage (default 0: always shrink when feasible). With no feasible
//!   layout it behaves exactly as `vllm_restart` (full-size restart with launched slots), or,
//!   while it already owns standbys, waits for them.
//! - **Restore.** vLLM cannot resize an engine, so restoring means a second restart at `P` on
//!   the survivors plus the booted replacements, through the same load and coordinated-init
//!   path. `pp_restore = "drain"` (default) withdraws the narrower engine from routing and lets
//!   in-flight requests finish first; `"restart"` retires it at once (in-flight requests replay).

use std::collections::{BTreeMap, BTreeSet};

use spotlab_core::{
    Cutover, ExecutionKey, InstanceId, LaunchOutcome, LaunchPurpose, LaunchRequest, LayoutId,
    LifecycleState, PlanScope, PpFailure, PpPlan, PpReplicaView, ReplicaId,
    ReplicaPlan, ReplicaState, ReplicaTarget, RequestId, Role, SlotOccupancy, SlotTarget, Time,
};
use spotlab_core::legacy::{Ctx, RecoveryPolicy};

use super::{Drain, ReplaceAt, VllmRestart, RETRY_S};

/// How a narrower engine is replaced by the planned width.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PpRestore {
    /// Close routing and admission, finish in-flight work, then restart at `P`.
    #[default]
    Drain,
    /// Retire the narrower engine at once; its in-flight requests replay.
    Restart,
}

/// `pp_shrink_restart` parameters (`[policy]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShrinkParams {
    pub grace_s: f64,
    pub restore: PpRestore,
}

impl Default for ShrinkParams {
    fn default() -> Self {
        Self { grace_s: 0.0, restore: PpRestore::Drain }
    }
}

/// Timer tags above every legacy retry tag (those count up from 0).
const TAG_BASE: u64 = 1 << 62;
const TAG_GRACE: u64 = 0;
const TAG_RETRY: u64 = 1;

#[derive(Default)]
struct Track {
    /// Planned-layout slot of each member, kept through a shrink so the restore puts a
    /// survivor back on the stage whose checkpoint it may hold.
    home: BTreeMap<InstanceId, usize>,
    /// Replacement standbys this replica owns (alive, unnoticed when launched).
    standbys: BTreeSet<InstanceId>,
    /// When the current outage may shrink (first evaluation + grace).
    shrink_at: Option<Time>,
    grace_armed: bool,
    retry_armed: bool,
    restoring: bool,
    /// Generation whose stop the driver has reported (`on_pp_failure` at detection, or
    /// `on_replica_drained`). An orphaned replica is acted on only once its stop is reported:
    /// a physical loss orphans it at the kill, `pp_detect_s` before the controller may know.
    detected: Option<u64>,
    /// This incident was handed to the baseline (a notice with no narrower layout fitting):
    /// every decision until the replica is back at the planned width is `vllm_restart`'s, so
    /// the baseline's reserved replacements and this policy's standbys never cover the same
    /// vacancies.
    baseline: bool,
}

pub struct PpShrinkRestart {
    replace_at: ReplaceAt,
    params: ShrinkParams,
    legacy: Drain,
    /// The baseline, for replicas with no feasible narrower layout (exact delegation).
    base: VllmRestart,
    tracks: BTreeMap<ReplicaId, Track>,
    owner: BTreeMap<InstanceId, ReplicaId>,
}

fn booted(ctx: &dyn Ctx, id: InstanceId) -> bool {
    ctx.instance(id).is_some_and(|v| {
        v.notice_deadline.is_none()
            && !matches!(
                v.state,
                LifecycleState::Pending
                    | LifecycleState::Booting
                    | LifecycleState::Stopped
                    | LifecycleState::Ended
            )
    })
}

fn alive_unnoticed(ctx: &dyn Ctx, id: InstanceId) -> bool {
    ctx.instance(id).is_some_and(|v| {
        v.notice_deadline.is_none()
            && !matches!(v.state, LifecycleState::Stopped | LifecycleState::Ended)
    })
}

fn plan(ctx: &mut dyn Ctx, view: &PpReplicaView, layout: LayoutId, slots: Vec<SlotTarget>) {
    let _ = ctx.reconfigure_pp(PpPlan {
        role: view.role,
        scope: PlanScope::Single,
        cutover: Cutover::WhenStopped,
        replicas: vec![ReplicaPlan {
            target: ReplicaTarget::Existing(ExecutionKey {
                replica: view.view.id,
                generation: view.view.generation,
            }),
            layout,
            slots,
        }],
    });
}

impl PpShrinkRestart {
    pub fn new(replace_at: ReplaceAt, params: ShrinkParams) -> Self {
        Self {
            replace_at,
            params,
            legacy: Drain::new(replace_at),
            base: VllmRestart::new(replace_at),
            tracks: BTreeMap::new(),
            owner: BTreeMap::new(),
        }
    }

    fn is_pp(ctx: &dyn Ctx, inst: InstanceId) -> bool {
        ctx.instance(inst)
            .is_some_and(|v| ctx.pp_role_epoch(v.slot.key_ns.role()).is_some())
    }

    fn replica_of(ctx: &dyn Ctx, inst: InstanceId) -> Option<PpReplicaView> {
        let role = ctx.instance(inst)?.slot.key_ns.role();
        ctx.pp_role_replicas(role).into_iter().find(|v| {
            v.slots.iter().any(|s| match s {
                SlotOccupancy::Attached(m) => m.instance == inst,
                SlotOccupancy::PendingLaunch(id) => *id == inst,
                SlotOccupancy::Vacant => false,
            }) || v.view.members.iter().any(|m| m.instance == inst)
        })
    }

    /// Whether the driver has reported the current orphaned generation's stop (see `Track`).
    fn detected(&self, view: &PpReplicaView) -> bool {
        self.tracks.get(&view.view.id).and_then(|t| t.detected) == Some(view.view.generation)
    }

    /// Actionable now: serving, or stopped with the stop reported.
    fn actionable(&self, view: &PpReplicaView) -> bool {
        view.view.state == ReplicaState::Serving || self.detected(view)
    }

    fn tag(replica: ReplicaId, kind: u64) -> u64 {
        TAG_BASE | ((replica.0 as u64) << 2) | kind
    }

    /// Launch owned standbys until `needed` are alive (booted or booting).
    fn ensure_standbys(&mut self, ctx: &mut dyn Ctx, view: &PpReplicaView, needed: usize) {
        let id = view.view.id;
        let track = self.tracks.entry(id).or_default();
        track.standbys.retain(|&s| alive_unnoticed(ctx, s));
        while track.standbys.len() < needed {
            let req = LaunchRequest {
                role: view.role,
                instance_type: view.instance_type.clone(),
                market: view.market,
                standby: true,
                weights_resident: false,
                purpose: LaunchPurpose::Replacement,
            };
            match ctx.launch(req) {
                LaunchOutcome::Launched(s) | LaunchOutcome::Scheduled { id: s, .. } => {
                    track.standbys.insert(s);
                    self.owner.insert(s, id);
                }
                LaunchOutcome::Unavailable { until } => {
                    if !track.retry_armed {
                        track.retry_armed = true;
                        let now = ctx.now();
                        let at = if until.is_finite() && until > now { until } else { now + RETRY_S };
                        ctx.set_timer(at, Self::tag(id, TAG_RETRY));
                    }
                    break;
                }
            }
        }
    }

    fn booted_standbys(&self, ctx: &dyn Ctx, replica: ReplicaId) -> Vec<InstanceId> {
        self.tracks.get(&replica).map_or_else(Vec::new, |t| {
            t.standbys
                .iter()
                .copied()
                .filter(|&s| {
                    ctx.instance(s).is_some_and(|v| {
                        v.standby && v.state == LifecycleState::Standby && v.notice_deadline.is_none()
                    })
                })
                .collect()
        })
    }

    /// Decide for a stopped (orphaned, unplanned) replica: restore, shrink, wait or restart.
    fn evaluate(&mut self, ctx: &mut dyn Ctx, replica: ReplicaId) {
        let Some(view) = ctx.pp_replica(replica) else { return };
        if view.view.state == ReplicaState::Serving {
            self.maybe_restore(ctx, replica);
            return;
        }
        if view.view.state != ReplicaState::Orphaned || !self.detected(&view) {
            return;
        }
        let layouts = ctx.pp_layouts(view.role);
        let Some(&(full, width)) = layouts.first() else { return };
        let occupants: Vec<(usize, InstanceId)> = view
            .slots
            .iter()
            .enumerate()
            .filter_map(|(slot, s)| match s {
                SlotOccupancy::Attached(m) => Some((slot, m.instance)),
                SlotOccupancy::PendingLaunch(id) => Some((slot, *id)),
                SlotOccupancy::Vacant => None,
            })
            .collect();
        let track = self.tracks.entry(replica).or_default();
        track.restoring = false;
        if view.layout == full {
            for &(slot, id) in &occupants {
                track.home.insert(id, slot);
            }
        }
        let (survivors, pending): (Vec<_>, Vec<_>) =
            occupants.into_iter().partition(|&(_, id)| booted(ctx, id));
        if self.tracks[&replica].baseline {
            VllmRestart::plan(ctx, view, false);
            return;
        }
        let owns = !self.tracks[&replica].standbys.is_empty();
        // At the planned width with no replacements of ours: shrink when a narrower layout
        // fits, else exactly the baseline (its launches, reservations and launch keys).
        if view.layout == full && (!pending.is_empty() || !owns) {
            let shrink = layouts
                .iter()
                .find(|&&(_, w)| w == survivors.len() && w < width)
                .map(|&(l, _)| l);
            if pending.is_empty() {
                if let Some(layout) = shrink.filter(|_| !survivors.is_empty()) {
                    self.shrink_or_wait(ctx, &view, layout, width, survivors);
                    return;
                }
            }
            // No feasible narrower layout (or launches already reserved): the baseline.
            VllmRestart::plan(ctx, view, false);
            return;
        }
        let ready = self.booted_standbys(ctx, replica);
        if survivors.len() + ready.len() >= width && pending.is_empty() {
            self.plan_full(ctx, &view, full, width, &survivors, &ready);
            return;
        }
        // Already shrunk once, or replacements already launched: shrink again when feasible,
        // else wait for the owned standbys to boot (`on_ready` re-evaluates).
        let shrink = layouts
            .iter()
            .find(|&&(_, w)| w == survivors.len() && w < width && !survivors.is_empty())
            .map(|&(l, _)| l);
        match shrink {
            Some(layout) if pending.is_empty() => {
                self.shrink_or_wait(ctx, &view, layout, width, survivors)
            }
            _ => self.ensure_standbys(ctx, &view, width.saturating_sub(survivors.len())),
        }
    }

    fn shrink_or_wait(
        &mut self,
        ctx: &mut dyn Ctx,
        view: &PpReplicaView,
        layout: LayoutId,
        width: usize,
        mut survivors: Vec<(usize, InstanceId)>,
    ) {
        let replica = view.view.id;
        self.ensure_standbys(ctx, view, width - survivors.len());
        let now = ctx.now();
        let grace = self.params.grace_s;
        let track = self.tracks.get_mut(&replica).unwrap();
        let at = *track.shrink_at.get_or_insert(now + grace);
        if now < at {
            if !track.grace_armed {
                track.grace_armed = true;
                ctx.set_timer(at, Self::tag(replica, TAG_GRACE));
            }
            return;
        }
        track.shrink_at = None;
        // Stage order of the planned layout; the narrower engine re-splits the layers.
        survivors.sort_by_key(|&(slot, id)| (track.home.get(&id).copied().unwrap_or(slot), id));
        let slots = survivors.into_iter().map(|(_, id)| SlotTarget::Use(id)).collect();
        plan(ctx, view, layout, slots);
    }

    fn plan_full(
        &mut self,
        ctx: &mut dyn Ctx,
        view: &PpReplicaView,
        full: LayoutId,
        width: usize,
        survivors: &[(usize, InstanceId)],
        ready: &[InstanceId],
    ) {
        let replica = view.view.id;
        let track = self.tracks.get_mut(&replica).unwrap();
        track.shrink_at = None;
        let mut slots = vec![None; width];
        let mut rest = Vec::new();
        for &(slot, id) in survivors {
            // On the planned layout a survivor keeps its reserved slot.
            let want = if view.layout == full { Some(slot) } else { track.home.get(&id).copied() };
            match want.filter(|&s| s < width && slots[s].is_none()) {
                Some(s) => slots[s] = Some(id),
                None => rest.push(id),
            }
        }
        let mut fill = rest.into_iter().chain(ready.iter().copied());
        for slot in slots.iter_mut().filter(|s| s.is_none()) {
            *slot = fill.next();
        }
        // Standbys stay owned until the planned-width join (`on_replica_ready`): if this restore
        // fails before activation the driver returns them to the standby pool, unreserved, and
        // the next evaluation must still count them.
        let slots = slots
            .into_iter()
            .map(|s| s.map_or(SlotTarget::Vacant, SlotTarget::Use))
            .collect();
        plan(ctx, view, full, slots);
    }

    /// A narrower replica serving with enough booted replacements restarts at `P`.
    fn maybe_restore(&mut self, ctx: &mut dyn Ctx, replica: ReplicaId) {
        let Some(view) = ctx.pp_replica(replica) else { return };
        let Some(&(full, width)) = ctx.pp_layouts(view.role).first() else { return };
        if view.view.state != ReplicaState::Serving || view.layout == full {
            return;
        }
        let ready = self.booted_standbys(ctx, replica).len();
        let Some(track) = self.tracks.get_mut(&replica) else { return };
        if track.restoring || view.view.members.len() + ready < width {
            return;
        }
        let Some(member) = view.view.members.first().map(|m| m.instance) else { return };
        track.restoring = true;
        match self.params.restore {
            PpRestore::Drain => ctx.drain(member),
            PpRestore::Restart => ctx.kill_workers(member),
        }
    }

    fn lost_standby(&mut self, ctx: &mut dyn Ctx, inst: InstanceId) {
        let Some(replica) = self.owner.remove(&inst) else { return };
        let Some(track) = self.tracks.get_mut(&replica) else { return };
        track.standbys.remove(&inst);
        let Some(view) = ctx.pp_replica(replica) else { return };
        let Some(&(full, width)) = ctx.pp_layouts(view.role).first() else { return };
        if view.view.state == ReplicaState::Serving && view.layout == full {
            return;
        }
        // A standby already assigned to a restore is a member of that execution: its loss stops
        // the replica and is handled at detection (`on_pp_failure`); an undetected stop waits.
        if view.view.state == ReplicaState::Reconfiguring || !self.actionable(&view) {
            return;
        }
        let have = match view.view.state {
            ReplicaState::Serving => view.view.members.len(),
            _ => view
                .slots
                .iter()
                .filter(|s| !matches!(s, SlotOccupancy::Vacant))
                .count(),
        };
        self.ensure_standbys(ctx, &view, width.saturating_sub(have));
    }
}

impl RecoveryPolicy for PpShrinkRestart {
    fn name(&self) -> &'static str {
        "pp_shrink_restart"
    }

    fn supports_pp(&self, _: Role) -> bool {
        true
    }

    fn on_notice(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, deadline: Time) {
        if !Self::is_pp(ctx, inst) {
            self.legacy.on_notice(ctx, inst, deadline);
            return;
        }
        if self.owner.contains_key(&inst) {
            self.lost_standby(ctx, inst);
            return;
        }
        if self.replace_at == ReplaceAt::Notice {
            let Some(view) = Self::replica_of(ctx, inst) else { return };
            let layouts = ctx.pp_layouts(view.role);
            let Some(&(full, width)) = layouts.first() else { return };
            if self.tracks.get(&view.view.id).is_some_and(|t| t.baseline) {
                self.base.on_notice(ctx, inst, deadline);
                return;
            }
            // Survivors as the controller knows them: live unnoticed members, plus members lost
            // in a stop not yet detected (`pp_detect_s`; a zero-lead kill also carries a notice
            // deadline). Noticed live members and detected losses are unavailable.
            let act = self.actionable(&view);
            let survivors = view
                .view
                .members
                .iter()
                .filter(|m| match ctx.instance(m.instance) {
                    Some(v) if !matches!(v.state, LifecycleState::Stopped | LifecycleState::Ended) => {
                        v.notice_deadline.is_none()
                    }
                    _ => !act,
                })
                .count();
            let have = self.tracks.get(&view.view.id).map_or(0, |t| t.standbys.len());
            let fits = survivors > 0 && layouts.iter().any(|&(_, w)| w == survivors && w < width);
            if view.layout == full && have == 0 && !fits {
                // No narrower layout fits: this incident is the baseline's (an active
                // replacement reserved in the noticed slot, active launch keys), to the end.
                self.tracks.entry(view.view.id).or_default().baseline = true;
                self.base.on_notice(ctx, inst, deadline);
                return;
            }
            // Pre-boot one owned standby per noticed member; the drained or failed replica
            // then shrinks or restores with them.
            self.ensure_standbys(ctx, &view, width.saturating_sub(survivors).max(have));
        }
    }

    fn on_kill(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, failures: &[RequestId], lead_zero: bool) {
        if !Self::is_pp(ctx, inst) {
            self.legacy.on_kill(ctx, inst, failures, lead_zero);
        } else if self.owner.contains_key(&inst) {
            self.lost_standby(ctx, inst);
        }
    }

    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        if tag < TAG_BASE {
            self.legacy.on_timer(ctx, tag);
            return;
        }
        let replica = ReplicaId(((tag & !TAG_BASE) >> 2) as usize);
        let Some(track) = self.tracks.get_mut(&replica) else { return };
        match tag & 3 {
            TAG_GRACE => track.grace_armed = false,
            TAG_RETRY => track.retry_armed = false,
            _ => return,
        }
        if tag & 3 == TAG_RETRY {
            if let Some(view) = ctx.pp_replica(replica) {
                let width = ctx.pp_layouts(view.role).first().map_or(0, |&(_, w)| w);
                let have = match view.view.state {
                    ReplicaState::Serving => view.view.members.len(),
                    _ => view.slots.iter().filter(|s| !matches!(s, SlotOccupancy::Vacant)).count(),
                };
                if self.actionable(&view)
                    && !(view.view.state == ReplicaState::Serving && view.view.members.len() == width)
                {
                    self.ensure_standbys(ctx, &view, width.saturating_sub(have));
                }
            }
        }
        self.evaluate(ctx, replica);
    }

    /// A booted standby: a stopped owner may now restore or stop waiting; a narrower serving
    /// owner may restore.
    fn on_ready(&mut self, ctx: &mut dyn Ctx, inst: InstanceId) {
        if let Some(&replica) = self.owner.get(&inst) {
            self.evaluate(ctx, replica);
        }
    }

    fn on_pp_failure(&mut self, ctx: &mut dyn Ctx, failure: &PpFailure) {
        if let Some(key) = failure.expected_repair {
            if ctx.pp_replica(key.replica).is_some_and(|v| v.view.generation == key.generation) {
                self.tracks.entry(key.replica).or_default().detected = Some(key.generation);
                self.evaluate(ctx, key.replica);
            }
        }
    }

    fn on_replica_drained(&mut self, ctx: &mut dyn Ctx, execution: ExecutionKey) {
        if ctx.pp_replica(execution.replica).is_some_and(|v| v.view.generation == execution.generation) {
            self.tracks.entry(execution.replica).or_default().detected = Some(execution.generation);
            self.evaluate(ctx, execution.replica);
        }
    }

    fn on_replica_ready(&mut self, ctx: &mut dyn Ctx, execution: ExecutionKey) {
        let replica = execution.replica;
        let Some(view) = ctx.pp_replica(replica) else { return };
        let Some(&(full, _)) = ctx.pp_layouts(view.role).first() else { return };
        let Some(track) = self.tracks.get_mut(&replica) else { return };
        track.restoring = false;
        track.shrink_at = None;
        if view.layout == full {
            track.baseline = false;
            // Back at the planned width: release replacements nobody needs any more.
            track.home = view
                .view
                .members
                .iter()
                .enumerate()
                .map(|(slot, m)| (m.instance, slot))
                .collect();
            for s in std::mem::take(&mut track.standbys) {
                self.owner.remove(&s);
                if !track.home.contains_key(&s) && alive_unnoticed(ctx, s) {
                    ctx.terminate(s);
                }
            }
        } else {
            self.maybe_restore(ctx, replica);
        }
    }
}
