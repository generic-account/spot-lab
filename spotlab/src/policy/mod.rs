//! CORE recovery policies (arch §8.4): [`Drain`], [`Replay`], [`OverprovisionFallback`].
//!
//! All three keep failed requests flowing with the default `on_failed` (resubmit now; the
//! driver's buffer holds them while no worker is active) and replace lost capacity. They see only
//! what [`Ctx`] exposes: no output lengths, no future events.

use std::collections::{BTreeMap, BTreeSet};

use spotlab_core::{
    Ctx, InstanceId, InstanceView, LaunchOutcome, LaunchRequest, LifecycleState, Market,
    RecoveryPolicy, RequestId, Time,
};

/// Builds a policy by its experiment name.
pub fn by_name(name: &str, standby_weights_resident: bool) -> Result<Box<dyn RecoveryPolicy>, String> {
    match name {
        "drain" => Ok(Box::new(Drain::default())),
        "replay" => Ok(Box::new(Replay::default())),
        "overprovision_fallback" => Ok(Box::new(OverprovisionFallback::new(
            standby_weights_resident,
        ))),
        _ => Err(format!("unknown policy {name:?}")),
    }
}

/// Retry delay when an availability answer carries no future `until`.
const RETRY_S: f64 = 60.0;

/// Launches retried after `Unavailable { until }`, keyed by timer tag.
#[derive(Default)]
struct Retries {
    next_tag: u64,
    pending: BTreeMap<u64, LaunchRequest>,
}

impl Retries {
    fn retry_at(&mut self, ctx: &mut dyn Ctx, req: LaunchRequest, until: Time) {
        let now = ctx.now();
        let t = if until.is_finite() && until > now {
            until
        } else {
            now + RETRY_S
        };
        let tag = self.next_tag;
        self.next_tag += 1;
        self.pending.insert(tag, req);
        ctx.set_timer(t, tag);
    }
}

/// Request for a replacement of `v` (same role, type and market).
fn replacement_of(v: &InstanceView, standby: bool, weights_resident: bool) -> LaunchRequest {
    LaunchRequest {
        role: v.slot.key_ns.role(),
        instance_type: v.slot.pool.instance_type.clone(),
        market: v.market,
        standby,
        weights_resident,
    }
}

/// Launches `req`, retrying at `until` when unavailable.
fn launch_or_retry(ctx: &mut dyn Ctx, retries: &mut Retries, req: LaunchRequest) {
    if let LaunchOutcome::Unavailable { until } = ctx.launch(req.clone()) {
        retries.retry_at(ctx, req, until);
    }
}

/// `Drain`: finish in-flight work until the kill (the driver already stopped admission and
/// re-routed unstarted requests at the notice); the remainder is replayed by the buffer. A
/// replacement is launched at the kill.
#[derive(Default)]
pub struct Drain {
    retries: Retries,
}

impl RecoveryPolicy for Drain {
    fn name(&self) -> &'static str {
        "drain"
    }
    fn on_notice(&mut self, _ctx: &mut dyn Ctx, _inst: InstanceId, _deadline: Time) {}
    fn on_kill(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, _f: &[RequestId], _lz: bool) {
        if let Some(v) = ctx.instance(inst) {
            launch_or_retry(ctx, &mut self.retries, replacement_of(&v, false, false));
        }
    }
    fn on_ready(&mut self, _ctx: &mut dyn Ctx, _inst: InstanceId) {}
    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        if let Some(req) = self.retries.pending.remove(&tag) {
            launch_or_retry(ctx, &mut self.retries, req);
        }
    }
}

/// `Replay`: at the notice, kill the IL workers (not the instance) so their requests are
/// resubmitted elsewhere at once; the instance idles until the provider's kill, staying
/// provider-terminated and refund-eligible. A replacement is launched at the kill.
#[derive(Default)]
pub struct Replay {
    retries: Retries,
}

impl RecoveryPolicy for Replay {
    fn name(&self) -> &'static str {
        "replay"
    }
    fn on_notice(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, _deadline: Time) {
        ctx.kill_workers(inst);
    }
    fn on_kill(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, _f: &[RequestId], _lz: bool) {
        if let Some(v) = ctx.instance(inst) {
            launch_or_retry(ctx, &mut self.retries, replacement_of(&v, false, false));
        }
    }
    fn on_ready(&mut self, _ctx: &mut dyn Ctx, _inst: InstanceId) {}
    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        if let Some(req) = self.retries.pending.remove(&tag) {
            launch_or_retry(ctx, &mut self.retries, req);
        }
    }
}

/// `OverprovisionFallback`: N_active + s standby per role. When an active instance is noticed, a
/// ready standby is promoted at once (it serves before the kill when the promotion latency is
/// shorter than the lead); at a kill without such cover, a standby is promoted or, if none is
/// ready, an active replacement is launched — on-demand when spot is unavailable. Standby
/// capacity is replenished (spot, retried at `until`).
pub struct OverprovisionFallback {
    weights_resident: bool,
    /// Noticed active instances already covered by a promotion.
    covered: BTreeSet<InstanceId>,
    /// Standbys promoted (views lag by one callback).
    promoted: BTreeSet<InstanceId>,
    retries: Retries,
}

impl OverprovisionFallback {
    pub fn new(weights_resident: bool) -> Self {
        OverprovisionFallback {
            weights_resident,
            covered: BTreeSet::new(),
            promoted: BTreeSet::new(),
            retries: Retries::default(),
        }
    }

    /// Lowest-id ready standby of `v`'s role that is neither noticed nor already promoted.
    fn pick_standby(&self, ctx: &dyn Ctx, v: &InstanceView) -> Option<InstanceId> {
        let role = v.slot.key_ns.role();
        ctx.instances()
            .into_iter()
            .find(|s| {
                s.standby
                    && s.state == LifecycleState::Standby
                    && s.notice_deadline.is_none()
                    && s.slot.key_ns.role() == role
                    && s.slot.pool.instance_type == v.slot.pool.instance_type
                    && !self.promoted.contains(&s.id)
            })
            .map(|s| s.id)
    }

    fn promote(&mut self, ctx: &mut dyn Ctx, sb: InstanceId) {
        ctx.promote_standby(sb);
        self.promoted.insert(sb);
    }

    fn replenish_standby(&mut self, ctx: &mut dyn Ctx, v: &InstanceView) {
        let mut req = replacement_of(v, true, self.weights_resident);
        req.market = Market::Spot;
        launch_or_retry(ctx, &mut self.retries, req);
    }

    /// Active replacement: spot, else on-demand fallback, else retry spot at `until`.
    fn replace_active(&mut self, ctx: &mut dyn Ctx, v: &InstanceView) {
        let spot = LaunchRequest {
            market: Market::Spot,
            ..replacement_of(v, false, false)
        };
        let until = match ctx.launch(spot.clone()) {
            LaunchOutcome::Unavailable { until } => until,
            _ => return,
        };
        let od = LaunchRequest {
            market: Market::OnDemand,
            ..spot.clone()
        };
        if let LaunchOutcome::Unavailable { until: u2 } = ctx.launch(od) {
            self.retries.retry_at(ctx, spot, until.min(u2));
        }
    }
}

impl RecoveryPolicy for OverprovisionFallback {
    fn name(&self) -> &'static str {
        "overprovision_fallback"
    }

    fn on_notice(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, _deadline: Time) {
        let Some(v) = ctx.instance(inst) else { return };
        if v.standby || self.covered.contains(&inst) {
            return;
        }
        if let Some(sb) = self.pick_standby(ctx, &v) {
            self.promote(ctx, sb);
            self.covered.insert(inst);
        }
    }

    fn on_kill(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, _f: &[RequestId], _lz: bool) {
        let Some(v) = ctx.instance(inst) else { return };
        if v.standby && !self.promoted.contains(&inst) {
            // A standby was lost: replenish it.
            self.replenish_standby(ctx, &v);
            return;
        }
        self.promoted.remove(&inst);
        if self.covered.remove(&inst) {
            // Its standby was promoted at the notice; restore the standby count.
            self.replenish_standby(ctx, &v);
        } else if let Some(sb) = self.pick_standby(ctx, &v) {
            self.promote(ctx, sb);
            self.replenish_standby(ctx, &v);
        } else {
            self.replace_active(ctx, &v);
        }
    }

    fn on_ready(&mut self, _ctx: &mut dyn Ctx, _inst: InstanceId) {}

    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        let Some(req) = self.retries.pending.remove(&tag) else { return };
        if req.standby {
            launch_or_retry(ctx, &mut self.retries, req);
        } else {
            let until = match ctx.launch(req.clone()) {
                LaunchOutcome::Unavailable { until } => until,
                _ => return,
            };
            let od = LaunchRequest {
                market: Market::OnDemand,
                ..req.clone()
            };
            if let LaunchOutcome::Unavailable { until: u2 } = ctx.launch(od) {
                self.retries.retry_at(ctx, req, until.min(u2));
            }
        }
    }
}
