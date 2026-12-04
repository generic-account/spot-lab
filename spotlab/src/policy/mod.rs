//! CORE recovery policies (arch §8.4): [`Drain`], [`Replay`], [`OverprovisionFallback`]; and
//! the decode-migration policies [`MigrateAll`] (docs/design/migration.md §4.2, in [`migrate`])
//! and [`Hybrid`] (`jit_hybrid`, `admission_hybrid`, `oracle_admission`: §4.3–§4.4, in
//! [`hybrid`]).
//!
//! All three keep failed requests flowing with the default `on_failed` (resubmit now; the
//! driver's buffer holds them while no worker is active) and replace lost capacity. They see only
//! what [`Ctx`] exposes: no output lengths, no future events.

use std::collections::{BTreeMap, BTreeSet};

pub mod hybrid;
pub mod migrate;
pub use hybrid::{Hybrid, HybridKind};
pub use migrate::{MigrateAll, MigrateParams, OutputSurvival, PolicyInputs};

use spotlab_core::{
    Ctx, InstanceId, InstanceView, LaunchOutcome, LaunchPurpose, LaunchRequest, LifecycleState, Market,
    RecoveryPolicy, RequestId, Time,
};

/// When `Drain` and `Replay` launch the replacement of a lost instance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReplaceAt {
    /// At the provider's kill (the original behavior).
    #[default]
    Kill,
    /// At the notice, so the replacement boots and loads during the lead; a zero-lead loss is
    /// still replaced at its kill.
    Notice,
}

impl std::str::FromStr for ReplaceAt {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "kill" => Ok(ReplaceAt::Kill),
            "notice" => Ok(ReplaceAt::Notice),
            _ => Err(format!("replace_at {s:?}: expected \"kill\" or \"notice\"")),
        }
    }
}

/// `overprovision_fallback` rebalance-to-spot mode (docs/design/availability.md §3.5.3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Rebalance {
    /// An accepted on-demand fallback stays on-demand (legacy).
    #[default]
    None,
    /// Per-fallback probe, pre-spin, commit and drain (SpotHedge / Karpenter mapping).
    Spothedge,
}

impl std::str::FromStr for Rebalance {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "none" => Ok(Rebalance::None),
            "spothedge" => Ok(Rebalance::Spothedge),
            _ => Err(format!(
                "[policy] rebalance {s:?}: expected \"none\" or \"spothedge\""
            )),
        }
    }
}

/// `overprovision_fallback` parameters (run.v2 `[policy]`, availability.md §3.5.3 table, §4.4),
/// resolved and validated by `RunConfig::opf_params`. The defaults are the legacy values.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct OpfParams {
    pub rebalance: Rebalance,
    pub rebalance_probe_s: f64,
    pub rebalance_cooldown_s: f64,
    pub rebalance_budget_frac: f64,
    pub rebalance_drain_timeout_s: f64,
    pub od_fallback: bool,
}

impl Default for OpfParams {
    fn default() -> Self {
        OpfParams {
            rebalance: Rebalance::None,
            rebalance_probe_s: 180.0,
            rebalance_cooldown_s: 0.0,
            rebalance_budget_frac: 0.10,
            rebalance_drain_timeout_s: 600.0,
            od_fallback: true,
        }
    }
}

impl OpfParams {
    /// Today's OPF behaviour: no rebalance, on-demand fallback on (the other keys are unused).
    pub fn is_legacy(&self) -> bool {
        self.rebalance == Rebalance::None && self.od_fallback
    }
}

/// Construction parameters of a policy (run.v2 `[candidate]` / `[policy]`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PolicyParams {
    /// `overprovision_fallback`: replenished standbys keep weights resident.
    pub standby_weights_resident: bool,
    /// `drain` / `replay` / `migrate_all` / `overprovision_fallback`: when the replacement is
    /// launched.
    pub replace_at: Option<ReplaceAt>,
    /// The decode-migration policies (§4.2–§4.4).
    pub migrate: MigrateParams,
    /// `overprovision_fallback` (availability.md §3.5.3).
    pub opf: OpfParams,
}

/// Builds a policy by its experiment name. `replace_at` applies to `drain`, `replay`, the
/// migration policies and `overprovision_fallback`; `inputs` carries workload-level fits (the
/// output-length survival, the max-gap SLO).
///
/// `overprovision_fallback` accepts `replace_at = "kill"` (today's behaviour, the same as
/// absent) and legacy [`OpfParams`]. `replace_at = "notice"`, `rebalance = "spothedge"` and
/// `od_fallback = false` are refused until WP R4 implements them (availability.md §3.5), so a
/// configured behaviour is never silently replaced by the legacy one.
pub fn by_name(
    name: &str,
    params: &PolicyParams,
    inputs: &PolicyInputs,
) -> Result<Box<dyn RecoveryPolicy>, String> {
    let r = params.replace_at;
    match (name, r) {
        ("drain", r) => Ok(Box::new(Drain::new(r.unwrap_or_default()))),
        ("replay", r) => Ok(Box::new(Replay::new(r.unwrap_or_default()))),
        ("migrate_all", r) => Ok(Box::new(MigrateAll::new(
            params.migrate.clone(),
            r.unwrap_or_default(),
            inputs,
        ))),
        ("overprovision_fallback", None | Some(ReplaceAt::Kill)) if params.opf.is_legacy() => {
            Ok(Box::new(OverprovisionFallback::new(
                params.standby_weights_resident,
            )))
        }
        ("overprovision_fallback", r) => Err(format!(
            "overprovision_fallback with replace_at {r:?}, rebalance {:?}, od_fallback {} is not \
             implemented yet (availability WP R4); only replace_at = \"kill\" (or absent), \
             rebalance = \"none\" and od_fallback = true run today",
            params.opf.rebalance, params.opf.od_fallback
        )),
        ("jit_hybrid" | "admission_hybrid" | "oracle_admission", r) => {
            let kind = match name {
                "jit_hybrid" => HybridKind::Jit,
                "admission_hybrid" => HybridKind::Admission,
                _ => HybridKind::Oracle,
            };
            Ok(Box::new(Hybrid::new(
                kind,
                params.migrate.clone(),
                r.unwrap_or_default(),
                inputs,
            )))
        }
        _ => Err(format!("unknown policy {name:?}")),
    }
}

/// Whether policy `name` migrates decode requests (the driver then configures IL's migration
/// mechanism from [`MigrateParams`]).
pub fn migrates(name: &str) -> bool {
    matches!(
        name,
        "migrate_all" | "jit_hybrid" | "admission_hybrid" | "oracle_admission"
    )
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
        purpose: if standby { LaunchPurpose::Standby } else { LaunchPurpose::Replacement },
    }
}

/// Launches `req`, retrying at `until` when unavailable.
fn launch_or_retry(ctx: &mut dyn Ctx, retries: &mut Retries, req: LaunchRequest) {
    if let LaunchOutcome::Unavailable { until } = ctx.launch(req.clone()) {
        retries.retry_at(ctx, req, until);
    }
}

/// One-for-one replacement of lost instances at the kill or at the notice ([`ReplaceAt`]);
/// shared by [`Drain`] and [`Replay`].
#[derive(Default)]
struct Replacer {
    at: ReplaceAt,
    retries: Retries,
    /// Noticed instances already replaced at their notice.
    replaced: BTreeSet<InstanceId>,
}

impl Replacer {
    fn replace(&mut self, ctx: &mut dyn Ctx, inst: InstanceId) {
        if let Some(v) = ctx.instance(inst) {
            // Like-for-like: a lost standby is replaced by a standby (same weight residency).
            let req = replacement_of(&v, v.standby, v.standby && v.weights_resident);
            launch_or_retry(ctx, &mut self.retries, req);
        }
    }

    fn on_notice(&mut self, ctx: &mut dyn Ctx, inst: InstanceId) {
        if self.at == ReplaceAt::Notice && self.replaced.insert(inst) {
            self.replace(ctx, inst);
        }
    }

    fn on_kill(&mut self, ctx: &mut dyn Ctx, inst: InstanceId) {
        if !self.replaced.remove(&inst) {
            self.replace(ctx, inst);
        }
    }

    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        if let Some(req) = self.retries.pending.remove(&tag) {
            launch_or_retry(ctx, &mut self.retries, req);
        }
    }
}

/// `Drain`: finish in-flight work until the kill (the driver already stopped admission and
/// re-routed unstarted requests at the notice); the remainder is replayed by the buffer. A
/// replacement is launched at the kill, or at the notice with [`ReplaceAt::Notice`].
#[derive(Default)]
pub struct Drain {
    r: Replacer,
}

impl Drain {
    pub fn new(replace_at: ReplaceAt) -> Self {
        Drain {
            r: Replacer {
                at: replace_at,
                ..Replacer::default()
            },
        }
    }
}

impl RecoveryPolicy for Drain {
    fn name(&self) -> &'static str {
        "drain"
    }
    fn on_notice(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, _deadline: Time) {
        self.r.on_notice(ctx, inst);
    }
    fn on_kill(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, _f: &[RequestId], _lz: bool) {
        self.r.on_kill(ctx, inst);
    }
    fn on_ready(&mut self, _ctx: &mut dyn Ctx, _inst: InstanceId) {}
    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        self.r.on_timer(ctx, tag);
    }
}

/// `Replay`: at the notice, kill the IL workers (not the instance) so their requests are
/// resubmitted elsewhere at once; the instance idles until the provider's kill, staying
/// provider-terminated and refund-eligible. A replacement is launched at the kill, or at the
/// notice with [`ReplaceAt::Notice`].
#[derive(Default)]
pub struct Replay {
    r: Replacer,
}

impl Replay {
    pub fn new(replace_at: ReplaceAt) -> Self {
        Replay {
            r: Replacer {
                at: replace_at,
                ..Replacer::default()
            },
        }
    }
}

impl RecoveryPolicy for Replay {
    fn name(&self) -> &'static str {
        "replay"
    }
    fn on_notice(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, _deadline: Time) {
        ctx.kill_workers(inst);
        self.r.on_notice(ctx, inst);
    }
    fn on_kill(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, _f: &[RequestId], _lz: bool) {
        self.r.on_kill(ctx, inst);
    }
    fn on_ready(&mut self, _ctx: &mut dyn Ctx, _inst: InstanceId) {}
    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        self.r.on_timer(ctx, tag);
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
            purpose: LaunchPurpose::Fallback,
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
                purpose: LaunchPurpose::Fallback,
                ..req.clone()
            };
            if let LaunchOutcome::Unavailable { until: u2 } = ctx.launch(od) {
                self.retries.retry_at(ctx, req, until.min(u2));
            }
        }
    }
}
