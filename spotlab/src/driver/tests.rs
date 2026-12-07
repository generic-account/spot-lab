//! Driver unit tests: one per §8.2 ordering rule and further rule (arch §9), Ctx contract,
//! the scripted single-event timeline for each CORE policy, and determinism.
//!
//! The engine is IL with its roofline step cost (no AISim): a 1B-parameter test model on a
//! one-GPU test instance type, one replica per instance.

use std::sync::{Arc, Mutex};

use inference_lab::config::{
    ClusterSpec, LayerClass, ModelSpec, Precision, RouterConfig, SchedulerConfig, WeightStream,
};
use inference_lab::scheduler::SchedulingPolicy;
use inference_lab::simulation::{Engine, Topology};
use spotlab_core::{
    ActionId, ActionOutcome, BlockPath, Ctx, EventId, ExecutionKey, FailKind, FailedInfo,
    InstanceId, InstanceSlot, LifecycleState, LossCause, Market, MigrationReport, Notice,
    NoticeModel, PoolEvent, PoolKey, ProviderSpec, RecoveryPolicy, Release, ReplicaLost,
    RequestId, Role, Severity, Time, UnitId,
};

use super::buffer::Status;
use super::config::{Lifecycle, SloConfig, TtftSlo};
use super::doubles::{ScriptedEnvironment, VecSource};
use spotlab_core::env::{AlwaysAvailable, FractionVictim, Windowed, WindowedSpec};
use super::instances::EndKind;
use super::*;
use crate::policy::v3::{Drain, OverprovisionFallback, Replay};
use crate::policy::ReplaceAt;

const TY: &str = "t1.gpu";
const ZONE: &str = "z1";

const PROVIDER: &str = r#"
schema = "provider.v2"
name = "test"
as_of = "2026-12-01"
[billing]
rules = "aws_linux_v1"
granularity_s = 1
minimum_s = 60
refund = { kind = "provider_kill_within", horizon_s = 3600 }
[notice]
model = "lead_mixture"
lead_s = 120
p_zero = 0.0
action = "terminate"
[transfer]
same_zone_per_gb = 0.0
cross_zone_per_gb_each_way = 0.01
[[instance_type]]
name = "t1.gpu"
gpu = "test"
gpus = 1
hbm_gib_per_gpu = 80
intra_node = "nvlink"
nic_total_gbps = 100
on_demand_per_hour = 3.6
"#;

fn model() -> ModelSpec {
    ModelSpec {
        name: "test-dense".into(),
        hidden_dim: 1024,
        max_seq_len: 8192,
        attention_precision: Precision::Bf16,
        activation_bytes: 2,
        weights: vec![WeightStream {
            scale: None,
            precision: Precision::Bf16,
            active_params: 1_000_000_000,
            resident_params: 1_000_000_000,
            routing: None,
        }],
        layers: vec![LayerClass::Attention {
            count: 8,
            heads: 8,
            head_dim: 128,
            kv_heads: 8,
            kv_shared: false,
            window: 0,
            kv_precision: Precision::Bf16,
        }],
    }
}

fn scheduler(max_num_seqs: u32) -> SchedulerConfig {
    SchedulerConfig {
        max_num_batched_tokens: 8192,
        max_num_seqs,
        max_waiting: 0,
        enable_chunked_prefill: false,
        mix_prefill_with_decode: true,
        overlap_schedule: false,
        prefill_delayer_max_passes: 0,
        idle_pass_s: 0.0,
        long_prefill_decode_interval: 0,
        long_prefill_min_tokens: 262_144,
        long_prefill_token_threshold: 0,
        max_num_partial_prefills: 1,
        block_size: 16,
        gpu_memory_utilization: 0.9,
        kv_cache_capacity: 2048 * model().kv_block_bytes(16),
        max_model_len: None,
        policy: SchedulingPolicy::FCFS,
        enable_preemption_free: false,
        enable_cascade_attention: false,
        balance_set: None,
        admission: Default::default(),
        handoff_bytes: Default::default(),
        pipeline: Default::default(),
        enable_prefix_caching: true,
    }
}

/// `n` one-GPU workers; with `nic = Some((total, ip))` each node has a NIC of that total
/// (bytes/s) and an IP sub-cap.
fn cluster_nic(n: u32, nic: Option<(f64, f64)>) -> ClusterSpec {
    cluster_nic_h(n, nic, false)
}

/// [`cluster_nic`]; with `handoff` worker-to-worker KV copies cross both NICs over RDMA.
fn cluster_nic_h(n: u32, nic: Option<(f64, f64)>, handoff: bool) -> ClusterSpec {
    cluster_nic_p(n, nic, handoff.then_some("rdma"))
}

/// [`cluster_nic`]; with `handoff = Some(p)` worker-to-worker KV copies cross both NICs over
/// protocol `p` (`ip` takes the IP sub-cap, `rdma` the NIC total).
fn cluster_nic_p(n: u32, nic: Option<(f64, f64)>, handoff: Option<&str>) -> ClusterSpec {
    cluster_nic_g(n, nic, handoff, 1)
}

/// [`cluster_nic_p`] with `gpn` one-GPU workers per node (a packed instance of `gpn` GPUs).
fn cluster_nic_g(n: u32, nic: Option<(f64, f64)>, handoff: Option<&str>, gpn: u32) -> ClusterSpec {
    let h = handoff.map_or(String::new(), |p| format!("handoff_protocol = \"{p}\"\n"));
    let nic = nic.map_or(String::new(), |(total, ip)| {
        format!("[hardware.memory.nic]\nbandwidth = {total:e}\nprotocols = {{ ip = {ip:e}, rdma = {total:e} }}\n{h}")
    });
    toml::from_str(&format!(
        r#"
num_workers = {n}
[hardware]
name = "test"
flops_bf16 = 1e15
flops_fp16 = 1e15
memory_bandwidth = 1e12
memory_capacity = 80000000000
[hardware.fabric]
gpus_per_node = {gpn}
scale_up = {{ bandwidth = 4e11, latency = 2e-6, in_network_reduction = false }}
{nic}"#
    ))
    .unwrap()
}

/// Shared log of policy callbacks (one line per callback, see [`Logged`]).
pub(super) type Log = Arc<Mutex<Vec<String>>>;

/// One recorded policy callback, with the callback's `ctx.now()`.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(super) enum Call {
    Notice { t: Time, execution: Option<ExecutionKey>, inst: InstanceId, deadline: Time },
    Lost { t: Time, lost: ReplicaLost },
    Failed { t: Time, failed: Vec<FailedInfo> },
    Ready { t: Time, execution: Option<ExecutionKey>, standby: Option<InstanceId> },
    Drained { t: Time, execution: ExecutionKey },
    Timer { t: Time, tag: u64 },
    Migration { t: Time, report: MigrationReport },
    Action { t: Time, id: ActionId, outcome: ActionOutcome },
}

/// Shared structured record of policy callbacks.
pub(super) type Calls = Arc<Mutex<Vec<Call>>>;

/// The physical victims of a loss as `"a,b"`, or the retirement kind (`"PolicyKillWorkers"`).
pub(super) fn loss_subject(lost: &ReplicaLost) -> String {
    match &lost.cause {
        LossCause::PhysicalLoss { victims, .. } => victims
            .iter()
            .map(|v| v.instance.0.to_string())
            .collect::<Vec<_>>()
            .join(","),
        LossCause::Retirement(k) => format!("{k:?}"),
    }
}

/// Wraps a policy and records every callback, both as a log line and as a [`Call`]:
///
/// * `on_notice:{inst}@{t}` (one per `on_member_notice`, so k lines for a packed instance);
/// * `on_lost:{victims or retirement}:{lead_zero}:{failures}@{t}` (`on_replica_lost`);
/// * `on_failed:{n}:{first reason:?}@{t}` (`on_request_failed`);
/// * `on_ready:{member instances}@{t}` for an activated execution (`,`-joined), or
///   `on_ready:{standby}@{t}` for a booted standby;
/// * `on_drained:r{replica}@{t}`, `on_timer:{tag}@{t}`, `on_action:{id}:{applied|rejected}@{t}`,
///   `on_migration:{kind:?}@{t}`.
pub(super) struct Logged<P> {
    pub inner: P,
    pub log: Log,
    pub calls: Calls,
    /// Timer to set at every `on_replica_lost` (tag 7, at now).
    pub timer_on_kill: bool,
}

impl<P> Logged<P> {
    fn push(&self, line: String, call: Call) {
        self.log.lock().unwrap().push(line);
        self.calls.lock().unwrap().push(call);
    }
}

impl<P: RecoveryPolicy> RecoveryPolicy for Logged<P> {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn on_member_notice(&mut self, ctx: &mut dyn Ctx, execution: Option<ExecutionKey>, inst: InstanceId, deadline: Time) {
        let t = ctx.now();
        self.push(format!("on_notice:{}@{t}", inst.0), Call::Notice { t, execution, inst, deadline });
        self.inner.on_member_notice(ctx, execution, inst, deadline);
    }
    fn on_replica_lost(&mut self, ctx: &mut dyn Ctx, lost: &ReplicaLost) {
        let t = ctx.now();
        self.push(
            format!("on_lost:{}:{}:{}@{t}", loss_subject(lost), lost.lead_zero, lost.failures.len()),
            Call::Lost { t, lost: lost.clone() },
        );
        if self.timer_on_kill {
            ctx.set_timer(t, 7);
        }
        self.inner.on_replica_lost(ctx, lost);
    }
    fn on_request_failed(&mut self, ctx: &mut dyn Ctx, failed: &[FailedInfo]) {
        let t = ctx.now();
        self.push(
            format!("on_failed:{}:{:?}@{t}", failed.len(), failed.first().map(|f| f.reason)),
            Call::Failed { t, failed: failed.to_vec() },
        );
        self.inner.on_request_failed(ctx, failed);
    }
    fn on_replica_ready(&mut self, ctx: &mut dyn Ctx, execution: Option<ExecutionKey>, standby: Option<InstanceId>) {
        let t = ctx.now();
        let who = match (execution, standby) {
            (Some(key), _) => ctx
                .replica(key.replica)
                .map(|v| v.members.iter().map(|m| m.instance.0.to_string()).collect::<Vec<_>>().join(","))
                .unwrap_or_else(|| format!("r{}", key.replica.0)),
            (None, Some(id)) => id.0.to_string(),
            (None, None) => "?".into(),
        };
        self.push(format!("on_ready:{who}@{t}"), Call::Ready { t, execution, standby });
        self.inner.on_replica_ready(ctx, execution, standby);
    }
    fn on_replica_drained(&mut self, ctx: &mut dyn Ctx, execution: ExecutionKey) {
        let t = ctx.now();
        self.push(format!("on_drained:r{}@{t}", execution.replica.0), Call::Drained { t, execution });
        self.inner.on_replica_drained(ctx, execution);
    }
    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        let t = ctx.now();
        self.push(format!("on_timer:{tag}@{t}"), Call::Timer { t, tag });
        self.inner.on_timer(ctx, tag);
    }
    fn on_migration(&mut self, ctx: &mut dyn Ctx, ev: &MigrationReport) {
        let t = ctx.now();
        self.push(format!("on_migration:{:?}@{t}", ev.kind), Call::Migration { t, report: ev.clone() });
        self.inner.on_migration(ctx, ev);
    }
    fn on_action(&mut self, ctx: &mut dyn Ctx, id: ActionId, outcome: &ActionOutcome) {
        let t = ctx.now();
        let what = match outcome {
            ActionOutcome::Applied { .. } => "applied",
            ActionOutcome::Rejected(_) => "rejected",
        };
        self.push(format!("on_action:{}:{what}@{t}", id.0), Call::Action { t, id, outcome: outcome.clone() });
        self.inner.on_action(ctx, id, outcome);
    }
    fn set_role_targets(&mut self, targets: &BTreeMap<Role, u32>) {
        self.inner.set_role_targets(targets);
    }
    fn probe_deferrals(&self, role: Role) -> spotlab_core::ProbeDeferrals {
        self.inner.probe_deferrals(role)
    }
}

type NoticeFn = Box<dyn FnMut(&mut dyn Ctx, Option<ExecutionKey>, InstanceId, Time) + Send>;
type LostFn = Box<dyn FnMut(&mut dyn Ctx, &ReplicaLost) + Send>;
type FailedFn = Box<dyn FnMut(&mut dyn Ctx, &[FailedInfo]) + Send>;
type ReadyFn = Box<dyn FnMut(&mut dyn Ctx, Option<ExecutionKey>, Option<InstanceId>) + Send>;
type DrainedFn = Box<dyn FnMut(&mut dyn Ctx, ExecutionKey) + Send>;
type TimerFn = Box<dyn FnMut(&mut dyn Ctx, u64) + Send>;
type MigrationFn = Box<dyn FnMut(&mut dyn Ctx, &MigrationReport) + Send>;
type ActionFn = Box<dyn FnMut(&mut dyn Ctx, ActionId, &ActionOutcome) + Send>;

/// Test policy scripted with one closure per callback. A callback without a closure does what
/// the trait's default does: `on_replica_lost` / `on_request_failed` resubmit now, the rest
/// nothing. [`Script::over`] wraps a real policy instead: each callback runs its closure (a
/// probe), then the inner policy. Closures keep their state by capture (`move`), or share it
/// through an `Arc`.
///
/// ```ignore
/// let p = Script::new("probe")
///     .on_notice(|c, key, _, _| if let Some(k) = key { c.kill_workers(k) })
///     .on_lost(|c, lost| c.drop_requests(&lost_ids(lost)));
/// ```
#[derive(Default)]
pub(super) struct Script {
    name: &'static str,
    notice: Option<NoticeFn>,
    lost: Option<LostFn>,
    failed: Option<FailedFn>,
    ready: Option<ReadyFn>,
    drained: Option<DrainedFn>,
    timer: Option<TimerFn>,
    migration: Option<MigrationFn>,
    action: Option<ActionFn>,
    /// Runs after each closure; with no closure, in its place.
    inner: Option<Box<dyn RecoveryPolicy>>,
}

#[allow(dead_code)]
impl Script {
    pub fn new(name: &'static str) -> Self {
        Script { name, ..Script::default() }
    }
    /// A script over `inner`: every callback runs its closure (if any), then `inner`'s.
    pub fn over(inner: impl RecoveryPolicy + 'static) -> Self {
        let name = inner.name();
        Script { name, inner: Some(Box::new(inner)), ..Script::default() }
    }
    pub fn on_notice(mut self, f: impl FnMut(&mut dyn Ctx, Option<ExecutionKey>, InstanceId, Time) + Send + 'static) -> Self {
        self.notice = Some(Box::new(f));
        self
    }
    pub fn on_lost(mut self, f: impl FnMut(&mut dyn Ctx, &ReplicaLost) + Send + 'static) -> Self {
        self.lost = Some(Box::new(f));
        self
    }
    pub fn on_failed(mut self, f: impl FnMut(&mut dyn Ctx, &[FailedInfo]) + Send + 'static) -> Self {
        self.failed = Some(Box::new(f));
        self
    }
    pub fn on_ready(mut self, f: impl FnMut(&mut dyn Ctx, Option<ExecutionKey>, Option<InstanceId>) + Send + 'static) -> Self {
        self.ready = Some(Box::new(f));
        self
    }
    pub fn on_drained(mut self, f: impl FnMut(&mut dyn Ctx, ExecutionKey) + Send + 'static) -> Self {
        self.drained = Some(Box::new(f));
        self
    }
    pub fn on_timer(mut self, f: impl FnMut(&mut dyn Ctx, u64) + Send + 'static) -> Self {
        self.timer = Some(Box::new(f));
        self
    }
    pub fn on_migration(mut self, f: impl FnMut(&mut dyn Ctx, &MigrationReport) + Send + 'static) -> Self {
        self.migration = Some(Box::new(f));
        self
    }
    pub fn on_action(mut self, f: impl FnMut(&mut dyn Ctx, ActionId, &ActionOutcome) + Send + 'static) -> Self {
        self.action = Some(Box::new(f));
        self
    }
    pub fn boxed(self) -> Box<dyn RecoveryPolicy> {
        Box::new(self)
    }
}

/// Resubmits `ids` now (the trait's default reaction to failures).
pub(super) fn resubmit_now(ctx: &mut dyn Ctx, ids: Vec<RequestId>) {
    if !ids.is_empty() {
        let t = ctx.now();
        ctx.resubmit(&ids, t);
    }
}

/// The ids of a loss's replay list.
pub(super) fn lost_ids(lost: &ReplicaLost) -> Vec<RequestId> {
    lost.failures.iter().map(|f| f.id.clone()).collect()
}

impl RecoveryPolicy for Script {
    fn name(&self) -> &'static str {
        if self.name.is_empty() { "script" } else { self.name }
    }
    fn on_member_notice(&mut self, ctx: &mut dyn Ctx, execution: Option<ExecutionKey>, inst: InstanceId, deadline: Time) {
        if let Some(f) = &mut self.notice {
            f(ctx, execution, inst, deadline);
        }
        if let Some(p) = &mut self.inner {
            p.on_member_notice(ctx, execution, inst, deadline);
        }
    }
    fn on_replica_lost(&mut self, ctx: &mut dyn Ctx, lost: &ReplicaLost) {
        let had = self.lost.is_some();
        if let Some(f) = &mut self.lost {
            f(ctx, lost);
        }
        match &mut self.inner {
            Some(p) => p.on_replica_lost(ctx, lost),
            None if !had => resubmit_now(ctx, lost_ids(lost)),
            None => {}
        }
    }
    fn on_request_failed(&mut self, ctx: &mut dyn Ctx, failed: &[FailedInfo]) {
        let had = self.failed.is_some();
        if let Some(f) = &mut self.failed {
            f(ctx, failed);
        }
        match &mut self.inner {
            Some(p) => p.on_request_failed(ctx, failed),
            None if !had => resubmit_now(ctx, failed.iter().map(|f| f.id.clone()).collect()),
            None => {}
        }
    }
    fn on_replica_ready(&mut self, ctx: &mut dyn Ctx, execution: Option<ExecutionKey>, standby: Option<InstanceId>) {
        if let Some(f) = &mut self.ready {
            f(ctx, execution, standby);
        }
        if let Some(p) = &mut self.inner {
            p.on_replica_ready(ctx, execution, standby);
        }
    }
    fn on_replica_drained(&mut self, ctx: &mut dyn Ctx, execution: ExecutionKey) {
        if let Some(f) = &mut self.drained {
            f(ctx, execution);
        }
        if let Some(p) = &mut self.inner {
            p.on_replica_drained(ctx, execution);
        }
    }
    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        if let Some(f) = &mut self.timer {
            f(ctx, tag);
        }
        if let Some(p) = &mut self.inner {
            p.on_timer(ctx, tag);
        }
    }
    fn on_migration(&mut self, ctx: &mut dyn Ctx, ev: &MigrationReport) {
        if let Some(f) = &mut self.migration {
            f(ctx, ev);
        }
        if let Some(p) = &mut self.inner {
            p.on_migration(ctx, ev);
        }
    }
    fn on_action(&mut self, ctx: &mut dyn Ctx, id: ActionId, outcome: &ActionOutcome) {
        if let Some(f) = &mut self.action {
            f(ctx, id, outcome);
        }
        if let Some(p) = &mut self.inner {
            p.on_action(ctx, id, outcome);
        }
    }
    fn set_role_targets(&mut self, targets: &BTreeMap<Role, u32>) {
        if let Some(p) = &mut self.inner {
            p.set_role_targets(targets);
        }
    }
    fn probe_deferrals(&self, role: Role) -> spotlab_core::ProbeDeferrals {
        self.inner.as_ref().map(|p| p.probe_deferrals(role)).unwrap_or_default()
    }
}

/// `drain` replacing at the kill (the legacy `drain()`).
pub(super) fn drain() -> Drain {
    Drain::new(ReplaceAt::Kill)
}

/// `replay` replacing at the kill (the legacy `replay()`).
pub(super) fn replay() -> Replay {
    Replay::new(ReplaceAt::Kill)
}

/// `overprovision_fallback` with resident standby weights, replacing at the kill.
pub(super) fn opf() -> OverprovisionFallback {
    OverprovisionFallback::new(true, ReplaceAt::Kill, Default::default())
}

/// The first leader worker of the first execution with a member slot on `inst`.
pub(super) fn inst_worker(ctx: &dyn Ctx, inst: InstanceId) -> spotlab_core::WorkerRef {
    let key = ctx.instance_replicas(inst)[0];
    ctx.workers(key.replica)[0]
}

/// Zero-lead notices everywhere.
pub(super) struct LeadZero;
impl NoticeModel for LeadZero {
    fn notice(&self, _: &PoolEvent, _: &InstanceSlot, _: u64) -> Notice {
        Notice {
            lead_s: 0.0,
            action: spotlab_core::DeadlineAction::Terminate,
            early_signal_s: None,
        }
    }
}

/// A fixed notice lead everywhere.
pub(super) struct FixedLead(pub f64);
impl NoticeModel for FixedLead {
    fn notice(&self, _: &PoolEvent, _: &InstanceSlot, _: u64) -> Notice {
        Notice {
            lead_s: self.0,
            action: spotlab_core::DeadlineAction::Terminate,
            early_signal_s: None,
        }
    }
}

/// First notice zero lead, later ones 120 s.
pub(super) struct LeadFirstZero(pub Mutex<bool>);
impl NoticeModel for LeadFirstZero {
    fn notice(&self, _: &PoolEvent, _: &InstanceSlot, _: u64) -> Notice {
        let mut first = self.0.lock().unwrap();
        let lead = if *first { 0.0 } else { 120.0 };
        *first = false;
        Notice {
            lead_s: lead,
            action: spotlab_core::DeadlineAction::Terminate,
            early_signal_s: None,
        }
    }
}

/// Notice lead by slot: slot 0 of the active namespace gets lead 0, everything else 120 s.
struct LeadBySlot;
impl NoticeModel for LeadBySlot {
    fn notice(&self, _ev: &PoolEvent, slot: &InstanceSlot, _seed: u64) -> Notice {
        Notice {
            lead_s: if slot.slot == 0 && !slot.key_ns.is_standby() {
                0.0
            } else {
                120.0
            },
            action: spotlab_core::DeadlineAction::Terminate,
            early_signal_s: None,
        }
    }
}

fn spot_pool() -> PoolKey {
    PoolKey::new(TY, ZONE, Market::Spot).unwrap()
}

fn od_pool() -> PoolKey {
    PoolKey::new(TY, ZONE, Market::OnDemand).unwrap()
}

fn ev(id: u64, t: f64, pool: PoolKey, frac: f64) -> PoolEvent {
    PoolEvent {
        id: EventId(id),
        t,
        pool,
        severity: Severity::Fraction(frac),
        unavailable_s: None,
        shock_id: None,
    }
}

/// `(t, input, output)` → releases with distinct block ids (no prefix sharing).
fn releases(spec: &[(f64, u32, u32)], t_end: f64) -> Vec<Release> {
    spec.iter()
        .enumerate()
        .map(|(k, &(t, input, output))| {
            let id = format!("{k:08}");
            let n = input.div_ceil(16) as u64;
            let blocks: Vec<u64> = (0..n).map(|j| 1000 * k as u64 + j).collect();
            Release {
                id: RequestId::new(0, &id),
                unit: UnitId::new(0, &id),
                thread: None,
                t,
                input_tokens: input,
                output_tokens: output,
                model: None,
                streaming: true,
                blocks: BlockPath::request(Arc::from(blocks), 16),
                ns: 5,
                counted: t < t_end,
            }
        })
        .collect()
}

struct Fx {
    pp: Option<PpRoleSpec>,
    /// PP package 3: stage-event timing of the PP pool (chunked prefill on).
    pp_timing: Option<inference_lab::simulation::PpTiming>,
    /// The PP pool's fixed full traversal per batch, seconds (default 1).
    pp_traversal_s: f64,
    fleet: Vec<FleetEntry>,
    events: Vec<PoolEvent>,
    unsorted_events: bool,
    reqs: Vec<(f64, u32, u32)>,
    t_end: f64,
    max_num_seqs: u32,
    lifecycle: Lifecycle,
    load: WeightLoad,
    nic_burst: Option<NicBurst>,
    /// Network for flow-based weight loads: `(NIC total, IP sub-cap, weight source)`, bytes/s.
    net: Option<(f64, f64, f64)>,
    notice: Option<Arc<dyn NoticeModel>>,
    t_abandon: f64,
    t_gap: f64,
    stall_g: f64,
    /// SLO `max_gap_g_s`.
    slo_g: f64,
    /// Replaces the scripted environment.
    env: Option<Box<dyn spotlab_core::EnvironmentProcess>>,
    /// Replaces the fraction victim mapping.
    victim: Option<Box<dyn spotlab_core::VictimModel>>,
    /// IL patch 8: worker-to-worker KV copies cross both NICs over RDMA (needs `net`).
    nic_handoff: bool,
    /// KV blocks per worker (default 2048).
    kv_blocks: u64,
    /// PP fixtures: the hand-off protocol `nic_handoff` names (default `rdma`).
    handoff_proto: Option<&'static str>,
    /// PP fixtures: `[scheduler.pipeline] runner` (default sync V1).
    pp_runner: Option<inference_lab::config::PpRunner>,
    /// Replaces `AlwaysAvailable`.
    availability: Option<Box<dyn spotlab_core::Availability>>,
    /// availability.md §3.4 refusal probe (`None` = the true window end).
    probe_s: Option<f64>,
    /// availability.md §5 outputs.
    avail_out: AvailOutputs,
    /// Costed-window start (default 0).
    t_warm: f64,
    /// `[policy] detect_s` (arch §8.9; default 0).
    detect_s: f64,
    /// Width-1 replicas per instance (packed W = 1: a `packed`-GPU instance type; default 1).
    packed: u32,
}

impl Default for Fx {
    fn default() -> Self {
        Fx {
            pp: None,
            pp_timing: None,
            pp_traversal_s: 1.0,
            fleet: vec![active(Market::Spot), active(Market::Spot)],
            events: Vec::new(),
            unsorted_events: false,
            reqs: Vec::new(),
            t_end: 1000.0,
            max_num_seqs: 64,
            lifecycle: Lifecycle {
                pending_s: 0.0,
                boot_s: 5.0,
                init_s: 5.0,
                promotion_latency_s: 30.0,
                standby_weights_resident: true,
            },
            load: WeightLoad::Fixed { s: 3.0 },
            nic_burst: None,
            net: None,
            notice: None,
            t_abandon: f64::INFINITY,
            t_gap: f64::INFINITY,
            stall_g: f64::INFINITY,
            slo_g: f64::INFINITY,
            env: None,
            victim: None,
            nic_handoff: false,
            kv_blocks: 2048,
            handoff_proto: None,
            pp_runner: None,
            availability: None,
            probe_s: None,
            avail_out: AvailOutputs::default(),
            t_warm: 0.0,
            detect_s: 0.0,
            packed: 1,
        }
    }
}

fn active(m: Market) -> FleetEntry {
    FleetEntry {
        role: Role::Aggregated,
        market: m,
        standby: false,
        weights_resident: true,
    }
}

fn standby(m: Market) -> FleetEntry {
    FleetEntry {
        role: Role::Aggregated,
        market: m,
        standby: true,
        weights_resident: true,
    }
}

#[derive(Debug)]
struct PpFixedStep(f64);

impl inference_lab::compute::StepPricer for PpFixedStep {
    fn step_time_s(&self, _: &[inference_lab::compute::RankBatch]) -> Result<f64, String> {
        Ok(self.0)
    }
}

fn driver(fx: Fx, policy: Box<dyn RecoveryPolicy>) -> Driver {
    let n_active = fx.fleet.iter().filter(|f| !f.standby).count() as u32;
    let mut sched = scheduler(fx.max_num_seqs);
    sched.kv_cache_capacity = fx.kv_blocks * model().kv_block_bytes(16);
    let topology = if let Some(pp) = &fx.pp {
        let width = pp.stages.len() as u32;
        let handoff = fx.nic_handoff.then(|| fx.handoff_proto.unwrap_or("rdma"));
        let mut cluster = cluster_nic_p(n_active / width, Some(fx.net.map_or((1e9, 1e9), |(t, ip, _)| (t, ip))), handoff);
        if let Some(r) = fx.pp_runner {
            sched.pipeline.runner = Some(r);
        }
        cluster.pricer = Some(Arc::new(PpFixedStep(fx.pp_traversal_s)));
        match fx.pp_timing.clone() {
            Some(timing) => {
                sched.enable_chunked_prefill = true;
                Topology::aggregated_pp(cluster, model(), sched, width)
                    .and_then(|t| t.with_pp_timing(0, timing))
            }
            None => Topology::aggregated_pp(cluster, model(), sched, width),
        }
        .and_then(|mut t| {
            // PP recovery fixtures: narrower layouts keep the fixture's KV and pass timing.
            for s in &pp.shrinks {
                // With stage timing, a variant is staged at its own width too (as in build).
                let timing = fx.pp_timing.clone().map(|t| inference_lab::simulation::PpTiming {
                    stages: s.stages.len() as u32,
                    depth: s.stages.len(),
                    ..t
                });
                t = t.with_pp_variant(0, inference_lab::simulation::PpVariant {
                    stages: s.stages.len() as u32,
                    kv_cache_capacity: fx.kv_blocks * model().kv_block_bytes(16),
                    timing,
                })?;
            }
            Ok(t)
        })
    } else {
        // Every instance has a NIC node (one lifecycle for every width): fixtures without a
        // network get an effectively unlimited one.
        let nic = Some(fx.net.map_or((1e15, 1e15), |(t, ip, _)| (t, ip)));
        let cluster = if fx.packed > 1 {
            let h = fx.nic_handoff.then_some("rdma");
            cluster_nic_g(n_active * fx.packed, nic, h, fx.packed)
        } else if fx.nic_handoff {
            cluster_nic_h(n_active, nic, true)
        } else {
            cluster_nic(n_active, nic)
        };
        Topology::aggregated(cluster, model(), sched)
    };
    let engine = Engine::new(topology.unwrap().with_router(&RouterConfig::RoundRobin {}));
    if let Some((_, _, src)) = fx.net {
        add_weight_source(&engine, src).unwrap();
    }
    let provider_toml = PROVIDER.replace("gpus = 1\n", &format!("gpus = {}\n", fx.packed));
    let mut provider = ProviderSpec::from_toml_str(&provider_toml)
        .unwrap()
        .build(0.6)
        .unwrap();
    if let Some(n) = fx.notice {
        provider.notice = n;
    }
    let env: Box<dyn spotlab_core::EnvironmentProcess> = match fx.env {
        Some(e) => e,
        None if fx.unsorted_events => Box::new(ScriptedEnvironment::unsorted(fx.events)),
        None => Box::new(ScriptedEnvironment::new(fx.events)),
    };
    let params = DriverParams {
        location: spotlab_core::provider::LaunchLocation::new(ZONE),
        t_warm: fx.t_warm,
        t_end: fx.t_end,
        t_sess_max: 3600.0,
        max_tail: 86400.0,
        t_abandon: fx.t_abandon,
        t_gap: fx.t_gap,
        stall_g_s: fx.stall_g,
        lifecycle: fx.lifecycle,
        rep_seed: 42,
        roles: vec![RoleSpec {
            role: Role::Aggregated,
            il_pool: 0,
            instance_type: TY.into(),
            replicas_per_instance: fx.packed,
            pp: fx.pp,
            load: fx.load.clone(),
            nic_burst: fx.nic_burst.clone(),
            detect_s: fx.detect_s,
        }],
        slos: vec![SloConfig {
            name: "loose".into(),
            ttft: TtftSlo {
                a_s: 1000.0,
                b_s_per_input_token: 0.0,
            },
            tpot_max_s: 10.0,
            max_gap_g_s: fx.slo_g,
        }],
        pool_universe: vec![od_pool(), spot_pool()],
        b_kv: 16,
        trace: true,
        ec_ages: None,
        rec_flow_cap: None,
        probe_s: fx.probe_s,
        avail_out: fx.avail_out,
    };
    Driver::new(DriverInit {
        params,
        engine,
        fleet: fx.fleet,
        provider,
        env,
        victim: fx.victim.unwrap_or_else(|| Box::new(FractionVictim)),
        availability: fx.availability.unwrap_or_else(|| Box::new(AlwaysAvailable)),
        policy,
        workload: Workload::Open(Box::new(VecSource::new(releases(&fx.reqs, fx.t_end)))),
    })
    .unwrap()
}

pub(super) fn logged<P: RecoveryPolicy + 'static>(p: P, timer_on_kill: bool) -> (Box<dyn RecoveryPolicy>, Log) {
    let (b, log, _) = recorded(p, timer_on_kill);
    (b, log)
}

/// [`logged`], also returning the structured [`Call`] record.
pub(super) fn recorded<P: RecoveryPolicy + 'static>(p: P, timer_on_kill: bool) -> (Box<dyn RecoveryPolicy>, Log, Calls) {
    let log: Log = Arc::default();
    let calls: Calls = Arc::default();
    (
        Box::new(Logged {
            inner: p,
            log: log.clone(),
            calls: calls.clone(),
            timer_on_kill,
        }),
        log,
        calls,
    )
}

fn pos(trace: &[String], pat: &str) -> usize {
    trace
        .iter()
        .position(|s| s.starts_with(pat))
        .unwrap_or_else(|| panic!("{pat:?} not in trace {trace:#?}"))
}

/// Every released request completed exactly once with all its output delivered.
fn assert_no_dup_or_loss(d: &Driver) {
    for r in d.requests() {
        assert_eq!(r.status, Status::Completed, "{} {:?}", r.id, r.status);
        assert_eq!(r.delivered, r.output_tokens, "{} delivered", r.id);
        // Patch 11: committed tokens sum to the delivered output, first commit = first token.
        assert_eq!(r.committed, r.delivered, "{} committed", r.id);
        assert_eq!(r.first_commit_t, r.first_token_t, "{} first commit", r.id);
        assert!(!r.cancel_pending, "{}", r.id);
    }
}

/// Nothing is left inside IL: no request waiting or running on any worker.
fn assert_engine_empty(d: &Driver) {
    for pool in d.engine.hbm_pool_stats() {
        for w in pool.workers {
            assert_eq!((w.waiting, w.running), (0, 0), "worker {} holds requests", w.worker);
        }
    }
}

fn busy_reqs(n: usize, t0: f64, dt: f64) -> Vec<(f64, u32, u32)> {
    (0..n).map(|k| (t0 + dt * k as f64, 64, 2000)).collect()
}

#[test]
fn legacy_empty_resubmit_records_policy_action() {
    let mut d = driver(Fx::default(), Box::new(Drain::new(ReplaceAt::Kill)));
    d.set_outputs_level(super::observe::Level::Full);
    d.dispatch(None, |_, c| c.resubmit(&[], c.now())).unwrap();
    let row = d.obs.actions.last().expect("empty resubmit policy action");
    assert_eq!(row.kind, "policy_action");
    assert_eq!(row.action, Some("resubmit"));
    assert_eq!(row.n, Some(0));
}

// ---------------------------------------------------------------------------------------------
// §8.2 ordering rules

/// Rule 1: engine events at t are processed before external events at t.
#[test]
fn rule1_engine_events_before_external_at_equal_t() {
    // Find an engine event time with a failure-free run, then put a pool event exactly there.
    let fx = || Fx {
        reqs: busy_reqs(4, 0.0, 0.5),
        ..Fx::default()
    };
    let out = driver(fx(), Box::new(drain())).run().unwrap();
    let te: f64 = out
        .driver
        .trace
        .iter()
        .filter_map(|s| s.strip_prefix("engine:Iteration@"))
        .nth(20)
        .unwrap()
        .parse()
        .unwrap();
    let mut f = fx();
    f.events = vec![ev(1, te, od_pool(), 1.0)]; // a pool we do not occupy with spot: no victims
    let out = driver(f, Box::new(drain())).run().unwrap();
    let tr = &out.driver.trace;
    let engine_at = tr
        .iter()
        .position(|s| *s == format!("engine:Iteration@{te}"))
        .unwrap();
    assert!(engine_at < pos(tr, "pool_event:1"), "{tr:#?}");
}

/// Rule 2: pool events at equal t in event_id order, whatever the stream order.
#[test]
fn rule2_pool_events_in_event_id_order() {
    let f = Fx {
        events: vec![ev(9, 50.0, spot_pool(), 0.0), ev(4, 50.0, spot_pool(), 0.0)],
        unsorted_events: true,
        ..Fx::default()
    };
    let out = driver(f, Box::new(drain())).run().unwrap();
    let tr = &out.driver.trace;
    assert!(pos(tr, "pool_event:4") < pos(tr, "pool_event:9"));
}

/// Rule 2a/2b: victims are noticed (phase a) before zero-lead kills (phase b), and the kill
/// reports are stepped at once, so the failures are in the buffer before the step-3 re-routes.
#[test]
fn rule2_two_phases_and_kill_reports_before_reroute() {
    let (pol, log) = logged(drain(), false);
    let f = Fx {
        reqs: busy_reqs(40, 0.0, 0.05),
        max_num_seqs: 2,
        events: vec![ev(1, 1.0, spot_pool(), 1.0)],
        notice: Some(Arc::new(LeadBySlot)),
        ..Fx::default()
    };
    let mut d = driver(f, pol);
    let victim = InstanceId(0);
    let on_victim = |d: &mut Driver| {
        let c = ctx::DriverCtx::new(d, None);
        Ctx::instance_replicas(&c, victim)
            .into_iter()
            .filter_map(|k| Ctx::replica(&c, k.replica))
            .collect::<Vec<_>>()
    };
    let before = on_victim(&mut d);
    assert_eq!(before.len(), 1);
    assert_eq!(before[0].state, spotlab_core::ReplicaState::Serving);
    assert_eq!(before[0].key.generation, 0);
    assert_eq!(before[0].members, vec![ReplicaMember { instance: victim, gpu_slots: vec![0] }]);
    let mut out = d.run().unwrap();
    // converge: the replica is repaired in place under a new generation; the dead instance
    // holds no member slot any more.
    assert!(on_victim(&mut out.driver).is_empty());
    let c = ctx::DriverCtx::new(&mut out.driver, None);
    let after = Ctx::replica(&c, before[0].key.replica).unwrap();
    assert!(after.key.generation > 0, "{after:?}");
    assert!(!after.members.iter().any(|m| m.instance == victim), "{after:?}");
    drop(c);
    let tr = &out.driver.trace;
    // Instance 0 (slot 0): zero lead; instance 1: lead 120.
    let n0 = pos(tr, "notice:0");
    let n1 = pos(tr, "notice:1");
    let k0 = pos(tr, "kill:0");
    let rep = pos(tr, "kill_report@1");
    let failed = pos(tr, "failed:");
    let reroute = pos(tr, "reroute:");
    // converge: the kill is settled (its reports stepped) before its `kill` event is traced.
    assert!(n0 < rep && n1 < rep, "phase a before phase b: {tr:#?}");
    assert!(rep < k0 && k0 < reroute && rep < reroute && failed < reroute, "{tr:#?}");
    let log = log.lock().unwrap();
    assert!(log[0].starts_with("on_lost:0:true:"), "{log:?}");
    assert!(log.iter().any(|s| s.starts_with("on_notice:1@1")), "{log:?}");
    assert_no_dup_or_loss(&out.driver);
}

/// Rule 3: unstarted requests of a noticed instance are re-routed to instances that are neither
/// noticed nor killed.
#[test]
fn rule3_reroute_targets_live_instances() {
    let f = Fx {
        reqs: busy_reqs(30, 0.0, 0.01),
        max_num_seqs: 2,
        events: vec![ev(1, 1.0, spot_pool(), 1.0)],
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        ..Fx::default()
    };
    let out = driver(f, Box::new(drain())).run().unwrap();
    let d = &out.driver;
    let rerouted: Vec<_> = d
        .requests()
        .iter()
        .filter(|r| r.recovery.iter().any(|m| m.kind == "reroute"))
        .collect();
    assert!(!rerouted.is_empty());
    for r in rerouted {
        assert_eq!(r.instance, Some(InstanceId(1)), "{} served by {:?}", r.id, r.instance);
    }
    assert_no_dup_or_loss(d);
}

/// Rule 4: ready/join stages at t (Phase 4) run before the policy callbacks at t; among the
/// callbacks, `on_replica_lost` (5a) precedes `on_replica_ready` (5e).
#[test]
fn rule4_ready_before_kill_callbacks() {
    // Instance 0 killed at 10 (zero lead); its replacement (id 2) is ready at 10+5+3+5 = 23,
    // when a second zero-lead event kills instance 1.
    let (pol, log) = logged(drain(), false);
    let f = Fx {
        events: vec![ev(1, 10.0, spot_pool(), 1.0), ev(2, 23.0, od_pool(), 1.0)],
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        notice: Some(Arc::new(LeadZero)),
        ..Fx::default()
    };
    let out = driver(f, pol).run().unwrap();
    let log = log.lock().unwrap();
    let ready = log.iter().position(|s| s == "on_ready:2@23").unwrap();
    let kill = log.iter().position(|s| s.starts_with("on_lost:1:")).unwrap();
    // converge: spec §3.1 Phase 5 dispatches losses (5a) before readiness (5e) at one t.
    assert!(kill < ready, "{log:?}");
    let tr = &out.driver.trace;
    // Instance 1 serves replica 1.
    assert!(pos(tr, "stage:2:InitDone") < pos(tr, "on_replica_lost:1"), "{tr:#?}");
}


/// Rule 5: every loss at t reaches `on_replica_lost` (with its failures) before the
/// `on_member_notice` calls of live noticed instances. Zero-lead victims get no notice.
#[test]
fn rule5_on_kill_per_kill_then_on_notice() {
    let (pol, log) = logged(drain(), false);
    // Three spot instances; slot 0 zero lead (instance 0); deadline kills of a previous event
    // coincide: event A at 0.5 notices all (lead 120 except slot 0) → instances 1, 2 killed at
    // 120.5; event B at 120.5 hits the replacement of instance 0 (slot 0 → zero lead).
    let f = Fx {
        reqs: busy_reqs(60, 0.0, 0.5),
        max_num_seqs: 4,
        fleet: vec![active(Market::Spot), active(Market::Spot), active(Market::Spot), active(Market::OnDemand)],
        events: vec![ev(1, 0.5, spot_pool(), 1.0), ev(2, 120.5, spot_pool(), 1.0)],
        notice: Some(Arc::new(LeadBySlot)),
        ..Fx::default()
    };
    let out = driver(f, pol).run().unwrap();
    let log = log.lock().unwrap();
    let at: Vec<&String> = log.iter().filter(|s| s.ends_with("@120.5")).collect();
    // Losses at 120.5: instances 1, 2 (deadline) and 4 (replacement of 0, zero lead).
    // converge: one `on_replica_lost` per execution in cause order, then `ReplicaId` order
    // (instance 4 serves replica 0), and each carries its own failures (no `on_failed`).
    let mut kills: Vec<String> = at
        .iter()
        .filter(|s| s.starts_with("on_lost"))
        .map(|s| s.splitn(4, ':').take(3).collect::<Vec<_>>().join(":"))
        .collect();
    kills.sort();
    assert_eq!(kills, vec!["on_lost:1:false", "on_lost:2:false", "on_lost:4:true"], "{log:?}");
    assert!(!at.iter().any(|s| s.starts_with("on_failed")), "{at:?}");
    // Event 1 at 0.5: on_lost for 0 (zero lead, no on_notice), on_notice for 1 and 2 after it.
    let at05: Vec<&String> = log.iter().filter(|s| s.ends_with("@0.5")).collect();
    assert!(at05[0].starts_with("on_lost:0:true"), "{at05:?}");
    assert!(!at05.iter().any(|s| s.starts_with("on_notice:0")));
    let i1 = at05.iter().position(|s| s.starts_with("on_notice:1")).unwrap();
    let i2 = at05.iter().position(|s| s.starts_with("on_notice:2")).unwrap();
    assert!(i1 < i2);
    assert_no_dup_or_loss(&out.driver);
}

/// Rule 6: timers at t run after the step-5 callbacks and before step-7 submissions.
#[test]
fn rule6_timers_after_callbacks_before_arrivals() {
    let (pol, log) = logged(drain(), true);
    let f = Fx {
        reqs: vec![(10.0, 64, 10)],
        events: vec![ev(1, 10.0, spot_pool(), 1.0)],
        notice: Some(Arc::new(LeadBySlot)),
        ..Fx::default()
    };
    let out = driver(f, pol).run().unwrap();
    let log = log.lock().unwrap();
    let k = log.iter().position(|s| s.starts_with("on_lost:0")).unwrap();
    let n = log.iter().position(|s| s.starts_with("on_notice:1")).unwrap();
    let t = log.iter().position(|s| s == "on_timer:7@10").unwrap();
    assert!(k < t && n < t, "{log:?}");
    let tr = &out.driver.trace;
    assert!(pos(tr, "timer:7") < pos(tr, "submit:0/00000000"), "{tr:#?}");
}

/// Rule 7: arrivals are submitted lazily; an arrival at a worker's join time is not failed with
/// NoWorker; work arriving while no worker is active is held, not failed.
#[test]
fn rule7_lazy_arrivals_at_join_time() {
    let (pol, log) = logged(drain(), false);
    // One instance, killed at 10 (zero lead); replacement ready at 23. Arrivals during the gap
    // and exactly at 23.
    let f = Fx {
        fleet: vec![active(Market::Spot)],
        events: vec![ev(1, 10.0, spot_pool(), 1.0)],
        notice: Some(Arc::new(LeadZero)),
        reqs: vec![(12.0, 64, 5), (20.0, 64, 5), (23.0, 64, 5), (30.0, 64, 5)],
        ..Fx::default()
    };
    let out = driver(f, pol).run().unwrap();
    let log = log.lock().unwrap();
    assert!(!log.iter().any(|s| s.contains("NoWorker")), "{log:?}");
    let d = &out.driver;
    for r in d.requests() {
        assert_eq!(r.attempts, 1, "{}", r.id);
    }
    let at23 = &d.requests()[2];
    assert!(at23.first_token_t.unwrap() >= 23.0);
    assert_no_dup_or_loss(d);
    let tr = &d.trace;
    assert!(pos(tr, "stage:1:InitDone") < pos(tr, "submit:0/00000000"), "{tr:#?}");
}

/// Recursion (schemas §7 Ctx): kill_workers in on_notice → kill reports stepped at t →
/// `on_replica_lost` (a `PolicyKillWorkers` retirement) with them, before the next ordering
/// step.
#[test]
fn recursion_kill_workers_then_on_failed() {
    let (pol, log) = logged(replay(), false);
    let f = Fx {
        reqs: busy_reqs(10, 0.0, 0.01),
        events: vec![ev(1, 1.0, spot_pool(), 1.0)],
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        ..Fx::default()
    };
    let out = driver(f, pol).run().unwrap();
    let log = log.lock().unwrap();
    let n = log.iter().position(|s| s == "on_notice:0@1").unwrap();
    // converge: the killed workers' requests arrive as a retirement loss, not `on_failed`.
    assert!(
        log[n + 1].starts_with("on_lost:PolicyKillWorkers:") && log[n + 1].ends_with("@1"),
        "{log:?}"
    );
    let tr = &out.driver.trace;
    let kw = pos(tr, "kill_workers:0");
    assert!(tr[kw + 1].starts_with("kill_report@1"), "{tr:#?}");
    // Replay leaves the instance idle (WorkersKilled) until the provider kill at 121.
    let i0 = out.driver.instances().next().unwrap();
    assert_eq!(i0.end, Some((121.0, EndKind::ProviderKill)));
    assert!(i0
        .phys
        .timeline
        .transitions
        .contains(&(1.0, LifecycleState::WorkersKilled)));
    assert_no_dup_or_loss(&out.driver);
}

// ---------------------------------------------------------------------------------------------
// further rules (§8.2)

/// A pass spanning a kill does not commit: delivered tokens equal the target exactly, with no
/// duplicates, after a kill mid-decode.
#[test]
fn pass_spanning_kill_does_not_commit() {
    let f = Fx {
        reqs: busy_reqs(4, 0.0, 0.0),
        events: vec![ev(1, 1.0, spot_pool(), 1.0)],
        notice: Some(Arc::new(LeadZero)),
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        ..Fx::default()
    };
    let out = driver(f, Box::new(drain())).run().unwrap();
    let d = &out.driver;
    let failed: Vec<_> = d.requests().iter().filter(|r| r.attempts > 1).collect();
    assert!(!failed.is_empty());
    assert_no_dup_or_loss(d);
}

/// A notice during boot/loading cancels the weight load: the instance never serves.
#[test]
fn notice_during_boot_cancels_load() {
    // Instance 0 killed at 10 (zero lead) → replacement 2 boots 10..15; noticed at 12 (lead
    // 120 for slot 0 is zero with LeadBySlot, so use plain 120 s lead from the provider).
    let f = Fx {
        events: vec![ev(1, 10.0, spot_pool(), 1.0), ev(2, 12.0, spot_pool(), 1.0)],
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        notice: Some(Arc::new(LeadFirstZero(Mutex::new(true)))),
        ..Fx::default()
    };
    let out = driver(f, Box::new(drain())).run().unwrap();
    let d = &out.driver;
    let r = d.instances().find(|i| i.id() == InstanceId(2)).unwrap();
    assert_eq!(r.noticed, Some((12.0, 132.0)));
    assert!(!r
        .phys
        .timeline
        .transitions
        .iter()
        .any(|(_, s)| matches!(s, LifecycleState::LoadingWeights | LifecycleState::Serving)));
    assert_eq!(r.end, Some((132.0, EndKind::ProviderKill)));
    assert!(d.trace.iter().all(|s| s != "stage:2:BootDone"));
}


/// A notice whose deadline lies past t_end: the simulation continues, the kill resolves in the
/// refund tail, and a young instance is refunded.
#[test]
fn notice_past_t_end_resolves_in_refund_tail() {
    // t_end = 100. Instance 0 killed at 10 → replacement 2 running from 10; noticed at 90 with
    // lead 120 → killed at 210 > t_end at age 200 s < 1 h: refunded.
    let f = Fx {
        t_end: 100.0,
        events: vec![ev(1, 10.0, spot_pool(), 1.0), ev(2, 90.0, spot_pool(), 1.0)],
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        notice: Some(Arc::new(LeadFirstZero(Mutex::new(true)))),
        ..Fx::default()
    };
    let out = driver(f, Box::new(drain())).run().unwrap();
    let d = &out.driver;
    let r = d.instances().find(|i| i.id() == InstanceId(2)).unwrap();
    assert_eq!(r.end, Some((210.0, EndKind::ProviderKill)));
    let a = d.artifacts(false);
    let row = &a.instances[2];
    assert_eq!(row["id"], 2);
    let bill = &row["bill"];
    assert!(bill["refunded"].as_f64().unwrap() > 0.0);
    assert!(bill["total"].as_f64().unwrap().abs() < 1e-9);
    // The warm instance 0 (age > 1 h) is not refunded.
    assert_eq!(a.instances[0]["bill"]["refunded"].as_f64().unwrap(), 0.0);
}

/// kill_worker is called only after checking worker_state: a noticed instance that drained and
/// retired before its deadline is killed without error.
#[test]
fn kill_after_retire_is_noop() {
    let f = Fx {
        events: vec![ev(1, 5.0, spot_pool(), 1.0)],
        ..Fx::default()
    };
    let out = driver(f, Box::new(drain())).run().unwrap();
    let d = &out.driver;
    let i0 = d.instances().next().unwrap();
    assert_eq!(i0.end, Some((125.0, EndKind::ProviderKill)));
    assert!(d.inst_workers(i0.id()).is_empty());
    // No kill reports at 125 (nothing left to kill).
    assert!(!d.trace.iter().any(|s| s == "kill_report@125"));
}

/// Advancing the engine past a pending engine event is a bug and is asserted.
#[test]
#[should_panic(expected = "advance_to")]
fn advance_past_pending_engine_event_panics() {
    let mut d = driver(Fx::default(), Box::new(drain()));
    let rel = releases(&[(0.0, 64, 5)], 1000.0).pop().unwrap();
    d.engine
        .submit(crate::workload::blocks::to_il_request(&rel, 16, 5).unwrap());
    d.external_step(5.0).unwrap();
}

/// Every kill at t — deadline kills included — is followed by stepping its reports before
/// on_kill.
#[test]
fn deadline_kill_reports_before_on_kill() {
    let (pol, log) = logged(drain(), false);
    let f = Fx {
        reqs: busy_reqs(10, 0.0, 0.1),
        max_num_seqs: 4,
        events: vec![ev(1, 1.0, spot_pool(), 1.0)],
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        notice: Some(Arc::new(FixedLead(2.0))),
        ..Fx::default()
    };
    let out = driver(f, pol).run().unwrap();
    let tr = &out.driver.trace;
    // converge: the kill's reports are stepped as it settles, before its `kill` event.
    let rep = pos(tr, "kill_report@3");
    let k = pos(tr, "kill:0");
    let on_kill = pos(tr, "on_replica_lost:0");
    assert!(rep < k && k < on_kill, "{tr:#?}");
    let log = log.lock().unwrap();
    // converge: the deadline kill's failures ride on its `on_replica_lost`.
    let ok = log.iter().find(|s| s.starts_with("on_lost:0:false")).unwrap();
    assert!(!ok.contains(":false:0@"), "the loss carries its failures: {log:?}");
    assert_no_dup_or_loss(&out.driver);
}


// ---------------------------------------------------------------------------------------------
// Ctx contract

/// Resubmits a request that is not held failed, at the notice.
fn bad_resubmit() -> Box<dyn RecoveryPolicy> {
    Script::new("bad")
        .on_notice(|ctx, _, _, _| {
            let t = ctx.now();
            ctx.resubmit(&[RequestId("0/00000000".into())], t);
        })
        .boxed()
}

#[test]
fn ctx_resubmit_of_non_failed_request_is_an_error() {
    let f = Fx {
        reqs: busy_reqs(1, 0.0, 0.0),
        events: vec![ev(1, 1.0, spot_pool(), 1.0)],
        ..Fx::default()
    };
    let err = driver(f, bad_resubmit()).run().err().unwrap();
    assert!(err.contains("not held failed"), "{err}");
}

/// Drops the first request of a loss and holds the rest (they time out); never repairs.
fn holder() -> Box<dyn RecoveryPolicy> {
    // converge: kill-time failures ride on `on_replica_lost` (formerly `on_failed`).
    Script::new("holder")
        .on_lost(|ctx, lost| {
            assert!(lost.failures.iter().all(|f| f.reason == FailKind::WorkerKilled));
            if let Some(f) = lost.failures.first() {
                ctx.drop_requests(&[f.id.clone()]);
            }
        })
        .boxed()
}

#[test]
fn held_failed_requests_drop_and_t_abandon() {
    let f = Fx {
        reqs: busy_reqs(3, 0.0, 0.0),
        events: vec![ev(1, 0.0005, spot_pool(), 1.0)],
        notice: Some(Arc::new(LeadZero)),
        fleet: vec![active(Market::Spot)],
        t_abandon: 50.0,
        ..Fx::default()
    };
    let out = driver(f, holder()).run().unwrap();
    let st: Vec<Status> = out.driver.requests().iter().map(|r| r.status).collect();
    assert_eq!(st.iter().filter(|s| **s == Status::Dropped).count(), 1, "{st:?}");
    assert_eq!(st.iter().filter(|s| **s == Status::TimedOut).count(), 2, "{st:?}");
}

// ---------------------------------------------------------------------------------------------
// scripted single event: notice → kill → replacement, billing, no duplicate / lost requests

fn scripted(policy: Box<dyn RecoveryPolicy>, fleet: Vec<FleetEntry>) -> Driver {
    let f = Fx {
        fleet,
        reqs: busy_reqs(200, 0.0, 1.0),
        max_num_seqs: 8,
        events: vec![ev(11, 100.0, spot_pool(), 1.0)],
        t_end: 400.0,
        ..Fx::default()
    };
    driver(f, policy).run().unwrap().driver
}

fn kinds(d: &Driver, inst: u64) -> Vec<(f64, &'static str)> {
    d.instance_events()
        .iter()
        .filter(|e| e.instance == Some(InstanceId(inst)))
        .map(|e| (e.t, e.kind))
        .collect()
}

#[test]
fn scripted_event_drain() {
    let d = scripted(
        Box::new(drain()),
        vec![active(Market::Spot), active(Market::OnDemand)],
    );
    assert_eq!(kinds(&d, 0), vec![(100.0, "notice"), (220.0, "kill")]);
    // Replacement: launched at 220, ready at 220 + 5 + 3 + 5.
    assert_eq!(kinds(&d, 2), vec![(220.0, "launch"), (233.0, "ready_join")]);
    let r = d.instances().find(|i| i.id() == InstanceId(2)).unwrap();
    assert_eq!(r.cause_instance, Some(InstanceId(0)));
    assert_eq!(r.cause_event_id, Some(EventId(11)));
    assert_eq!(r.phys.slot.slot, 0);
    check_bills(&d);
    assert_no_dup_or_loss(&d);
}

#[test]
fn scripted_event_replay() {
    let d = scripted(
        Box::new(replay()),
        vec![active(Market::Spot), active(Market::OnDemand)],
    );
    assert_eq!(
        kinds(&d, 0),
        vec![(100.0, "notice"), (100.0, "kill_workers"), (220.0, "kill")]
    );
    assert_eq!(kinds(&d, 2), vec![(220.0, "launch"), (233.0, "ready_join")]);
    // Every request that was on instance 0 at the notice was replayed at 100.
    assert!(d
        .requests()
        .iter()
        .any(|r| r.recovery.iter().any(|m| m.kind == "failed" && m.t == 100.0)));
    check_bills(&d);
    assert_no_dup_or_loss(&d);
}

#[test]
fn scripted_event_overprovision_fallback() {
    let d = scripted(
        Box::new(opf()),
        vec![
            active(Market::Spot),
            active(Market::OnDemand),
            standby(Market::OnDemand),
        ],
    );
    assert_eq!(kinds(&d, 0), vec![(100.0, "notice"), (220.0, "kill")]);
    // Standby 2 promoted at the notice, serving after the promotion latency (30 s).
    assert_eq!(kinds(&d, 2), vec![(100.0, "promote"), (130.0, "ready_join")]);
    let sb = d.instances().find(|i| i.id() == InstanceId(2)).unwrap();
    assert_eq!(sb.promoted_s, Some(130.0));
    // At the kill, a spot standby replaces the promoted one: boot, load, init → standby.
    assert_eq!(kinds(&d, 3), vec![(220.0, "launch"), (233.0, "ready_join")]);
    let r = d.instances().find(|i| i.id() == InstanceId(3)).unwrap();
    assert!(r.standby && r.state == LifecycleState::Standby);
    check_bills(&d);
    assert_no_dup_or_loss(&d);
}

/// Smoke-test fix B: with no possible provider kill in the refund tail (no pending kill, no
/// environment event before t_end + H) the run stops at t_end; bills are identical to the
/// full-tail run. A notice whose kill lands in the tail keeps the tail.
#[test]
fn idle_refund_tail_is_skipped_with_identical_bills() {
    let run = |events: Vec<PoolEvent>, skip: bool| {
        let f = Fx {
            fleet: vec![active(Market::Spot), active(Market::OnDemand)],
            reqs: busy_reqs(200, 0.0, 1.0),
            max_num_seqs: 8,
            events,
            t_end: 400.0,
            ..Fx::default()
        };
        let mut d = driver(f, Box::new(drain()));
        d.skip_idle_tail = skip;
        let out = d.run().unwrap();
        let a = out.driver.artifacts(false);
        let bills: Vec<serde_json::Value> = a.instances.iter().map(|i| i["bill"].clone()).collect();
        (out.sim_end, a.summary["bill"].clone(), bills)
    };
    // Event at 100 (kill at 220, replacement young and alive at t_end): nothing in the tail.
    let ev1 = || vec![ev(11, 100.0, spot_pool(), 1.0)];
    let (end_skip, b_skip, i_skip) = run(ev1(), true);
    let (end_full, b_full, i_full) = run(ev1(), false);
    assert_eq!(b_skip, b_full);
    assert_eq!(i_skip, i_full);
    assert!(end_skip < end_full && end_full >= 400.0 + 3600.0, "{end_skip} {end_full}");
    // A second notice at 350 on the young replacement: its kill at 470 resolves a refund in
    // the tail, so the tail is kept (and the bills still agree).
    let ev2 = || vec![ev(11, 100.0, spot_pool(), 1.0), ev(12, 350.0, spot_pool(), 1.0)];
    let (end_skip, b_skip, i_skip) = run(ev2(), true);
    let (_, b_full, i_full) = run(ev2(), false);
    assert!(end_skip >= 470.0, "{end_skip}");
    assert_eq!(b_skip, b_full);
    assert_eq!(i_skip, i_full);
    assert!(b_skip["refunded"].as_f64().unwrap() > 0.0, "{b_skip}");
}

/// Smoke-test fix A: Drain and Replay replace a killed standby with a standby (like-for-like),
/// not an active instance.
#[test]
fn drain_and_replay_replace_standby_with_standby() {
    for policy in [Box::new(drain()) as Box<dyn RecoveryPolicy>, Box::new(replay())] {
        let d = scripted(policy, vec![active(Market::Spot), active(Market::OnDemand), standby(Market::Spot)]);
        let k2 = kinds(&d, 2);
        assert!(k2.contains(&(100.0, "notice")) && k2.contains(&(220.0, "kill")), "{k2:?}");
        let new: Vec<_> = d.instances().filter(|i| i.id().0 >= 3).collect();
        assert_eq!(new.len(), 2);
        let sb: Vec<_> = new.iter().filter(|i| i.standby).collect();
        assert_eq!(sb.len(), 1, "one replacement standby");
        assert_eq!(sb[0].state, LifecycleState::Standby);
        assert_eq!(sb[0].cause_instance, Some(InstanceId(2)));
        let act = new.iter().find(|i| !i.standby).unwrap();
        assert_eq!(act.cause_instance, Some(InstanceId(0)));
        assert_no_dup_or_loss(&d);
    }
}

/// A standby noticed during promotion never joins, and the policy sees the fence immediately.
#[test]
fn notice_during_promotion_voids_promote_done() {
    // At the notice of the promoting standby 2, the execution it was promoted into is no
    // longer installed-and-joining under that generation: the policy sees the fence at once.
    struct CheckReplicaOnNotice(OverprovisionFallback, Arc<Mutex<u32>>);

    impl RecoveryPolicy for CheckReplicaOnNotice {
        fn name(&self) -> &'static str {
            self.0.name()
        }
        fn set_role_targets(&mut self, targets: &BTreeMap<Role, u32>) {
            self.0.set_role_targets(targets);
        }
        fn on_member_notice(&mut self, ctx: &mut dyn Ctx, execution: Option<ExecutionKey>, inst: InstanceId, deadline: Time) {
            if inst == InstanceId(2) {
                *self.1.lock().unwrap() += 1;
                // converge: the promotion is fenced by a StartupNotice retirement; the noticed
                // member's execution is not a live, joining one any more.
                if let Some(key) = execution {
                    let v = ctx.replica(key.replica).unwrap();
                    assert!(
                        v.key != key || v.state != spotlab_core::ReplicaState::Reconfiguring,
                        "{v:?}"
                    );
                }
            }
            self.0.on_member_notice(ctx, execution, inst, deadline);
        }
        fn on_replica_lost(&mut self, ctx: &mut dyn Ctx, lost: &ReplicaLost) {
            self.0.on_replica_lost(ctx, lost);
        }
        fn on_request_failed(&mut self, ctx: &mut dyn Ctx, failed: &[FailedInfo]) {
            self.0.on_request_failed(ctx, failed);
        }
        fn on_replica_ready(&mut self, ctx: &mut dyn Ctx, e: Option<ExecutionKey>, s: Option<InstanceId>) {
            self.0.on_replica_ready(ctx, e, s);
        }
        fn on_replica_drained(&mut self, ctx: &mut dyn Ctx, e: ExecutionKey) {
            self.0.on_replica_drained(ctx, e);
        }
        fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
            self.0.on_timer(ctx, tag);
        }
        fn on_action(&mut self, ctx: &mut dyn Ctx, id: ActionId, o: &ActionOutcome) {
            self.0.on_action(ctx, id, o);
        }
    }

    let f = Fx {
        fleet: vec![active(Market::Spot), active(Market::OnDemand), standby(Market::OnDemand)],
        reqs: busy_reqs(200, 0.0, 1.0),
        max_num_seqs: 8,
        // 11 notices 0 → standby 2 promoted (PromoteDone due at 130); 12 notices 1 and 2 at 110.
        events: vec![ev(11, 100.0, spot_pool(), 1.0), ev(12, 110.0, od_pool(), 1.0)],
        t_end: 400.0,
        ..Fx::default()
    };
    let seen: Arc<Mutex<u32>> = Arc::default();
    let policy = CheckReplicaOnNotice(opf(), seen.clone());
    let d = driver(f, Box::new(policy)).run().unwrap().driver;
    assert!(*seen.lock().unwrap() >= 1, "the policy was told of standby 2's notice");
    let k = kinds(&d, 2);
    assert!(k.contains(&(100.0, "promote")) && k.contains(&(110.0, "notice")), "{k:?}");
    assert!(d.trace.iter().any(|s| s == "on_notice:2"));
    assert!(!k.iter().any(|(_, e)| *e == "ready_join"), "{k:?}");
    let sb = d.instances().find(|i| i.id() == InstanceId(2)).unwrap();
    assert_eq!(sb.promoted_s, None);
    assert!(!sb.phys.timeline.transitions.iter().any(|(_, s)| *s == LifecycleState::Serving));
    assert_no_dup_or_loss(&d);
}

/// OverprovisionFallback falls back to on-demand when spot is unavailable.
#[test]
fn overprovision_fallback_on_demand_when_spot_unavailable() {
    let f = Fx {
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        reqs: busy_reqs(50, 0.0, 1.0),
        events: vec![PoolEvent {
            unavailable_s: Some(1000.0),
            ..ev(3, 10.0, spot_pool(), 1.0)
        }],
        ..Fx::default()
    };
    let mut d = driver(f, Box::new(opf()));
    d.avail = Box::new(Windowed::new(WindowedSpec { nominal_lead_s: 120.0, window_start: spotlab_core::env::WindowStart::Kill, fallback: Default::default(), spot: Default::default(), on_demand: Default::default(), respect_cap: true, params: None, od_in_spot_window: None }, 42, (0.0, f64::INFINITY)).unwrap());
    let d = d.run().unwrap().driver;
    let r = d.instances().find(|i| i.id() == InstanceId(2)).unwrap();
    assert_eq!(r.phys.market, Market::OnDemand);
    assert!(d.instance_events().iter().any(|e| e.kind == "launch_unavailable"));
    assert_no_dup_or_loss(&d);
}

fn check_bills(d: &Driver) {
    let a = d.artifacts(true);
    // Warm instance 0 killed at 220 (age > 1 h): no refund; billed serving [0,100), noticed
    // [100,220) at the spot price 3.6 · 0.4 / 3600 $/s.
    let price = 3.6 * 0.4 / 3600.0;
    let b0 = &a.instances[0]["bill"];
    assert_eq!(a.instances[0]["end_kind"], "provider_kill");
    assert!((b0["refunded"].as_f64().unwrap()).abs() < 1e-12);
    assert!((b0["noticed"].as_f64().unwrap() - 120.0 * price).abs() < 1e-9, "{b0}");
    let total: f64 = a.instances.iter().map(|i| i["bill"]["total"].as_f64().unwrap()).sum();
    assert!((a.summary["bill"]["total"].as_f64().unwrap() - total).abs() < 1e-9);
    let daily: f64 = a.summary["daily"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d["cost"].as_f64().unwrap())
        .sum();
    assert!((daily - total).abs() < 1e-9);
    assert_eq!(a.summary["per_pool"][spot_pool().to_string()]["provider_losses"], 1);
    assert_eq!(a.summary["per_pool"][spot_pool().to_string()]["pool_events"], 1);
}

// ---------------------------------------------------------------------------------------------
// determinism

#[test]
fn determinism_same_inputs_same_artifacts() {
    let run = || {
        let d = scripted(
            Box::new(replay()),
            vec![active(Market::Spot), active(Market::OnDemand)],
        );
        let a = d.artifacts(true);
        (
            a.summary.to_string(),
            serde_json::to_string(&a.instances).unwrap(),
            serde_json::to_string(&a.instance_events).unwrap(),
            serde_json::to_string(&a.requests).unwrap(),
        )
    };
    assert_eq!(run(), run());
}

// ---------------------------------------------------------------------------------------------
// closed loop (spotlab_core::workload::sources::SessionFormSource)

fn session_file(dir: &std::path::Path) -> std::path::PathBuf {
    let mut text = String::new();
    for s in 0..2 {
        let mut reqs = Vec::new();
        for k in 0..3u32 {
            let preds = if k == 0 {
                "[]".to_string()
            } else {
                format!("[{{\"id\":\"s{s}:{}\",\"gap_s\":0.5}}]", k - 1)
            };
            reqs.push(format!(
                "{{\"id\":\"s{s}:{k}\",\"thread\":\"main\",\"group\":null,\"model\":\"m\",\"streaming\":true,\
                 \"input_tokens\":{},\"output_tokens\":300,\"leaf_block\":{k},\"ext_leaf_block\":null,\
                 \"rec_arrival_s\":{},\"rec_service_s\":1.0,\"rec_ttft_s\":null,\"preds\":{preds},\"anchor\":null}}",
                64 * (k + 1),
                2.0 * f64::from(k)
            ));
        }
        text += &format!(
            "{{\"session\":\"s{s}\",\"hash_ns_key\":\"s{s}\",\"rec_start_offset_s\":{},\
             \"block_parents\":[-1,0,1],\"block_ids\":[0,1,2],\"requests\":[{}]}}\n",
            0.5 * f64::from(s),
            reqs.join(",")
        );
    }
    let p = dir.join("s.jsonl");
    std::fs::write(&p, text).unwrap();
    std::fs::write(
        dir.join("s.meta.json"),
        r#"{"schema":"workload.session.v2","source":"t","block_size":64,"hash_scope":"session",
            "max_context":8192,"context_policy":"none"}"#,
    )
    .unwrap();
    p
}

#[test]
fn sessions_release_after_completions_and_count_units() {
    use spotlab_core::workload::sources::{
        SessionComposition, SessionFile, SessionFormSource, Window,
    };
    let dir = std::env::temp_dir().join(format!("spotlab-drv-sess-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = Arc::new(SessionFile::open(&session_file(&dir)).unwrap());
    let src = SessionFormSource::new(
        file,
        SessionComposition::Replay,
        42,
        Window::new(0.0, 1000.0),
    )
    .unwrap();
    let mut d = driver(
        Fx {
            events: vec![ev(1, 0.3, spot_pool(), 1.0)],
            notice: Some(Arc::new(LeadZero)),
            fleet: vec![active(Market::Spot), active(Market::OnDemand)],
            ..Fx::default()
        },
        Box::new(drain()),
    );
    d.workload = Workload::Sessions(Box::new(src));
    let d = d.run().unwrap().driver;
    assert_eq!(d.requests().len(), 6);
    assert_no_dup_or_loss(&d);
    // Each turn is released after its predecessor's completion + gap.
    for r in d.requests() {
        let (s, k) = r.id.0.rsplit_once(':').unwrap();
        let k: u32 = k.parse().unwrap();
        if k > 0 {
            let prev = d
                .requests()
                .iter()
                .find(|q| q.id.0 == format!("{s}:{}", k - 1))
                .unwrap();
            assert!(r.release_t >= prev.completion_t.unwrap() + 0.5 - 1e-9, "{}", r.id);
        }
    }
    let a = d.artifacts_with(true, true);
    assert_eq!(a.summary["n_counted"], 2);
    assert_eq!(a.summary["turns_counted"], 6);
    assert_eq!(a.summary["slo"]["loose"]["n_slo"], 2);
    assert_eq!(a.sessions.len(), 2);
    assert_eq!(a.sessions[0]["status"], "completed");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Regression (fixed_concurrency): with a zero abandonment deadline every session times out
/// at its own release, and its slot refilled at the same instant forever (the clock never
/// advanced, so neither the horizon nor the tail cap fired). Config validation rejects
/// t_abandon_s = 0; behind it, the source's churn guard must fail the run explicitly.
#[test]
fn fixed_concurrency_same_instant_refill_churn_fails_the_run() {
    use spotlab_core::workload::sources::{
        SessionComposition, SessionFile, SessionFormSource, Window, CHURN_REFILLS_PER_SLOT,
    };
    let dir = std::env::temp_dir().join(format!("spotlab-drv-fcchurn-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = Arc::new(SessionFile::open(&session_file(&dir)).unwrap());
    let n = 2;
    let src = SessionFormSource::new(
        file,
        SessionComposition::FixedConcurrency {
            n,
            horizon_s: Some(500.0),
        },
        42,
        Window::new(0.0, 1000.0),
    )
    .unwrap();
    let mut d = driver(
        Fx {
            t_abandon: 0.0,
            ..Fx::default()
        },
        Box::new(drain()),
    );
    d.workload = Workload::Sessions(Box::new(src));
    let e = match d.run() {
        Ok(_) => panic!("a same-instant refill loop must fail the run"),
        Err(e) => e,
    };
    assert!(
        e.contains("fixed_concurrency")
            && e.contains(&format!("{}", CHURN_REFILLS_PER_SLOT * u64::from(n))),
        "{e}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------------------------
// spotlab_core::env through the driver: trace replay, realized hazard, CRN

use spotlab_core::env::{
    RegimeChainMode, RegimeCompound, RegimeCompoundSpec, Rho, SeverityByRegime, SeverityDist,
    Shape, TraceFile, TraceReplay,
};

/// `(t, event_id, pool, severity)` of every pool event the driver processed.
fn pool_events_seen(d: &Driver) -> Vec<(f64, u64, String, String)> {
    d.instance_events()
        .iter()
        .filter(|e| e.kind == "pool_event")
        .map(|e| {
            (
                e.t,
                e.event_id.unwrap().0,
                e.details["pool"].as_str().unwrap().to_string(),
                e.details["severity"].to_string(),
            )
        })
        .collect()
}

/// A replayed trace reaches the driver exactly: every file event (pool mapped) at its time, in
/// order, and with R1 `count 1` events spaced beyond the recovery time each kills exactly one.
#[test]
fn trace_replay_through_driver_reproduces_file_events() {
    let mut jsonl = String::new();
    for n in 0..12u64 {
        let t = 50.0 + 300.0 * n as f64 + 0.25 * n as f64;
        jsonl += &format!(
            "{{\"event_id\":{n},\"t_s\":{t},\"pool\":\"src.gpu|zz|spot\",\
             \"severity\":{{\"kind\":\"count\",\"value\":1}},\"unavailable_s\":null,\"shock_id\":null}}\n"
        );
    }
    let meta = r#"{"schema":"env.pool_events.v2","time_shift_s":120.0,
        "conversion":{"semantics":"R1","binning":"indep","m_target":4},
        "pool_map":{"skypilot:src.gpu|zz":"src.gpu|zz|spot"},"duration_s":4000.0,
        "realized_hazard_per_instance_day":3.0}"#;
    let tf = TraceFile::from_strs(&jsonl, meta).unwrap();
    let file_events = tf.events.clone();
    // Mapped via the meta's source key.
    let map = [("skypilot:src.gpu|zz".to_string(), spot_pool())]
        .into_iter()
        .collect();
    let tr = TraceReplay::new(vec![(tf, map)]).unwrap();
    assert_eq!(
        spotlab_core::EnvironmentProcess::declared_hazard_per_instance_day(&tr, &spot_pool()),
        Some(3.0)
    );
    let fx = Fx {
        fleet: vec![active(Market::Spot); 4],
        reqs: busy_reqs(300, 0.0, 10.0),
        t_end: 4000.0,
        env: Some(Box::new(tr)),
        ..Fx::default()
    };
    let d = driver(fx, Box::new(drain())).run().unwrap().driver;
    let seen = pool_events_seen(&d);
    let want: Vec<_> = file_events
        .iter()
        .map(|e| {
            (
                e.t,
                e.id.0,
                spot_pool().to_string(),
                serde_json::to_value(&e.severity).unwrap().to_string(),
            )
        })
        .collect();
    assert_eq!(seen, want);
    // One notice per event, caused by it, then a kill 120 s later.
    let notices: Vec<_> = d
        .instance_events()
        .iter()
        .filter(|e| e.kind == "notice")
        .map(|e| (e.t, e.event_id.unwrap().0))
        .collect();
    assert_eq!(notices, want.iter().map(|w| (w.0, w.1)).collect::<Vec<_>>());
    let kills = d.instance_events().iter().filter(|e| e.kind == "kill").count();
    assert_eq!(kills, want.len());
    assert_no_dup_or_loss(&d);
    let a = d.artifacts(true);
    let pp = &a.summary["per_pool"][spot_pool().to_string()];
    assert_eq!(pp["pool_events"], 12);
    assert_eq!(pp["provider_losses"], 12);
}

fn test_shape() -> Shape {
    let sev = SeverityDist {
        mean: 0.05,
        conc: 2.0,
    };
    Shape {
        pi_t: 0.1,
        kappa: 4.0,
        tau_t_s: 3600.0,
        severity: SeverityByRegime { c: sev, t: sev },
        unavailable: None,
    }
}

fn regime(h: f64, seed: u64) -> RegimeCompound {
    RegimeCompound::new(
        RegimeCompoundSpec {
            shape: test_shape(),
            pool_universe: vec![od_pool(), spot_pool()],
            h_per_instance_day: h,
            h_by_pool: Default::default(),
            regime_chain: RegimeChainMode::Independent,
            rho: Rho::default(),
            market_h_per_instance_day: None,
            shock_severity_shared: false,
        },
        seed,
    )
    .unwrap()
}

/// The regime process's realized hazard on the driver's (replaced, standby-free) fleet matches
/// its declared fully-exposed hazard: ~1200 pool events, ~480 losses over 30 days.
#[test]
fn regime_realized_hazard_on_driver_fleet_matches_declared() {
    let h = 2.0;
    let env = regime(h, 42);
    let declared =
        spotlab_core::EnvironmentProcess::declared_hazard_per_instance_day(&env, &spot_pool())
            .unwrap();
    assert!((declared - h).abs() < 1e-9);
    let days = 30.0;
    let fx = Fx {
        fleet: vec![active(Market::Spot); 8],
        t_end: days * 86400.0,
        env: Some(Box::new(env)),
        ..Fx::default()
    };
    let mut d = driver(fx, Box::new(drain()));
    d.p.trace = false;
    let d = d.run().unwrap().driver;
    let a = d.artifacts(false);
    let pp = &a.summary["per_pool"][spot_pool().to_string()];
    let losses = pp["provider_losses"].as_u64().unwrap() as f64;
    let exposure = pp["exposure_instance_days"].as_f64().unwrap();
    let realized = losses / exposure;
    // Exposure is ~8 instance-days per day less the replacement gaps (133 s per loss).
    assert!(
        exposure > 0.99 * 8.0 * days && exposure <= 8.0 * days + 1e-9,
        "{exposure}"
    );
    assert!(losses > 300.0, "{losses}");
    assert!(
        (realized / declared - 1.0).abs() < 0.10,
        "realized {realized} vs declared {declared} ({losses} losses, {exposure} inst-days)"
    );
    // Every loss is attributed to a spot-pool event.
    assert!(d
        .instances()
        .filter(|i| i.end.is_some_and(|e| e.1 == EndKind::ProviderKill))
        .all(|i| i.cause_event_id.is_some()));
}

type DrawLog = Arc<Mutex<Vec<(u64, String, u32, bool)>>>;

/// Records every exposed slot's outcome per event (CRN check).
struct RecordingVictim {
    inner: FractionVictim,
    log: DrawLog,
}

impl spotlab_core::VictimModel for RecordingVictim {
    fn select(&mut self, ev: &PoolEvent, exposed: &[InstanceSlot], seed: u64) -> Vec<InstanceId> {
        let hit = self.inner.select(ev, exposed, seed);
        let mut log = self.log.lock().unwrap();
        for s in exposed {
            log.push((
                ev.id.0,
                s.key_ns.to_string(),
                s.slot,
                hit.contains(&s.instance),
            ));
        }
        hit
    }
    fn crn_keys(&self) -> &'static str {
        spotlab_core::VictimModel::crn_keys(&self.inner)
    }
}

/// CRN: two candidates (3 spot + 1 on-demand with Drain; 5 spot + a spot standby with Replay)
/// under the same environment configuration and seed see identical pool events, and every
/// (event, key_ns, slot) exposed in both gets the same victim outcome.
#[test]
fn crn_same_env_same_pool_events_and_victim_draws_on_shared_slots() {
    let run = |fleet: Vec<FleetEntry>, policy: Box<dyn RecoveryPolicy>| {
        let log: DrawLog = Arc::default();
        let fx = Fx {
            fleet,
            reqs: busy_reqs(200, 0.0, 30.0),
            t_end: 3.0 * 86400.0,
            env: Some(Box::new(regime(20.0, 42))),
            victim: Some(Box::new(RecordingVictim {
                inner: FractionVictim,
                log: log.clone(),
            })),
            ..Fx::default()
        };
        let mut d = driver(fx, policy);
        d.p.trace = false;
        let d = d.run().unwrap().driver;
        assert_no_dup_or_loss(&d);
        let draws: std::collections::BTreeMap<(u64, String, u32), bool> = log
            .lock()
            .unwrap()
            .iter()
            .map(|(e, ns, s, h)| ((*e, ns.clone(), *s), *h))
            .collect();
        (pool_events_seen(&d), draws)
    };
    let (ev_a, dr_a) = run(
        vec![
            active(Market::Spot),
            active(Market::Spot),
            active(Market::Spot),
            active(Market::OnDemand),
        ],
        Box::new(drain()),
    );
    let (ev_b, dr_b) = run(
        vec![active(Market::Spot); 5]
            .into_iter()
            .chain([standby(Market::Spot)])
            .collect(),
        Box::new(replay()),
    );
    assert!(ev_a.len() > 100, "{}", ev_a.len());
    assert_eq!(ev_a, ev_b);
    let shared: Vec<_> = dr_a.keys().filter(|k| dr_b.contains_key(*k)).collect();
    let hits = shared.iter().filter(|k| dr_a[**k]).count();
    assert!(
        shared.len() > 200 && hits > 10,
        "{} shared, {hits} hits",
        shared.len()
    );
    for k in shared {
        assert_eq!(dr_a[k], dr_b[k], "draw differs at {k:?}");
    }
}

// ---------------------------------------------------------------------------------------------
// driver v2: replace_at, causes, weight-load flows, committed tokens, cancellation, pending

/// `replace_at = "notice"`: Drain and Replay launch the replacement at the notice (it serves
/// before the kill when boot + load + init < lead); a zero-lead loss is still replaced at its
/// kill, and no instance is replaced twice.
#[test]
fn replace_at_notice_launches_at_the_notice() {
    for policy in [
        Box::new(Drain::new(ReplaceAt::Notice)) as Box<dyn RecoveryPolicy>,
        Box::new(Replay::new(ReplaceAt::Notice)),
    ] {
        let d = scripted(policy, vec![active(Market::Spot), active(Market::OnDemand)]);
        assert_eq!(kinds(&d, 2), vec![(100.0, "launch"), (113.0, "ready_join")]);
        let r = d.instances().find(|i| i.id() == InstanceId(2)).unwrap();
        assert_eq!(r.cause_instance, Some(InstanceId(0)));
        assert_eq!(r.cause_event_id, Some(EventId(11)));
        // The noticed instance still holds slot 0 until its kill: the replacement takes slot 1.
        assert_eq!(r.phys.slot.slot, 1);
        assert_eq!(d.instances().count(), 3, "replaced once");
        assert_no_dup_or_loss(&d);
    }
    // Zero lead: no notice, replaced at the kill.
    let f = Fx {
        events: vec![ev(1, 10.0, spot_pool(), 1.0)],
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        notice: Some(Arc::new(LeadZero)),
        ..Fx::default()
    };
    let d = driver(f, Box::new(Drain::new(ReplaceAt::Notice))).run().unwrap().driver;
    assert_eq!(kinds(&d, 2), vec![(10.0, "launch"), (23.0, "ready_join")]);
    assert_eq!(d.instances().count(), 3);
}

/// Causes: launch / promote events carry the cause event id and instance; a launch retried by
/// a timer after `Unavailable` keeps the cause of the callback that set the timer.
#[test]
fn causes_on_launch_promote_and_retried_launch() {
    let d = scripted(
        Box::new(opf()),
        vec![active(Market::Spot), active(Market::OnDemand), standby(Market::OnDemand)],
    );
    let promote = d.instance_events().iter().find(|e| e.kind == "promote").unwrap();
    assert_eq!(promote.event_id, Some(EventId(11)));
    assert_eq!(promote.details["cause_instance"], 0);
    let sb = d.instances().find(|i| i.id() == InstanceId(2)).unwrap();
    assert_eq!(sb.promote_cause_instance, Some(InstanceId(0)));
    assert_eq!(sb.promote_cause_event_id, Some(EventId(11)));
    let launch = d.instance_events().iter().find(|e| e.kind == "launch").unwrap();
    assert_eq!(launch.event_id, Some(EventId(11)));
    assert_eq!(launch.details["cause_instance"], 0);
    let a = d.artifacts(false);
    assert_eq!(a.instances[2]["promote_cause_event_id"], 11);

    // Drain under a spot outage: the replacement is refused at the kill and retried later.
    let f = Fx {
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        events: vec![PoolEvent {
            unavailable_s: Some(300.0),
            ..ev(3, 10.0, spot_pool(), 1.0)
        }],
        ..Fx::default()
    };
    let mut d = driver(f, Box::new(drain()));
    d.avail = Box::new(Windowed::new(WindowedSpec { nominal_lead_s: 120.0, window_start: spotlab_core::env::WindowStart::Kill, fallback: Default::default(), spot: Default::default(), on_demand: Default::default(), respect_cap: true, params: None, od_in_spot_window: None }, 42, (0.0, f64::INFINITY)).unwrap());
    let d = d.run().unwrap().driver;
    let refused = d.instance_events().iter().find(|e| e.kind == "launch_unavailable").unwrap();
    assert_eq!(refused.event_id, Some(EventId(3)));
    let r = d.instances().find(|i| i.id() == InstanceId(2)).unwrap();
    assert!(r.launched_s > 130.0, "retried later: {}", r.launched_s);
    assert_eq!(r.cause_instance, Some(InstanceId(0)));
    assert_eq!(r.cause_event_id, Some(EventId(3)));
}

/// Flow fixture: weight load of 10 GB, IP sub-cap 10 GB/s, source 5 GB/s, deser 1 s.
fn flow_fx(fleet: Vec<FleetEntry>, events: Vec<PoolEvent>) -> Fx {
    Fx {
        fleet,
        events,
        notice: Some(Arc::new(LeadZero)),
        load: WeightLoad::Flow {
            bytes: 10_000_000_000,
            fetches: 1,
            cap_bytes_per_s: None,
            deser_s: 1.0,
        },
        net: Some((100e9, 10e9, 5e9)),
        ..Fx::default()
    }
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-6
}

/// A replacement's weights come in one `wl:` flow from the weight source to its GPU: boot 5 s,
/// fetch 10 GB at the source's 5 GB/s (2 s), deserialize 1 s, init 5 s.
#[test]
fn weight_load_is_one_flow_then_deserialization() {
    let f = flow_fx(
        vec![active(Market::Spot), active(Market::OnDemand)],
        vec![ev(1, 10.0, spot_pool(), 1.0)],
    );
    let d = driver(f, Box::new(drain())).run().unwrap().driver;
    let fl = d.flows();
    assert_eq!(fl.len(), 1);
    assert_eq!(fl[0].class, "wl");
    assert_eq!(fl[0].instance, InstanceId(2));
    assert!(close(fl[0].start, 15.0) && close(fl[0].end.unwrap(), 17.0), "{fl:?}");
    assert!(!fl[0].cancelled);
    let r = d.instances().find(|i| i.id() == InstanceId(2)).unwrap();
    assert!(close(r.ready_s.unwrap(), 23.0), "{:?}", r.ready_s);
    let rows = d.artifacts(false).flows;
    assert_eq!(rows[0]["class"], "wl");
    assert_eq!(rows[0]["bytes"], 10_000_000_000u64);
    // A per-flow cap below the source binds: 10 GB at 1 GB/s.
    let mut f = flow_fx(
        vec![active(Market::Spot), active(Market::OnDemand)],
        vec![ev(1, 10.0, spot_pool(), 1.0)],
    );
    f.load = WeightLoad::Flow {
        bytes: 10_000_000_000,
        fetches: 1,
        cap_bytes_per_s: Some(1e9),
        deser_s: 1.0,
    };
    let d = driver(f, Box::new(drain())).run().unwrap().driver;
    assert!(close(d.flows()[0].end.unwrap(), 25.0), "{:?}", d.flows());
}

/// Streaming with k replicas per instance: k `wl:` flows of the full bytes (one per replica
/// process), sharing the 5 GB/s source (2 x 10 GB: 4 s); deserialization starts only once
/// both have arrived: ready = 15 + 4 + 1 + 5.
#[test]
fn weight_load_with_k_fetches_waits_for_all() {
    let mut f = flow_fx(
        vec![active(Market::Spot), active(Market::OnDemand)],
        vec![ev(1, 10.0, spot_pool(), 1.0)],
    );
    f.load = WeightLoad::Flow {
        bytes: 10_000_000_000,
        fetches: 2,
        cap_bytes_per_s: None,
        deser_s: 1.0,
    };
    let d = driver(f, Box::new(drain())).run().unwrap().driver;
    let fl = d.flows();
    assert_eq!(fl.len(), 2, "{fl:?}");
    for x in fl {
        assert_eq!(x.instance, InstanceId(2));
        assert!(close(x.start, 15.0) && close(x.end.unwrap(), 19.0), "{fl:?}");
    }
    let r = d.instances().find(|i| i.id() == InstanceId(2)).unwrap();
    assert!(close(r.ready_s.unwrap(), 25.0), "{:?}", r.ready_s);
}

/// Concurrent replacements contend on the shared weight-source edge: two loads at once each
/// get half of 5 GB/s (4 s instead of 2 s).
#[test]
fn concurrent_weight_loads_share_the_source() {
    let f = flow_fx(
        vec![active(Market::Spot), active(Market::Spot), active(Market::OnDemand)],
        vec![ev(1, 10.0, spot_pool(), 1.0)],
    );
    let d = driver(f, Box::new(drain())).run().unwrap().driver;
    let fl = d.flows();
    assert_eq!(fl.len(), 2);
    for x in fl {
        assert!(close(x.start, 15.0) && close(x.end.unwrap(), 19.0), "{fl:?}");
    }
    // SPOTLAB: patch 7. Each took 4 s against 2 s alone: slowdown 2, no deadline.
    let a = d.artifacts(false);
    for row in &a.flows {
        assert!(close(row["slowdown"].as_f64().unwrap(), 2.0), "{row}");
        assert!(row["deadline_t"].is_null() && row["deadline_met"].is_null());
        assert!(row["slack_at_completion"].is_null());
    }
    let wl = &a.summary["flows_by_class"]["wl"];
    assert_eq!(wl["completed"], 2);
    assert!(close(wl["mean_slowdown"].as_f64().unwrap(), 2.0), "{wl}");
    assert_eq!(a.summary["flows_by_class"]["handoff"]["completed"], 0);
    // The IP sub-cap of the node NIC binds when the source does not: 10 GB at 10 GB/s.
    let mut f = flow_fx(
        vec![active(Market::Spot), active(Market::OnDemand)],
        vec![ev(1, 10.0, spot_pool(), 1.0)],
    );
    f.net = Some((100e9, 10e9, 1e12));
    let d = driver(f, Box::new(drain())).run().unwrap().driver;
    assert!(close(d.flows()[0].end.unwrap(), 16.0), "{:?}", d.flows());
}

/// `aggregate_gbps = "inf"` (S3-like): no shared store bottleneck, so two concurrent loads each
/// run at their per-client cap (5 GB/s: 2 s), not half of a shared edge.
#[test]
fn infinite_aggregate_source_does_not_couple_loads() {
    let mut f = flow_fx(
        vec![active(Market::Spot), active(Market::Spot), active(Market::OnDemand)],
        vec![ev(1, 10.0, spot_pool(), 1.0)],
    );
    f.net = Some((100e9, 100e9, f64::INFINITY));
    f.load = WeightLoad::Flow {
        bytes: 10_000_000_000,
        fetches: 1,
        cap_bytes_per_s: Some(5e9),
        deser_s: 1.0,
    };
    let d = driver(f, Box::new(drain())).run().unwrap().driver;
    let fl = d.flows();
    assert_eq!(fl.len(), 2);
    for x in fl {
        assert!(close(x.start, 15.0) && close(x.end.unwrap(), 17.0), "{fl:?}");
    }
}

/// A notice during the weight load cancels its flow; the instance never serves.
#[test]
fn notice_during_weight_load_cancels_the_flow() {
    let mut f = flow_fx(
        vec![active(Market::Spot), active(Market::OnDemand)],
        vec![ev(1, 10.0, spot_pool(), 1.0), ev(2, 16.0, spot_pool(), 1.0)],
    );
    f.notice = Some(Arc::new(LeadFirstZero(Mutex::new(true))));
    let d = driver(f, Box::new(drain())).run().unwrap().driver;
    let x = &d.flows()[0];
    assert_eq!(x.instance, InstanceId(2));
    assert!(x.cancelled && close(x.end.unwrap(), 16.0), "{x:?}");
    let r = d.instances().find(|i| i.id() == InstanceId(2)).unwrap();
    assert!(r.ready_s.is_none());
    assert!(d.trace.iter().any(|s| s.starts_with("flow_cancel:wl:2:")));
    // The cancelled load identifies the worker even after it has retired.
    let g = d.engine.memory().lock().unwrap();
    assert_eq!(g.worker_deadline(x.worker.unwrap() as usize), Some(136.0));
}

/// Review finding 8: transfer is part of bill.total (and so of J); a completed weight load
/// bills all its bytes and a cancelled one the bytes it moved, at the same-zone price (the
/// cross-zone price is set too, and differs, so a misclassified path would show).
#[test]
fn transfer_cost_in_bill_total_and_cancelled_flows_bill_moved_bytes() {
    use spotlab_core::provider::BYTES_PER_GB;
    let price = |d: &mut Driver| {
        d.provider.transfer.same_zone_per_gb = 0.02;
        d.provider.transfer.cross_zone_per_gb_each_way = 0.5;
    };
    let total_without_transfer = |b: &serde_json::Value| {
        ["serving", "idle", "standby", "startup", "noticed"].iter().map(|k| b[*k].as_f64().unwrap()).sum::<f64>()
            - b["refunded"].as_f64().unwrap()
    };
    // Completed: 10 GB.
    let f = flow_fx(vec![active(Market::Spot), active(Market::OnDemand)], vec![ev(1, 10.0, spot_pool(), 1.0)]);
    let mut d = driver(f, Box::new(drain()));
    price(&mut d);
    let d = d.run().unwrap().driver;
    let s = d.artifacts(false).summary;
    let want = 10e9 / BYTES_PER_GB * 0.02;
    let b = &s["bill"];
    assert!(close(b["transfer"].as_f64().unwrap(), want), "{b}");
    assert!(close(s["transfer_cost"].as_f64().unwrap(), want));
    assert!(close(b["total"].as_f64().unwrap(), total_without_transfer(b) + want), "{b}");
    let daily: f64 = s["daily"].as_array().unwrap().iter().map(|x| x["cost"].as_f64().unwrap()).sum();
    assert!(close(daily, b["total"].as_f64().unwrap()), "{daily} vs {b}");
    // Cancelled at 16 after 1 s at 5 GB/s: 5 GB moved and billed.
    let mut f = flow_fx(
        vec![active(Market::Spot), active(Market::OnDemand)],
        vec![ev(1, 10.0, spot_pool(), 1.0), ev(2, 16.0, spot_pool(), 1.0)],
    );
    f.notice = Some(Arc::new(LeadFirstZero(Mutex::new(true))));
    let mut d = driver(f, Box::new(drain()));
    price(&mut d);
    let d = d.run().unwrap().driver;
    let x = &d.flows()[0];
    assert!(x.cancelled && x.moved == Some(5_000_000_000), "{x:?}");
    let a = d.artifacts(false);
    assert_eq!(a.flows[0]["bytes_moved"], 5_000_000_000u64);
    let b = &a.summary["bill"];
    let moved_cost: f64 = d
        .flows()
        .iter()
        .map(|f| f.moved.unwrap_or(if f.end.is_some() { f.bytes } else { 0 }) as f64 / BYTES_PER_GB * 0.02)
        .sum();
    assert!(moved_cost > 5e9 / BYTES_PER_GB * 0.02 - 1e-9);
    assert!(close(b["transfer"].as_f64().unwrap(), moved_cost), "{b}");
    assert!(close(b["total"].as_f64().unwrap(), total_without_transfer(b) + moved_cost), "{b}");
}

/// Burstable NIC: the replacement's node NIC runs at the burst rate from launch for burst_s,
/// then at the baseline (a scheduled set_edge_capacity). Launch 10, burst to 16; the load
/// starts at 15: 10 GB/s for 1 s, then the rest (10 GB) at 1 GB/s, done at 26.
#[test]
fn burst_nic_drops_to_baseline_after_burst_s() {
    let mut f = flow_fx(
        vec![active(Market::Spot), active(Market::OnDemand)],
        vec![ev(1, 10.0, spot_pool(), 1.0)],
    );
    f.net = Some((1e9, 100e9, 100e9));
    f.load = WeightLoad::Flow {
        bytes: 20_000_000_000,
        fetches: 1,
        cap_bytes_per_s: None,
        deser_s: 0.0,
    };
    f.nic_burst = Some(NicBurst {
        burst_bytes_per_s: 10e9,
        baseline_bytes_per_s: 1e9,
        burst_s: 6.0,
    });
    let d = driver(f, Box::new(drain())).run().unwrap().driver;
    assert!(close(d.flows()[0].end.unwrap(), 26.0), "{:?}", d.flows());
    assert!(d.trace.iter().any(|s| s == "nic_cap:2"));
}

/// Ctx::flow_estimate_s maps an instance to its GPU and asks IL's memory graph.
#[test]
fn ctx_flow_estimate_uses_the_memory_graph() {
    let f = flow_fx(vec![active(Market::Spot)], Vec::new());
    let mut d = driver(f, Box::new(drain()));
    let ctx = ctx::DriverCtx::new(&mut d, None);
    let src = spotlab_core::Endpoint::External(WEIGHT_SOURCE.into());
    let est = Ctx::flow_estimate_s(
        &ctx,
        10_000_000_000,
        &src,
        &spotlab_core::Endpoint::Instance(InstanceId(0)),
    );
    assert!(close(est.unwrap(), 2.0), "{est:?}");
    let none = Ctx::flow_estimate_s(
        &ctx,
        1,
        &src,
        &spotlab_core::Endpoint::Instance(InstanceId(9)),
    );
    assert!(none.is_none());
}

/// Committed tokens (patch 11): a request killed mid-decode and resumed elsewhere has its max
/// gap measured across the kill, counts a stall (gap > g), and fails an SLO bounding the gap;
/// requests.jsonl and the max_gap histogram are filled.
#[test]
fn committed_tokens_give_max_gap_stalls_and_slo() {
    let f = Fx {
        reqs: busy_reqs(4, 0.0, 0.0),
        events: vec![ev(1, 1.0, spot_pool(), 1.0)],
        notice: Some(Arc::new(LeadZero)),
        fleet: vec![active(Market::Spot)],
        stall_g: 1.0,
        slo_g: 1.0,
        ..Fx::default()
    };
    let d = driver(f, Box::new(drain())).run().unwrap().driver;
    assert_no_dup_or_loss(&d);
    for r in d.requests() {
        // Down from the kill at 1 until the replacement serves at 14.
        assert!(r.max_gap > 12.0, "{} {}", r.id, r.max_gap);
        assert!(r.stall_count >= 1);
    }
    let a = d.artifacts(true);
    assert_eq!(a.summary["slo"]["loose"]["n_slo"], 0);
    let row = &a.requests[0];
    assert!(row["max_gap_s"].as_f64().unwrap() > 12.0);
    assert!(row["stall_count"].as_u64().unwrap() >= 1);
    let h: u64 = a.summary["hist"]["max_gap"]["counts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .sum();
    assert_eq!(h, 4);
    assert_eq!(a.summary["completed_units"], 4);
    assert_eq!(a.summary["delivered_tokens"], 4 * 2000);
    // Without a gap bound: SLO met, stall_count null.
    let f = Fx {
        reqs: busy_reqs(4, 0.0, 0.0),
        ..Fx::default()
    };
    let d = driver(f, Box::new(drain())).run().unwrap().driver;
    let a = d.artifacts(true);
    assert_eq!(a.summary["slo"]["loose"]["n_slo"], 4);
    assert!(a.requests[0]["stall_count"].is_null());
    assert!(a.requests[0]["max_gap_s"].as_f64().unwrap() < 1.0);
}

/// T_abandon inside IL (patch 10): requests still waiting for their first token are cancelled
/// where they wait, releasing their slots; nothing leaks and the rest complete.
#[test]
fn t_abandon_cancels_inside_il_without_leaks() {
    let f = Fx {
        reqs: vec![(0.0, 64, 3000), (0.0, 64, 50), (0.0, 64, 50)],
        max_num_seqs: 1,
        fleet: vec![active(Market::OnDemand)],
        t_abandon: 2.0,
        ..Fx::default()
    };
    let d = driver(f, Box::new(drain())).run().unwrap().driver;
    let st: Vec<Status> = d.requests().iter().map(|r| r.status).collect();
    assert_eq!(st, vec![Status::Completed, Status::TimedOut, Status::TimedOut]);
    for r in &d.requests()[1..] {
        assert_eq!(r.timed_out_t, Some(2.0));
        assert!(!r.cancel_pending);
        assert_eq!(r.committed, 0);
    }
    assert!(d.trace.iter().any(|s| s == "cancel:0/00000001"));
    assert_engine_empty(&d);
    assert_eq!(d.artifacts(true).summary["backlog"]["queued_at_t_end"], 0);
}

/// T_gap (patch 11 + 10): a request that got tokens, was replayed at the notice, and then
/// waits in a busy worker's queue longer than T_gap times out there and is cancelled.
#[test]
fn t_gap_times_out_a_stalled_request_inside_il() {
    let f = Fx {
        reqs: vec![(0.0, 64, 3000), (0.0, 64, 3000)],
        max_num_seqs: 1,
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        events: vec![ev(1, 1.0, spot_pool(), 1.0)],
        t_gap: 5.0,
        ..Fx::default()
    };
    let d = driver(f, Box::new(replay())).run().unwrap().driver;
    let a = &d.requests()[0];
    assert_eq!(a.status, Status::TimedOut, "{:?}", a.status);
    let to = a.timed_out_t.unwrap();
    assert!(close(to, a.last_commit_t.unwrap() + 5.0), "{to} {:?}", a.last_commit_t);
    assert!(a.attempts == 2 && a.delivered == a.committed && a.committed > 0);
    assert_eq!(d.requests()[1].status, Status::Completed);
    assert_engine_empty(&d);
}

/// `pending_s`: a launch is Pending (unbilled, not exposed) for pending_s before running; the
/// launch-to-ready time includes it; instances.jsonl records it.
#[test]
fn pending_delay_is_unbilled_and_delays_ready() {
    let mut f = Fx {
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        reqs: busy_reqs(200, 0.0, 1.0),
        max_num_seqs: 8,
        events: vec![ev(11, 100.0, spot_pool(), 1.0)],
        t_end: 400.0,
        ..Fx::default()
    };
    f.lifecycle.pending_s = 7.0;
    let d = driver(f, Box::new(drain())).run().unwrap().driver;
    assert_eq!(kinds(&d, 2), vec![(220.0, "launch"), (240.0, "ready_join")]);
    let r = d.instances().find(|i| i.id() == InstanceId(2)).unwrap();
    assert_eq!(r.phys.timeline.running_at, Some(227.0));
    let a = d.artifacts(false);
    let row = &a.instances[2];
    assert_eq!(row["pending_start_s"], 220.0);
    assert_eq!(row["pending_end_s"], 227.0);
    assert_eq!(row["running_s"], 227.0);
    let price = 3.6 * 0.4 / 3600.0;
    // Startup = boot + load + init (13 s) from 227; serving [240, 400). Pending is not billed.
    let b = &row["bill"];
    assert!((b["startup"].as_f64().unwrap() - 13.0 * price).abs() < 1e-9, "{b}");
    assert!((b["serving"].as_f64().unwrap() - 160.0 * price).abs() < 1e-9, "{b}");
    assert_no_dup_or_loss(&d);
}

/// Repairs a lost replica with a fresh launch and terminates that launch one second later
/// (an abandoned launch).
fn launch_then_terminate() -> Box<dyn RecoveryPolicy> {
    use crate::policy::v3::repair::{member_request, single_plan};
    let launched: Arc<Mutex<Vec<InstanceId>>> = Arc::default();
    let l2 = launched.clone();
    Script::new("launch_then_terminate")
        .on_lost(move |ctx, lost| {
            resubmit_now(ctx, lost_ids(lost));
            let Some(key) = lost.expected_repair else { return };
            let v = ctx.replica(key.replica).unwrap();
            let plan = single_plan(&v, vec![spotlab_core::SlotTarget::Launch(member_request(&v))]);
            let ticket = ctx.reconfigure(plan).unwrap();
            for (_, _, o) in &ticket.launches {
                if let spotlab_core::LaunchOutcome::Launched(id) | spotlab_core::LaunchOutcome::Scheduled { id, .. } = o {
                    launched.lock().unwrap().push(*id);
                    let t = ctx.now() + 1.0;
                    ctx.set_timer(t, 0);
                }
            }
        })
        .on_timer(move |ctx, _| {
            for id in l2.lock().unwrap().drain(..) {
                ctx.terminate(id);
            }
        })
        .boxed()
}

/// A launch abandoned while Pending ends unbilled, never running.
#[test]
fn pending_launch_can_be_abandoned_unbilled() {
    let mut f = Fx {
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        events: vec![ev(1, 10.0, spot_pool(), 1.0)],
        notice: Some(Arc::new(LeadZero)),
        ..Fx::default()
    };
    f.lifecycle.pending_s = 30.0;
    let d = driver(f, launch_then_terminate())
        .run()
        .unwrap()
        .driver;
    let r = d.instances().find(|i| i.id() == InstanceId(2)).unwrap();
    assert_eq!(r.end, Some((11.0, EndKind::UserTerminate)));
    assert_eq!(r.running_s, None);
    let a = d.artifacts(false);
    assert_eq!(a.instances[2]["bill"]["total"], 0.0);
    assert!(a.instances[2]["pending_end_s"].is_null());
}

/// Event-conditioned victim ages (`ec_age`): the injected shock's victim gets a refund age
/// from the stationary sample, so a young victim is refunded.
#[test]
fn ec_victim_age_drives_the_refund() {
    let mut d = driver(
        Fx {
            fleet: vec![active(Market::Spot), active(Market::OnDemand)],
            events: vec![ev(11, 100.0, spot_pool(), 1.0)],
            ..Fx::default()
        },
        Box::new(drain()),
    );
    d.p.ec_ages = Some(EcAges {
        event_id: EventId(11),
        k: 1,
        j: 0,
        sorted_ages: vec![500.0],
    });
    let d = d.run().unwrap().driver;
    assert_eq!(d.ec_victim_ages(), &[(InstanceId(0), 500.0)]);
    let a = d.artifacts(false);
    assert_eq!(a.instances[0]["age_at_kill_s"], 500.0);
    assert!(a.instances[0]["bill"]["refunded"].as_f64().unwrap() > 0.0);
    assert!(a.instances[0]["bill"]["total"].as_f64().unwrap().abs() < 1e-9);
}

/// arch §10.1 backlog: an overloaded single worker leaves counted work queued at t_end, more
/// than at the start of the last quarter.
#[test]
fn backlog_reports_growing_queue() {
    let f = Fx {
        reqs: busy_reqs(100, 0.0, 1.0),
        max_num_seqs: 1,
        t_end: 100.0,
        fleet: vec![active(Market::OnDemand)],
        ..Fx::default()
    };
    let d = driver(f, Box::new(drain())).run().unwrap().driver;
    let b = &d.artifacts(false).summary["backlog"];
    assert_eq!(b["window_arrivals"], 100);
    assert!(b["queued_at_t_end"].as_u64().unwrap() > 10, "{b}");
    assert_eq!(b["growing_last_quarter"], true, "{b}");
}

// ---------------------------------------------------------------------------------------------
// IL patch 8: decode migration through the driver (docs/design/migration.md §4.2, §7, §9)

/// Two instances (the spot one noticed, the on-demand one healthy), NICs crossed by worker KV
/// copies at `nic` bytes/s, `reqs` long-context requests released at once.
fn mig_fx(nic: f64, reqs: Vec<(f64, u32, u32)>, lead: f64) -> Fx {
    Fx {
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        events: vec![ev(11, 5.0, spot_pool(), 1.0)],
        reqs,
        t_end: 100.0,
        net: Some((nic, nic, 1e12)),
        nic_handoff: true,
        notice: Some(Arc::new(FixedLead(lead))),
        kv_blocks: 4096,
        ..Fx::default()
    }
}

fn migrate_all() -> Box<dyn RecoveryPolicy> {
    Box::new(crate::policy::v3::migrate::MigrateAll::new(
        crate::policy::MigrateParams::default(),
        ReplaceAt::Kill,
        &crate::policy::PolicyInputs::default(),
    ))
}

/// Integration: a noticed decode instance with K long-context requests. Every one is migrated
/// before the kill and resumes on the healthy instance with zero recomputed tokens (one
/// attempt, never failed, every output token committed once); each pause ≈ bytes / rate.
#[test]
fn migrate_all_moves_long_context_requests_without_recompute() {
    let nic = 1e10;
    // Round robin: the even requests land on instance 0 (the noticed one).
    let reqs: Vec<(f64, u32, u32)> = (0..8).map(|k| (0.01 * k as f64, 3000, 4000)).collect();
    let d = driver(mig_fx(nic, reqs, 3.0), migrate_all()).run().unwrap().driver;
    let migrated: Vec<_> = d
        .requests()
        .iter()
        .filter(|r| r.recovery.iter().any(|m| m.kind == "migrated"))
        .collect();
    assert_eq!(migrated.len(), 4, "K = 4 on the noticed instance");
    let setup = crate::policy::MigrateParams::default().migration_setup_s;
    for r in &migrated {
        assert_eq!(r.attempts, 1, "{}: never resubmitted", r.id);
        assert!(r.recovery.iter().all(|m| m.kind != "failed"), "{}", r.id);
        assert_eq!(r.cached_per_attempt.len(), 1);
        assert_eq!(r.migration_pause_s.len(), 1);
        let bytes = r.migration_bytes[0] as f64;
        let expect = bytes / nic + setup;
        let pause = r.migration_pause_s[0];
        // ≈ bytes / rate, plus at most a pass of the destination's decode step.
        assert!(pause >= expect - 1e-6 && pause < expect + 0.02, "{}: pause {pause} vs {expect}", r.id);
        assert!(r.migration_queue_s[0] >= 0.0);
    }
    assert_no_dup_or_loss(&d);
    let a = d.artifacts(true);
    let m = &a.summary["migrations"];
    assert_eq!(m["attempted"], 4);
    assert_eq!(m["succeeded"], 4);
    assert_eq!(m["aborted"], 0);
    assert_eq!(m["recovery_paths"]["migrated"], 4);
    let paths: Vec<_> = a.requests.iter().map(|r| r["recovery_path"].clone()).collect();
    assert_eq!(paths.iter().filter(|p| *p == "migrated").count(), 4);
    assert!(a.requests.iter().any(|r| r["migration_pause_s"].is_number()));
}

/// Same K requests, with drain: they finish in place or are recomputed at the kill — the
/// baseline the migration integration test is compared to.
#[test]
fn drain_baseline_recomputes_at_the_kill() {
    let reqs: Vec<(f64, u32, u32)> = (0..8).map(|k| (0.01 * k as f64, 3000, 4000)).collect();
    let d = driver(mig_fx(1e10, reqs, 3.0), Box::new(drain())).run().unwrap().driver;
    let a = d.artifacts(true);
    assert_eq!(a.summary["migrations"]["recovery_paths"]["recomputed_at_kill"], 4);
    assert_no_dup_or_loss(&d);
}

/// Probe: two `migrate` calls to one destination in one callback see the ledger; a refused one
/// (to its own worker) is reported to `on_migration` at the notice's t, after `on_notice`.
struct MigProbe {
    log: Log,
}

impl RecoveryPolicy for MigProbe {
    fn name(&self) -> &'static str {
        "probe"
    }
    fn on_member_notice(&mut self, ctx: &mut dyn Ctx, _: Option<ExecutionKey>, inst: InstanceId, _deadline: Time) {
        let src = inst_worker(&*ctx, inst);
        let dst = ctx
            .instances()
            .into_iter()
            .find(|v| v.id != inst)
            .map(|v| inst_worker(&*ctx, v.id))
            .unwrap();
        let reqs: Vec<_> = ctx
            .worker_requests(src)
            .into_iter()
            .filter(|r| r.phase == spotlab_core::Phase::Decode)
            .collect();
        assert!(reqs.len() >= 2, "{reqs:?}");
        let f0 = ctx.worker_free_blocks(dst).unwrap();
        let need = ctx.migration_blocks(&reqs[0].id).unwrap();
        let a = ctx.migrate(&reqs[0].id, dst);
        let f1 = ctx.worker_free_blocks(dst).unwrap();
        let b = ctx.migrate(&reqs[1].id, dst);
        let c = ctx.migrate(&reqs[0].id, src);
        assert_eq!(f1, f0 - need, "ledger-adjusted");
        assert!(a.0 < b.0 && b.0 < c.0, "sequential ids");
        self.log
            .lock()
            .unwrap()
            .push(format!("notice@{}", ctx.now()));
    }
    fn on_migration(&mut self, ctx: &mut dyn Ctx, ev: &spotlab_core::MigrationReport) {
        self.log
            .lock()
            .unwrap()
            .push(format!("mig:{}:{:?}@{}", ev.id.0, ev.kind, ctx.now()));
    }
}

#[test]
fn ctx_migrate_ledger_and_refusal_at_the_same_t() {
    let log: Log = Arc::default();
    let reqs: Vec<(f64, u32, u32)> = (0..8).map(|k| (0.01 * k as f64, 3000, 4000)).collect();
    let d = driver(
        mig_fx(1e10, reqs, 3.0),
        Box::new(MigProbe { log: log.clone() }),
    )
    .run()
    .unwrap()
    .driver;
    let log = log.lock().unwrap().clone();
    assert_eq!(log[0], "notice@5");
    assert!(
        log[1].starts_with("mig:2:Aborted { t: 5.0, reason: Precondition }@5"),
        "{log:?}"
    );
    assert!(log.iter().any(|l| l.starts_with("mig:0:Completed")), "{log:?}");
    assert!(log.iter().any(|l| l.starts_with("mig:1:Completed")), "{log:?}");
    assert_eq!(d.mig_stats().attempted, 3);
    assert_eq!(d.mig_stats().succeeded, 2);
}

/// Review M2: a destination at `max_num_seqs` is not a migration target. With 4 sequences per
/// worker and 4 requests on each instance, `migrate_all` finds no destination (its Ctx sees no
/// free sequence slot), issues no migration, and every request still completes once.
#[test]
fn migrate_all_skips_a_destination_at_max_num_seqs() {
    let reqs = || -> Vec<(f64, u32, u32)> { (0..8).map(|k| (0.01 * k as f64, 3000, 4000)).collect() };
    let mut f = mig_fx(1e10, reqs(), 3.0);
    f.max_num_seqs = 4;
    let d = driver(f, migrate_all()).run().unwrap().driver;
    assert_eq!(d.mig_stats().attempted, 0, "{:?}", d.mig_stats());
    assert_no_dup_or_loss(&d);
    // With room for one more sequence, exactly one request migrates.
    let mut f = mig_fx(1e10, reqs(), 3.0);
    f.max_num_seqs = 5;
    let d = driver(f, migrate_all()).run().unwrap().driver;
    assert_eq!(d.mig_stats().attempted, 1, "{:?}", d.mig_stats());
    assert_eq!(d.mig_stats().succeeded, 1);
    assert_no_dup_or_loss(&d);
}

/// Review M3: under speculation the migration policies' time per committed token is one
/// (verify) pass over the expected commits per pass `1 + a1 + a1·a2`, not one pass.
#[test]
fn token_interval_divides_the_pass_by_expected_commits_under_spec() {
    let reqs: Vec<(f64, u32, u32)> = (0..2).map(|k| (0.01 * k as f64, 3000, 4000)).collect();
    let mut d = driver(mig_fx(1e10, reqs, 3.0), migrate_all());
    let spec = inference_lab::config::SpeculativeConfig {
        gamma: 2,
        acceptance: inference_lab::config::AcceptanceModel::PerPosition { a: vec![0.8, 0.5] },
        policy: inference_lab::config::GammaPolicy::Fixed,
        measured_cost: None,
        switch: Default::default(),
        drafter: None,
    };
    let plain = {
        let ctx = ctx::DriverCtx::new(&mut d, None);
        let w = inst_worker(&ctx, InstanceId(0));
        assert_eq!(Ctx::expected_commits_per_pass(&ctx, w), Some(1.0));
        let step = Ctx::decode_step_estimate_s(&ctx, w).unwrap();
        assert_eq!(crate::policy::v3::migrate::token_interval_s(&ctx, w), step);
        step
    };
    d.engine.enable_speculative_on(0, spec, 1, 2).unwrap();
    let ctx = ctx::DriverCtx::new(&mut d, None);
    let w = inst_worker(&ctx, InstanceId(0));
    let commits = Ctx::expected_commits_per_pass(&ctx, w).unwrap();
    assert!((commits - 2.2).abs() < 1e-12);
    let step = Ctx::decode_step_estimate_s(&ctx, w).unwrap();
    assert!(step > plain, "the verify pass of 3 positions costs more");
    let itl = crate::policy::v3::migrate::token_interval_s(&ctx, w);
    assert!((itl - step / 2.2).abs() < 1e-15 && itl < plain, "{itl} vs {plain}");
}

/// Migrates the first decode request of the noticed instance, ignoring the deadline.
struct OneMigration;

impl RecoveryPolicy for OneMigration {
    fn name(&self) -> &'static str {
        "one_migration"
    }
    fn on_member_notice(&mut self, ctx: &mut dyn Ctx, _: Option<ExecutionKey>, inst: InstanceId, _deadline: Time) {
        let src = inst_worker(&*ctx, inst);
        let dst = ctx
            .instances()
            .into_iter()
            .find(|v| v.id != inst)
            .map(|v| inst_worker(&*ctx, v.id))
            .unwrap();
        let r = ctx
            .worker_requests(src)
            .into_iter()
            .find(|r| r.phase == spotlab_core::Phase::Decode)
            .unwrap();
        ctx.migrate(&r.id, dst);
    }
}

pub(super) fn run_partial_migration(rate: f64, lead: f64, level: observe::Level) -> Driver {
    let reqs: Vec<(f64, u32, u32)> = (0..2).map(|k| (0.01 * k as f64, 3000, 4000)).collect();
    let mut d = driver(mig_fx(rate, reqs, lead), Box::new(OneMigration));
    d.provider.transfer.same_zone_per_gb = 0.02;
    d.set_outputs_level(level);
    d.run().unwrap().driver
}

/// Review (low): a migration cut by the kill bills the bytes its flow moved, like a cancelled
/// weight load (summary `migrations.bytes_moved_aborted`, in `bill.transfer`).
#[test]
fn an_aborted_migration_bills_the_bytes_it_moved() {
    use spotlab_core::provider::BYTES_PER_GB;
    let (rate, lead) = (1e8, 0.5);
    let d = run_partial_migration(rate, lead, observe::Level::default());
    let m = d.mig_stats();
    assert_eq!(m.aborted.get("source_killed"), Some(&1), "{m:?}");
    assert_eq!(m.aborted_moved.len(), 1, "{m:?}");
    let (t, moved) = m.aborted_moved[0];
    let setup = inference_lab::simulation::MigrationConfig::default().setup_s;
    assert!(close(t, 5.0 + lead), "cut at the kill: {t}");
    // Frozen at the notice's first pass boundary: (lead − ≤ one pass − setup) × rate.
    assert!(moved > 0 && (moved as f64) <= (lead - setup) * rate + 1.0, "{moved}");
    assert!((moved as f64) > (lead - setup - 0.05) * rate, "{moved}");
    let s = d.artifacts(false).summary;
    assert_eq!(s["migrations"]["bytes_moved_aborted"], moved);
    let want = moved as f64 / BYTES_PER_GB * 0.02;
    assert!(close(s["bill"]["transfer"].as_f64().unwrap(), want), "{}", s["bill"]);
}

/// Migrates two decode requests at the notice (one head at a time per source); at the first
/// freeze records `migrate::candidates` of the source and which requests show `migrating`.
struct CandProbe {
    log: Arc<Mutex<Vec<(Vec<String>, Vec<String>, Vec<String>)>>>,
    queued: Vec<String>,
}

impl RecoveryPolicy for CandProbe {
    fn name(&self) -> &'static str {
        "cand_probe"
    }
    fn on_member_notice(&mut self, ctx: &mut dyn Ctx, _: Option<ExecutionKey>, inst: InstanceId, _deadline: Time) {
        let src = inst_worker(&*ctx, inst);
        let dst = ctx
            .instances()
            .into_iter()
            .find(|v| v.id != inst)
            .map(|v| inst_worker(&*ctx, v.id))
            .unwrap();
        let reqs: Vec<_> = ctx
            .worker_requests(src)
            .into_iter()
            .filter(|r| r.phase == spotlab_core::Phase::Decode)
            .collect();
        assert!(reqs.len() >= 3 && reqs.iter().all(|r| !r.migrating), "{reqs:?}");
        for r in &reqs[..2] {
            ctx.migrate(&r.id, dst);
            self.queued.push(r.id.0.clone());
        }
    }
    fn on_migration(&mut self, ctx: &mut dyn Ctx, ev: &spotlab_core::MigrationReport) {
        if !matches!(ev.kind, spotlab_core::MigrationKind::Frozen { .. }) {
            return;
        }
        let mut log = self.log.lock().unwrap();
        if !log.is_empty() {
            return;
        }
        let cands = crate::policy::v3::migrate::candidates(&*ctx, ev.src);
        let migrating = ctx
            .worker_requests(ev.src)
            .into_iter()
            .filter(|r| r.migrating)
            .map(|r| r.id.0)
            .collect();
        log.push((cands.into_iter().map(|c| c.id.0).collect(), migrating, self.queued.clone()));
    }
}

/// Review (low): `RunningView.migrating` marks a request with a migration in flight, and
/// `migrate::candidates` skips it (no second migration of a queued request).
#[test]
fn candidates_skip_requests_already_migrating() {
    let log: Arc<Mutex<Vec<(Vec<String>, Vec<String>, Vec<String>)>>> = Arc::default();
    let reqs: Vec<(f64, u32, u32)> = (0..8).map(|k| (0.01 * k as f64, 3000, 4000)).collect();
    let p = CandProbe { log: log.clone(), queued: Vec::new() };
    let d = driver(mig_fx(1e9, reqs, 30.0), Box::new(p)).run().unwrap().driver;
    assert_no_dup_or_loss(&d);
    let log = log.lock().unwrap();
    let (cands, migrating, queued) = &log[0];
    // The first is frozen (off the running set); the second is queued behind it.
    assert_eq!(migrating, &vec![queued[1].clone()], "{log:?}");
    assert!(!cands.contains(&queued[0]) && !cands.contains(&queued[1]), "{log:?}");
    assert!(!cands.is_empty(), "the others remain candidates: {log:?}");
}

// ---------------------------------------------------------------------------------------------
// §4.3–§4.4: jit_hybrid / admission_hybrid / oracle_admission through the driver

fn hybrid(
    kind: crate::policy::v3::hybrid::HybridKind,
    p: crate::policy::MigrateParams,
    g: f64,
    survival: Vec<u32>,
) -> Box<dyn RecoveryPolicy> {
    Box::new(crate::policy::v3::hybrid::Hybrid::new(
        kind,
        p,
        ReplaceAt::Kill,
        &crate::policy::PolicyInputs {
            output_survival: crate::policy::OutputSurvival::from_lengths(survival),
            max_gap_g_s: g,
        },
    ))
}

fn paths(d: &Driver) -> serde_json::Value {
    d.artifacts(true).summary["migrations"]["recovery_paths"].clone()
}

fn path_count(p: &serde_json::Value, k: &str) -> u64 {
    p[k].as_u64().unwrap_or(0)
}

/// Times of each request's `migrated` mark.
fn migrated_at(d: &Driver) -> Vec<f64> {
    d.requests()
        .iter()
        .flat_map(|r| r.recovery.iter().filter(|m| m.kind == "migrated").map(|m| m.t))
        .collect()
}

/// jit_hybrid: the K = 4 requests of the noticed instance (notice 5 s, lead 3 s, safety 1 s)
/// all migrate, each *just in time* — delivered near `deadline − safety` = 7 s, not at the
/// notice as `migrate_all` does — with zero recompute and every request completed once.
#[test]
fn jit_hybrid_migrates_just_in_time() {
    use crate::policy::v3::hybrid::HybridKind;
    use crate::policy::MigrateParams;
    let reqs: Vec<(f64, u32, u32)> = (0..8).map(|k| (0.01 * k as f64, 3000, 4000)).collect();
    let d = driver(
        mig_fx(1e10, reqs.clone(), 3.0),
        hybrid(HybridKind::Jit, MigrateParams::default(), f64::INFINITY, vec![]),
    )
    .run()
    .unwrap()
    .driver;
    assert_no_dup_or_loss(&d);
    assert_engine_empty(&d);
    let m = d.mig_stats();
    assert_eq!((m.attempted, m.succeeded), (4, 4), "{m:?}");
    assert!(m.aborted.is_empty(), "{m:?}");
    let at = migrated_at(&d);
    assert_eq!(at.len(), 4);
    assert!(at.iter().all(|&t| t > 6.5 && t < 8.0), "just in time: {at:?}");
    for r in d.requests().iter().filter(|r| r.recovery.iter().any(|m| m.kind == "migrated")) {
        assert_eq!(r.attempts, 1, "{}", r.id);
        assert_eq!(r.cached_per_attempt.len(), 1, "{}: no recompute", r.id);
    }
    assert_eq!(path_count(&paths(&d), "migrated"), 4);
    // migrate_all, same inputs: delivered right after the notice.
    let d = driver(mig_fx(1e10, reqs, 3.0), migrate_all()).run().unwrap().driver;
    assert!(migrated_at(&d).iter().all(|&t| t < 5.5), "{:?}", migrated_at(&d));
}

/// jit_hybrid on a slow NIC (1.75 s per copy, a 2 s window): one migration fits; the other
/// three are pruned and replayed at the notice (empty survival: P_inplace = 0) — or, with a
/// survival that says they are about to finish, drained to the kill. Requests are conserved.
#[test]
fn jit_hybrid_prunes_to_the_deadline_and_falls_back() {
    use crate::policy::v3::hybrid::HybridKind;
    use crate::policy::MigrateParams;
    let reqs: Vec<(f64, u32, u32)> = (0..8).map(|k| (0.01 * k as f64, 3000, 4000)).collect();
    let d = driver(
        mig_fx(1e8, reqs.clone(), 3.0),
        hybrid(HybridKind::Jit, MigrateParams::default(), f64::INFINITY, vec![]),
    )
    .run()
    .unwrap()
    .driver;
    assert_no_dup_or_loss(&d);
    let m = d.mig_stats();
    assert_eq!((m.attempted, m.succeeded), (1, 1), "{m:?}");
    let p = paths(&d);
    assert_eq!(path_count(&p, "migrated"), 1, "{p}");
    assert_eq!(path_count(&p, "recomputed_at_notice"), 3, "{p}");
    // Drain instead: a survival in which every request ends within ~2500 tokens.
    let d = driver(
        mig_fx(1e8, reqs, 3.0),
        hybrid(HybridKind::Jit, MigrateParams::default(), f64::INFINITY, vec![2500; 8]),
    )
    .run()
    .unwrap()
    .driver;
    assert_no_dup_or_loss(&d);
    let p = paths(&d);
    assert_eq!(path_count(&p, "migrated"), 1, "{p}");
    assert_eq!(path_count(&p, "recomputed_at_kill"), 3, "drained to the kill: {p}");
}

/// admission_hybrid at λ = 0 migrates only where it buys the max-gap SLO: with no gap SLO
/// (g = ∞) nothing (every request is replayed at the notice); with g between the copy (~2 ms
/// + a pass) and the recompute (~10 ms prefill) every request; at λ = ∞ (pure work) everything.
#[test]
fn admission_hybrid_migrates_where_it_buys_the_slo() {
    use crate::policy::v3::hybrid::HybridKind;
    use crate::policy::MigrateParams;
    let reqs: Vec<(f64, u32, u32)> = (0..8).map(|k| (0.01 * k as f64, 3000, 4000)).collect();
    let p0 = MigrateParams {
        migration_setup_s: 0.0,
        ..MigrateParams::default()
    };
    // The engine's setup matches the policy's (0), as the config builder makes it: the queue
    // wait behind a frozen copy is the flow model's projection, which includes the engine's
    // setup latency (round 3).
    let run = |p: MigrateParams, g: f64| {
        let mut d = driver(mig_fx(1e11, reqs.clone(), 3.0), hybrid(HybridKind::Admission, p, g, vec![]));
        d.engine.set_migration_config(inference_lab::simulation::MigrationConfig {
            setup_s: 0.0,
            ..inference_lab::simulation::MigrationConfig::default()
        });
        d.run().unwrap().driver
    };
    let d = run(p0.clone(), f64::INFINITY);
    assert_no_dup_or_loss(&d);
    assert_eq!(d.mig_stats().attempted, 0);
    assert_eq!(path_count(&paths(&d), "recomputed_at_notice"), 4, "{}", paths(&d));

    let d = run(p0.clone(), 0.008);
    assert_no_dup_or_loss(&d);
    let m = d.mig_stats();
    assert_eq!((m.attempted, m.succeeded), (4, 4), "{m:?}");
    // The realized pause includes the freeze's pass wait and the destination's pass, which
    // ΔP_SLO ignores (§4.4: dst queueing ignored, labeled), so it exceeds the ~4 ms estimate —
    // but stays below the ~10 ms+ a recompute would cost plus the source's pass.
    for r in d.requests() {
        for &p in &r.migration_pause_s {
            assert!(p < 0.02, "{}: pause {p}", r.id);
        }
    }

    let d = run(
        MigrateParams {
            lambda: f64::INFINITY,
            ..p0
        },
        f64::INFINITY,
    );
    assert_no_dup_or_loss(&d);
    assert_eq!(d.mig_stats().succeeded, 4);
}

/// oracle_admission reads the target lengths: the two noticed requests that finish by the
/// deadline stay in place, the two that cannot are migrated (λ = ∞: the work is what counts;
/// moving the short ones gains nothing and costs bytes).
#[test]
fn oracle_admission_moves_only_requests_that_cannot_finish() {
    use crate::policy::v3::hybrid::HybridKind;
    use crate::policy::MigrateParams;
    // Even k land on the noticed instance: outputs 2800 and 2600 finish before the kill at 8 s.
    let outs = [2800, 4000, 2600, 4000, 4000, 4000, 4000, 4000];
    let reqs: Vec<(f64, u32, u32)> = (0..8).map(|k| (0.01 * k as f64, 3000, outs[k])).collect();
    let p = MigrateParams {
        lambda: f64::INFINITY,
        ..MigrateParams::default()
    };
    let d = driver(mig_fx(1e10, reqs, 3.0), hybrid(HybridKind::Oracle, p, f64::INFINITY, vec![]))
        .run()
        .unwrap()
        .driver;
    assert_no_dup_or_loss(&d);
    assert_engine_empty(&d);
    let m = d.mig_stats();
    assert_eq!((m.attempted, m.succeeded), (2, 2), "{m:?}");
    let p = paths(&d);
    assert_eq!(path_count(&p, "migrated"), 2, "{p}");
    assert_eq!(path_count(&p, "in_place"), 2, "{p}");
    for r in d.requests().iter().filter(|r| r.recovery.iter().any(|m| m.kind == "migrated")) {
        assert_eq!(r.output_tokens, 4000, "{}", r.id);
    }
}

/// At the notice records, for every decode request of the noticed instance: its visible
/// `max_output_tokens`, `oracle_target_output_tokens`, and the committed counts of
/// `RunningView` and `RequestProgress`. Named `name`.
struct InfoProbe {
    name: &'static str,
    log: Arc<Mutex<Vec<(u32, Option<u32>, u32, u32)>>>,
}

impl RecoveryPolicy for InfoProbe {
    fn name(&self) -> &'static str {
        self.name
    }
    fn on_member_notice(&mut self, ctx: &mut dyn Ctx, key: Option<ExecutionKey>, _: InstanceId, _deadline: Time) {
        let mut log = self.log.lock().unwrap();
        for w in key.map_or_else(Vec::new, |k| ctx.workers(k.replica)) {
            for r in ctx.worker_requests(w) {
                if r.phase != spotlab_core::Phase::Decode {
                    continue;
                }
                let q = ctx.request_progress(&r.id).unwrap();
                log.push((
                    r.max_output_tokens,
                    ctx.oracle_target_output_tokens(&r.id),
                    r.committed_output,
                    q.committed_output_tokens,
                ));
            }
        }
    }
}

/// Review C1 / M1 / M2: a realizable policy sees neither the target output length (not as
/// `RunningView.max_output_tokens`, IL's own `max_output_tokens` being the target, nor via
/// `oracle_target_output_tokens`); an `oracle_*` policy may read the target; and
/// `RequestProgress.committed_output_tokens` counts live commits mid-decode.
#[test]
fn only_oracle_policies_see_target_lengths_and_progress_counts_live_commits() {
    let reqs: Vec<(f64, u32, u32)> = (0..2).map(|k| (0.01 * k as f64, 3000, 4000)).collect();
    for (name, oracle) in [("info_probe", false), ("oracle_info_probe", true)] {
        let log: Arc<Mutex<Vec<(u32, Option<u32>, u32, u32)>>> = Arc::default();
        let p = InfoProbe { name, log: log.clone() };
        driver(mig_fx(1e9, reqs.clone(), 3.0), Box::new(p)).run().unwrap();
        let log = log.lock().unwrap();
        assert!(!log.is_empty(), "{name}: a decode request at the notice");
        for &(max_out, target, committed, progress) in log.iter() {
            assert_eq!(max_out, u32::MAX, "{name}: no max_model_len → no cap, never the target 4000");
            assert_eq!(target, oracle.then_some(4000), "{name}");
            assert!(committed > 0, "{name}: decoding since t ≈ 0");
            assert_eq!(progress, committed, "{name}: live commits, not completions only");
        }
    }
}

/// Review C1: the visible cap is vLLM's default `max_tokens` = `max_model_len − prompt`.
#[test]
fn visible_max_output_is_the_engine_cap() {
    assert_eq!(ctx::visible_max_output(None, 3000, 10), u32::MAX);
    assert_eq!(ctx::visible_max_output(Some(8192), 3000, 10), 5192);
    // At or past the cap (long-context extrapolation): the engine places no cap the policy can
    // see, so no completion bound is implied (round 2, M4).
    assert_eq!(ctx::visible_max_output(Some(4096), 5000, 7), u32::MAX);
    assert_eq!(ctx::visible_max_output(Some(4096), 4000, 96), u32::MAX);
    assert_eq!(ctx::visible_max_output(Some(4096), 4000, 95), 96);
}

// ---------------------------------------------------------------------------------------------
// convergence spec pinning tests (§3.1 ties, §3.4 packed width-1 replicas) through the driver

/// The `on_replica_lost` calls of a record, with their callback times.
fn losts(calls: &Calls) -> Vec<(Time, ReplicaLost)> {
    calls
        .lock()
        .unwrap()
        .iter()
        .filter_map(|c| match c {
            Call::Lost { t, lost } => Some((*t, lost.clone())),
            _ => None,
        })
        .collect()
}

/// Two 2-GPU instances (spot, on-demand), each packing k = 2 width-1 replicas; zero-lead
/// kill of the spot instance at 10 s.
fn packed_fx(detect_s: f64) -> Fx {
    Fx {
        packed: 2,
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        reqs: busy_reqs(16, 0.0, 0.25),
        max_num_seqs: 4,
        events: vec![ev(1, 10.0, spot_pool(), 1.0)],
        notice: Some(Arc::new(LeadZero)),
        detect_s,
        ..Fx::default()
    }
}

/// §3.4: a packed instance's kill invalidates all k replicas under ONE cause: one
/// `on_replica_lost` per replica, in `ReplicaId` order, all naming the same victim; the
/// repair launches one instance and binds both replicas onto it.
#[test]
fn packed_w1_kill_invalidates_all_k_replicas_under_one_cause() {
    let (pol, _, calls) = recorded(drain(), false);
    let mut d = driver(packed_fx(0.0), pol).run().unwrap().driver;
    assert_no_dup_or_loss(&d);
    let l = losts(&calls);
    assert_eq!(l.len(), 2, "{l:#?}");
    let keys: Vec<_> = l.iter().map(|(_, x)| x.failed_execution.unwrap().replica.0).collect();
    assert_eq!(keys, vec![0, 1], "ReplicaId order");
    for (t, x) in &l {
        assert_eq!(*t, 10.0);
        assert!(x.lead_zero);
        assert_eq!((x.occurred_at, x.detect_at), (10.0, 10.0));
        assert_eq!(x.cause, l[0].1.cause, "one cause for the k executions");
        assert_eq!(loss_subject(x), "0");
    }
    // One replacement instance (id 2) hosts both repaired replicas.
    let launched: Vec<_> = d.instances().filter(|i| i.id().0 >= 2).collect();
    assert_eq!(launched.len(), 1, "one launch for k replicas");
    let ready: Vec<_> = calls
        .lock()
        .unwrap()
        .iter()
        .filter_map(|c| match c {
            Call::Ready { execution: Some(k), .. } => Some(k.replica.0),
            _ => None,
        })
        .collect();
    assert_eq!(ready, vec![0, 1], "both replicas reactivated");
    let c = ctx::DriverCtx::new(&mut d, None);
    let on2 = Ctx::instance_replicas(&c, InstanceId(2));
    assert_eq!(on2.iter().map(|k| k.replica.0).collect::<Vec<_>>(), vec![0, 1]);
}

/// §3.4 + §3.3: a deferred (`detect_s`) kill of a packed instance hides all k replicas until
/// detection: in the window the instance looks alive and both executions keep their pre-kill
/// key and state; at t_d both are reported, in `ReplicaId` order.
#[test]
#[ignore = "converge bug: ctx_v3.rs:106 instance_replicas pre-filters by real member slots, so a hidden-dead instance shows no replicas before t_d"]
fn packed_w1_deferred_kill_hides_all_k_until_detect() {
    let seen: Arc<Mutex<Vec<(bool, Vec<(usize, u64, spotlab_core::ReplicaState)>)>>> = Arc::default();
    let s2 = seen.clone();
    let probe = Script::over(drain()).on_timer(move |ctx, tag| {
        if tag != 999 {
            return;
        }
        let alive = ctx
            .instance(InstanceId(0))
            .is_some_and(|v| !matches!(v.state, LifecycleState::Stopped | LifecycleState::Ended));
        let reps = ctx
            .instance_replicas(InstanceId(0))
            .into_iter()
            .map(|k| {
                let v = ctx.replica(k.replica).unwrap();
                (k.replica.0, v.key.generation, v.state)
            })
            .collect();
        s2.lock().unwrap().push((alive, reps));
    });
    let (pol, _, calls) = recorded(probe, false);
    let mut d = driver(packed_fx(5.0), pol);
    d.ext_push(12.0, C_TIMER, 0, Ext::Timer { tag: 999, subject: None });
    let d = d.run().unwrap().driver;
    let seen = seen.lock().unwrap().clone();
    use spotlab_core::ReplicaState::Serving;
    assert_eq!(seen, vec![(true, vec![(0, 0, Serving), (1, 0, Serving)])], "masked at 12 s");
    let l = losts(&calls);
    assert_eq!(l.len(), 2, "{l:#?}");
    for (k, (t, x)) in l.iter().enumerate() {
        assert_eq!(*t, 15.0, "reported at t_d");
        assert_eq!((x.occurred_at, x.detect_at), (10.0, 15.0));
        assert_eq!(x.failed_execution.unwrap().replica.0, k);
        assert_eq!(x.cause, l[0].1.cause, "one cause");
    }
    assert_no_dup_or_loss(&d);
}

/// §3.4: one plan binds all k width-1 replicas onto one promoted standby instance (driver
/// counterpart of the policy-level test in `policy/v3/opf_tests.rs`).
#[test]
fn packed_w1_standby_promotion_binds_k_replicas_on_one_inst() {
    let f = Fx {
        packed: 2,
        fleet: vec![active(Market::Spot), active(Market::OnDemand), standby(Market::OnDemand)],
        reqs: busy_reqs(40, 0.0, 1.0),
        max_num_seqs: 4,
        events: vec![ev(11, 100.0, spot_pool(), 1.0)],
        t_end: 400.0,
        ..Fx::default()
    };
    let (pol, log, calls) = recorded(opf(), false);
    let mut d = driver(f, pol).run().unwrap().driver;
    let promotes = kinds(&d, 2).into_iter().filter(|(_, k)| *k == "promote").count();
    assert_eq!(promotes, 1, "{:?}", kinds(&d, 2));
    let notices = log.lock().unwrap().iter().filter(|s| s.starts_with("on_notice:0@100")).count();
    assert_eq!(notices, 2, "one on_member_notice per packed replica");
    let ready_on_2: Vec<usize> = calls
        .lock()
        .unwrap()
        .iter()
        .filter_map(|c| match c {
            Call::Ready { execution: Some(k), t, .. } if *t > 100.0 && *t < 220.0 => Some(k.replica.0),
            _ => None,
        })
        .collect();
    assert_eq!(ready_on_2, vec![0, 1], "{:?}", log.lock().unwrap());
    let c = ctx::DriverCtx::new(&mut d, None);
    for r in [0, 1] {
        let v = Ctx::replica(&c, spotlab_core::ReplicaId(r)).unwrap();
        assert_eq!(v.members.iter().map(|m| m.instance).collect::<Vec<_>>(), vec![InstanceId(2)], "{v:?}");
    }
    drop(c);
    assert_no_dup_or_loss(&d);
}

/// §3.1 tie: a request held for an undetected loss that times out (T_abandon) inside the
/// detection window is omitted from that loss's replay list at t_d.
#[test]
fn tie_timeout_while_held_for_detection() {
    // Round robin: requests 0, 2, 4 land on instance 0 (killed at 2, detected at 7). 0 and 2
    // (released at ~0, still decoding at 2) abandon at ~4, inside the window; 4 arrives at the
    // dead worker in the window (3.5) and abandons at 7.5, after the detection.
    let f = Fx {
        reqs: vec![(0.0, 64, 8000), (0.01, 64, 8000), (0.02, 64, 8000), (0.03, 64, 8000), (3.5, 64, 8000), (3.51, 64, 8000)],
        events: vec![ev(1, 2.0, spot_pool(), 1.0)],
        notice: Some(Arc::new(LeadZero)),
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        detect_s: 5.0,
        t_abandon: 4.0,
        ..Fx::default()
    };
    let (pol, _, calls) = recorded(drain(), false);
    let d = driver(f, pol).run().unwrap().driver;
    let l = losts(&calls);
    let (t, lost) = l.iter().find(|(_, x)| x.failed_execution.is_some_and(|k| k.replica.0 == 0)).unwrap();
    assert_eq!(*t, 7.0);
    let status = |id: &str| d.requests().iter().find(|r| r.id.0 == id).unwrap().status;
    assert_eq!(status("0/00000000"), Status::TimedOut);
    assert_eq!(status("0/00000002"), Status::TimedOut);
    let ids: Vec<&str> = lost.failures.iter().map(|f| f.id.0.as_str()).collect();
    assert!(!ids.contains(&"0/00000000") && !ids.contains(&"0/00000002"), "{ids:?}");
    assert!(ids.contains(&"0/00000004"), "the live held request is replayed: {ids:?}");
}

/// A noticed W = 1 replica with no work drains at its notice (`on_replica_drained`); the
/// provider kill at the deadline then reports the stopped replica seated on the victim as one
/// `ReplicaLost { failed_execution: None, expected_repair: Some(..) }` (not a standby loss),
/// and repairing from it launches exactly one replacement.
#[test]
fn noticed_w1_early_drain_then_kill_repairs_once() {
    use crate::policy::v3::repair::{member_request, single_plan};
    // Repairs only from `expected_repair` (keeps the test about the driver's contract).
    let policy = Script::new("repair_from_lost").on_lost(|ctx, lost| {
        resubmit_now(ctx, lost_ids(lost));
        if let Some(key) = lost.expected_repair {
            let v = ctx.replica(key.replica).unwrap();
            assert_eq!(v.key, key);
            let plan = single_plan(&v, vec![spotlab_core::SlotTarget::Launch(member_request(&v))]);
            ctx.reconfigure(plan).unwrap();
        }
    });
    let (pol, log, calls) = recorded(policy, false);
    let f = Fx {
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        events: vec![ev(1, 10.0, spot_pool(), 1.0)],
        notice: Some(Arc::new(FixedLead(120.0))),
        ..Fx::default()
    };
    let d = driver(f, pol).run().unwrap().driver;
    let log = log.lock().unwrap().clone();
    assert!(log.iter().any(|s| s == "on_drained:r0@10"), "drained at the notice: {log:?}");
    let l = losts(&calls);
    assert_eq!(l.len(), 1, "{l:#?}");
    let (t, lost) = &l[0];
    assert_eq!(*t, 130.0);
    assert_eq!(lost.failed_execution, None);
    assert_eq!(lost.expected_repair.map(|k| k.replica.0), Some(0), "{lost:?}");
    assert_eq!(loss_subject(lost), "0");
    assert!(!d.trace.iter().any(|s| s == "on_replica_lost:standby"), "{:#?}", d.trace);
    let launched: Vec<_> = d.instances().filter(|i| i.id().0 >= 2).map(|i| i.id()).collect();
    assert_eq!(launched, vec![InstanceId(2)], "one replacement");
    assert_eq!(kinds(&d, 2).iter().filter(|(_, k)| *k == "launch").count(), 1);
    assert!(log.iter().any(|s| s == "on_ready:2@143"), "{log:?}");
}

// TODO(WP4 test port, B): round-3/4 SpotServe regressions and detection tests.
#[cfg(any())]
#[path = "tests_r3.rs"]
mod r3;

#[cfg(any())]
#[path = "tests_r4.rs"]
mod r4;

#[cfg(any())]
#[path = "tests_detect.rs"]
mod detect_tests;

// TODO(WP4 test port, B): PP, shrink and SpotServe/re-shard tests (B moves them to their own file).
#[cfg(any())]
mod pp_tests {
    use super::*;
    use crate::policy::VllmRestart;
    use inference_lab::request::Request;
    use spotlab_core::{
        Cutover, ExecutionKey, LaunchDecision, LaunchKey, LaunchRequest, LayoutId, PlanScope,
        PpActionError, PpActionId, PpActionOutcome, PpFailure, PpFailureCause, PpPhysicalLossKind,
        PpPlan, PpRetirement, PpStandbyAssignment, ReplicaPlan, ReplicaTarget, SlotTarget,
        UnavailReason,
    };

    #[derive(Default)]
    struct PpLog {
        failure: Vec<(Time, PpFailure)>,
        ready: Vec<(Time, ExecutionKey)>,
        drained: Vec<(Time, ExecutionKey)>,
        actions: Vec<PpActionOutcome>,
        legacy_failed: usize,
    }

    enum Command {
        Plans(Vec<PpPlan>),
        Assign(PpStandbyAssignment),
        Terminate(InstanceId),
        KillWorkers(InstanceId),
    }

    struct Policy {
        baseline: Option<VllmRestart>,
        log: Arc<Mutex<PpLog>>,
        commands: BTreeMap<u64, Command>,
    }

    impl RecoveryPolicy for Policy {
        fn name(&self) -> &'static str { "vllm_restart" }
        fn supports_pp(&self, _: Role) -> bool { true }
        fn on_notice(&mut self, c: &mut dyn Ctx, id: InstanceId, deadline: Time) {
            if let Some(p) = &mut self.baseline { p.on_notice(c, id, deadline); }
        }
        fn on_kill(&mut self, _: &mut dyn Ctx, _: InstanceId, _: &[RequestId], _: bool) {}
        fn on_ready(&mut self, _: &mut dyn Ctx, _: InstanceId) {}
        fn on_failed(&mut self, _: &mut dyn Ctx, _: &[FailedInfo]) {
            self.log.lock().unwrap().legacy_failed += 1;
        }
        fn on_pp_failure(&mut self, c: &mut dyn Ctx, f: &PpFailure) {
            self.log.lock().unwrap().failure.push((c.now(), f.clone()));
            if let Some(p) = &mut self.baseline { p.on_pp_failure(c, f); }
        }
        fn on_replica_ready(&mut self, c: &mut dyn Ctx, key: ExecutionKey) {
            self.log.lock().unwrap().ready.push((c.now(), key));
        }
        fn on_replica_drained(&mut self, c: &mut dyn Ctx, key: ExecutionKey) {
            self.log.lock().unwrap().drained.push((c.now(), key));
            if let Some(p) = &mut self.baseline { p.on_replica_drained(c, key); }
        }
        fn on_pp_action(&mut self, _: &mut dyn Ctx, _: PpActionId, result: &PpActionOutcome) {
            self.log.lock().unwrap().actions.push(result.clone());
        }
        fn on_timer(&mut self, c: &mut dyn Ctx, tag: u64) {
            match self.commands.remove(&tag).unwrap() {
                Command::Plans(ps) => for p in ps { c.reconfigure_pp(p).unwrap(); },
                Command::Assign(a) => { c.assign_pp_standby(a).unwrap(); }
                Command::Terminate(id) => c.terminate(id),
                Command::KillWorkers(id) => c.kill_workers(id),
            }
        }
    }

    type KillScript = BTreeMap<EventId, (Vec<InstanceId>, f64)>;
    struct KillEvents(Arc<KillScript>);

    impl spotlab_core::VictimModel for KillEvents {
        fn select(&mut self, ev: &PoolEvent, exposed: &[InstanceSlot], _: u64) -> Vec<InstanceId> {
            let victims = &self.0[&ev.id].0;
            for id in victims {
                assert!(exposed.iter().any(|s| s.instance == *id), "event {} victim {id} not exposed", ev.id.0);
            }
            victims.clone()
        }
        fn crn_keys(&self) -> &'static str { "fixture" }
    }

    impl NoticeModel for KillEvents {
        fn notice(&self, ev: &PoolEvent, _: &InstanceSlot, _: u64) -> Notice {
            Notice {
                lead_s: self.0[&ev.id].1,
                action: spotlab_core::DeadlineAction::Terminate,
                early_signal_s: None,
            }
        }
    }

    fn fixtures(width: usize) -> Fx {
        Fx {
            fleet: vec![active(Market::Spot); width],
            pp: Some(PpRoleSpec {
                layout: LayoutId(12), gpus_per_member: 1, stages: vec![WeightLoad::Fixed { s: 3.0 }; width],
                restart_s: 1.0, reload: PpReload::RemoteAll,
                local_bytes_per_s: None, deserialize_bytes_per_s: 100.0, retain_checkpoints: false, shrinks: Vec::new(), reshard: None,
            }),
            t_end: 40.0,
            ..Fx::default()
        }
    }

    fn scenario(
        mut fx: Fx, baseline: Option<ReplaceAt>, physical: &[(u64, Time, &[u64], f64)],
        timers: Vec<(Time, Command)>,
    ) -> (Driver, Arc<Mutex<PpLog>>) {
        let script = Arc::new(physical.iter().map(|&(id, _, victims, lead)| {
            (EventId(id), (victims.iter().copied().map(InstanceId).collect(), lead))
        }).collect());
        fx.events = physical.iter().map(|&(id, t, _, _)| ev(id, t, spot_pool(), 1.0)).collect();
        fx.victim = Some(Box::new(KillEvents(Arc::clone(&script))));
        fx.notice = Some(Arc::new(KillEvents(script)));
        let log = Arc::new(Mutex::new(PpLog::default()));
        let (times, commands): (Vec<_>, BTreeMap<_, _>) = timers.into_iter().enumerate()
            .map(|(k, (t, command))| ((t, k as u64), (k as u64, command))).unzip();
        let mut driver = driver(fx, Box::new(Policy {
            baseline: baseline.map(VllmRestart::new), log: Arc::clone(&log), commands,
        }));
        for (t, tag) in times {
            driver.ext_push(t, C_TIMER, tag, Ext::Timer { tag, subject: None });
        }
        (driver, log)
    }

    fn launch() -> SlotTarget {
        SlotTarget::Launch(LaunchRequest {
            role: Role::Aggregated, instance_type: TY.into(), market: Market::Spot,
            standby: false, weights_resident: false, purpose: spotlab_core::LaunchPurpose::Replacement,
        })
    }

    fn plan(target: ReplicaTarget, slots: Vec<SlotTarget>) -> PpPlan {
        PpPlan {
            role: Role::Aggregated, scope: PlanScope::Single, cutover: Cutover::WhenStopped,
            replicas: vec![ReplicaPlan { target, slots, layout: LayoutId(12) }],
        }
    }

    fn key(generation: u64) -> ExecutionKey {
        ExecutionKey { replica: ReplicaId(0), generation }
    }

    fn deadline(d: &mut Driver, id: u64, event: u64, at: Time) {
        let inst = InstanceId(id);
        if let Some(i) = d.insts.get_mut(&inst) { i.cause_event_id = Some(EventId(event)); }
        d.ext_push(at, C_KILL, id, Ext::Kill(inst));
    }

    fn before(d: &mut Driver, until: Time) {
        while let Some(t) = d.engine.next_queued_event_time().into_iter().chain(d.next_external()).min_by(f64::total_cmp) {
            if t >= until { break; }
            if d.engine.next_queued_event_time() == Some(t) {
                let o = d.engine.step().unwrap();
                d.now = o.time;
                d.dispatch_engine(o).unwrap();
            } else {
                d.external_step(t).unwrap();
            }
        }
    }

    fn victims(f: &PpFailure) -> Vec<(u64, Option<u64>, PpPhysicalLossKind)> {
        let PpFailureCause::PhysicalLoss { victims, head_lost: false } = &f.cause else { panic!("{f:?}") };
        victims.iter().map(|v| (v.instance.0, v.event.map(|e| e.0), v.kind)).collect()
    }

    #[test]
    fn join_fence_checks_due_init_starting_worker_and_notice() {
        for (pre_attached, lead) in [(false, 0.0), (true, 0.0), (true, 5.0)] {
            let mut fx = fixtures(2);
            fx.fleet.clear();
            fx.reqs = vec![(0.0, 32, 1)];
            let create = plan(ReplicaTarget::New, vec![launch(), launch()]);
            let (mut d, log) = scenario(fx, Some(ReplaceAt::Kill), &[(5, 9.0, &[1], lead)],
                vec![(0.0, Command::Plans(vec![create]))]);
            if pre_attached {
                before(&mut d, 9.0);
                d.engine.advance_to(9.0);
                d.now = 9.0;
                d.process_stages(9.0).unwrap();
                assert_eq!(d.engine.worker_state(WorkerId(0)), Some(WorkerState::Starting));
                assert!(!d.pool_active(0));
                assert_eq!(d.requests()[0].attempts, 0);
            }
            let d = d.run().unwrap().driver;
            let loss = &log.lock().unwrap().failure[0].1;
            assert_eq!(loss.failed_execution, Some(key(0)));
            assert!(matches!(loss.cause, PpFailureCause::Retirement(PpRetirement::StartupNotice)) == (lead > 0.0));
            assert_eq!(d.rt.events.iter().filter(|e| e.key == key(0) && e.transition == "joined").count(), 0);
            assert!(!d.rt.events.iter().any(|e| e.key == key(0) && e.transition == "attached") || pre_attached);
            assert!(d.requests()[0].obs.first_submit_t().unwrap() > 9.0);
            assert_no_dup_or_loss(&d);
        }
    }

    #[test]
    fn completion_at_loss_timestamp_commits_before_retirement() {
        let mut fx = fixtures(2);
        fx.reqs = vec![(0.0, 64, 1)];
        let (d, log) = scenario(fx, None, &[(2, 1.0, &[1], 0.0)], vec![]);
        let d = d.run().unwrap().driver;
        assert_no_dup_or_loss(&d);
        assert_eq!(d.requests()[0].first_commit_t, Some(1.0));
        assert!(log.lock().unwrap().failure[0].1.failed.is_empty());
    }

    fn queued_successor_at_boundary(lead: Time) -> Driver {
        let mut fx = fixtures(2);
        fx.max_num_seqs = 1;
        fx.reqs = vec![(0.0, 64, 1), (0.25, 64, 1)];
        let (d, _) = scenario(fx, Some(ReplaceAt::Kill), &[(2, 1.0, &[1], lead)], vec![]);
        let d = d.run().unwrap().driver;
        assert_no_dup_or_loss(&d);
        assert_eq!(d.requests()[0].first_commit_t, Some(1.0));
        let queued = &d.requests()[1];
        assert!(queued.release_t + f64::from(queued.obs.first_sched_s().unwrap()) > 1.0,
                "the queued request started on the old execution");
        d
    }

    // ---- PP package 3: stage-event timing through Driver::run (pp.md §8.4).

    /// P = 2 stage timing: τ = 0.5 (the fixed 1 s traversal split in two), no hop latency,
    /// 1 MB per row eager: a 64-token prompt sends 64 MB per hop.
    fn staged() -> inference_lab::simulation::PpTiming {
        inference_lab::simulation::PpTiming {
            stages: 2,
            depth: 2,
            hop_latency_s: 0.0,
            hop_flow_cap: None,
            hop_protocol: None,
            wire_bytes_per_row: 1_000_000,
            graph_mode: inference_lab::config::CudaGraphMode::None,
            capture_sizes: Vec::new(),
            split: inference_lab::simulation::StageSplit::Equal,
        }
    }

    /// One 64-token prompt on a staged P = 2 replica launched at t = 0 (so its NICs get the
    /// burst schedule) whose NICs drop from 1e9 to 1e8 B/s at `burst_s` after launch; `kill` =
    /// a zero-lead kill of member 1 at that time.
    fn nic_tie(burst_s: f64, kill: bool) -> (Driver, Arc<Mutex<PpLog>>) {
        staged_tie(1.0, burst_s, kill.then_some(burst_s))
    }

    /// [`nic_tie`] with traversal `traversal_s` and an optional zero-lead kill of member 1 at
    /// `kill_at`, the stage-event trace on.
    fn staged_tie(traversal_s: f64, burst_s: f64, kill_at: Option<f64>) -> (Driver, Arc<Mutex<PpLog>>) {
        let kill = kill_at.is_some();
        let mut fx = fixtures(2);
        fx.fleet.clear();
        fx.pp_timing = Some(staged());
        fx.pp_traversal_s = traversal_s;
        fx.net = Some((1e9, 1e9, 1e12));
        fx.nic_burst = Some(NicBurst { burst_bytes_per_s: 1e9, baseline_bytes_per_s: 1e8, burst_s });
        fx.reqs = vec![(0.0, 64, 1)];
        let create = plan(ReplicaTarget::New, vec![launch(), launch()]);
        let kills: Vec<(u64, Time, &[u64], f64)> =
            kill_at.map(|t| (2, t, &[1u64][..], 0.0)).into_iter().collect();
        let (mut d, log) = scenario(
            fx, kill.then_some(ReplaceAt::Kill), &kills, vec![(0.0, Command::Plans(vec![create]))],
        );
        d.engine.enable_pp_trace();
        let out = d.run().unwrap().driver;
        (out, log)
    }

    /// The submission time of the prompt's batch on the new replica (the burst never ends).
    fn staged_submit_t() -> f64 {
        let (d, _) = nic_tie(1e6, false);
        assert_no_dup_or_loss(&d);
        let r = &d.requests()[0];
        let t = r.obs.first_submit_t().unwrap();
        // Burst-rate hop: 64e6 / 1e9.
        assert!((r.first_commit_t.unwrap() - (t + 0.5 + 0.064 + 0.5)).abs() < 1e-9);
        t
    }

    #[test]
    fn pp_hop_tied_with_nic_cap_starts_at_the_baseline_rate() {
        // Stage 0 computes [t0, t0 + 0.5); the burst ends exactly then, as the hop becomes
        // ready: the cap change applies first and the hop runs 64e6 / 1e8 = 0.64 s.
        let t0 = staged_submit_t();
        let (d, _) = nic_tie(t0 + 0.5, false);
        assert_no_dup_or_loss(&d);
        assert!(d.trace.iter().any(|s| s == "nic_cap:0"), "{:?}", d.trace);
        let t = d.requests()[0].first_commit_t.unwrap();
        assert!((t - (t0 + 0.5 + 0.64 + 0.5)).abs() < 1e-9, "{t} {t0}");
    }

    #[test]
    fn pp_hop_started_before_the_nic_cap_keeps_its_rate() {
        // The hop starts at t0 + 0.5 at 1e9 B/s (0.064 s); the drop 0.02 s later leaves it.
        let t0 = staged_submit_t();
        let (d, _) = nic_tie(t0 + 0.52, false);
        assert_no_dup_or_loss(&d);
        assert!(d.trace.iter().any(|s| s == "nic_cap:0"), "{:?}", d.trace);
        let t = d.requests()[0].first_commit_t.unwrap();
        assert!((t - (t0 + 0.5 + 0.064 + 0.5)).abs() < 1e-9, "{t} {t0}");
    }

    #[test]
    fn pp_member_kill_with_a_private_partial_block_replays_cleanly() {
        // Codex review 2, item 1: an 8200-token hashed prompt chunks at 8192, so its second
        // chunk leaves block 512 partial (private) in flight when member 1 dies. The
        // resubmitted request re-prefills on the replacement with no stale private count.
        let t0 = staged_submit_t();
        let mut fx = fixtures(2);
        fx.fleet.clear();
        fx.pp_timing = Some(staged());
        fx.net = Some((1e9, 1e9, 1e12));
        fx.nic_burst = Some(NicBurst { burst_bytes_per_s: 1e9, baseline_bytes_per_s: 1e8, burst_s: 1e6 });
        fx.reqs = vec![(0.0, 8200, 2)];
        let create = plan(ReplicaTarget::New, vec![launch(), launch()]);
        let kills: Vec<(u64, Time, &[u64], f64)> = vec![(2, t0 + 0.25, &[1u64][..], 0.0)];
        let (d, log) = scenario(
            fx, Some(ReplaceAt::Kill), &kills, vec![(0.0, Command::Plans(vec![create]))],
        );
        let d = d.run().unwrap().driver;
        assert_no_dup_or_loss(&d);
        assert_eq!(log.lock().unwrap().failure.len(), 1);
        let r = &d.requests()[0];
        assert!(r.attempts >= 1 && r.first_commit_t.unwrap() > t0 + 1.0, "{:?}", r.first_commit_t);
        // Every live member's KV is whole again: the replay held and returned exactly its blocks.
        let free: Vec<u64> = (0..64).filter_map(|w| d.engine.worker_free_blocks(WorkerId(w))).collect();
        assert!(!free.is_empty() && free.iter().all(|&f| f == 2048), "{free:?}");
    }

    #[test]
    fn pp_kill_tied_with_hop_readiness_starts_no_hop_and_replays() {
        // Member 1 dies as stage 0 finishes: the killed execution starts no hop and never
        // commits; the request completes once, on the replacement execution.
        let t0 = staged_submit_t();
        let (d, log) = nic_tie(t0 + 0.5, true);
        assert_no_dup_or_loss(&d);
        let log = log.lock().unwrap();
        assert_eq!(log.failure[0].0, t0 + 0.5);
        assert_eq!(log.failure[0].1.failed_execution, Some(key(0)));
        let r = &d.requests()[0];
        assert!(r.first_commit_t.unwrap() > t0 + 1.64, "{:?}", r.first_commit_t);
        assert!(r.attempts >= 1);
    }

    #[test]
    fn pp_zero_compute_hop_completion_tied_with_kill_commits_nothing_on_the_old_execution() {
        // τ = 0 and a 0.064 s hop (64e6 B at 1e9 B/s): the old execution's hop finishes at
        // t0 + 0.064, exactly when member 1 dies. The stage-1 compute start is an intent
        // released after the kill settles: it never starts and nothing commits at t.
        let (probe, _) = staged_tie(0.0, 1e6, None);
        assert_no_dup_or_loss(&probe);
        let r = &probe.requests()[0];
        let t0 = r.obs.first_submit_t().unwrap();
        let t = t0 + 0.064;
        assert!((r.first_commit_t.unwrap() - t).abs() < 1e-9, "{:?} {t0}", r.first_commit_t);

        let (mut d, log) = staged_tie(0.0, 1e6, Some(t));
        assert_no_dup_or_loss(&d);
        {
            let log = log.lock().unwrap();
            assert_eq!(log.failure[0].0, t);
            assert_eq!(log.failure[0].1.failed_execution, Some(key(0)));
        }
        let trace = d.engine.take_pp_trace().unwrap();
        let old = trace.batches[0].worker_id;
        let first = &trace.batches[0];
        assert_eq!(first.submit, t0);
        assert_eq!(first.hops.len(), 1);
        assert_eq!(first.hops[0].end, Some(t), "{first:?}");
        for b in trace.batches.iter().filter(|b| b.worker_id == old) {
            assert!(b.retire.is_none(), "old execution retired {b:?}");
            assert!(b.computes.iter().all(|c| c.stage == 0), "stage 1 computed {b:?}");
        }
        // The only commit is on the replacement execution, after the kill.
        assert_eq!(trace.requests.len(), 1);
        let times = &trace.requests.values().next().unwrap().token_times;
        assert_eq!(times.len(), 1, "{times:?}");
        assert!(times[0] > t);
        assert!(trace.batches.iter().any(|b| b.worker_id != old && b.retire == Some(times[0])));
        let r = &d.requests()[0];
        assert!(r.first_commit_t.unwrap() > t && r.attempts >= 1);
    }

    #[test]
    fn pp_notice_at_batch_boundary_reroutes_queued_successor() {
        let d = queued_successor_at_boundary(20.0);
        assert!(d.requests()[1].recovery.iter().any(|m| m.kind == "reroute" && m.t == 1.0));
    }

    #[test]
    fn pp_zero_lead_kill_at_batch_boundary_prevents_queued_successor_start() {
        let d = queued_successor_at_boundary(0.0);
        assert_eq!(d.insts[&InstanceId(1)].end, Some((1.0, EndKind::ProviderKill)));
    }

    #[test]
    fn pp_recovery_path_tracks_nonrepresentative_physical_victims() {
        let cases: &[(&[(u64, Time, &[u64], f64)], &str, &str)] = &[
            (&[(1, 1.5, &[1], 18.5)], "noticed", "in_place"),
            (&[(1, 1.5, &[0], 18.5), (2, 3.0, &[1], 0.0)], "failed", "recomputed_at_kill"),
        ];
        for &(physical, mark, path) in cases {
            let mut fx = fixtures(2);
            fx.reqs = vec![(0.0, 64, 5)];
            let (d, _) = scenario(fx, Some(ReplaceAt::Kill), physical, vec![]);
            let d = d.run().unwrap().driver;
            assert_no_dup_or_loss(&d);
            let artifacts = d.artifacts(true);
            assert_eq!(artifacts.requests[0]["recovery_path"], path);
            assert_eq!(artifacts.summary["migrations"]["recovery_paths"][path], 1);
            assert!(d.requests()[0].recovery.iter().any(|m| m.kind == mark
                && m.instance == Some(InstanceId(1))));
        }
    }

    #[test]
    fn booting_member_nic_cap_is_fenced_on_death() {
        let mut fx = fixtures(2);
        fx.fleet.clear();
        fx.nic_burst = Some(NicBurst { burst_bytes_per_s: 1e9, baseline_bytes_per_s: 5e8, burst_s: 2.0 });
        let new = plan(ReplicaTarget::New, vec![launch(), launch()]);
        let (d, _) = scenario(fx, None, &[(2, 2.0, &[1], 0.0)], vec![(0.0, Command::Plans(vec![new]))]);
        let d = d.run().unwrap().driver;
        assert_eq!(d.insts[&InstanceId(1)].end, Some((2.0, EndKind::ProviderKill)));
        assert!(d.trace.iter().any(|s| s == "nic_cap:0"));
        assert!(!d.trace.iter().any(|s| s == "nic_cap:1"));
    }

    #[test]
    fn deadline_and_pool_losses_collect_one_original_execution() {
        let mut fx = fixtures(2);
        fx.reqs = vec![(0.0, 64, 20), (0.0, 64, 20)];
        let (d, log) = scenario(fx, Some(ReplaceAt::Kill), &[(90, 2.0, &[0], 2.0), (91, 4.0, &[1], 0.0)], vec![]);
        let d = d.run().unwrap().driver;
        let log = log.lock().unwrap();
        assert_eq!(log.failure.len(), 1);
        let (at, f) = &log.failure[0];
        assert_eq!(*at, 4.0);
        assert_eq!(f.failed_execution, Some(key(0)));
        assert_eq!(f.expected_repair, Some(key(1)));
        assert_eq!(victims(f), vec![(0, Some(90), PpPhysicalLossKind::ProviderKill), (1, Some(91), PpPhysicalLossKind::ProviderKill)]);
        assert_eq!(f.failed, d.requests().iter().map(|r| r.id.clone()).collect::<Vec<_>>());
        assert_eq!(d.rt.replicas[0].generation, 1);
        assert_eq!(d.trace.iter().filter(|s| s.starts_with("kill_report@")).count(), 1);
        for id in [0, 1] { assert_eq!(d.insts[&InstanceId(id)].end, Some((4.0, EndKind::ProviderKill))); }
        assert_eq!(log.legacy_failed, 0);
        assert_no_dup_or_loss(&d);
    }

    #[test]
    fn startup_losses_collect_without_worker_and_cancel_all_member_flows() {
        let mut fx = fixtures(2);
        fx.fleet.clear();
        fx.net = Some((100.0, 100.0, 100.0));
        fx.pp.as_mut().unwrap().stages.fill(WeightLoad::Flow {
            bytes: 10_000, fetches: 1, cap_bytes_per_s: Some(100.0), deser_s: 1.0,
        });
        let new = plan(ReplicaTarget::New, vec![launch(), launch()]);
        let (mut d, log) = scenario(fx, None, &[(91, 7.0, &[1], 0.0)], vec![(0.0, Command::Plans(vec![new]))]);
        before(&mut d, 7.0);
        deadline(&mut d, 0, 90, 7.0);
        let d = d.run().unwrap().driver;
        let log = log.lock().unwrap();
        assert_eq!(log.failure.len(), 1);
        let f = &log.failure[0].1;
        assert_eq!(f.failed_execution, Some(key(0)));
        assert_eq!(victims(f), vec![(0, Some(90), PpPhysicalLossKind::ProviderKill), (1, Some(91), PpPhysicalLossKind::ProviderKill)]);
        assert!(f.failed.is_empty());
        assert!(d.rt.worker_to_exec.is_empty());
        assert_eq!(d.flows.len(), 2);
        assert!(d.flows.iter().all(|f| f.cancelled && f.end == Some(7.0) && f.moved == Some(100)));
    }

    #[test]
    fn startup_donor_loss_is_attributed_and_cancels_the_read() {
        let mut fx = fixtures(2);
        let mut donor = standby(Market::Spot);
        donor.weights_resident = false;
        fx.fleet = vec![donor];
        fx.net = Some((100.0, 100.0, 100.0));
        fx.pp.as_mut().unwrap().stages.fill(WeightLoad::Flow {
            bytes: 10_000, fetches: 1, cap_bytes_per_s: Some(100.0), deser_s: 1.0,
        });
        let (mut d, log) = scenario(fx, None, &[(4, 7.0, &[0], 0.0)],
            vec![(0.0, Command::Plans(vec![plan(ReplicaTarget::New, vec![launch(), launch()])]))]);
        d.rt.source_fixture.insert((Role::Aggregated, 1), InstanceId(0));
        let d = d.run().unwrap().driver;
        let f = &log.lock().unwrap().failure[0].1;
        assert_eq!(victims(f), vec![(0, Some(4), PpPhysicalLossKind::ProviderKill)]);
        assert!(f.failed.is_empty());
        assert!(d.flows.iter().any(|f| f.src == "node:0" && f.cancelled && f.moved.unwrap() > 0));
        assert!(d.flows.iter().all(|f| f.cancelled));
    }

    #[test]
    fn reservation_loss_alone_and_tied_with_an_execution_loss() {
        for tied in [false, true] {
            let mut fx = fixtures(2);
            fx.reqs = vec![(0.0, 64, 5)];
            let (mut d, log) = scenario(fx, Some(ReplaceAt::Notice), &[(1, 1.5, &[1], 14.0), (2, 3.0, &[2], 0.0)], vec![]);
            if tied { deadline(&mut d, 0, 90, 3.0); }
            let d = d.run().unwrap().driver;
            let log = log.lock().unwrap();
            assert_eq!(d.insts[&InstanceId(2)].end, Some((3.0, EndKind::ProviderKill)));
            assert_eq!(d.rt.replicas[0].generation, 1);
            let members = &d.rt.replicas[0].members;
            assert!(!members.iter().any(|m| m.instance == InstanceId(2)));
            if tied {
                assert_eq!(log.failure.len(), 1);
                assert_eq!(victims(&log.failure[0].1), vec![(0, Some(90), PpPhysicalLossKind::ProviderKill)]);
                assert_eq!(log.failure[0].1.failed.len(), 1);
                assert!(log.drained.is_empty());
                assert_eq!(d.insts.len(), 5);
                assert_eq!(d.insts[&InstanceId(0)].end, Some((3.0, EndKind::ProviderKill)));
            } else {
                assert!(log.failure.is_empty());
                assert_eq!(log.drained, vec![(5.0, key(1))]);
                assert_eq!(d.insts.len(), 4);
                assert_eq!(members[0].instance, InstanceId(0));
            }
            assert_no_dup_or_loss(&d);
        }
    }

    #[test]
    fn graceful_notice_drain_runs_retained_decode_and_reroutes_unstarted() {
        let mut fx = fixtures(2);
        fx.max_num_seqs = 1;
        fx.reqs = vec![(0.0, 64, 5), (0.2, 64, 1), (2.0, 64, 1)];
        let (d, log) = scenario(fx, Some(ReplaceAt::Kill), &[(1, 1.5, &[1], 20.0)], vec![]);
        let d = d.run().unwrap().driver;
        assert_no_dup_or_loss(&d);
        let log = log.lock().unwrap();
        assert_eq!(log.drained, vec![(5.0, key(1))]);
        assert!(log.failure.is_empty());
        assert_eq!(d.requests()[0].last_commit_t, Some(5.0));
        assert!(d.requests()[1].recovery.iter().any(|r| r.kind == "reroute"));
        assert!(d.requests()[1..].iter().all(|r| r.first_token_t.unwrap() > 5.0 && r.instance != Some(InstanceId(1))));
        assert_eq!(d.requests()[2].attempts, 1);
    }

    #[test]
    fn prebooted_repair_loads_once_before_after_or_at_authorization() {
        for boot in [2.0, 4.0, 6.0] {
            let mut fx = fixtures(2);
            fx.lifecycle.boot_s = boot;
            fx.detect_s = 2.0;
            fx.reqs = vec![(0.0, 64, 10)];
            let (d, log) = scenario(fx, Some(ReplaceAt::Notice), &[(1, 1.0, &[1], 22.0), (2, 3.0, &[0], 0.0)], vec![]);
            let d = d.run().unwrap().driver;
            let inst = &d.insts[&InstanceId(2)];
            let loads: Vec<_> = inst.phys.timeline.transitions.iter().filter(|(_, s)| *s == LifecycleState::LoadingWeights).collect();
            assert_eq!(loads, vec![&((1.0_f64 + boot).max(5.0), LifecycleState::LoadingWeights)]);
            assert_eq!(d.rt.replicas[0].members[1].instance, InstanceId(2));
            assert_eq!(d.insts.len(), 4);
            let log = log.lock().unwrap();
            assert_eq!(log.failure.len(), 1);
            assert_eq!(log.failure[0].0, 5.0);
            assert!(log.drained.is_empty());
            assert_eq!(log.ready.len(), 1);
            assert_no_dup_or_loss(&d);
        }
    }

    #[test]
    fn aborted_standby_assignment_can_be_reused_for_pp_load_and_init() {
        let mut fx = fixtures(2);
        let mut spare = standby(Market::Spot);
        spare.weights_resident = false;
        fx.fleet = vec![spare];
        let stand = |generation| Command::Assign(PpStandbyAssignment {
            execution: key(generation), slot: 0, instance: InstanceId(0),
        });
        let (d, log) = scenario(fx, None, &[(1, 2.0, &[1], 0.0)], vec![
            (0.0, Command::Plans(vec![plan(ReplicaTarget::New, vec![SlotTarget::Vacant, launch()])])),
            (1.0, stand(0)),
            (3.0, Command::Plans(vec![plan(ReplicaTarget::Existing(key(1)), vec![SlotTarget::Vacant, launch()])])),
            (4.0, stand(1)),
        ]);
        let d = d.run().unwrap().driver;
        let inst = &d.insts[&InstanceId(0)];
        assert!(!inst.standby);
        assert!(inst.promoted_s.is_some());
        let states = &inst.phys.timeline.transitions;
        assert!(states.contains(&(2.0, LifecycleState::Standby)));
        assert!(states.contains(&(1.0, LifecycleState::LoadingWeights)));
        assert!(states.contains(&(4.0, LifecycleState::LoadingWeights)));
        assert!(states.iter().any(|(_, s)| *s == LifecycleState::Initializing));
        assert_eq!(log.lock().unwrap().actions.len(), 4);
    }

    struct RefuseUntil(Time);

    impl Availability for RefuseUntil {
        fn on_event(&mut self, _: &PoolEvent) -> WindowOutcome { WindowOutcome::NotApplicable }
        fn can_launch(&mut self, t: Time, _: &LaunchKey, _: u32) -> LaunchDecision {
            if t >= self.0 { LaunchDecision::Now } else {
                LaunchDecision::Unavailable { until: self.0, reason: UnavailReason::Cap, window_event: None }
            }
        }
    }

    #[test]
    fn new_replica_launches_all_slots_with_one_retry_and_coordinated_init() {
        let mut fx = fixtures(2);
        fx.fleet.clear();
        fx.availability = Some(Box::new(RefuseUntil(4.0)));
        let (d, log) = scenario(fx, None, &[], vec![(0.0, Command::Plans(vec![plan(ReplicaTarget::New, vec![launch(), launch()])]))]);
        let d = d.run().unwrap().driver;
        assert_eq!(log.lock().unwrap().ready, vec![(13.0, key(0))]);
        assert_eq!(d.insts.len(), 2);
        assert_eq!(d.events.iter().filter(|e| e.kind == "launch_unavailable").count(), 2);
        assert!(d.insts.values().all(|i| i.running_s == Some(4.0) && i.ready_s == Some(13.0)));
    }

    fn report(d: &Driver, index: usize, worker: Option<WorkerId>, reason: FailureReason) -> FailedRequest {
        let r = &d.requests()[index];
        let mut request = Request::new(r.id.0.clone(), 0, r.release_t, r.input_tokens, r.output_tokens);
        request.submission_attempt = r.attempts;
        request.num_output_tokens = r.committed;
        request.first_token_time = r.first_token_t;
        FailedRequest { request, worker, pool: 0, reason, time: d.now }
    }

    fn step(d: &Driver, worker_event: Option<WorkerEvent>, failed: Vec<FailedRequest>) -> StepOutcome {
        StepOutcome {
            time: d.now, kind: StepKind::WorkerRemoved, worker_event, failed, iteration: None,
            completions: vec![], committed: vec![], cancelled: vec![], flow_completions: vec![],
            migrations: vec![], handoffs: vec![],
        }
    }

    #[test]
    fn replay_hold_survives_duplicate_deferred_resubmit_timeout_and_superseding_generation() {
        let mut fx = fixtures(2);
        fx.fleet.extend(vec![active(Market::OnDemand); 2]);
        fx.detect_s = 5.0;
        fx.reqs = vec![(0.0, 64, 10), (0.0, 64, 10), (0.1, 64, 10)];
        fx.max_num_seqs = 1;
        fx.t_abandon = 4.0;
        let repair = plan(ReplicaTarget::Existing(key(1)), vec![SlotTarget::KeepReservation(InstanceId(0)), launch()]);
        let (mut d, log) = scenario(fx, None, &[(1, 2.0, &[1], 0.0)], vec![
            (3.0, Command::Plans(vec![repair])), (4.0, Command::Terminate(InstanceId(4))),
        ]);
        before(&mut d, 3.0);
        let held: Vec<_> = d.requests().iter().enumerate().filter(|(_, r)| r.status == Status::HeldFailed)
            .map(|(i, r)| (i, r.id.clone())).collect();
        assert!(!held.is_empty());
        let duplicate = report(&d, held[0].0, Some(WorkerId(0)), FailureReason::WorkerKilled);
        d.dispatch_engine(step(&d, None, vec![duplicate.clone()])).unwrap();
        d.dispatch(None, |_, c| c.resubmit(&[held[0].1.clone()], c.now())).unwrap();
        for (i, _) in &held { assert_eq!(d.requests()[*i].status, Status::HeldFailed); }
        before(&mut d, 8.0);
        assert_eq!(d.rt.replicas[0].generation, 2);
        assert!(log.lock().unwrap().failure.iter().any(|(t, f)| *t == 7.0
            && f.failed_execution == Some(key(0)) && f.expected_repair.is_none()));
        d.dispatch_engine(step(&d, None, vec![duplicate])).unwrap();
        let d = d.run().unwrap().driver;
        assert!(d.requests().iter().any(|r| r.status == Status::TimedOut && r.attempts == 1));
        assert!(d.requests().iter().any(|r| r.status == Status::Completed && r.attempts == 2));
        assert!(d.requests().iter().all(|r| r.attempts <= 2));
    }

    /// arch §8.9, aligned with legacy `[policy].detect_s`: `pp_detect_s` delays only zero-lead
    /// provider kills. A kill at a noticed deadline (lead 3 s: notice at 2, kill at 5) reaches
    /// the policy at the kill; a zero-lead kill at 2 reaches it at 2 + 5. Meanwhile the dead
    /// PP worker stays routable and inert: a request arriving at 3 is routed to it, parks, and
    /// fails with the loss at the detection (7), then completes on the repaired replica.
    #[test]
    fn pp_detect_s_delays_only_zero_lead_kills_and_keeps_the_dead_worker_routable() {
        for lead in [3.0, 0.0] {
            let mut fx = fixtures(2);
            fx.detect_s = 5.0;
            fx.reqs = vec![(0.0, 64, 2000), (3.0, 64, 4)];
            fx.t_end = 200.0;
            let (d, log) = scenario(fx, Some(ReplaceAt::Kill), &[(1, 2.0, &[1], lead)], vec![]);
            let d = d.run().unwrap().driver;
            assert_no_dup_or_loss(&d);
            let log = log.lock().unwrap();
            let physical: Vec<_> = log.failure.iter()
                .filter(|(_, f)| matches!(f.cause, PpFailureCause::PhysicalLoss { .. })).collect();
            assert_eq!(physical.len(), 1, "{:?}", log.failure);
            let (t, f) = physical[0];
            let late = &d.requests()[1];
            if lead > 0.0 {
                assert_eq!((*t, f.occurred_at, f.detect_at), (5.0, 5.0, 5.0));
                assert_eq!(f.failed, vec![d.requests()[0].id.clone()]);
                assert_eq!(late.attempts, 1);
            } else {
                assert_eq!((*t, f.occurred_at, f.detect_at), (7.0, 2.0, 7.0));
                let mut want = vec![d.requests()[0].id.clone(), late.id.clone()];
                want.sort();
                assert_eq!(f.failed, want);
                assert_eq!(late.attempts, 2);
                assert!(late.recovery.iter().any(|m| m.kind == "failed" && m.t == 7.0), "{:?}", late.recovery);
                assert!(late.first_token_t.unwrap() > 7.0);
            }
            assert_eq!(late.status, Status::Completed);
        }
    }

    /// Review fix: every pending PP detection extends the tail, not only one with a dead
    /// routable worker. PP2, pp_detect_s = 10, no requests, `t_end` = 25: member 1 is killed
    /// with zero lead at 2 (detected at 12), its replacement (2) boots at 17 and is killed with
    /// zero lead at 18.5 while loading (no worker yet). That startup loss is detected at 28.5,
    /// after `t_end`, with nothing else pending: the run still reaches it.
    #[test]
    fn pp_startup_loss_detection_without_worker_extends_the_tail() {
        let mut fx = fixtures(2);
        fx.detect_s = 10.0;
        fx.reqs = vec![];
        fx.t_end = 25.0;
        let (d, log) = scenario(fx, Some(ReplaceAt::Kill), &[(1, 2.0, &[1], 0.0), (2, 18.5, &[2], 0.0)], vec![]);
        let out = d.run().unwrap();
        let log = log.lock().unwrap();
        let times: Vec<(Time, Time)> = log.failure.iter().map(|(t, f)| (*t, f.occurred_at)).collect();
        assert_eq!(times, vec![(12.0, 2.0), (28.5, 18.5)], "{:?}", log.failure);
        assert!(out.sim_end >= 28.5, "{}", out.sim_end);
        assert_eq!(out.driver.insts[&InstanceId(2)].end, Some((18.5, EndKind::ProviderKill)));
    }

    #[test]
    fn deferred_terminate_and_kill_workers_have_distinct_causes() {
        for user in [false, true] {
            let mut fx = fixtures(2);
            fx.detect_s = 9.0;
            fx.reqs = vec![(0.0, 64, 5)];
            let action = if user { Command::Terminate(InstanceId(1)) } else { Command::KillWorkers(InstanceId(1)) };
            let (d, log) = scenario(fx, Some(ReplaceAt::Kill), &[], vec![(2.0, action)]);
            let d = d.run().unwrap().driver;
            let log = log.lock().unwrap();
            assert_eq!(log.failure.len(), 1);
            assert_eq!(log.legacy_failed, 0);
            let (t, f) = &log.failure[0];
            assert_eq!(*t, 2.0);
            assert_eq!(f.failed.len(), 1);
            if user {
                assert_eq!(d.insts[&InstanceId(1)].end, Some((2.0, EndKind::UserTerminate)));
                assert_eq!(victims(f), vec![(1, None, PpPhysicalLossKind::UserTerminate)]);
            } else {
                assert_eq!(f.cause, PpFailureCause::Retirement(PpRetirement::PolicyKillWorkers));
                assert!(d.insts[&InstanceId(1)].alive());
            }
            assert_no_dup_or_loss(&d);
        }
    }

    #[test]
    fn workerless_request_report_replays_without_membership_repair() {
        let mut fx = fixtures(2);
        fx.reqs = vec![(0.0, 64, 1)];
        let (mut d, log) = scenario(fx, Some(ReplaceAt::Kill), &[], vec![]);
        d.pull_sources(0.0).unwrap();
        d.buf.pending.clear();
        let request = &mut d.buf.reqs[0];
        request.status = Status::InEngine;
        request.attempts = 1;
        request.obs.on_submit(0.0);
        let failure = report(&d, 0, None, FailureReason::NoWorker);
        d.dispatch_engine(step(&d, None, vec![failure.clone(), failure])).unwrap();
        let d = d.run().unwrap().driver;
        let log = log.lock().unwrap();
        assert_eq!(log.failure.len(), 1);
        let (t, f) = &log.failure[0];
        assert_eq!(*t, 0.0);
        assert_eq!(f.cause, PpFailureCause::RequestFailure(FailKind::NoWorker));
        assert!(f.expected_repair.is_none() && f.failed_execution.is_none());
        assert_eq!(d.rt.replicas[0].generation, 0);
        assert_eq!(d.requests()[0].attempts, 2);
        assert_no_dup_or_loss(&d);
    }

    #[test]
    fn competing_deferred_plans_reject_stale_without_double_reserving() {
        let mut fx = fixtures(2);
        fx.fleet.clear();
        let repair = plan(ReplicaTarget::Existing(key(1)), vec![launch(), SlotTarget::KeepReservation(InstanceId(1))]);
        let (d, log) = scenario(fx, None, &[(1, 2.0, &[0], 0.0)], vec![
            (0.0, Command::Plans(vec![plan(ReplicaTarget::New, vec![launch(), launch()])])),
            (3.0, Command::Plans(vec![repair.clone(), repair])),
        ]);
        let d = d.run().unwrap().driver;
        assert_eq!(d.insts.len(), 3);
        let log = log.lock().unwrap();
        assert_eq!(log.actions[1], PpActionOutcome::Applied { keys: vec![key(1)], transaction: None });
        assert_eq!(log.actions[2], PpActionOutcome::Rejected(PpActionError::StaleGeneration));
        assert_eq!(log.ready.len(), 1);
    }

    #[test]
    fn death_during_coordinated_init_invalidates_all_member_readiness() {
        let mut fx = fixtures(2);
        fx.fleet.clear();
        fx.pp.as_mut().unwrap().restart_s = 4.0;
        let new = plan(ReplicaTarget::New, vec![launch(), launch()]);
        let (d, log) = scenario(fx, Some(ReplaceAt::Kill), &[(1, 10.0, &[1], 0.0)], vec![(0.0, Command::Plans(vec![new]))]);
        let d = d.run().unwrap().driver;
        assert_eq!(log.lock().unwrap().ready, vec![(22.0, key(1))]);
        assert!(d.rt.events.iter().all(|e| e.key != key(0) || e.transition != "attached"));
        assert_eq!(d.rt.replicas[0].members[0].instance, InstanceId(0));
        assert_eq!(d.insts.len(), 3);
    }

    #[test]
    fn stale_removal_cannot_change_reattached_replica_or_attribution() {
        let (d, _) = scenario(fixtures(2), Some(ReplaceAt::Kill), &[(1, 1.0, &[0], 0.0)], vec![]);
        let mut d = d.run().unwrap().driver;
        assert_eq!(d.worker_instance(WorkerId(0)), Some(InstanceId(0)));
        assert_eq!(d.worker_instance(WorkerId(1)), Some(InstanceId(2)));
        let removal = WorkerEvent::Removed { pool: 0, worker: WorkerId(0), killed: false, preemptions: 0 };
        d.dispatch_engine(step(&d, Some(removal), vec![])).unwrap();
        assert_eq!(d.rt.replicas[0].key(), key(1));
        assert!(d.inst_workers(InstanceId(1)).contains(&WorkerId(1)));
        assert_eq!(d.rt_historical_view(ReplicaId(0), InstanceId(0)).unwrap().generation, 0);
        assert_eq!(d.engine.worker_state(WorkerId(1)), Some(WorkerState::Active));
    }

    #[test]
    fn physical_loss_takes_precedence_over_a_same_time_startup_notice() {
        let mut fx = fixtures(2);
        fx.fleet.clear();
        let new = plan(ReplicaTarget::New, vec![launch(), launch()]);
        let (d, log) = scenario(fx, None, &[(1, 7.0, &[0], 3.0), (2, 7.0, &[1], 0.0)],
            vec![(0.0, Command::Plans(vec![new]))]);
        let d = d.run().unwrap().driver;
        let log = log.lock().unwrap();
        assert_eq!(log.failure.len(), 1);
        assert_eq!(victims(&log.failure[0].1), vec![(1, Some(2), PpPhysicalLossKind::ProviderKill)]);
        assert_eq!(d.insts[&InstanceId(0)].end, Some((10.0, EndKind::ProviderKill)));
        assert_eq!(d.rt.replicas[0].generation, 1);
    }

    #[test]
    fn local_reload_requires_confirmed_stage_checkpoint_and_charges_deserialize() {
        for reload in [PpReload::LocalSurvivors, PpReload::RemoteAll] {
            let mut fx = fixtures(2);
            fx.net = Some((100.0, 100.0, 100.0));
            let pp = fx.pp.as_mut().unwrap();
            pp.reload = reload;
            pp.local_bytes_per_s = Some(1000.0);
            pp.deserialize_bytes_per_s = 10.0;
            pp.stages.fill(WeightLoad::Flow {
                bytes: 100, fetches: 1, cap_bytes_per_s: Some(100.0), deser_s: 0.5,
            });
            let (d, log) = scenario(fx, Some(ReplaceAt::Kill), &[(1, 1.0, &[1], 0.0)], vec![]);
            let d = d.run().unwrap().driver;
            let log = log.lock().unwrap();
            if reload == PpReload::LocalSurvivors {
                assert_eq!(d.flows.len(), 1);
                assert_eq!(log.ready, vec![(12.0, key(1))]);
            } else {
                assert_eq!(d.flows.len(), 2);
                assert_eq!(log.ready, vec![(8.5, key(1))]);
            }
            assert!(d.flows.iter().any(|f| f.instance == InstanceId(2)));
            assert!(d.insts[&InstanceId(2)].checkpoints.is_empty());
        }
    }

    #[test]
    fn configured_pp1_uses_membership_and_v3_output_at_every_level() {
        let dir = std::env::temp_dir().join(format!("spotlab-pp-output-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut history = None;
        for level in [observe::Level::Minimal, observe::Level::Standard, observe::Level::Full] {
            let (mut d, _) = scenario(fixtures(1), Some(ReplaceAt::Kill), &[(1, 1.0, &[0], 0.0)], vec![]);
            d.set_outputs_level(level);
            let d = d.run().unwrap().driver;
            let summary = d.artifacts(false).summary;
            assert_eq!(summary["replicas"]["aggregated"]["serving_replica_s_by_p"]["1"], json!(31.0));
            assert_eq!(summary["replicas"]["aggregated"]["reconfiguring_replica_s"], json!(9.0));
            assert_eq!(d.rt.replicas[0].key(), key(1));
            d.write_outputs(&dir, "fixture").unwrap();
            let o: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("outputs.json")).unwrap()).unwrap();
            assert_eq!(o["schema"], "outputs.v3");
            assert_eq!(o["files"]["replica_events.parquet"]["rows"], json!(6));
            let bytes = std::fs::read(dir.join("replica_events.parquet")).unwrap();
            if let Some(prev) = &history { assert_eq!(prev, &bytes); }
            history = Some(bytes);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// PP recovery option (c), `pp_shrink_restart` (pp.md §6.5 "Restart smaller on survivors").
    mod shrink {
        use super::*;
        use crate::policy::{PpRestore, PpShrinkRestart, ShrinkParams};

        struct Logged<P: RecoveryPolicy> { inner: P, log: Arc<Mutex<PpLog>> }

        impl<P: RecoveryPolicy> RecoveryPolicy for Logged<P> {
            fn name(&self) -> &'static str { self.inner.name() }
            fn supports_pp(&self, r: Role) -> bool { self.inner.supports_pp(r) }
            fn on_notice(&mut self, c: &mut dyn Ctx, id: InstanceId, d: Time) { self.inner.on_notice(c, id, d) }
            fn on_kill(&mut self, c: &mut dyn Ctx, id: InstanceId, f: &[RequestId], z: bool) { self.inner.on_kill(c, id, f, z) }
            fn on_ready(&mut self, c: &mut dyn Ctx, id: InstanceId) { self.inner.on_ready(c, id) }
            fn on_timer(&mut self, c: &mut dyn Ctx, tag: u64) { self.inner.on_timer(c, tag) }
            fn on_failed(&mut self, _: &mut dyn Ctx, _: &[FailedInfo]) { self.log.lock().unwrap().legacy_failed += 1; }
            fn on_pp_failure(&mut self, c: &mut dyn Ctx, f: &PpFailure) {
                self.log.lock().unwrap().failure.push((c.now(), f.clone()));
                self.inner.on_pp_failure(c, f);
            }
            fn on_replica_ready(&mut self, c: &mut dyn Ctx, key: ExecutionKey) {
                self.log.lock().unwrap().ready.push((c.now(), key));
                self.inner.on_replica_ready(c, key);
            }
            fn on_replica_drained(&mut self, c: &mut dyn Ctx, key: ExecutionKey) {
                self.log.lock().unwrap().drained.push((c.now(), key));
                self.inner.on_replica_drained(c, key);
            }
            fn on_pp_action(&mut self, c: &mut dyn Ctx, id: PpActionId, r: &PpActionOutcome) {
                self.log.lock().unwrap().actions.push(r.clone());
                self.inner.on_pp_action(c, id, r);
            }
        }

        /// PP4 with prevalidated narrower layouts of `widths` (ids 100 x width + 12).
        fn fx4(widths: &[usize]) -> Fx {
            let mut fx = fixtures(4);
            let pp = fx.pp.as_mut().unwrap();
            pp.shrinks = widths.iter().map(|&w| crate::driver::PpShrinkSpec {
                layout: LayoutId(100 * w as u64 + 12),
                stages: vec![WeightLoad::Fixed { s: 3.0 }; w],
            }).collect();
            fx
        }

        fn run(
            fx: Fx, policy: Option<ShrinkParams>, physical: &[(u64, Time, &[u64], f64)],
        ) -> (Driver, Arc<Mutex<PpLog>>) {
            run_at(fx, policy, physical, ReplaceAt::Kill)
        }

        fn run_at(
            mut fx: Fx, policy: Option<ShrinkParams>, physical: &[(u64, Time, &[u64], f64)], at: ReplaceAt,
        ) -> (Driver, Arc<Mutex<PpLog>>) {
            let script = Arc::new(physical.iter().map(|&(id, _, victims, lead)| {
                (EventId(id), (victims.iter().copied().map(InstanceId).collect(), lead))
            }).collect());
            fx.events = physical.iter().map(|&(id, t, _, _)| ev(id, t, spot_pool(), 1.0)).collect();
            fx.victim = Some(Box::new(KillEvents(Arc::clone(&script))));
            fx.notice = Some(Arc::new(KillEvents(script)));
            let log = Arc::new(Mutex::new(PpLog::default()));
            let inner: Box<dyn RecoveryPolicy> = match policy {
                Some(p) => Box::new(Logged { inner: PpShrinkRestart::new(at, p), log: Arc::clone(&log) }),
                None => Box::new(Logged { inner: VllmRestart::new(at), log: Arc::clone(&log) }),
            };
            let d = driver(fx, inner).run().unwrap().driver;
            (d, log)
        }

        fn widths(d: &Driver) -> Vec<(Time, &'static str, usize)> {
            d.rt.events.iter().map(|e| (e.time, e.transition, e.width)).collect()
        }

        fn by_p(d: &Driver) -> serde_json::Value {
            d.artifacts(false).summary["replicas"]["aggregated"].clone()
        }

        fn joined(d: &Driver) -> Vec<(Time, usize)> {
            widths(d).into_iter().filter(|e| e.1 == "joined").map(|e| (e.0, e.2)).collect()
        }

        /// Closed form, PP4, one member lost at t = 5 with detection 0: (a) restarts at P = 4
        /// after pending + boot (5 s) + load (3 s) + init (1 s), joining at 14 s; (c) serves
        /// P = 3 after reload + init (4 s, at 9 s), then restores when the replacement boots
        /// (10 s; drain of an idle engine is immediate): load + init again, P = 4 at 14 s.
        #[test]
        fn pp4_member_loss_shrinks_then_restores_versus_full_restart() {
            let (a, alog) = run(fx4(&[3]), None, &[(1, 5.0, &[1], 0.0)]);
            let (c, clog) = run(fx4(&[3]), Some(ShrinkParams::default()), &[(1, 5.0, &[1], 0.0)]);
            assert_eq!(alog.lock().unwrap().ready, vec![(14.0, key(1))]);
            assert_eq!(by_p(&a)["serving_replica_s_by_p"], json!({ "4": 31.0 }));
            assert_eq!(by_p(&a)["reconfiguring_replica_s"], json!(9.0));
            assert_eq!(clog.lock().unwrap().ready, vec![(9.0, key(1)), (14.0, key(2))]);
            assert_eq!(joined(&c), vec![(0.0, 4), (9.0, 3), (14.0, 4)], "{:?}", widths(&c));
            assert!(widths(&c).contains(&(10.0, "drained", 3)), "{:?}", widths(&c));
            assert_eq!(by_p(&c)["serving_replica_s_by_p"], json!({ "3": 1.0, "4": 31.0 }));
            assert_eq!(by_p(&c)["reconfiguring_replica_s"], json!(8.0));
            // Survivors keep stage order on P' = 3, then return to their planned slots.
            let members = |d: &Driver, k: ExecutionKey| d.rt.worker_to_exec.values().find(|s| s.key == k)
                .map(|s| s.members.iter().map(|m| m.instance.0).collect::<Vec<_>>()).unwrap();
            assert_eq!(members(&c, key(1)), vec![0, 2, 3]);
            assert_eq!(members(&c, key(2)), vec![0, 4, 2, 3]);
            assert_eq!(c.rt.worker_to_exec.values().find(|s| s.key == key(1)).unwrap().layout, LayoutId(312));
            // One replacement each; (c) holds it as an idle standby from boot to restore.
            assert_eq!(a.insts.len(), 5);
            assert_eq!(c.insts.len(), 5);
            assert!(clog.lock().unwrap().actions.iter().all(|r| matches!(r, PpActionOutcome::Applied { .. })));
        }

        /// Availability keyed by launch namespace: standby keys are refused until `0`, active
        /// keys launch at once (a policy that launches in the other namespace diverges).
        struct RefuseStandbyUntil(Time);

        impl Availability for RefuseStandbyUntil {
            fn on_event(&mut self, _: &PoolEvent) -> WindowOutcome { WindowOutcome::NotApplicable }
            fn can_launch(&mut self, t: Time, k: &LaunchKey, _: u32) -> LaunchDecision {
                if t >= self.0 || matches!(k.key_ns, spotlab_core::KeyNs::Active(_)) { LaunchDecision::Now } else {
                    LaunchDecision::Unavailable { until: self.0, reason: UnavailReason::Cap, window_event: None }
                }
            }
        }

        /// No prevalidated layout for the survivor count: identical to `vllm_restart` (events,
        /// summary, requests, instances and their launch namespaces), under `replace_at` kill
        /// and notice (2 s lead), with and without namespace-keyed availability.
        #[test]
        fn infeasible_shrink_is_the_baseline() {
            for (shrinks, victims) in [(&[][..], &[1u64][..]), (&[3][..], &[1, 2][..])] {
                for (at, lead) in [(ReplaceAt::Kill, 0.0), (ReplaceAt::Notice, 2.0)] {
                    for keyed in [false, true] {
                        let mk = || {
                            let mut f = fx4(shrinks);
                            f.reqs = vec![(0.0, 64, 20), (2.0, 64, 20)];
                            if keyed {
                                f.availability = Some(Box::new(RefuseStandbyUntil(20.0)));
                            }
                            f
                        };
                        let (a, _) = run_at(mk(), None, &[(1, 5.0, victims, lead)], at);
                        let (c, _) = run_at(mk(), Some(ShrinkParams::default()), &[(1, 5.0, victims, lead)], at);
                        let case = format!("{shrinks:?} {victims:?} {at:?} keyed={keyed}");
                        assert_eq!(widths(&a), widths(&c), "{case}");
                        assert_eq!(by_p(&a), by_p(&c), "{case}");
                        let done = |d: &Driver| d.requests().iter()
                            .map(|r| (r.id.clone(), r.attempts, r.obs.first_submit_t())).collect::<Vec<_>>();
                        assert_eq!(done(&a), done(&c), "{case}");
                        let insts = |d: &Driver| d.insts.iter()
                            .map(|(id, i)| (id.0, i.launched_standby, i.launched_s, i.ready_s)).collect::<Vec<_>>();
                        assert_eq!(insts(&a), insts(&c), "{case}");
                        assert_no_dup_or_loss(&c);
                    }
                }
            }
        }

        /// Review fix: a restore interrupted during init keeps the replacement standby. PP4,
        /// member 1 lost at 5: P' = 3 joins at 9 ([0,2,3]); standby 4 boots at 10, the idle
        /// P' = 3 drains at once, and the P = 4 restore ([0,4,2,3]) loads 10-13 and inits
        /// 13-14. Survivor 0 dies at 13.5 (init): the restore fails, 4 returns to the standby
        /// pool, and the repair counts it, launching one replacement (5, 13.5 -> booted 18.5),
        /// not two; P = 4 ([4,5,2,3]) loads 18.5-21.5, inits, joins at 22.5. Six instances, no
        /// idle billed standby left.
        #[test]
        fn interrupted_restore_keeps_its_standby() {
            let (c, _) = run(fx4(&[3]), Some(ShrinkParams::default()), &[(1, 5.0, &[1], 0.0), (2, 13.5, &[0], 0.0)]);
            assert_eq!(joined(&c), vec![(0.0, 4), (9.0, 3), (22.5, 4)], "{:?}", widths(&c));
            assert_eq!(c.insts.len(), 6);
            assert_eq!(c.insts[&InstanceId(5)].launched_s, 13.5);
            let m: Vec<u64> = c.rt.replicas[0].members.iter().map(|m| m.instance.0).collect();
            assert_eq!(m, vec![4, 5, 2, 3]);
            assert!(c.insts.values().filter(|i| i.alive()).all(|i| !i.standby),
                "a live standby is left over: {:?}", c.insts.values().filter(|i| i.alive() && i.standby).map(|i| i.phys.id).collect::<Vec<_>>());
            assert_no_dup_or_loss(&c);
        }

        /// Review fix: the policy acts on a loss only at its detection. PP4 with P' = 3 and 2,
        /// pp_detect_s = 30. Member 1 lost at 5, detected at 35: shrink to [0,2,3] (load 35-38,
        /// init, joins 39) and standby 4 launched (boots 40). Member 0 lost at 39.5, 0.5 s
        /// before that boot, detected at 69.5. Standby 4's boot at 40 must not start a repair:
        /// at 69.5 the replica shrinks to [2,3] (joins 73.5) and launches standby 5 (boots
        /// 74.5); the idle P'' = 2 drains then and restores P = 4 ([4,5,2,3]) at 78.5.
        #[test]
        fn standby_boot_does_not_act_before_the_loss_is_detected() {
            let mut fx = fx4(&[3, 2]);
            fx.detect_s = 30.0;
            fx.t_end = 100.0;
            let (c, log) = run(fx, Some(ShrinkParams::default()), &[(1, 5.0, &[1], 0.0), (2, 39.5, &[0], 0.0)]);
            assert_eq!(joined(&c), vec![(0.0, 4), (39.0, 3), (73.5, 2), (78.5, 4)], "{:?}", widths(&c));
            let planned: Vec<_> = widths(&c).into_iter().filter(|e| e.1 == "planned").map(|e| (e.0, e.2)).collect();
            assert_eq!(planned, vec![(35.0, 3), (69.5, 2), (74.5, 4)]);
            assert_eq!(c.insts[&InstanceId(5)].launched_s, 69.5);
            assert_eq!(c.insts.len(), 6);
            let failures: Vec<Time> = log.lock().unwrap().failure.iter().map(|f| f.0).collect();
            assert_eq!(failures, vec![35.0, 69.5]);
            assert_no_dup_or_loss(&c);
        }

        /// Review fix: a zero-lead kill reaches the policy only at its detection, a standby's
        /// loss included. PP4 (P' = 3), pp_detect_s = 10: member 1 lost at 5, detected at 15:
        /// shrink to [0,2,3] (joins 19) and standby 4 launched (boots 20). Standby 4 is killed
        /// with zero lead at 19.5 while P' = 3 serves: its capacity and billing end at 19.5, but
        /// `pp_shrink_restart` learns of it (and launches standby 5) only at 29.5.
        #[test]
        fn zero_lead_standby_loss_reaches_the_policy_at_detection() {
            let mut fx = fx4(&[3]);
            fx.detect_s = 10.0;
            fx.t_end = 80.0;
            let (c, _) = run(fx, Some(ShrinkParams::default()), &[(1, 5.0, &[1], 0.0), (2, 19.5, &[4], 0.0)]);
            assert_eq!(c.insts[&InstanceId(4)].launched_s, 15.0);
            assert_eq!(c.insts[&InstanceId(4)].end, Some((19.5, EndKind::ProviderKill)));
            assert_eq!(c.insts[&InstanceId(5)].launched_s, 29.5, "{:?}", widths(&c));
            assert_eq!(c.insts.len(), 6);
            // P' = 3 joins at 19; standby 5 boots at 34.5: restore [0,5,2,3] joins at 38.5.
            assert_eq!(joined(&c), vec![(0.0, 4), (19.0, 3), (38.5, 4)], "{:?}", widths(&c));
            assert_no_dup_or_loss(&c);
        }

        /// Review fix: a deferred kill notification extends the tail like a detection. As
        /// above with `t_end` = 25: the standby loss (no execution, so no PP detection) is
        /// noticed at 29.5, past `t_end` with nothing else pending; the run still reaches it.
        #[test]
        fn deferred_standby_kill_notice_extends_the_tail() {
            let mut fx = fx4(&[3]);
            fx.detect_s = 10.0;
            fx.t_end = 25.0;
            let (c, _) = run(fx, Some(ShrinkParams::default()), &[(1, 5.0, &[1], 0.0), (2, 19.5, &[4], 0.0)]);
            assert_eq!(c.insts[&InstanceId(4)].end, Some((19.5, EndKind::ProviderKill)));
            assert_eq!(c.insts.get(&InstanceId(5)).map(|i| i.launched_s), Some(29.5), "{:?}", widths(&c));
        }

        /// A grace period longer than the replacement's boot: the replica waits and restarts
        /// once at P = 4 with the booted standby (no narrower engine).
        #[test]
        fn grace_longer_than_boot_waits_for_the_replacement() {
            let p = ShrinkParams { grace_s: 30.0, restore: PpRestore::Drain };
            let (c, log) = run(fx4(&[3, 2]), Some(p), &[(1, 5.0, &[1], 0.0)]);
            assert_eq!(log.lock().unwrap().ready, vec![(14.0, key(1))]);
            assert_eq!(by_p(&c)["serving_replica_s_by_p"], json!({ "4": 31.0 }));
            assert_eq!(by_p(&c)["orphaned_replica_s"], json!(5.0));
            assert_eq!(by_p(&c)["reconfiguring_replica_s"], json!(4.0));
        }

        /// Restore modes with a request in flight on the narrower engine at the replacement's
        /// boot: `drain` finishes it first (no failure), `restart` retires the engine at once and
        /// replays it (one policy retirement, the same request set).
        #[test]
        fn restore_drain_finishes_in_flight_restart_replays() {
            for restore in [PpRestore::Drain, PpRestore::Restart] {
                let mut fx = fx4(&[3]);
                fx.reqs = vec![(9.5, 64, 8)];
                let p = ShrinkParams { grace_s: 0.0, restore };
                let (c, log) = run(fx, Some(p), &[(1, 5.0, &[1], 0.0)]);
                let log = log.lock().unwrap();
                let retired: Vec<_> = log.failure.iter().filter(|(_, f)| matches!(f.cause,
                    PpFailureCause::Retirement(PpRetirement::PolicyKillWorkers))).collect();
                let r = &c.requests()[0];
                match restore {
                    PpRestore::Drain => {
                        assert!(retired.is_empty());
                        assert_eq!(r.attempts, 1);
                        assert_eq!(log.drained.len(), 1);
                        assert!(log.drained[0].0 > 10.0, "{:?}", log.drained);
                    }
                    PpRestore::Restart => {
                        assert_eq!(retired.len(), 1);
                        assert_eq!(retired[0].0, 10.0);
                        assert_eq!(retired[0].1.failed, vec![r.id.clone()]);
                        assert_eq!(r.attempts, 2);
                        assert_eq!(log.ready.last().unwrap().0, 14.0);
                    }
                }
                assert_eq!(c.rt.replicas[0].members.len(), 4);
                assert_no_dup_or_loss(&c);
            }
        }

        /// A second loss while shrunk shrinks again when P'' is prevalidated, and the restore
        /// waits for both replacements.
        #[test]
        fn second_loss_while_shrunk_shrinks_again_and_restores_with_two_standbys() {
            let (c, log) = run(fx4(&[3, 2]), Some(ShrinkParams::default()),
                &[(1, 5.0, &[1], 0.0), (2, 9.5, &[2], 0.0)]);
            assert_eq!(joined(&c), vec![(0.0, 4), (9.0, 3), (13.5, 2), (18.5, 4)], "{:?}", widths(&c));
            assert_eq!(c.insts.len(), 6);
            assert_eq!(log.lock().unwrap().failure.len(), 2);
        }

        /// Review fix (re-review 1): with `replace_at = "notice"` a notice counts only the
        /// controller's known losses. PP4 (P' = 3, 2), pp_detect_s = 10: member 1 is killed at 5
        /// with no notice (detected at 15); member 2 is noticed at 7 (killed at 27). At 7 the
        /// loss of 1 is not yet known: one standby (4) for the noticed member, not two. At the
        /// detection (15) the replica, with survivors 0 and 3 (2 is noticed), shrinks to P' = 2
        /// and launches the second standby (5) then; P' = 2 joins at 19, P = 4 at 24.
        #[test]
        fn notice_before_detection_counts_only_known_losses() {
            let mut fx = fx4(&[3, 2]);
            fx.detect_s = 10.0;
            fx.t_end = 60.0;
            let (c, _) = run_at(fx, Some(ShrinkParams::default()), &[(1, 5.0, &[1], 0.0), (2, 7.0, &[2], 20.0)],
                ReplaceAt::Notice);
            let launches: Vec<(u64, Time)> = c.insts.iter().filter(|(_, i)| i.launched_standby)
                .map(|(id, i)| (id.0, i.launched_s)).collect();
            assert_eq!(launches, vec![(4, 7.0), (5, 15.0)], "{:?}", widths(&c));
            let planned: Vec<_> = widths(&c).into_iter().filter(|e| e.1 == "planned").map(|e| (e.0, e.2)).collect();
            assert_eq!(planned[0], (15.0, 2), "{:?}", widths(&c));
            // P' = 2 on [0, 3]: load 3 + init 1 -> 19; standby 5 boots at 20: drain (idle) and
            // restore [0, 4, 5, 3], load + init -> 24.
            assert_eq!(joined(&c), vec![(0.0, 4), (19.0, 2), (24.0, 4)], "{:?}", widths(&c));
            assert_eq!(c.rt.replicas[0].members.len(), 4);
            assert_no_dup_or_loss(&c);
        }

        /// Review fix (re-review 2): one path per incident. A PP4 role whose only narrower
        /// layout is P' = 2, notices staggered at 5 and 7 (kills at 15 and 17), requests in
        /// flight. The first notice leaves 3 survivors (no layout): the incident is the
        /// baseline's, and the second notice (2 survivors, P' = 2 would fit) stays on it: the
        /// run equals `vllm_restart` (events, summary, requests, instances), with no standby
        /// launched next to the baseline's reserved replacements.
        #[test]
        fn staggered_notices_stay_on_one_path() {
            let mk = || {
                let mut f = fx4(&[2]);
                f.reqs = vec![(0.0, 64, 20), (2.0, 64, 20), (4.0, 64, 20)];
                f
            };
            let ev: &[(u64, Time, &[u64], f64)] = &[(1, 5.0, &[1], 10.0), (2, 7.0, &[2], 10.0)];
            let (a, _) = run_at(mk(), None, ev, ReplaceAt::Notice);
            let (c, _) = run_at(mk(), Some(ShrinkParams::default()), ev, ReplaceAt::Notice);
            assert_eq!(widths(&a), widths(&c));
            assert_eq!(by_p(&a), by_p(&c));
            let done = |d: &Driver| d.requests().iter()
                .map(|r| (r.id.clone(), r.attempts, r.obs.first_submit_t())).collect::<Vec<_>>();
            assert_eq!(done(&a), done(&c));
            let insts = |d: &Driver| d.insts.iter()
                .map(|(id, i)| (id.0, i.launched_standby, i.launched_s, i.ready_s)).collect::<Vec<_>>();
            assert_eq!(insts(&a), insts(&c));
            assert!(c.insts.values().all(|i| !i.launched_standby));
            assert_no_dup_or_loss(&c);
        }

        /// Survivors reload a re-split stage remotely (their checkpoint is for the planned
        /// layout) and reload their home stage locally at the restore.
        #[test]
        fn local_survivors_reload_only_matching_stage_checkpoints() {
            let mut fx = fx4(&[3]);
            fx.net = Some((100.0, 100.0, 100.0));
            let pp = fx.pp.as_mut().unwrap();
            pp.reload = PpReload::LocalSurvivors;
            pp.local_bytes_per_s = Some(1000.0);
            let flow = WeightLoad::Flow { bytes: 100, fetches: 1, cap_bytes_per_s: Some(100.0), deser_s: 0.0 };
            pp.stages.fill(flow.clone());
            pp.shrinks[0].stages.fill(flow);
            let (c, _) = run(fx, Some(ShrinkParams::default()), &[(1, 5.0, &[1], 0.0)]);
            let by_inst = |id: u64| c.flows.iter().filter(|f| f.instance == InstanceId(id)).count();
            // Shrink: three remote re-split stages. Restore: survivors local, replacement remote.
            assert_eq!(c.flows.len(), 4);
            assert_eq!([by_inst(0), by_inst(2), by_inst(3), by_inst(4)], [1, 1, 1, 1]);
            assert_eq!(c.rt.replicas[0].members.len(), 4);
        }
    }

    /// PP recovery option (b), `pp_spotserve` (pp.md §6.5 "SpotServe-style recovery").
    mod spotserve {
        use super::*;
        use crate::driver::PpReshardSpec;
        use crate::policy::PpSpotServe;
        use spotlab_core::PpStageInfo;

        struct Logged { inner: PpSpotServe, log: Arc<Mutex<PpLog>> }

        impl RecoveryPolicy for Logged {
            fn name(&self) -> &'static str { self.inner.name() }
            fn supports_pp(&self, r: Role) -> bool { self.inner.supports_pp(r) }
            fn on_notice(&mut self, c: &mut dyn Ctx, id: InstanceId, d: Time) { self.inner.on_notice(c, id, d) }
            fn on_kill(&mut self, c: &mut dyn Ctx, id: InstanceId, f: &[RequestId], z: bool) { self.inner.on_kill(c, id, f, z) }
            fn on_ready(&mut self, c: &mut dyn Ctx, id: InstanceId) { self.inner.on_ready(c, id) }
            fn on_timer(&mut self, c: &mut dyn Ctx, tag: u64) { self.inner.on_timer(c, tag) }
            fn on_failed(&mut self, _: &mut dyn Ctx, _: &[FailedInfo]) { self.log.lock().unwrap().legacy_failed += 1; }
            fn on_pp_failure(&mut self, c: &mut dyn Ctx, f: &PpFailure) {
                self.log.lock().unwrap().failure.push((c.now(), f.clone()));
                self.inner.on_pp_failure(c, f);
            }
            fn on_replica_ready(&mut self, c: &mut dyn Ctx, key: ExecutionKey) {
                self.log.lock().unwrap().ready.push((c.now(), key));
                self.inner.on_replica_ready(c, key);
            }
            fn on_replica_drained(&mut self, c: &mut dyn Ctx, key: ExecutionKey) {
                self.log.lock().unwrap().drained.push((c.now(), key));
                self.inner.on_replica_drained(c, key);
            }
            fn on_pp_action(&mut self, c: &mut dyn Ctx, id: PpActionId, r: &PpActionOutcome) {
                self.log.lock().unwrap().actions.push(r.clone());
                self.inner.on_pp_action(c, id, r);
            }
        }

        /// 12 decoder layers, 1000 weight bytes per layer.
        fn info(width: usize) -> Vec<PpStageInfo> {
            vec![PpStageInfo { layers: 12 / width as u32, weight_bytes: 12_000 / width as u64, ..Default::default() }; width]
        }

        /// Two staged PP4 replicas (instances 0-3 and 4-7) with the prevalidated P' = 3 layout
        /// (id 312).
        fn fx2x4() -> Fx {
            let mut fx = fixtures(4);
            fx.pp_timing = Some(inference_lab::simulation::PpTiming { stages: 4, depth: 4, ..staged() });
            fx.fleet = vec![active(Market::Spot); 8];
            fx.net = Some((1e9, 1e9, 1e9));
            fx.t_end = 60.0;
            fx.nic_handoff = true;
            let pp = fx.pp.as_mut().unwrap();
            pp.shrinks = vec![crate::driver::PpShrinkSpec {
                layout: LayoutId(312),
                stages: vec![WeightLoad::Fixed { s: 3.0 }; 3],
            }];
            pp.reshard = Some(PpReshardSpec {
                init_s: 1.0,
                stages: [(LayoutId(12), info(4)), (LayoutId(312), info(3))].into_iter().collect(),
                member_capacity_bytes: None,
                kv_capacity: BTreeMap::new(),
                flow_protocol: None,
                flow_cap_bytes_per_s: None,
            });
            fx
        }

        fn run(fx: Fx, physical: &[(u64, Time, &[u64], f64)], spotserve: bool) -> (Driver, Arc<Mutex<PpLog>>) {
            let physical: Vec<_> = physical.iter().map(|&(id, t, v, lead)| (id, t, spot_pool(), v, lead)).collect();
            run_p(fx, &physical, spotserve)
        }

        /// [`run`] with each event's pool.
        fn run_p(fx: Fx, physical: &[(u64, Time, PoolKey, &[u64], f64)], spotserve: bool) -> (Driver, Arc<Mutex<PpLog>>) {
            run_pr(fx, physical, spotserve, ReplaceAt::Kill)
        }

        /// [`run_p`] with the policy's `replace_at`.
        fn run_pr(mut fx: Fx, physical: &[(u64, Time, PoolKey, &[u64], f64)], spotserve: bool, at: ReplaceAt) -> (Driver, Arc<Mutex<PpLog>>) {
            let script = Arc::new(physical.iter().map(|&(id, _, _, victims, lead)| {
                (EventId(id), (victims.iter().copied().map(InstanceId).collect(), lead))
            }).collect());
            fx.events = physical.iter().map(|&(id, t, ref pool, _, _)| ev(id, t, pool.clone(), 1.0)).collect();
            fx.victim = Some(Box::new(KillEvents(Arc::clone(&script))));
            fx.notice = Some(Arc::new(KillEvents(script)));
            let log = Arc::new(Mutex::new(PpLog::default()));
            let policy: Box<dyn RecoveryPolicy> = if spotserve {
                Box::new(Logged { inner: PpSpotServe::new(at), log: Arc::clone(&log) })
            } else {
                Box::new(VllmRestart::new(ReplaceAt::Kill))
            };
            (driver(fx, policy).run().unwrap().driver, log)
        }

        fn events(d: &Driver) -> Vec<(Time, &'static str, u64, usize, Vec<u64>)> {
            d.rt.events.iter()
                .map(|e| (e.time, e.transition, e.key.replica.0 as u64, e.width, e.members.iter().map(|m| m.0).collect()))
                .collect()
        }

        fn ss(d: &Driver) -> serde_json::Value {
            d.artifacts(false).summary["replicas"]["aggregated"]["spotserve"].clone()
        }

        /// Kill -> re-shard -> publish, with KV migration, replay and restore. 2 x PP4, member 1
        /// of replica 0 lost at 5 (detection 0): 7 devices left, so the role re-shards to
        /// 2 x PP3 (6 devices, more than the 4 that still serve). Replica 1's decoding contexts
        /// migrate (KV layer slices as `rec` flows, same-node slices kept); replica 0's requests
        /// replay. The standby launched at 5 boots at 10 and the role restores 2 x PP4.
        #[test]
        fn kill_reshards_migrates_kv_replays_the_broken_replica_and_restores() {
            let mut fx = fx2x4();
            fx.reqs = vec![(0.0, 64, 40), (0.0, 64, 40), (0.0, 64, 40), (0.0, 64, 40)];
            let (d, log) = run(fx, &[(1, 5.0, &[1], 0.0)], true);
            let ev = events(&d);
            let joined: Vec<_> = ev.iter().filter(|e| e.1 == "joined").map(|e| (e.0, e.2, e.3)).collect();
            // Planned 2 x P4 at 0; then both replicas at P3; then both back at P4.
            assert_eq!(joined.len(), 6, "{ev:?}");
            assert_eq!(joined[..2], [(0.0, 0, 4), (0.0, 1, 4)], "{ev:?}");
            let (t3, t4) = (joined[2].0, joined[4].0);
            assert!(joined[2..4].iter().all(|j| j.2 == 3 && j.0 == t3), "{ev:?}");
            assert!(joined[4..].iter().all(|j| j.2 == 4 && j.0 == t4), "{ev:?}");
            assert!(t3 > 5.0 && t4 > 10.0 && t4 > t3, "{ev:?}");
            // The P3 replicas use 6 distinct surviving devices.
            let p3: BTreeSet<u64> = ev.iter().filter(|e| e.1 == "joined" && e.3 == 3).flat_map(|e| e.4.clone()).collect();
            assert_eq!(p3.len(), 6, "{ev:?}");
            assert!(!p3.contains(&1));
            let s = ss(&d);
            assert_eq!(s["reconfigurations"], json!(2), "{s}");
            assert_eq!(s["aborted"], json!(0), "{s}");
            assert_eq!(s["cutover"], json!("serialized"));
            assert_eq!(s["init_s"], json!(1.0));
            // KV: every exported byte either crossed the wire as a `rec` flow or stayed in place.
            let rec: Vec<_> = d.flows.iter().filter(|f| f.id.starts_with("rec:ss:")).collect();
            assert!(rec.iter().all(|f| f.class == "rec" && f.end.is_some()), "{rec:?}");
            let rec: u64 = rec.iter().map(|f| f.bytes).sum();
            let n = |k: &str| s[k].as_u64().unwrap();
            let (wire, kept, exported) = (n("kv_wire_planned_bytes"), n("kv_retained_planned_bytes"), n("kv_exported_bytes"));
            assert!(exported > 0 && wire > 0, "{s}");
            // No abort: every planned wire byte moved and landed.
            assert_eq!(rec, wire, "{s}");
            assert_eq!(n("kv_wire_completed_bytes"), wire, "{s}");
            assert_eq!(n("kv_landed_bytes"), exported, "{s}");
            assert_eq!(wire + kept, exported, "{s}");
            assert_eq!(s["replayed_contexts"], json!(0), "{s}");
            assert!(n("kv_migrated_requests") >= 2, "{s}");
            assert!(n("weight_retained_bytes") > 0, "{s}");
            assert!(s["degraded_s"].as_f64().unwrap() > 0.0, "{s}");
            // Replay: replica 0's requests (broken at 5) restart; replica 1's migrated ones don't.
            let attempts: Vec<u32> = d.requests().iter().map(|r| r.attempts).collect();
            assert_eq!(attempts.iter().filter(|&&a| a == 1).count(), 2, "{attempts:?} {ev:?}");
            assert_eq!(log.lock().unwrap().legacy_failed, 0);
            // One replacement, nothing idle left billed.
            assert_eq!(d.insts.len(), 9);
            assert!(d.insts.values().filter(|i| i.alive()).all(|i| !i.standby));
            assert_eq!(d.rt.replicas.iter().filter(|r| r.state == ReplicaState::Serving).count(), 2);
            assert_no_dup_or_loss(&d);
        }

        /// The weight byte identity: per transaction, each target stage's bytes are retained,
        /// copied from a peer or read from the checkpoint (2 x P3 then 2 x P4 = 48 000 bytes).
        #[test]
        fn every_target_weight_byte_has_one_source() {
            let (d, _) = run(fx2x4(), &[(1, 5.0, &[1], 0.0)], true);
            let s = ss(&d);
            let w = |k: &str| s[k].as_u64().unwrap();
            assert_eq!(w("weight_retained_bytes") + w("weight_peer_planned_bytes") + w("weight_checkpoint_planned_bytes"), 48_000, "{s}");
            assert!(w("weight_retained_bytes") >= 12_000, "{s}");
        }

        /// A target lost during the transaction aborts it: every exported context replays, and
        /// the role plans again. No request is lost or duplicated.
        #[test]
        fn loss_during_the_transaction_aborts_and_replays() {
            let mut fx = fx2x4();
            fx.reqs = vec![(0.0, 64, 40), (0.0, 64, 40), (0.0, 64, 40), (0.0, 64, 40)];
            let (d, _) = run(fx, &[(1, 5.0, &[1], 0.0), (2, 6.0, &[5], 0.0)], true);
            let s = ss(&d);
            assert!(s["aborted"].as_u64().unwrap() >= 1, "{s} {:?}", events(&d));
            assert_no_dup_or_loss(&d);
        }

        /// Detection (pp_detect_s = 3, zero-lead kill at 5): the dead member stays inert until
        /// 8, and the re-shard plans at detection, not at the kill; its standby launches then.
        #[test]
        fn reshard_waits_for_detection() {
            let mut fx = fx2x4();
            fx.detect_s = 3.0;
            fx.reqs = vec![(0.0, 64, 40), (0.0, 64, 40), (0.0, 64, 40), (0.0, 64, 40)];
            let (d, log) = run(fx, &[(1, 5.0, &[1], 0.0)], true);
            let ev = events(&d);
            let planned: Vec<_> = ev.iter().filter(|e| e.1 == "planned" && e.0 > 0.0).map(|e| (e.0, e.3)).collect();
            // Applied at 8; the cutover (`planned`) follows once the frozen worker quiesces.
            assert!(planned[..2].iter().all(|&(t, w)| w == 3 && (8.0..9.0).contains(&t)), "{ev:?}");
            assert_eq!(log.lock().unwrap().failure.first().map(|f| f.0), Some(8.0));
            assert_eq!(d.insts[&InstanceId(8)].launched_s, 8.0);
            assert_eq!(ss(&d)["reconfigurations"], json!(2), "{ev:?}");
            assert_no_dup_or_loss(&d);
        }

        fn four_reqs() -> Vec<(f64, u32, u32)> {
            vec![(0.0, 64, 40), (0.0, 64, 40), (0.0, 64, 40), (0.0, 64, 40)]
        }

        /// Time of the last `joined` at width `w`.
        fn last_join(d: &Driver, w: usize) -> Time {
            events(d).iter().filter(|e| e.1 == "joined" && e.3 == w).map(|e| e.0).fold(f64::NAN, f64::max)
        }

        /// Review fix (item 1): replenishment is per (zone, market) group. A spot PP4 and an
        /// on-demand PP4 replica; an on-demand member dies. The replacement launches on demand
        /// (it used to launch in the first replica's market, spot), and the role restores the
        /// planned layout and placement: one PP4 replica per market.
        #[test]
        fn groups_replenish_in_their_own_market_and_restore_the_planned_placement() {
            let mut fx = fx2x4();
            fx.fleet = [vec![active(Market::Spot); 4], vec![active(Market::OnDemand); 4]].concat();
            fx.reqs = four_reqs();
            let (d, _) = run_p(fx, &[(1, 5.0, od_pool(), &[5], 0.0)], true);
            let launched: Vec<_> = d.insts.values().filter(|i| i.launched_s > 0.0).collect();
            assert!(!launched.is_empty());
            assert!(launched.iter().all(|i| i.phys.market == Market::OnDemand), "{:?}",
                launched.iter().map(|i| (i.phys.id.0, i.phys.market)).collect::<Vec<_>>());
            let serving: Vec<_> = d.rt.replicas.iter().filter(|r| r.state == ReplicaState::Serving).collect();
            assert_eq!(serving.len(), 2, "{:?}", events(&d));
            let mut markets: Vec<Market> = serving.iter().map(|r| {
                assert_eq!(r.members.len(), 4);
                let m: BTreeSet<_> = r.members.iter().map(|m| d.insts[&m.instance].phys.market).collect();
                assert_eq!(m.len(), 1, "a replica mixes markets: {m:?}");
                *m.iter().next().unwrap()
            }).collect();
            markets.sort();
            assert_eq!(markets, [Market::Spot, Market::OnDemand].into_iter().collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>());
            assert!(d.insts.values().filter(|i| i.alive()).all(|i| !i.standby));
            assert_no_dup_or_loss(&d);
        }

        /// Review fix (item 2): an owned standby already attached to the restore transaction
        /// (an execution target) that dies with zero lead is an execution loss: its replacement
        /// waits for detection (pp_detect_s = 3), not the kill.
        #[test]
        fn attached_standby_loss_waits_for_detection() {
            let mk = || {
                let mut fx = fx2x4();
                fx.detect_s = 3.0;
                fx.reqs = four_reqs();
                fx
            };
            let (a, _) = run(mk(), &[(1, 5.0, &[1], 0.0)], true);
            let standby = &a.insts[&InstanceId(8)];
            let (ready, t4) = (standby.ready_s.unwrap(), last_join(&a, 4));
            assert!(t4 > ready, "{:?}", events(&a));
            let tk = (ready + t4) / 2.0;
            let (b, _) = run(mk(), &[(1, 5.0, &[1], 0.0), (2, tk, &[8], 0.0)], true);
            let after: Vec<Time> = b.insts.values().map(|i| i.launched_s).filter(|&t| t >= tk).collect();
            assert!(!after.is_empty(), "no replacement: {:?}", events(&b));
            assert!(after.iter().all(|&t| t >= tk + 3.0 - 1e-9), "launched before detection: {after:?} (kill {tk})");
            assert_no_dup_or_loss(&b);
            // Review r3 (N4): no phantom: the lost standby is replaced and the role restores.
            let mut fx = mk();
            fx.t_end = 120.0;
            let (c, _) = run(fx, &[(1, 5.0, &[1], 0.0), (2, tk, &[8], 0.0)], true);
            assert!(c.insts.values().any(|i| i.launched_s >= tk + 3.0 - 1e-9), "{:?}", events(&c));
            assert_eq!(c.rt.replicas.iter().filter(|r| r.state == ReplicaState::Serving && r.members.len() == 4).count(), 2, "{:?}", events(&c));
        }

        /// Review fix (item 3): the fence covers frozen sources that are not targets. A notice on
        /// the survivor the 2 x PP3 plan leaves out (a frozen source while the role quiesces)
        /// aborts the transaction. Its later kill (an idle device) is replaced at once, and the
        /// role still restores 2 x PP4.
        #[test]
        fn notice_on_an_excluded_frozen_source_aborts() {
            let (a, _) = run(Fx { reqs: four_reqs(), ..fx2x4() }, &[(1, 5.0, &[1], 0.0)], true);
            assert_eq!(ss(&a)["aborted"], json!(0));
            let ev = events(&a);
            let p3: BTreeSet<u64> = ev.iter().filter(|e| e.1 == "joined" && e.3 == 3).flat_map(|e| e.4.clone()).collect();
            let left: Vec<u64> = (0..8).filter(|x| *x != 1 && !p3.contains(x)).collect();
            assert_eq!(left.len(), 1, "{p3:?}");
            // The cutover (`planned` at width 3) ends the quiesce.
            let cut = ev.iter().find(|e| e.1 == "planned" && e.3 == 3).unwrap().0;
            assert!(cut > 5.0, "{ev:?}");
            let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
            fx.t_end = 120.0;
            let (b, _) = run(fx, &[(1, 5.0, &[1], 0.0), (2, (5.0 + cut) / 2.0, &[left[0]], 30.0)], true);
            assert!(ss(&b)["aborted"].as_u64().unwrap() >= 1, "{} {:?}", ss(&b), events(&b));
            assert_eq!(b.rt.replicas.iter().filter(|r| r.state == ReplicaState::Serving && r.members.len() == 4).count(), 2, "{:?}", events(&b));
            assert_no_dup_or_loss(&b);
        }

        /// Review fix (item 4): a target whose contexts exceed its layout's KV capacity drops the
        /// replica's staging (its contexts replay instead of migrating).
        #[test]
        fn staging_respects_the_target_kv_capacity() {
            let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
            let spec = fx.pp.as_mut().unwrap().reshard.as_mut().unwrap();
            spec.kv_capacity = [(LayoutId(12), 1), (LayoutId(312), 1)].into_iter().collect();
            let (d, _) = run(fx, &[(1, 5.0, &[1], 0.0)], true);
            let s = ss(&d);
            assert!(s["staging_dropped_replicas"].as_u64().unwrap() >= 1, "{s}");
            assert_eq!(s["kv_migrated_requests"], json!(0), "{s}");
            assert_eq!(s["kv_wire_planned_bytes"], json!(0), "{s}");
            assert_no_dup_or_loss(&d);
        }

        /// Review fix (item 6): re-shard KV legs take the PP fabric path with the hand-off
        /// protocol's sub-cap. Over `ip` (sub-cap 1e7 B/s) they run far slower than over `rdma`
        /// (the 1e9 B/s NIC total); on the generic node route both ran at the NIC total.
        #[test]
        fn reshard_legs_take_the_protocol_sub_cap() {
            let mk = |proto| {
                let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
                fx.net = Some((1e9, 1e7, 1e9));
                fx.handoff_proto = Some(proto);
                fx.t_end = 200.0;
                run(fx, &[(1, 5.0, &[1], 0.0)], true).0
            };
            let rate = |d: &Driver| {
                let rec: Vec<_> = d.flows.iter().filter(|f| f.id.starts_with("rec:ss:") && f.end.is_some() && f.bytes > 0).collect();
                assert!(!rec.is_empty());
                rec.iter().map(|f| f.bytes as f64 / (f.end.unwrap() - f.start)).fold(0.0, f64::max)
            };
            let (fast, slow) = (rate(&mk("rdma")), rate(&mk("ip")));
            assert!(slow <= 1e7 * (1.0 + 1e-6), "{slow}");
            assert!(fast > 10.0 * slow, "{fast} vs {slow}");
        }

        /// Review fix (item 7): the degraded time is measured against the warm fleet (2 full
        /// replicas): it ends at the restore (it used to count every `planned` transition, so it
        /// never ended). Moved and landed bytes never exceed the planned and exported ones.
        #[test]
        fn degraded_time_ends_at_the_restore() {
            let (d, _) = run(Fx { reqs: four_reqs(), ..fx2x4() }, &[(1, 5.0, &[1], 0.0)], true);
            let s = ss(&d);
            let t4 = last_join(&d, 4);
            assert_eq!(s["planned_replicas"], json!(2), "{s}");
            assert!((s["degraded_s"].as_f64().unwrap() - (t4 - 5.0)).abs() < 1e-9, "{s} restore {t4}");
            let idle = s["idle_billed_instance_s"].as_f64().unwrap();
            assert!(idle >= 0.0 && idle < 9.0 * 60.0, "{s}");
        }

        /// Abort accounting (item 7): after an abort, the moved bytes are the completed legs only.
        #[test]
        fn aborted_transfers_report_moved_at_most_planned() {
            let (d, _) = run(Fx { reqs: four_reqs(), ..fx2x4() }, &[(1, 5.0, &[1], 0.0), (2, 6.0, &[5], 0.0)], true);
            let s = ss(&d);
            let n = |k: &str| s[k].as_u64().unwrap();
            assert!(n("aborted") >= 1, "{s}");
            assert!(n("kv_wire_completed_bytes") <= n("kv_wire_planned_bytes"), "{s}");
            assert!(n("weight_peer_completed_bytes") <= n("weight_peer_planned_bytes"), "{s}");
            assert!(n("weight_checkpoint_completed_bytes") <= n("weight_checkpoint_planned_bytes"), "{s}");
            assert!(n("kv_landed_bytes") <= n("kv_exported_bytes"), "{s}");
        }

        /// Review gap (item 9): a second loss during staging with a nonzero detection delay. The
        /// first loss is detected at 8; the second (a target, zero lead at 8.5) aborts the
        /// transaction, and its replacement waits for its own detection at 11.5.
        #[test]
        fn second_loss_during_staging_with_detection_delay() {
            let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
            fx.detect_s = 3.0;
            let (d, log) = run(fx, &[(1, 5.0, &[1], 0.0), (2, 8.5, &[5], 0.0)], true);
            let failures: Vec<Time> = log.lock().unwrap().failure.iter().map(|f| f.0).collect();
            assert!(failures.contains(&8.0) && failures.contains(&11.5), "{failures:?}");
            let launched: Vec<Time> = d.insts.values().map(|i| i.launched_s).filter(|&t| t > 0.0).collect();
            assert!(launched.iter().all(|&t| t == 8.0 || t >= 11.5), "{launched:?}");
            assert_no_dup_or_loss(&d);
        }

        /// Review gap (item 9): async V2 (queue depth P + 1) with several entries in flight at the
        /// freeze: they retire before export, and every request completes once.
        #[test]
        fn async_v2_with_several_entries_in_flight_at_freeze() {
            let mut fx = fx2x4();
            fx.pp_runner = Some(inference_lab::config::PpRunner::AsyncV2);
            fx.pp_timing = Some(inference_lab::simulation::PpTiming { stages: 4, depth: 5, ..staged() });
            fx.reqs = (0..12).map(|i| (0.1 * f64::from(i), 64, 40)).collect();
            let (d, _) = run(fx, &[(1, 5.0, &[1], 0.0)], true);
            let s = ss(&d);
            assert_eq!(s["reconfigurations"], json!(2), "{s} {:?}", events(&d));
            assert!(s["kv_migrated_requests"].as_u64().unwrap() >= 2, "{s}");
            assert_no_dup_or_loss(&d);
        }

        /// Review r3 (N1): a same-width repair (2 x PP4 plus a booted spare; member 1 lost, so
        /// replica 0 is rebuilt on the spare while replica 1 keeps serving outside the
        /// transaction). A replica 1 member dies with zero lead (pp_detect_s = 3) while the
        /// repair's targets initialize: the role epoch moves, the publication holds, and
        /// activation is not due while the fence is broken, so time advances to the detection,
        /// which aborts the transaction. (This used to livelock at the end of init.)
        #[test]
        fn held_publication_yields_to_detection() {
            let mk = || {
                let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
                fx.detect_s = 3.0;
                fx.fleet.push(FleetEntry { role: Role::Aggregated, market: Market::Spot, standby: true, weights_resident: false });
                fx
            };
            let (a, _) = run(mk(), &[(1, 5.0, &[1], 0.0)], true);
            let ev = events(&a);
            let repair = ev.iter().find(|e| e.1 == "joined" && e.0 > 5.0).unwrap_or_else(|| panic!("{ev:?}"));
            assert_eq!(repair.3, 4, "{ev:?}");
            // Replica 1 was not part of the transaction (no re-join).
            assert!(!ev.iter().any(|e| e.1 == "joined" && e.0 > 5.0 && e.2 == 1), "{ev:?}");
            let tk = repair.0 - 0.5; // inside the 1 s coordinated init
            let (b, log) = run(mk(), &[(1, 5.0, &[1], 0.0), (2, tk, &[5], 0.0)], true);
            let s = ss(&b);
            assert!(s["aborted"].as_u64().unwrap() >= 1, "{s} {:?}", events(&b));
            let retired: Vec<Time> = log.lock().unwrap().failure.iter()
                .filter(|f| matches!(f.1.cause, PpFailureCause::Retirement(_)))
                .map(|f| f.0)
                .collect();
            assert!(retired.iter().any(|&t| (t - (tk + 3.0)).abs() < 1e-9), "{retired:?} kill {tk}");
            assert!(!events(&b).iter().any(|e| e.1 == "joined" && e.0 > tk && e.0 < tk + 3.0), "{:?}", events(&b));
            assert_no_dup_or_loss(&b);
        }

        /// Node and instance of the donor of `f` (`node:<n>` source).
        fn donor_of(d: &Driver, f: &FlowRec) -> Option<u64> {
            let n: usize = f.src.strip_prefix("node:")?.parse().ok()?;
            d.insts.values().find(|i| i.node == Some(n)).map(|i| i.id().0)
        }

        /// Review r3 (N2): a donor lost mid-leg with zero lead stops its legs at the kill (partial
        /// bytes recorded) and stays fenced: nothing publishes before its detection, which aborts.
        /// (The leg used to complete from the dead node and the transaction published.)
        #[test]
        fn dead_donor_leg_stops_and_holds_until_detection() {
            let mk = || {
                let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
                fx.detect_s = 3.0;
                fx.net = Some((1e9, 1e6, 1e9));
                fx.handoff_proto = Some("ip");
                fx.t_end = 120.0;
                fx
            };
            let (a, _) = run(mk(), &[(1, 5.0, &[1], 0.0)], true);
            let ev = events(&a);
            let p3: BTreeSet<u64> = ev.iter().filter(|e| e.1 == "joined" && e.3 == 3).flat_map(|e| e.4.clone()).collect();
            // A KV leg whose donor is an old member the plan leaves out.
            let leg = a.flows.iter()
                .find(|f| f.id.starts_with("rec:ss:") && donor_of(&a, f).is_some_and(|x| x != 1 && !p3.contains(&x)))
                .expect("a leg from the excluded member");
            let (donor, fid) = (donor_of(&a, leg).unwrap(), leg.id.clone());
            let tk = (leg.start + leg.end.unwrap()) / 2.0;
            let (b, _) = run(mk(), &[(1, 5.0, &[1], 0.0), (2, tk, &[donor], 0.0)], true);
            let f = b.flows.iter().find(|f| f.id == fid).unwrap();
            assert!(f.cancelled && f.end == Some(tk), "{f:?}");
            let moved = f.moved.unwrap();
            assert!(moved > 0 && moved < f.bytes, "{f:?}");
            let s = ss(&b);
            assert!(s["aborted"].as_u64().unwrap() >= 1, "{s}");
            assert!(s["cancelled_partial_bytes"].as_u64().unwrap() >= moved, "{s}");
            assert!(!events(&b).iter().any(|e| e.1 == "joined" && e.0 > tk && e.0 < tk + 3.0), "{:?}", events(&b));
            assert_no_dup_or_loss(&b);
        }

        /// Review r3 (N3): a noticed device is never a weight donor. One PP4 replica,
        /// `replace_at = notice`: member 1 (the only holder of layers 3-5) is noticed at 5 (lead
        /// 30) and member 2 dies at 6, stopping the replica. The re-shard once the replacements
        /// boot (while 1 is still alive) reads 1's layers from the checkpoint (no leg from its
        /// node) instead of aborting and replanning on the noticed donor.
        #[test]
        fn noticed_device_is_not_a_donor() {
            let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
            fx.fleet = vec![active(Market::Spot); 4];
            // Member 2 dies at 6 (zero lead): the replica stops while 1 is still alive, noticed.
            let (d, _) = run_pr(fx, &[(1, 5.0, spot_pool(), &[1], 30.0), (2, 6.0, spot_pool(), &[2], 0.0)], true, ReplaceAt::Notice);
            let s = ss(&d);
            assert!(s["reconfigurations"].as_u64().unwrap() >= 1, "{s} {:?}", events(&d));
            assert_eq!(s["aborted"], json!(0), "{s}");
            let node1 = d.insts[&InstanceId(1)].node.unwrap();
            assert!(!d.flows.iter().any(|f| f.id.starts_with("wl:ss:") && f.src == format!("node:{node1}")
                && f.start < 35.0), "a leg from the noticed member");
            assert_no_dup_or_loss(&d);
        }

        /// Review r3 (N4): deficits come from the controller's ledger. Member 1 dies with zero
        /// lead at 5 (detected at 8); member 6 is noticed at 6 (`replace_at = notice`). At 6 only
        /// 6's replacement launches; 1's waits for its detection at 8. (Physical state used to
        /// count 1 as gone at the notice.)
        #[test]
        fn deficits_wait_for_the_kill_notification() {
            let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
            fx.detect_s = 3.0;
            let (d, _) = run_pr(fx, &[(1, 5.0, spot_pool(), &[1], 0.0), (2, 6.0, spot_pool(), &[6], 30.0)], true, ReplaceAt::Notice);
            let at = |t: f64| d.insts.values().filter(|i| i.launched_s == t).count();
            assert_eq!(at(6.0), 1, "{:?}", d.insts.values().map(|i| i.launched_s).collect::<Vec<_>>());
            assert_eq!(at(8.0), 1, "{:?}", d.insts.values().map(|i| i.launched_s).collect::<Vec<_>>());
            assert_no_dup_or_loss(&d);
        }

        /// Review r3 (N4): no phantom standby. The restore's standby (8) dies with zero lead after
        /// the restore froze the role (it was selected as a target) but before the cutover. It is
        /// replaced at its kill notification (detection) and the role restores 2 x PP4. (It used
        /// to stay counted as live forever: no execution failure ever named it.)
        #[test]
        fn standby_lost_between_freeze_and_cutover_is_replaced() {
            let mk = || {
                let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
                fx.detect_s = 3.0;
                fx.t_end = 120.0;
                fx
            };
            let (a, _) = run(mk(), &[(1, 5.0, &[1], 0.0)], true);
            let ready = a.insts[&InstanceId(8)].ready_s.unwrap();
            let ev = events(&a);
            let cut = ev.iter().find(|e| e.1 == "planned" && e.3 == 4 && e.0 >= ready).unwrap_or_else(|| panic!("{ev:?}")).0;
            assert!(cut > ready, "{ev:?} ready {ready}");
            let tk = (ready + cut) / 2.0;
            let (b, _) = run(mk(), &[(1, 5.0, &[1], 0.0), (2, tk, &[8], 0.0)], true);
            assert!(b.insts.values().any(|i| (i.launched_s - (tk + 3.0)).abs() < 1e-9), "{:?}",
                b.insts.values().map(|i| i.launched_s).collect::<Vec<_>>());
            assert_eq!(b.rt.replicas.iter().filter(|r| r.state == ReplicaState::Serving && r.members.len() == 4).count(), 2, "{:?}", events(&b));
            assert_no_dup_or_loss(&b);
        }

        /// Review r3 (N5): a known cause aborts at once, not behind an unrelated undetected loss.
        /// Loss of 1 at 5 is detected at 8 (pp_detect_s = 3) and the role re-shards; at 8.1 the
        /// idle booting standby dies with zero lead (detected at 11.1), and at 8.2 a frozen source
        /// (member 0) is noticed: the transaction aborts at 8.2.
        #[test]
        fn known_notice_aborts_despite_an_unrelated_undetected_loss() {
            let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
            fx.detect_s = 3.0;
            let (d, log) = run(fx, &[(1, 5.0, &[1], 0.0), (2, 8.1, &[8], 0.0), (3, 8.2, &[0], 30.0)], true);
            assert!(ss(&d)["aborted"].as_u64().unwrap() >= 1, "{}", ss(&d));
            let first = log.lock().unwrap().failure.iter()
                .filter(|f| matches!(f.1.cause, PpFailureCause::Retirement(_)) && f.0 > 8.0)
                .map(|f| f.0)
                .fold(f64::INFINITY, f64::min);
            assert_eq!(first, 8.2, "{:?}", events(&d));
            assert_no_dup_or_loss(&d);
        }

        /// Refuses spot launches before `0`.
        struct RefuseSpot(f64);
        impl spotlab_core::Availability for RefuseSpot {
            fn on_event(&mut self, _: &PoolEvent) -> spotlab_core::WindowOutcome { spotlab_core::WindowOutcome::NotApplicable }
            fn can_launch(&mut self, t: Time, key: &LaunchKey, _: u32) -> LaunchDecision {
                if key.pool.market == Market::Spot && t < self.0 {
                    LaunchDecision::Unavailable { until: self.0, reason: UnavailReason::Cap, window_event: None }
                } else {
                    LaunchDecision::Now
                }
            }
        }

        /// Review r3 (N6): a spot refusal does not starve the on-demand group. Both groups lose a
        /// member at 5; spot launches are refused until 100. The on-demand replacement launches
        /// at 5, the spot one at 100.
        #[test]
        fn spot_refusal_does_not_block_on_demand() {
            let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
            fx.fleet = [vec![active(Market::Spot); 4], vec![active(Market::OnDemand); 4]].concat();
            fx.availability = Some(Box::new(RefuseSpot(100.0)));
            fx.t_end = 150.0;
            let (d, _) = run_p(fx, &[(1, 5.0, spot_pool(), &[1], 0.0), (2, 5.0, od_pool(), &[5], 0.0)], true);
            let launched: Vec<(Time, Market)> = d.insts.values().filter(|i| i.launched_s > 0.0)
                .map(|i| (i.launched_s, i.phys.market)).collect();
            assert!(launched.contains(&(5.0, Market::OnDemand)), "{launched:?}");
            assert!(launched.iter().any(|&(t, m)| m == Market::Spot && t >= 100.0), "{launched:?}");
            assert_no_dup_or_loss(&d);
        }

        /// Review r3 (N7): re-shard legs route over the protocol resolved with their cap, not the
        /// NICs' hand-off protocol. The NICs name `rdma` (1e9 B/s), the spec `ip` (sub-cap 1e7).
        #[test]
        fn reshard_legs_use_the_resolved_protocol() {
            let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
            fx.net = Some((1e9, 1e7, 1e9));
            fx.t_end = 200.0;
            fx.pp.as_mut().unwrap().reshard.as_mut().unwrap().flow_protocol = Some("ip".into());
            let (d, _) = run(fx, &[(1, 5.0, &[1], 0.0)], true);
            let rec: Vec<_> = d.flows.iter().filter(|f| f.id.starts_with("rec:ss:") && f.end.is_some() && f.bytes > 0).collect();
            assert!(!rec.is_empty());
            let rate = rec.iter().map(|f| f.bytes as f64 / (f.end.unwrap() - f.start)).fold(0.0, f64::max);
            assert!(rate <= 1e7 * (1.0 + 1e-6), "{rate}");
        }

        /// Without the policy there is no `spotserve` block.
        #[test]
        fn summary_block_only_with_the_policy() {
            let mut a = fx2x4();
            a.pp.as_mut().unwrap().reshard = None;
            let (d, _) = run(a, &[(1, 5.0, &[1], 0.0)], false);
            assert!(d.artifacts(false).summary["replicas"]["aggregated"].get("spotserve").is_none());
        }
    }
}
