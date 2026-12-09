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
use crate::policy::{Drain, OverprovisionFallback, Replay};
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
        async_scheduling: None,
        async_stop: None,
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
        pp_prefill_notice_guard_s: None,
        pp_prefill_notice_guard_only_if_all_at_risk: false,
        pp_decode_fallback: false,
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

/// Codex review of the drained-run fix, finding 1: with one client whose first turn can never
/// fit (rejected at t = 0 on every refill), the churn guard stops the refills and both queues
/// empty. No T_abandon check is left to wake the loop (T_abandon is infinite here, and resolved
/// requests drop theirs), so the fault must be read when the loop ends, not only at the next
/// source pull.
#[test]
fn fixed_concurrency_churn_fault_fails_a_drained_run() {
    use spotlab_core::workload::sources::{
        SessionComposition, SessionFile, SessionFormSource, Window,
    };
    let dir = std::env::temp_dir().join(format!("spotlab-drv-fcdrain-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = Arc::new(SessionFile::open(&session_file(&dir)).unwrap());
    let src = SessionFormSource::new(
        file,
        SessionComposition::FixedConcurrency {
            n: 1,
            horizon_s: Some(500.0),
        },
        42,
        Window::new(0.0, 1000.0),
    )
    .unwrap();
    // Two KV blocks (32 tokens): every turn (>= 64 input tokens) is refused at admission.
    let mut d = driver(Fx { kv_blocks: 2, ..Fx::default() }, Box::new(drain()));
    d.workload = Workload::Sessions(Box::new(src));
    let e = match d.run() {
        Ok(out) => panic!(
            "the churn guard tripped; the run must fail (ended Ok at {} with {} requests)",
            out.sim_end,
            out.driver.requests().len()
        ),
        Err(e) => e,
    };
    assert!(e.contains("fixed_concurrency"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Regression (validation recheck, Dec 6: far session windows ran out of memory). With
/// t_end, T_sess_max, max_tail and T_abandon all 1e9 (as the validation harness writes them),
/// resolved requests kept their T_abandon checks scheduled, so the clock ran to ~1e9, and the
/// observer wrote one row per Δ up to `sim_end >= t_end`. Now a resolved request drops its
/// check, the run drains at its last event, and the series stop subdividing there: a few rows,
/// the same requests as a near window, and the bill still covers the whole costed window.
#[test]
fn far_window_session_run_has_bounded_series() {
    use spotlab_core::workload::sources::{
        SessionComposition, SessionFile, SessionFormSource, Window,
    };
    let dir = std::env::temp_dir().join(format!("spotlab-drv-farwin-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = Arc::new(SessionFile::open(&session_file(&dir)).unwrap());
    let run = |t_end: f64| {
        let src = SessionFormSource::new(
            file.clone(),
            SessionComposition::Replay,
            42,
            Window::new(0.0, t_end),
        )
        .unwrap();
        let mut d = driver(
            Fx {
                t_end,
                t_abandon: 1e9,
                fleet: vec![active(Market::OnDemand)],
                ..Fx::default()
            },
            Box::new(drain()),
        );
        d.p.t_sess_max = 1e9;
        d.p.max_tail = 1e9;
        d.workload = Workload::Sessions(Box::new(src));
        let out = d.run().unwrap();
        let d = out.driver;
        let last = d.requests().iter().filter_map(|r| r.completion_t).fold(0.0, f64::max);
        let rows = (d.obs.fleet_rows.len(), d.obs.role_rows.len(), d.obs.rep_rows.len());
        let tail = d.obs.fleet_rows.last().map(|r| (r.t_lo, r.t_hi));
        let a = d.artifacts_with(true, true);
        (out.sim_end, last, rows, tail, a)
    };
    let (end, last, (fleet, role, rep), tail, far) = run(1e9);
    assert_eq!(far.requests.len(), 6);
    assert_eq!(far.summary["turns_counted"], 6);
    assert!(last > 0.0 && last < 100.0, "last completion {last}");
    // sim_end keeps its meaning (the stop condition), but the frozen rest is one interval.
    assert_eq!(end, 1e9);
    let max_rows = (last / 10.0).ceil() as usize + 2;
    assert!(fleet <= max_rows && role <= max_rows && rep <= max_rows, "{fleet} {role} {rep} rows");
    let (lo, hi) = tail.unwrap();
    assert!(lo <= last && hi == end, "last fleet row [{lo}, {hi}]");
    // Same requests as a near window; the bill scales with t_end (the idle rest is billed).
    let (_, _, _, _, near) = run(1e6);
    assert_eq!(
        serde_json::to_string(&far.requests).unwrap(),
        serde_json::to_string(&near.requests).unwrap()
    );
    let total = |a: &crate::driver::record::Artifacts| a.summary["bill"]["total"].as_f64().unwrap();
    let ratio = total(&far) / total(&near);
    assert!((ratio - 1000.0).abs() < 1.0, "bill ratio {ratio}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Codex review of the drained-run fix, finding 2 (fixture; asserted in outputs.rs): one
/// on-demand replica, costed window [10, 100); a request that completes well before t_warm and
/// an oversized one rejected at t = 0. The run drains within the first second.
pub(super) fn run_drained_before_warm() -> Driver {
    let mut d = driver(
        Fx {
            fleet: vec![active(Market::OnDemand)],
            reqs: vec![(0.0, 64, 4), (0.0, 40_000, 4)],
            t_warm: 10.0,
            t_end: 100.0,
            ..Fx::default()
        },
        Box::new(drain()),
    );
    d.set_outputs_level(observe::Level::Full);
    d.run().unwrap().driver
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
    // converge: a load belongs to the instance; its worker is created at activation, so a load
    // cancelled before activation names no worker.
    assert_eq!(x.worker, None, "{x:?}");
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
    use crate::policy::repair::{member_request, single_plan};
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
    Box::new(crate::policy::migrate::MigrateAll::new(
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
        assert_eq!(crate::policy::migrate::token_interval_s(&ctx, w), step);
        step
    };
    d.engine.enable_speculative_on(0, spec, 1, 2).unwrap();
    let ctx = ctx::DriverCtx::new(&mut d, None);
    let w = inst_worker(&ctx, InstanceId(0));
    let commits = Ctx::expected_commits_per_pass(&ctx, w).unwrap();
    assert!((commits - 2.2).abs() < 1e-12);
    let step = Ctx::decode_step_estimate_s(&ctx, w).unwrap();
    assert!(step > plain, "the verify pass of 3 positions costs more");
    let itl = crate::policy::migrate::token_interval_s(&ctx, w);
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
        let cands = crate::policy::migrate::candidates(&*ctx, ev.src);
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
    kind: crate::policy::hybrid::HybridKind,
    p: crate::policy::MigrateParams,
    g: f64,
    survival: Vec<u32>,
) -> Box<dyn RecoveryPolicy> {
    Box::new(crate::policy::hybrid::Hybrid::new(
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
    use crate::policy::hybrid::HybridKind;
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
    use crate::policy::hybrid::HybridKind;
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
    use crate::policy::hybrid::HybridKind;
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
    use crate::policy::hybrid::HybridKind;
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
    // Make-before-break: the promotion seats two new replicas (4, 5) on the standby while the
    // noticed replicas 0 and 1 drain.
    assert_eq!(ready_on_2, vec![4, 5], "{:?}", log.lock().unwrap());
    let c = ctx::DriverCtx::new(&mut d, None);
    for r in [4, 5] {
        let v = Ctx::replica(&c, spotlab_core::ReplicaId(r)).unwrap();
        assert_eq!(v.members.iter().map(|m| m.instance).collect::<Vec<_>>(), vec![InstanceId(2)], "{v:?}");
    }
    drop(c);
    assert_no_dup_or_loss(&d);
}

/// §3.1 tie: a request held for an undetected loss that times out (T_gap) inside the
/// detection window is omitted from that loss's replay list at t_d.
#[test]
fn tie_timeout_while_held_for_detection() {
    // Round robin: requests 0, 2, 4 land on instance 0 (killed at 0.5, detected at 5.5). 0 and
    // 2 (decoding at 0.5) stall and time out (T_gap, from their last commit) at ~2.5, inside
    // the window; 4 arrives at the dead worker in the window (4.0), never commits, and is
    // replayed at the detection.
    let f = Fx {
        reqs: vec![(0.0, 64, 8000), (0.01, 64, 8000), (0.02, 64, 8000), (0.03, 64, 8000), (4.0, 64, 8000), (4.01, 64, 8000)],
        events: vec![ev(1, 0.5, spot_pool(), 1.0)],
        notice: Some(Arc::new(LeadZero)),
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        detect_s: 5.0,
        t_gap: 2.0,
        ..Fx::default()
    };
    let (pol, _, calls) = recorded(drain(), false);
    let d = driver(f, pol).run().unwrap().driver;
    let l = losts(&calls);
    let (t, lost) = l.iter().find(|(_, x)| x.failed_execution.is_some_and(|k| k.replica.0 == 0)).unwrap();
    assert_eq!(*t, 5.5);
    let status = |id: &str| d.requests().iter().find(|r| r.id.0 == id).unwrap().status;
    let story = |id: &str| -> Vec<&String> {
        d.trace.iter().filter(|s| s.contains(id) || s.starts_with("kill") || s.starts_with("defer_kill") || s.starts_with("on_replica_lost")).collect()
    };
    assert_eq!(status("0/00000000"), Status::TimedOut, "{:#?}", story("0/00000000"));
    assert_eq!(status("0/00000002"), Status::TimedOut, "{:#?}", story("0/00000002"));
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
    use crate::policy::repair::{member_request, single_plan};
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

/// Review finding 8: `fleet_mix.deficit_s` counts replicas against the replica target. Two
/// healthy packed instances (k = 2 width-1 replicas each) with no event: N_target = 4 replicas
/// and 4 are covered the whole window, so no deficit (before the fix: 2 instances against 4,
/// a deficit of 2 × t_end).
#[test]
fn packed_fleet_mix_has_no_deficit_when_failure_free() {
    let f = Fx {
        packed: 2,
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        reqs: busy_reqs(16, 0.0, 0.25),
        max_num_seqs: 4,
        t_end: 100.0,
        avail_out: AvailOutputs { fleet_mix: true, ..Default::default() },
        ..Fx::default()
    };
    let d = driver(f, Box::new(drain())).run().unwrap().driver;
    assert_eq!(d.n_target.get(&Role::Aggregated), Some(&4));
    let m = &d.artifacts(false).summary["fleet_mix"]["aggregated"];
    assert_eq!(m["deficit_s"].as_f64(), Some(0.0), "{m}");
    assert_no_dup_or_loss(&d);
}

/// Regression (e56fb5e): an open-loop `P = 1` run stops at its tail end, not at the end of its
/// trace. Arrivals continue every second to 1199 past t_end = 200 (uncounted); with no event
/// the idle refund tail is skipped, so the run ends once the counted work resolves, shortly
/// after 200 (before the fix, a `P = 1` batch always in flight held the run to the trace end).
#[test]
fn open_loop_p1_stops_at_the_tail_end_not_the_trace_end() {
    let f = Fx {
        fleet: vec![active(Market::OnDemand), active(Market::OnDemand)],
        reqs: (0..1200).map(|k| (k as f64, 64, 200)).collect(),
        t_end: 200.0,
        ..Fx::default()
    };
    let out = driver(f, Box::new(drain())).run().unwrap();
    assert!(out.sim_end >= 200.0 && out.sim_end < 260.0, "sim_end {}", out.sim_end);
    let counted: Vec<_> = out.driver.requests().iter().filter(|r| r.counted).collect();
    assert_eq!(counted.len(), 200);
    assert!(counted.iter().all(|r| r.status == Status::Completed));
}

// ---------------------------------------------------------------------------------------------
// PP1 reference recheck findings (convergence.md "As built"): staged replacements load before
// the cutover, ts_role starting/standby gauges, retired-by-swap replicas, policy drain rows.

/// The time `inst`'s replica (the first one it served) stopped: its first `drained` or
/// `invalidated` row.
fn stop_time(d: &Driver, inst: InstanceId) -> Time {
    let replica = d.rt.events.iter().find(|e| e.transition == "joined" && e.members.contains(&inst)).unwrap().key.replica;
    d.rt.events
        .iter()
        .find(|e| e.key.replica == replica && matches!(e.transition, "drained" | "invalidated"))
        .unwrap()
        .time
}

/// A `replace_at = "notice"` replacement is a separate instance: its weight-load flow starts
/// when it has booted (5 + 5), not when the noticed replica stops; it is ready at 10 + 2 + 1
/// + 5 = 18 and joins when the old execution stops (long requests keep it draining to its
/// kill at 65). Before the fix its load waited for the stop.
#[test]
fn staged_replacement_loads_before_the_cutover() {
    for policy in [
        Box::new(Drain::new(ReplaceAt::Notice)) as Box<dyn RecoveryPolicy>,
        Box::new(Replay::new(ReplaceAt::Notice)),
    ] {
        let replay = policy.name() == "replay";
        let mut f = flow_fx(vec![active(Market::Spot), active(Market::OnDemand)], vec![ev(11, 5.0, spot_pool(), 1.0)]);
        f.notice = Some(Arc::new(FixedLead(60.0)));
        f.reqs = (0..16).map(|_| (0.0, 64, 8000)).collect();
        f.max_num_seqs = 8;
        f.t_end = 400.0;
        let d = driver(f, policy).run().unwrap().driver;
        let wl: Vec<_> = d.flows().iter().filter(|fl| fl.instance == InstanceId(2)).collect();
        assert_eq!(wl.len(), 1, "{wl:?}");
        assert!(close(wl[0].start, 10.0) && close(wl[0].end.unwrap(), 12.0), "{wl:?}");
        let stop = stop_time(&d, InstanceId(0));
        if replay {
            // Replay kills the workers at the notice: the stop is at once.
            assert!(close(stop, 5.0), "{stop}");
        } else {
            assert!(stop > 18.0, "the old replica must still serve when the replacement is ready: {stop}");
        }
        let join = kinds(&d, 2).into_iter().find(|(_, k)| *k == "ready_join").unwrap().0;
        assert!(close(join, stop.max(18.0)), "join {join}, stop {stop}");
        assert_no_dup_or_loss(&d);
    }
}

/// `ts_role.replicas_starting` counts replicas being rebuilt (`reconfiguring`): the drain
/// replacement launched at the kill (220) starts until it joins at 233. `replicas_standby`
/// counts the replicas warm standbys could host.
#[test]
fn ts_role_counts_starting_and_standby_replicas() {
    let rows_in = |d: &Driver, lo: f64, hi: f64| -> Vec<(f64, u64, u64)> {
        d.obs
            .role_rows
            .iter()
            .filter(|r| r.t_lo >= lo && r.t_hi <= hi)
            .map(|r| (r.t_lo, r.gauge[0].replicas_starting, r.gauge[0].replicas_standby))
            .collect()
    };
    let f = Fx {
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        reqs: busy_reqs(200, 0.0, 1.0),
        max_num_seqs: 8,
        events: vec![ev(11, 100.0, spot_pool(), 1.0)],
        t_end: 400.0,
        ..Fx::default()
    };
    let mut d = driver(f, Box::new(drain()));
    d.set_outputs_level(super::observe::Level::Full);
    let d = d.run().unwrap().driver;
    assert_eq!(kinds(&d, 2), vec![(220.0, "launch"), (233.0, "ready_join")]);
    let starting = rows_in(&d, 221.0, 232.0);
    assert!(!starting.is_empty() && starting.iter().all(|r| r.1 == 1), "{starting:?}");
    let quiet: Vec<_> = rows_in(&d, 120.0, 219.0).into_iter().chain(rows_in(&d, 240.0, 400.0)).collect();
    assert!(!quiet.is_empty() && quiet.iter().all(|r| r.1 == 0 && r.2 == 0), "{quiet:?}");

    // OPF: one standby before the notice (promoted at 100); its spot replacement is a ready
    // standby from 233.
    let f = Fx {
        fleet: vec![active(Market::Spot), active(Market::OnDemand), standby(Market::OnDemand)],
        reqs: busy_reqs(200, 0.0, 1.0),
        max_num_seqs: 8,
        events: vec![ev(11, 100.0, spot_pool(), 1.0)],
        t_end: 400.0,
        ..Fx::default()
    };
    let mut d = driver(f, Box::new(opf()));
    d.set_outputs_level(super::observe::Level::Full);
    let d = d.run().unwrap().driver;
    let before = rows_in(&d, 20.0, 99.0);
    assert!(!before.is_empty() && before.iter().all(|r| r.2 == 1), "{before:?}");
    // The replacement standby boots from 220: it counts as starting until it is ready.
    let booting = rows_in(&d, 221.0, 232.0);
    assert!(!booting.is_empty() && booting.iter().all(|r| r.1 == 1 && r.2 == 0), "{booting:?}");
    // The run's last interval (after 233; the grid stops at the last event).
    let last = d.obs.role_rows.last().unwrap();
    assert!(last.t_lo >= 233.0, "{}", last.t_lo);
    assert_eq!((last.gauge[0].replicas_starting, last.gauge[0].replicas_standby), (0, 1));

    // A staged notice-time replacement counts as starting while the noticed replica still
    // serves (launch 100, joins 113), as a reconfiguring one does after the stop.
    let f = Fx {
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        reqs: busy_reqs(200, 0.0, 1.0),
        max_num_seqs: 8,
        events: vec![ev(11, 100.0, spot_pool(), 1.0)],
        t_end: 400.0,
        ..Fx::default()
    };
    let mut d = driver(f, Box::new(Drain::new(ReplaceAt::Notice)));
    d.set_outputs_level(super::observe::Level::Full);
    let d = d.run().unwrap().driver;
    assert_eq!(kinds(&d, 2), vec![(100.0, "launch"), (113.0, "ready_join")]);
    let starting = rows_in(&d, 100.0, 113.0);
    assert!(starting.len() == 13 && starting.iter().all(|r| r.1 == 1), "{starting:?}");
}

/// OPF make-before-break: the replica superseded by the promoted standby drains and retires.
/// Its last row shows `retired` and it adds no orphaned (degraded) replica-seconds; the
/// policy's `retire_replica` is a `policy_action` row.
#[test]
fn make_before_break_retires_the_superseded_replica() {
    let f = Fx {
        fleet: vec![active(Market::Spot), active(Market::OnDemand), standby(Market::OnDemand)],
        reqs: busy_reqs(200, 0.0, 1.0),
        max_num_seqs: 8,
        events: vec![ev(11, 100.0, spot_pool(), 1.0)],
        t_end: 400.0,
        ..Fx::default()
    };
    let mut d = driver(f, Box::new(opf()));
    d.set_outputs_level(super::observe::Level::Full);
    let d = d.run().unwrap().driver;
    assert_eq!(kinds(&d, 2), vec![(100.0, "promote"), (130.0, "ready_join")]);
    let old = d.rt.events.iter().find(|e| e.transition == "joined" && e.members == [InstanceId(0)]).unwrap().key.replica;
    let last = d.rt.events.iter().rev().find(|e| e.key.replica == old).unwrap();
    assert_eq!(last.state, spotlab_core::ReplicaState::Retired, "{last:?}");
    assert_eq!(d.rt.replicas[old.0].state, spotlab_core::ReplicaState::Retired);
    let s = super::readout::RuntimeReadout::role_replica_summary(&d, Role::Aggregated, 400.0);
    assert_eq!(s.orphaned_replica_s, 0.0, "{s:?}");
    // The promoted replica rebuilds for the promotion latency only.
    assert!(close(s.degraded_replica_s, 30.0), "{s:?}");
    assert!(d.obs.actions.iter().any(|a| a.action == Some("retire_replica")));
    check_bills(&d);
    assert_no_dup_or_loss(&d);
}

/// A policy drain (`Ctx::drain_replica`) writes a `drain` row per member instance when the
/// drain starts; the notice's own drain writes none.
#[test]
fn policy_drain_writes_a_drain_row() {
    let policy = Script::new("drain_other")
        .on_notice(|c, _, _, _| {
            let other = c.instance_replicas(InstanceId(1))[0];
            c.drain_replica(other);
            // A second request for the same drain starts nothing.
            c.drain_replica(other);
        })
        .boxed();
    let f = Fx {
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        reqs: busy_reqs(50, 0.0, 1.0),
        max_num_seqs: 8,
        events: vec![ev(11, 30.0, spot_pool(), 1.0)],
        t_end: 400.0,
        ..Fx::default()
    };
    let d = driver(f, policy).run().unwrap().driver;
    let drains: Vec<_> = d.instance_events().iter().filter(|e| e.kind == "drain").collect();
    assert_eq!(drains.len(), 1, "{drains:?}");
    assert_eq!((drains[0].t, drains[0].instance), (30.0, Some(InstanceId(1))));
    assert!(drains[0].details["replica"].is_u64() && drains[0].details["generation"] == 0, "{:?}", drains[0]);
}


/// A packed neighbour that stops before its instance's kill is still repaired (notice 10, kill
/// 15). Replica A of the noticed packed instance finishes its short request and drains at the
/// notice (orphaned, awaiting the kill); replica B serves long requests until the kill ends its
/// execution. The kill reports both (B's failed execution, then A as a stopped seated replica)
/// and the one replacement instance hosts both. Before the fix A was reported only when the
/// cause ended no execution, so it stayed orphaned for the rest of the run.
#[test]
fn packed_neighbour_drained_before_the_kill_is_repaired() {
    let (pol, _, calls) = recorded(Drain::new(ReplaceAt::Kill), false);
    let mut f = packed_fx(0.0);
    f.notice = Some(Arc::new(FixedLead(5.0)));
    f.reqs = vec![(0.0, 64, 8), (0.0, 64, 8000), (0.0, 64, 8000), (0.0, 64, 8000)];
    f.t_end = 200.0;
    let mut d = driver(f, pol).run().unwrap().driver;
    let stops: Vec<(usize, &str, Time)> = d
        .rt
        .events
        .iter()
        .filter(|e| e.members.contains(&InstanceId(0)) && matches!(e.transition, "drained" | "invalidated"))
        .map(|e| (e.key.replica.0, e.transition, e.time))
        .collect();
    assert!(stops.iter().any(|s| s.1 == "drained" && s.2 < 15.0), "one replica stops before the kill: {stops:?}");
    assert!(stops.iter().any(|s| s.1 == "invalidated" && close(s.2, 15.0)), "the other dies at the kill: {stops:?}");
    let l = losts(&calls);
    assert_eq!(l.len(), 2, "{l:#?}");
    assert!(l[0].1.failed_execution.is_some() && l[1].1.failed_execution.is_none(), "{l:#?}");
    assert_eq!(loss_subject(&l[0].1), loss_subject(&l[1].1), "the same victim");
    assert_eq!(l[1].1.expected_repair.unwrap().replica.0, stops.iter().find(|s| s.1 == "drained").unwrap().0);
    let launched: Vec<_> = d.instances().filter(|i| i.id().0 >= 2).collect();
    assert_eq!(launched.len(), 1, "one launch for both replicas");
    let c = ctx::DriverCtx::new(&mut d, None);
    assert_eq!(Ctx::instance_replicas(&c, InstanceId(2)).len(), 2);
    drop(c);
    assert!(d.rt.replicas.iter().all(|r| r.state == spotlab_core::ReplicaState::Serving));
    assert_no_dup_or_loss(&d);
}

// ---------------------------------------------------------------------------------------------
// fin-recov review: concurrent loads on one instance, hidden staged seats, retirement of a
// staged replacement, standby gauges.

/// Busy width-1 replicas on [spot, on-demand] packed k = 2 (replicas 0, 1 on instance 0), a
/// 100 s notice of instance 0 at 10 and 10 GB weight-load flows.
fn packed_flow_fx() -> Fx {
    let mut f = flow_fx(vec![active(Market::Spot), active(Market::OnDemand)], vec![ev(1, 10.0, spot_pool(), 1.0)]);
    f.packed = 2;
    f.notice = Some(Arc::new(FixedLead(100.0)));
    f.reqs = (0..8).map(|_| (0.0, 64, 8000)).collect();
    f.max_num_seqs = 8;
    f.t_end = 300.0;
    f
}

/// A packed seat staged on a replacement whose first load is still in flight starts a second
/// load next to it; neither clobbers the other. Replica 0's staged replacement (instance 2)
/// boots at 15 and loads; at 16 replica 1 is staged on its free seat. Both loads complete and
/// both replicas join instance 2 once their executions stop. Before the fix the second load
/// replaced the first's record, so replica 0 never joined.
#[test]
fn late_packed_seat_loads_beside_the_first() {
    use crate::policy::repair::{member_request, single_plan};
    use spotlab_core::SlotTarget;
    let policy = Script::new("late_seat")
        .on_notice(|c, key, _, _| {
            if let Some(k) = key.filter(|k| k.replica.0 == 0) {
                let v = c.replica(k.replica).unwrap();
                c.reconfigure(single_plan(&v, vec![SlotTarget::Launch(member_request(&v))])).unwrap();
                c.set_timer(16.0, 7);
            }
        })
        .on_timer(|c, tag| {
            if tag == 7 {
                let v = c.replica(ReplicaId(1)).unwrap();
                c.reconfigure(single_plan(&v, vec![SlotTarget::Use(InstanceId(2))])).unwrap();
            }
        })
        .on_drained(|c, key| {
            // The stop authorizes the staged seat (as the repair rule's `KeepReservation`).
            let v = c.replica(key.replica).unwrap();
            if let spotlab_core::SlotOccupancy::PendingLaunch(x) = v.slots[0] {
                c.reconfigure(single_plan(&v, vec![SlotTarget::KeepReservation(x)])).unwrap();
            }
        })
        .boxed();
    let d = driver(packed_flow_fx(), policy).run().unwrap().driver;
    let stop = d.rt.events.iter().find(|e| e.key.replica.0 == 0 && e.transition == "drained").unwrap().time;
    let wl: Vec<_> = d.flows().iter().filter(|fl| fl.instance == InstanceId(2)).collect();
    assert_eq!(wl.len(), 2, "{wl:?}");
    assert!(wl.iter().all(|fl| fl.end.is_some() && !fl.cancelled), "{wl:?}");
    assert!(close(wl[0].start, 15.0) && close(wl[1].start, 16.0), "{wl:?}");
    for r in [0, 1] {
        let join = d.rt.events.iter().find(|e| e.key.replica.0 == r && e.transition == "joined" && e.members == [InstanceId(2)]);
        assert!(join.is_some_and(|e| e.time >= stop.max(16.0)), "replica {r}: {:?}", d.rt.events);
        assert_eq!(d.rt.replicas[r].state, spotlab_core::ReplicaState::Serving);
    }
}

/// A staged replacement retired with its replica stops loading: the replica (busy, noticed at
/// 10) stages instance 2, whose 1 TB load (200 s) starts at 15; the policy retires the replica,
/// so at its stop the staged seat is released and the load is cancelled.
#[test]
fn retired_staged_replacement_cancels_its_load() {
    use crate::policy::repair::{member_request, single_plan};
    use spotlab_core::SlotTarget;
    let policy = Script::new("retire_staged")
        .on_notice(|c, key, _, _| {
            if let Some(k) = key {
                let v = c.replica(k.replica).unwrap();
                c.reconfigure(single_plan(&v, vec![SlotTarget::Launch(member_request(&v))])).unwrap();
                c.retire_replica(k.replica);
            }
        })
        .boxed();
    let mut f = flow_fx(vec![active(Market::Spot), active(Market::OnDemand)], vec![ev(1, 10.0, spot_pool(), 1.0)]);
    f.notice = Some(Arc::new(FixedLead(100.0)));
    f.load = WeightLoad::Flow { bytes: 1_000_000_000_000, fetches: 1, cap_bytes_per_s: None, deser_s: 1.0 };
    f.reqs = (0..8).map(|_| (0.0, 64, 8000)).collect();
    f.max_num_seqs = 8;
    f.t_end = 400.0;
    let d = driver(f, policy).run().unwrap().driver;
    let wl: Vec<_> = d.flows().iter().filter(|fl| fl.instance == InstanceId(2)).collect();
    assert_eq!(wl.len(), 1, "{wl:?}");
    let stop = stop_time(&d, InstanceId(0));
    assert!(stop < 200.0 && wl[0].cancelled && close(wl[0].end.unwrap(), stop), "{wl:?} stop {stop}");
    assert_eq!(d.rt.replicas[0].state, spotlab_core::ReplicaState::Retired);
}

/// Notice leads by pool event: a long notice for event 1, none (a zero-lead kill) otherwise.
struct LeadByEvent;

impl NoticeModel for LeadByEvent {
    fn notice(&self, ev: &PoolEvent, _: &InstanceSlot, _: u64) -> spotlab_core::Notice {
        let lead_s = if ev.id == EventId(1) { 1000.0 } else { 0.0 };
        spotlab_core::Notice { lead_s, action: spotlab_core::DeadlineAction::Terminate, early_signal_s: None }
    }
}

/// A hidden zero-lead kill of a staged replacement stays hidden until detection: replica 0
/// (busy, its spot instance noticed at 1) stages an on-demand replacement (instance 2), which
/// boots at 6 and is killed with zero lead at 7 while loading (detect_s = 5). Until 12 the
/// policy still sees instance 2 alive and the replica's slot pending on it; after detection,
/// neither.
#[test]
fn hidden_kill_of_a_staged_seat_stays_hidden() {
    use crate::policy::repair::{member_request, single_plan};
    use spotlab_core::{SlotOccupancy, SlotTarget};
    type Seen = Vec<(u64, bool, Vec<SlotOccupancy>, Vec<usize>)>;
    let seen: Arc<Mutex<Seen>> = Arc::default();
    let s2 = seen.clone();
    let policy = Script::new("stage_od")
        .on_notice(|c, key, _, _| {
            if let Some(k) = key.filter(|k| k.replica.0 == 0) {
                let v = c.replica(k.replica).unwrap();
                let launch = spotlab_core::LaunchRequest { market: Market::OnDemand, ..member_request(&v) };
                c.reconfigure(single_plan(&v, vec![SlotTarget::Launch(launch)])).unwrap();
                c.set_timer(9.0, 2);
                c.set_timer(13.0, 3);
            }
        })
        .on_timer(move |c, tag| {
            let alive = c.instance(InstanceId(2)).is_some_and(|v| !matches!(v.state, LifecycleState::Stopped | LifecycleState::Ended));
            let slots = c.replica(ReplicaId(0)).unwrap().slots;
            let on2 = c.instance_replicas(InstanceId(2)).into_iter().map(|k| k.replica.0).collect();
            s2.lock().unwrap().push((tag, alive, slots, on2));
        })
        .boxed();
    let mut f = flow_fx(
        vec![active(Market::Spot), active(Market::Spot)],
        vec![ev(1, 1.0, spot_pool(), 1.0), ev(2, 7.0, od_pool(), 1.0)],
    );
    f.notice = Some(Arc::new(LeadByEvent));
    f.detect_s = 5.0;
    f.reqs = (0..8).map(|_| (0.0, 64, 8000)).collect();
    f.max_num_seqs = 8;
    f.t_end = 60.0;
    let d = driver(f, policy).run().unwrap().driver;
    assert!(d.insts[&InstanceId(2)].end.is_some_and(|(t, _)| close(t, 7.0)), "{:?}", d.insts[&InstanceId(2)].end);
    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 2, "{seen:?}");
    let (_, alive, slots, on2) = &seen[0];
    assert!(*alive, "{seen:?}");
    assert_eq!(slots, &vec![SlotOccupancy::PendingLaunch(InstanceId(2))], "{seen:?}");
    assert_eq!(on2, &vec![0], "{seen:?}");
    let (_, alive, slots, on2) = &seen[1];
    assert!(!*alive && on2.is_empty(), "{seen:?}");
    assert!(!slots.contains(&SlotOccupancy::PendingLaunch(InstanceId(2))), "{seen:?}");
}

/// The mask outlives the execution: as above, instance 2 (replica 0's staged replacement) is
/// killed with zero lead at 7 (detect_s = 5), but the policy drains replica 0 at 8, so it stops
/// before detection. At 10 its new (stopped) execution still shows the seat pending on instance
/// 2, and `instance_replicas(2)` still lists it; after detection at 12 neither, and the loss
/// names the stopped replica's current execution as the repair target.
#[test]
fn hidden_staged_seat_stays_masked_after_the_replica_stops() {
    use crate::policy::repair::{member_request, single_plan};
    use spotlab_core::{SlotOccupancy, SlotTarget};
    type Seen = Vec<(u64, u64, Vec<SlotOccupancy>, Vec<usize>)>;
    let seen: Arc<Mutex<Seen>> = Arc::default();
    let lost: Arc<Mutex<Vec<(Option<ExecutionKey>, Option<ExecutionKey>, f64)>>> = Arc::default();
    let (s2, l2) = (seen.clone(), lost.clone());
    let policy = Script::new("stage_od_then_drain")
        .on_notice(|c, key, _, _| {
            if let Some(k) = key.filter(|k| k.replica.0 == 0) {
                let v = c.replica(k.replica).unwrap();
                let launch = spotlab_core::LaunchRequest { market: Market::OnDemand, ..member_request(&v) };
                c.reconfigure(single_plan(&v, vec![SlotTarget::Launch(launch)])).unwrap();
                c.set_timer(10.0, 2);
                c.set_timer(13.0, 3);
            }
        })
        .on_timer(move |c, tag| {
            let v = c.replica(ReplicaId(0)).unwrap();
            let on2 = c.instance_replicas(InstanceId(2)).into_iter().map(|k| k.replica.0).collect();
            s2.lock().unwrap().push((tag, v.key.generation, v.slots, on2));
        })
        .on_lost(move |_, l| {
            l2.lock().unwrap().push((l.failed_execution, l.expected_repair, l.detect_at));
        })
        .boxed();
    let mut f = flow_fx(
        vec![active(Market::Spot), active(Market::Spot)],
        vec![ev(1, 1.0, spot_pool(), 1.0), ev(2, 7.0, od_pool(), 1.0)],
    );
    f.notice = Some(Arc::new(LeadByEvent));
    f.detect_s = 5.0;
    f.reqs = (0..8).map(|_| (0.0, 64, 3600)).collect();
    f.max_num_seqs = 8;
    f.t_end = 60.0;
    let d = driver(f, policy).run().unwrap().driver;
    assert!(d.insts[&InstanceId(2)].end.is_some_and(|(t, _)| close(t, 7.0)), "{:?}", d.insts[&InstanceId(2)].end);
    let stop = d.rt.events.iter().find(|e| e.key.replica.0 == 0 && e.transition == "drained").unwrap().time;
    assert!(stop > 7.0 && stop < 10.0, "drained at {stop}: {:?}", d.rt.events);
    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 2, "{seen:?}");
    let (_, gen, slots, on2) = &seen[0];
    assert!(*gen > 0, "the replica has stopped: {seen:?}");
    assert_eq!(slots, &vec![SlotOccupancy::PendingLaunch(InstanceId(2))], "{seen:?}");
    assert_eq!(on2, &vec![0], "{seen:?}");
    let (_, _, slots, on2) = &seen[1];
    assert!(on2.is_empty(), "{seen:?}");
    assert!(!slots.contains(&SlotOccupancy::PendingLaunch(InstanceId(2))), "{seen:?}");
    let lost = lost.lock().unwrap().clone();
    let current = d.rt.replicas[0].key();
    assert!(
        lost.iter().any(|&(failed, repair, at)| failed.is_none() && repair == Some(current) && close(at, 12.0)),
        "{lost:?} current {current:?}"
    );
}

/// `replicas_standby` leaves out a noticed standby: the spot standby noticed at 100 (killed at
/// 160) counts until the notice only.
#[test]
fn noticed_standby_is_not_counted() {
    let f = Fx {
        fleet: vec![active(Market::OnDemand), standby(Market::Spot)],
        reqs: busy_reqs(50, 0.0, 1.0),
        max_num_seqs: 8,
        events: vec![ev(11, 100.0, spot_pool(), 1.0)],
        notice: Some(Arc::new(FixedLead(60.0))),
        t_end: 300.0,
        ..Fx::default()
    };
    let mut d = driver(f, Box::new(drain()));
    d.set_outputs_level(super::observe::Level::Full);
    let d = d.run().unwrap().driver;
    let standby = |lo: f64, hi: f64| -> Vec<u64> {
        d.obs.role_rows.iter().filter(|r| r.t_lo >= lo && r.t_hi <= hi).map(|r| r.gauge[0].replicas_standby).collect()
    };
    let before = standby(20.0, 99.0);
    assert!(!before.is_empty() && before.iter().all(|&n| n == 1), "{before:?}");
    let noticed = standby(100.0, 159.0);
    assert!(!noticed.is_empty() && noticed.iter().all(|&n| n == 0), "{noticed:?}");
}

// Deleted (converge): tests_pp's replay_hold_survives_duplicate_deferred_resubmit_timeout_and_
// superseding_generation. Under v3 visibility no visible action can supersede the hidden
// successor while the hold lasts (before detection the policy sees only the masked execution;
// terminating the survivor makes the loss visible at once), so the situation it protected
// cannot arise.
#[path = "tests_r3.rs"]
mod r3;

#[path = "tests_r4.rs"]
mod r4;

#[path = "tests_detect.rs"]
mod detect_tests;

// SpotServe/re-shard tests (ported to the replica-keyed traits).
#[path = "tests_reshard.rs"]
mod reshard_tests;

// PP membership and shrink tests (ported).
#[path = "tests_pp.rs"]
mod pp_tests;
