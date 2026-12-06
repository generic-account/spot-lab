//! Unified discrete-event engine. Pure state machine: knows about pools,
//! workers, the event heap, KV bookkeeping and time. Knows nothing about
//! request generation, metrics, real wall-clock, or how to render progress.
//! Drivers (batch [`super::simulator::Simulator`], serve `crate::serve::engine`)
//! pump it by alternating `next_event_time` / `submit` / `step`.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};

use super::spec::{DepthSample, DraftPlan, PlanCosts, SpecPlanner};
use crate::compute::ComputeEngine;
use crate::config::{
    AcceptanceModel, ClusterSpec, DisaggTopology, GammaPolicy, HandoffBytes, ModelSpec,
    RouterConfig, SchedulerConfig, SourcePolicy, SpeculativeConfig,
};
use crate::kv_cache::{
    ClassStats, EdgeId, Endpoint, FlowClass, FlowStat, KVCacheManager, KvEvent, MemoryGraph, Owner,
    PrefixCacheStats, SharedMemoryGraph, SharedRadix, SharingPolicy,
};
use crate::request::{Request, SessionStep};
pub use crate::router::WorkerId;
use crate::router::{build_router, PrefixSignal, Router, RouterStats, WorkerSignal};
use crate::scheduler::scheduler::Held;
use crate::scheduler::{RecomputeFn, Scheduler, StepPlan};

pub type PoolId = usize;

// SPOTLAB: patch 8
mod migration;
// SPOTLAB: PP (docs/design/pp.md §3.2).
mod pp_stage;
pub use pp_stage::{
    PpBatchRecord, PpComputeRecord, PpHopRecord, PpPoolMeta, PpRequestRecord, PpTiming, PpTrace, StageSplit,
};
use pp_stage::{PpPipe, PpStart};
// SPOTLAB: PP package 4 (docs/design/pp.md §6.3).
mod pd;
pub use pd::HandoffConnector;
pub use migration::{
    MigrationAbortReason, MigrationConfig, MigrationEvent, MigrationEventKind, MigrationMode,
    HeldRequest, MigrationRefused,
};

/// SPOTLAB: patch 8. What [`Engine::evict_request`] did.
pub type EvictOutcome = CancelOutcome;

/// Per-request timing breakdown produced when a request completes.
#[derive(Debug, Clone)]
pub struct RequestTiming {
    pub request_id: String,
    pub arrival_time: f64,
    /// Time the request's prefill phase finished on the prefill worker. For
    /// aggregated topologies, falls back to `first_token_time`.
    pub prefill_done_time: f64,
    /// Time the KV hand-off transfer completed and the request entered the
    /// decode worker. Equal to `prefill_done_time` for aggregated mode.
    pub handoff_done_time: f64,
    /// Time the first output token reached the client (= TTFT relative to
    /// arrival): the end of the pass that completed the prompt, or on a
    /// disaggregated topology the end of the KV hand-off, which carries it.
    pub first_token_time: f64,
    pub completion_time: f64,
    pub num_prompt_tokens: u32,
    pub num_output_tokens: u32,
    /// Prompt tokens served from the prefix cache at admission.
    pub num_cached_tokens: u32,
    /// Prompt-prefix tokens already resident on the selected decoder when
    /// the hand-off began (`None` in aggregated mode).
    pub decode_cached_tokens: Option<u32>,
    /// Session workloads: which step of which session this was.
    pub session: Option<Box<SessionStep>>,
    /// Memory-graph id of the worker that served the request.
    pub worker: Option<u32>,
    /// Times the request was preempted (and recomputed) before completing.
    pub num_preemptions: u32,
    /// Refused at submission (context larger than the worker's KV cache).
    pub rejected: bool,
    /// The prefix lookup that fixed `num_cached_tokens` (see
    /// [`crate::request::LookupRecord`]).
    pub lookup: Option<crate::request::LookupRecord>,
}

impl RequestTiming {
    pub fn ttft(&self) -> f64 {
        self.first_token_time - self.arrival_time
    }
    pub fn e2e(&self) -> f64 {
        self.completion_time - self.arrival_time
    }
    /// Mean time per output token, computed across the decode phase only
    /// (token 1 onwards).
    pub fn tpot(&self) -> Option<f64> {
        if self.num_output_tokens <= 1 {
            return None;
        }
        let decode_span = self.completion_time - self.first_token_time;
        Some(decode_span / (self.num_output_tokens - 1) as f64)
    }
}

/// One worker = one scheduler + one compute engine + (transitively) one KV
/// cache manager.
pub(crate) struct Worker {
    pub scheduler: Scheduler,
    pub compute_engine: ComputeEngine,
    /// This worker's id in the topology's memory graph (pools numbered in
    /// order: prefill workers, then decode workers; a DP-attention replica
    /// is `ranks` consecutive ids; workers added at run time after every
    /// other). Its [`WorkerId`] is the same number.
    pub global_id: usize,
    /// DP-attention: this worker's rank within its replica (0 for a whole
    /// replica). The ranks of a replica step in lockstep as one group (see
    /// `WorkerPool::groups`).
    pub rank: usize,
    pub state: WorkerState,
    /// Whether the pool's router was told the worker joined (so must be
    /// told it left).
    joined: bool,
    /// A `WorkerRetire` event is pending for this draining worker.
    retiring: bool,
    /// Requests whose first token the worker's last iteration produced,
    /// reported to the router when that iteration ends, and that end.
    prefilled: Vec<String>,
    prefilled_at: f64,
    /// Under an overlap scheduler, the requests whose first token the last
    /// iteration produced: the client sees it when the next one ends.
    overlap_first_tokens: Vec<String>,
    /// A DP replica leader's prefill-delayer count: passes run while some
    /// ranks had prefill to start and others did not.
    delay_passes: u32,
    /// A DP replica leader's passes left in a long prompt's decode interval
    /// (`SchedulerConfig::long_prefill_decode_interval`): no rank prefills.
    defer_passes: u32,
    /// SPOTLAB: PP. The stage pipeline of a PP worker with P > 1.
    pp: Option<PpPipe>,
    /// SPOTLAB: detection delay (arch §8.9). Set by
    /// [`Engine::kill_worker_deferred`]: the rank is dead but still
    /// routable; what reaches it parks here until
    /// [`Engine::finish_removal`].
    dead: Option<DeadInbox>,
}

/// SPOTLAB: detection delay (arch §8.9). What a dead, still-routable rank
/// received since its kill.
#[derive(Default)]
struct DeadInbox {
    /// Requests routed to it (arrivals, resubmissions, P/D hand-offs), in
    /// arrival order. They never run.
    requests: Vec<Request>,
    /// Every delivery since the kill, cancelled ones included.
    routed: u64,
}

impl Worker {
    /// `graph` is the topology's KV memory graph and `global_id` this
    /// worker's id in it. The manager attaches to the graph when the worker
    /// has tiers there. A DP-attention rank gets `1 / ranks` of the
    /// replica's KV capacity and the replica-wide compute engine. PP uses
    /// a private HBM manager with the supplied logical KV byte budget.
    pub fn new(
        cluster: &ClusterSpec,
        model: ModelSpec,
        scheduler_config: SchedulerConfig,
        graph: Option<&SharedMemoryGraph>,
        global_id: usize,
        rank: usize,
        ranks: usize,
    ) -> Result<Self, String> {
        let kv_capacity = if graph.is_some() {
            cluster.kv_cache_capacity(&scheduler_config, cluster.resident_weight_bytes(&model))
                / ranks.max(1) as u64
        } else {
            scheduler_config.kv_cache_capacity
        };

        // Blocks are the model's content KV per block of tokens (the part
        // that grows for life: full-context layers, compressed history);
        // sliding windows and per-sequence state ride in auxiliary blocks.
        let policies = cluster.memory.policies();
        if let Some(bs) = scheduler_config.balance_set {
            bs.validate()?;
        }
        if !(scheduler_config.idle_pass_s.is_finite() && scheduler_config.idle_pass_s >= 0.0) {
            return Err(format!(
                "[scheduler] idle_pass_s must be >= 0, got {}",
                scheduler_config.idle_pass_s
            ));
        }
        let mut kv_cache_manager = KVCacheManager::for_model(
            kv_capacity,
            scheduler_config.block_size,
            &model,
            scheduler_config.enable_prefix_caching,
        )
        .with_hbm_eviction(policies.hbm_eviction);
        if let Some(graph) = graph {
            if graph.lock().unwrap().num_tiers(global_id) > 0 {
                kv_cache_manager = kv_cache_manager.with_memory(graph.clone(), global_id);
            }
        }
        if kv_cache_manager.total_blocks() == 0 {
            return Err(format!(
                "KV cache capacity ({} bytes) holds less than one {}-token block ({} bytes) of {}",
                kv_capacity,
                scheduler_config.block_size,
                kv_cache_manager.bytes_per_block(),
                model.name
            ));
        }

        let compute_engine = cluster
            .compute_engine(model.clone())
            .with_cascade_attention(
                scheduler_config.enable_cascade_attention,
                scheduler_config.block_size,
            );
        // `source = min_time` prices recomputing a tier-held prefix at the
        // worker's own step cost: a second engine over the same hardware.
        let recompute: Option<RecomputeFn> = match policies.source {
            SourcePolicy::Promote {} => None,
            SourcePolicy::MinTime {} => {
                let pricer = cluster.compute_engine(model);
                Some(Box::new(move |req: &Request, from: u32, tokens: u32| {
                    let mut probe = req.clone();
                    probe.num_computed_tokens = from;
                    probe.kv_blocks.clear();
                    pricer.calculate_iteration_time(&[&probe], &[tokens])
                }))
            }
        };
        let scheduler = Scheduler::new(scheduler_config.clone(), kv_cache_manager)
            .with_source(policies.source, recompute)
            .with_prefetch(policies.prefetch)
            .with_hicache(
                policies.promote_fill,
                policies.storage_prefetch,
                policies.load_overlap,
            );
        Ok(Self {
            scheduler,
            compute_engine,
            global_id,
            rank,
            state: WorkerState::Active,
            joined: true,
            retiring: false,
            prefilled: Vec::new(),
            prefilled_at: 0.0,
            overlap_first_tokens: Vec::new(),
            delay_passes: 0,
            defer_passes: 0,
            pp: None,
            dead: None,
        })
    }

    pub fn id(&self) -> WorkerId {
        WorkerId(self.global_id as u32)
    }

    /// An empty rank need not take the shared graph lock just to discover
    /// that [`Scheduler::schedule`] has nothing to do. A queued transfer
    /// completion is graph-owned state and therefore keeps the rank live.
    fn can_skip_schedule(&self, now: f64, completed_owners: &[Owner]) -> bool {
        !self.scheduler.has_local_work_for_schedule(now)
            && !completed_owners.contains(&Owner::Worker(self.global_id))
    }
}

/// What a pool's workers are built from, kept to build more at run time.
#[derive(Clone)]
struct PoolSpec {
    cluster: ClusterSpec,
    scheduler: SchedulerConfig,
    pp: Option<u32>,
    /// SPOTLAB: PP. Stage timing of a PP pool with P > 1, installed on every
    /// worker built from this spec (warm or reattached).
    pp_timing: Option<PpTiming>,
    /// SPOTLAB: PP recovery (pp.md §6.5 "Restart smaller on survivors").
    /// Prevalidated narrower layouts a worker of this pool may attach with,
    /// keyed by stage count. Empty unless a shrink policy configured them.
    pp_variants: Vec<PpVariant>,
}

/// SPOTLAB: PP recovery. A narrower prevalidated layout of a PP pool: a
/// worker attached on `stages` member nodes gets this logical KV capacity
/// and, for `stages > 1`, this stage timing (P = 1 keeps pass timing).
#[derive(Clone, Debug)]
pub struct PpVariant {
    pub stages: u32,
    pub kv_cache_capacity: u64,
    pub timing: Option<PpTiming>,
}

impl PoolSpec {
    /// Make `w` a pipelined worker if this pool has stage timing. A P = 1
    /// shrink variant keeps pass timing (vLLM's admission and length rules
    /// at `max_model_len` apply to every engine, pp.md §9).
    fn install_pp(&self, w: &mut Worker) {
        if let Some(t) = &self.pp_timing {
            w.scheduler.enable_pp(t.stages);
            w.pp = Some(PpPipe::new(t.clone()));
        }
    }

    /// The spec a PP worker on `stages` member nodes is built from: this
    /// one at the configured width, else the matching variant.
    fn pp_width(&self, stages: u32) -> Option<PoolSpec> {
        if self.pp == Some(stages) {
            return Some(self.clone());
        }
        let v = self.pp_variants.iter().find(|v| v.stages == stages)?;
        let mut spec = self.clone();
        spec.pp = Some(stages);
        spec.scheduler.kv_cache_capacity = v.kv_cache_capacity;
        spec.pp_timing = v.timing.clone();
        spec.pp_variants.clear();
        Some(spec)
    }
}

pub(crate) struct WorkerPool {
    /// Every worker the pool has had, by slot: the order they were added,
    /// so a fixed topology's replica index. A removed worker leaves `None`;
    /// slots are never reused.
    slots: Vec<Option<Worker>>,
    /// Slots taking new work (active), ascending.
    routable: Vec<usize>,
    /// Picks the worker each request enters. Round-robin unless
    /// [`Topology::with_router`] set another. Routes flat over every
    /// active worker, so on a DP-attention pool it places requests on
    /// ranks.
    router: Box<dyn Router>,
    router_stats: RouterStats,
    /// Tier-attached managers in a pool share one radix. Keep that handle
    /// and the routable workers' radix-local ids so a KV-aware routing
    /// decision resolves the prompt path once, then reads each worker's
    /// view. Multi-worker HBM-only pools retain private trees and use the
    /// per-manager fallback.
    routing_radix: Option<SharedRadix>,
    worker_ids: Vec<usize>,
    /// Lockstep groups: the ranks of one replica, stepped together as one
    /// iteration (they meet at every layer's FFN collective). Each group
    /// lists its members' slots; the first is the leader that carries the
    /// group's events.
    groups: Vec<Vec<usize>>,
    group_of: Vec<usize>,
    spec: PoolSpec,
    /// Where the pool's newest worker sits in the memory graph, and how
    /// many of the pool's workers that node holds: runtime additions pack
    /// onto it until it is full, as the build packs the fixed ones.
    last_node: (usize, usize),
}

impl WorkerPool {
    fn new(workers: Vec<Worker>, spec: PoolSpec, memory: &MemoryGraph) -> Self {
        let n = workers.len();
        let last_node = workers.last().map_or((memory.next_node(), 0), |last| {
            let node = memory.node_of(last.global_id);
            let on_node = workers
                .iter()
                .filter(|w| memory.node_of(w.global_id) == node)
                .count();
            (node, on_node)
        });
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut group_of = Vec::with_capacity(n);
        for (i, w) in workers.iter().enumerate() {
            if w.rank == 0 || groups.is_empty() {
                groups.push(Vec::new());
            }
            group_of.push(groups.len() - 1);
            groups.last_mut().unwrap().push(i);
        }
        let mut pool = Self {
            slots: workers.into_iter().map(Some).collect(),
            routable: Vec::new(),
            router: build_router(&RouterConfig::RoundRobin {}),
            router_stats: RouterStats::new(n),
            routing_radix: None,
            worker_ids: Vec::new(),
            groups,
            group_of,
            spec,
            last_node,
        };
        pool.refresh_routing();
        pool
    }

    /// The live worker in `slot`.
    fn worker(&self, slot: usize) -> &Worker {
        self.slots[slot].as_ref().expect("a live worker")
    }

    fn worker_mut(&mut self, slot: usize) -> &mut Worker {
        self.slots[slot].as_mut().expect("a live worker")
    }

    fn is_live(&self, slot: usize) -> bool {
        self.slots.get(slot).is_some_and(Option::is_some)
    }

    /// Live workers, in slot order.
    fn live(&self) -> impl Iterator<Item = &Worker> {
        self.slots.iter().flatten()
    }

    fn live_mut(&mut self) -> impl Iterator<Item = &mut Worker> {
        self.slots.iter_mut().flatten()
    }

    /// The worker that carries `worker`'s group's events.
    fn leader_of(&self, worker: usize) -> usize {
        self.groups[self.group_of[worker]][0]
    }

    /// The workers stepped together with `worker` (itself included).
    fn members_of(&self, worker: usize) -> &[usize] {
        &self.groups[self.group_of[worker]]
    }

    /// The live replicas' first ranks, in slot order.
    fn replicas(&self) -> impl Iterator<Item = &Worker> {
        self.groups.iter().filter_map(|g| self.slots[g[0]].as_ref())
    }

    /// Install `router` at `now`: it hears of every replica already in the
    /// pool, and the workers record KV events if it wants them.
    fn set_router(&mut self, mut router: Box<dyn Router>, now: f64) {
        let kv_events = router.wants_kv_events();
        for w in self.live_mut() {
            w.scheduler.kv_cache_manager_mut().set_kv_events(kv_events);
        }
        for group in &self.groups {
            if let Some(w) = self.slots[group[0]].as_ref().filter(|w| w.joined) {
                router.on_worker_added(w.id(), group.len() as u32, now);
            }
        }
        self.router = router;
        self.router_stats = RouterStats::new(self.slots.len());
    }

    /// Recompute the routable set and the shared routing radix after a
    /// worker joined or stopped taking work.
    fn refresh_routing(&mut self) {
        self.routable = (0..self.slots.len())
            .filter(|&s| {
                self.slots[s]
                    .as_ref()
                    .is_some_and(|w| w.state == WorkerState::Active)
            })
            .collect();
        let slots = &self.slots;
        let managers: Vec<&KVCacheManager> = self
            .routable
            .iter()
            .map(|&s| {
                slots[s]
                    .as_ref()
                    .expect("a live worker")
                    .scheduler
                    .kv_cache_manager()
            })
            .collect();
        let worker_ids = managers.iter().map(|m| m.radix_worker()).collect();
        let routing_radix = managers.first().map(|m| m.radix().clone()).filter(|radix| {
            managers
                .iter()
                .all(|m| std::sync::Arc::ptr_eq(radix, m.radix()))
        });
        self.worker_ids = worker_ids;
        self.routing_radix = routing_radix;
    }

    /// Ask the router where `req` goes at `now`: the slot of the chosen
    /// worker, or `None` when no worker takes new work. Builds one signal
    /// per routable worker; the per-worker prefix estimate is only computed
    /// for routers that ask. Tells the router where the request went.
    fn pick(&mut self, req: &Request, now: f64) -> Result<Option<usize>, String> {
        if self.routable.is_empty() {
            return Ok(None);
        }
        let prefix = self.router.prefix_signal();
        let hashes = &req.prompt_block_hashes;
        let routable = &self.routable;
        let slots = &self.slots;
        let manager = |i: usize| {
            slots[routable[i]]
                .as_ref()
                .expect("a live worker")
                .scheduler
                .kv_cache_manager()
        };
        let shared_prefix_tokens: Option<Vec<u32>> = match prefix {
            PrefixSignal::None => None,
            _ if hashes.is_empty() => Some(vec![0; routable.len()]),
            PrefixSignal::Cached => self.routing_radix.as_ref().map(|radix| {
                radix
                    .lock()
                    .unwrap()
                    .lookup_workers(&self.worker_ids, hashes)
                    .into_iter()
                    .enumerate()
                    .map(|(i, lk)| lk.cached() * manager(i).block_size())
                    .collect()
            }),
            PrefixSignal::Resident => self.routing_radix.as_ref().map(|radix| {
                radix
                    .lock()
                    .unwrap()
                    .resident_prefix_workers(&self.worker_ids, hashes)
                    .into_iter()
                    .enumerate()
                    .map(|(i, blocks)| blocks * manager(i).block_size())
                    .collect()
            }),
        };
        let (groups, group_of) = (&self.groups, &self.group_of);
        let signals: Vec<WorkerSignal> = routable
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let w = slots[s].as_ref().expect("a live worker");
                let replica = slots[groups[group_of[s]][0]]
                    .as_ref()
                    .expect("a live replica")
                    .id();
                let sched = &w.scheduler;
                let mgr = sched.kv_cache_manager();
                // SPOTLAB: detection delay (arch §8.9). A dead rank looks
                // idle and empty: what it was given never ran.
                if let Some(dead) = &w.dead {
                    let remaining = |r: &Request| {
                        r.prefill_len().saturating_sub(r.num_computed_tokens) as u64
                    };
                    return WorkerSignal {
                        worker: w.id(),
                        replica,
                        rank: w.rank as u32,
                        running: 0,
                        waiting: dead.requests.len(),
                        queued_prefill_tokens: dead.requests.iter().map(remaining).sum(),
                        kv_util: 0.0,
                        free_kv_tokens: mgr.total_blocks() as u64 * mgr.block_size() as u64,
                        cached_prefix_tokens: match prefix {
                            PrefixSignal::None => None,
                            _ => Some(0),
                        },
                    };
                }
                WorkerSignal {
                    worker: w.id(),
                    replica,
                    rank: w.rank as u32,
                    // SPOTLAB: patch 8. Inbound migration shells count.
                    running: sched.num_running() + sched.num_inbound(),
                    waiting: sched.num_waiting(),
                    queued_prefill_tokens: sched.queued_prefill_tokens(),
                    kv_util: mgr.utilization(),
                    free_kv_tokens: mgr.num_free_blocks() as u64 * mgr.block_size() as u64,
                    cached_prefix_tokens: shared_prefix_tokens.as_ref().map_or_else(
                        || match prefix {
                            PrefixSignal::None => None,
                            PrefixSignal::Cached => Some(mgr.cached_prefix_tokens_estimate(hashes)),
                            PrefixSignal::Resident => Some(mgr.hbm_prefix_tokens(hashes)),
                        },
                        |tokens| Some(tokens[i]),
                    ),
                }
            })
            .collect();
        let chosen = self.router.route(req, &signals, now);
        let Some(i) = signals.iter().position(|s| s.worker == chosen) else {
            return Err(format!(
                "router chose {chosen} for {}, which is not among the workers it was offered",
                req.request_id
            ));
        };
        let slot = self.routable[i];
        self.router_stats.record(&signals, i, slot);
        self.router.on_routed(req, chosen, now);
        Ok(Some(slot))
    }
}

#[derive(Debug, Clone, Copy)]
enum PoolRole {
    Aggregated,
    DisaggPrefill,
    DisaggDecode,
}

pub(crate) enum Roles {
    Aggregated { pool: PoolId },
    Disagg { prefill: PoolId, decode: PoolId },
}

pub struct Topology {
    pub(crate) pools: Vec<WorkerPool>,
    pub(crate) roles: Roles,
    /// The KV memory graph every worker's tiers and every hand-off move
    /// over.
    pub(crate) memory: SharedMemoryGraph,
    model: ModelSpec,
    /// Pool and slot of every live worker.
    slot_of: HashMap<WorkerId, (PoolId, usize)>,
}

impl Topology {
    pub fn aggregated(
        cluster: ClusterSpec,
        model: ModelSpec,
        scheduler_config: SchedulerConfig,
    ) -> Result<Self, String> {
        Self::aggregated_with_pp(cluster, model, scheduler_config, None)
    }

    /// Build an explicitly configured PP pool, including when `stages == 1`.
    /// Supply logical KV capacity in `scheduler_config.kv_cache_capacity`
    /// and fixture timing in `cluster.pricer` or `cluster.step_cost`.
    pub fn aggregated_pp(
        cluster: ClusterSpec,
        model: ModelSpec,
        scheduler_config: SchedulerConfig,
        stages: u32,
    ) -> Result<Self, String> {
        Self::aggregated_with_pp(cluster, model, scheduler_config, Some(stages))
    }

    fn aggregated_with_pp(
        cluster: ClusterSpec,
        model: ModelSpec,
        scheduler_config: SchedulerConfig,
        pp: Option<u32>,
    ) -> Result<Self, String> {
        let memory = MemoryGraph::build_with_pp(
            &[(&cluster, pp)],
            scheduler_config.block_size,
            KVCacheManager::content_curve(&model, scheduler_config.block_size),
            None,
        )?
        .shared_handle();
        let spec = PoolSpec {
            cluster,
            scheduler: scheduler_config,
            pp,
            pp_timing: None,
            pp_variants: Vec::new(),
        };
        let workers = Self::build_pool(&spec, &model, &memory, 0)?;
        let pool = WorkerPool::new(workers, spec, &memory.lock().unwrap());
        Ok(Self::new(
            vec![pool],
            Roles::Aggregated { pool: 0 },
            memory,
            model,
        ))
    }

    fn new(
        pools: Vec<WorkerPool>,
        roles: Roles,
        memory: SharedMemoryGraph,
        model: ModelSpec,
    ) -> Self {
        let slot_of = pools
            .iter()
            .enumerate()
            .flat_map(|(p, pool)| {
                pool.slots
                    .iter()
                    .enumerate()
                    .filter_map(move |(s, w)| w.as_ref().map(|w| (w.id(), (p, s))))
            })
            .collect();
        Self {
            pools,
            roles,
            memory,
            model,
            slot_of,
        }
    }

    /// The workers of one pool, numbered `first_id..` in the memory graph.
    fn build_pool(
        spec: &PoolSpec,
        model: &ModelSpec,
        memory: &SharedMemoryGraph,
        first_id: usize,
    ) -> Result<Vec<Worker>, String> {
        if spec.pp.is_some() && spec.scheduler.overlap_schedule {
            return Err("overlap_schedule = true is not supported for configured PP pools".into());
        }
        let cluster = &spec.cluster;
        cluster.step_cost.validate()?;
        let memory = spec.pp.is_none().then_some(memory);
        let n = if spec.pp.is_some() { cluster.num_workers } else { cluster.num_workers.max(1) } as usize;
        let ranks = cluster.kv_ranks() as usize;
        let mut workers = Vec::with_capacity(n * ranks);
        for w in 0..n {
            for r in 0..ranks {
                workers.push(Worker::new(
                    cluster,
                    model.clone(),
                    spec.scheduler.clone(),
                    memory,
                    first_id + w * ranks + r,
                    r,
                    ranks,
                )?);
            }
        }
        Ok(workers)
    }

    pub fn from_disagg(
        topology: &DisaggTopology,
        model: ModelSpec,
        scheduler_config: SchedulerConfig,
    ) -> Result<Self, String> {
        Self::from_disagg_per_pool(topology, model, scheduler_config.clone(), scheduler_config)
    }

    /// SPOTLAB: patch 14. [`Topology::from_disagg`] with a scheduler config
    /// per pool (prefill and decode engines with their own KV capacity and
    /// batching pins). Both pools share one memory graph, so their
    /// `block_size` must agree.
    pub fn from_disagg_per_pool(
        topology: &DisaggTopology,
        model: ModelSpec,
        prefill_scheduler: SchedulerConfig,
        decode_scheduler: SchedulerConfig,
    ) -> Result<Self, String> {
        Self::from_disagg_per_pool_with_pp(
            topology, model, prefill_scheduler, decode_scheduler, [None, None],
        )
    }

    /// Use `Some(stages)` to configure PP separately for prefill and decode.
    /// Scheduler capacity and fixture timing use the same inputs as
    /// [`Self::aggregated_pp`].
    pub fn from_disagg_per_pool_with_pp(
        topology: &DisaggTopology,
        model: ModelSpec,
        prefill_scheduler: SchedulerConfig,
        decode_scheduler: SchedulerConfig,
        [prefill_pp, decode_pp]: [Option<u32>; 2],
    ) -> Result<Self, String> {
        if prefill_scheduler.block_size != decode_scheduler.block_size {
            return Err(format!(
                "prefill and decode block_size differ ({} vs {})",
                prefill_scheduler.block_size, decode_scheduler.block_size
            ));
        }
        let block_size = prefill_scheduler.block_size;
        let memory = MemoryGraph::build_with_pp(
            &[(&topology.prefill, prefill_pp), (&topology.decode, decode_pp)],
            block_size,
            KVCacheManager::content_curve(&model, block_size),
            topology.kv_link_bw,
        )?
        .shared_handle();
        let prefill = PoolSpec {
            cluster: topology.prefill.clone(),
            scheduler: prefill_scheduler,
            pp: prefill_pp,
            pp_timing: None,
            pp_variants: Vec::new(),
        };
        let decode = PoolSpec {
            cluster: topology.decode.clone(),
            scheduler: decode_scheduler,
            pp: decode_pp,
            pp_timing: None,
            pp_variants: Vec::new(),
        };
        let p_workers = Self::build_pool(&prefill, &model, &memory, 0)?;
        let p_count = p_workers.len();
        let d_workers = Self::build_pool(&decode, &model, &memory, p_count)?;
        // Every hand-off route must exist up front (a missing NIC template
        // and no `kv_link_bw` is a config error, not a run-time one).
        let pools = {
            let mut g = memory.lock().unwrap();
            let d_count = d_workers.len();
            for p in 0..p_count {
                for d in 0..d_count {
                    g.handoff_path(p, p_count + d)?;
                }
            }
            vec![
                WorkerPool::new(p_workers, prefill, &g),
                WorkerPool::new(d_workers, decode, &g),
            ]
        };
        Ok(Self::new(
            pools,
            Roles::Disagg {
                prefill: 0,
                decode: 1,
            },
            memory,
            model,
        ))
    }

    /// The topology's memory graph.
    pub fn memory(&self) -> &SharedMemoryGraph {
        &self.memory
    }

    /// Front every pool with the router `cfg` names. On a disaggregated
    /// topology the same policy routes arrivals into the prefill pool and
    /// hand-offs into the decode pool; see `with_routers` to split them.
    pub fn with_router(mut self, cfg: &RouterConfig) -> Self {
        for pool in &mut self.pools {
            pool.set_router(build_router(cfg), 0.0);
        }
        self
    }

    /// Front the pool arrivals enter with `entry` and, on a disaggregated
    /// topology, the decode pool with `decode`.
    pub fn with_routers(mut self, entry: &RouterConfig, decode: &RouterConfig) -> Self {
        let entry_pool = self.entry_pool();
        for (i, pool) in self.pools.iter_mut().enumerate() {
            pool.set_router(
                build_router(if i == entry_pool { entry } else { decode }),
                0.0,
            );
        }
        self
    }

    /// Front `pool` with a caller's own router: any [`Router`], such as one
    /// that keeps its own view of the pool from the engine's notifications.
    /// It hears of the pool's workers at once (`on_worker_added` at t = 0).
    /// Panics if the topology has no pool `pool`.
    pub fn with_pool_router(mut self, pool: PoolId, router: Box<dyn Router>) -> Self {
        self.pools[pool].set_router(router, 0.0);
        self
    }

    /// Number of pools: one aggregated, or prefill then decode.
    pub fn num_pools(&self) -> usize {
        self.pools.len()
    }

    /// SPOTLAB: PP recovery (pp.md §6.5). Register a prevalidated narrower
    /// layout of configured PP pool `pool`: a worker later attached on
    /// `variant.stages` member nodes uses its KV capacity and timing.
    pub fn with_pp_variant(mut self, pool: PoolId, variant: PpVariant) -> Result<Self, String> {
        let p = self.pools.get_mut(pool).ok_or_else(|| format!("no pool {pool}"))?;
        let Some(width) = p.spec.pp else {
            return Err(format!("pool {pool} is not configured for PP"));
        };
        if variant.stages == 0 || variant.stages >= width
            || p.spec.pp_variants.iter().any(|v| v.stages == variant.stages)
        {
            return Err(format!(
                "pool {pool}: PP variant width {} must be unique and in [1, {width})",
                variant.stages
            ));
        }
        if variant.kv_cache_capacity == 0 {
            return Err(format!("pool {pool}: PP variant width {} has no KV", variant.stages));
        }
        // `None` keeps pass timing (width 1, or a fixture pool without stage timing).
        if let Some(t) = &variant.timing {
            if variant.stages < 2 || t.stages != variant.stages {
                return Err(format!(
                    "pool {pool}: PP variant width {} has stage timing for {}",
                    variant.stages, t.stages
                ));
            }
            t.validate()?;
        }
        p.spec.pp_variants.push(variant);
        Ok(self)
    }

    /// SPOTLAB: PP. Give configured PP pool `pool` (P > 1) its stage timing
    /// (docs/design/pp.md §3.2): its workers, warm and attached later, run
    /// the stage-event pipeline over one logical KV space. P = 1 pools keep
    /// the legacy pass timing.
    pub fn with_pp_timing(mut self, pool: PoolId, timing: PpTiming) -> Result<Self, String> {
        timing.validate()?;
        let p = self
            .pools
            .get_mut(pool)
            .ok_or_else(|| format!("no pool {pool}"))?;
        if p.spec.pp != Some(timing.stages) {
            return Err(format!(
                "pool {pool} is configured for PP width {:?}, timing for {}",
                p.spec.pp, timing.stages
            ));
        }
        let sched = &p.spec.scheduler;
        if !sched.enable_chunked_prefill || sched.balance_set.is_some() || sched.enable_preemption_free {
            return Err("PP pools with more than one stage need chunked prefill, no balance \
                        set and no preemption-free admission"
                .into());
        }
        if sched.policy != crate::scheduler::SchedulingPolicy::FCFS {
            return Err("PP pools with more than one stage schedule FCFS".into());
        }
        if p.spec.cluster.parallel.dp_attention {
            return Err("PP pools do not support DP-attention".into());
        }
        sched.pipeline.validate(sched.max_num_batched_tokens)?;
        p.spec.pp_timing = Some(timing);
        let spec = p.spec.clone();
        for w in p.slots.iter_mut().flatten() {
            spec.install_pp(w);
        }
        Ok(self)
    }

    /// The pool arrivals enter: the aggregated pool, or the prefill pool.
    pub fn entry_pool(&self) -> PoolId {
        match self.roles {
            Roles::Aggregated { pool } => pool,
            Roles::Disagg { prefill, .. } => prefill,
        }
    }

    /// The decode pool of a disaggregated topology.
    pub fn decode_pool(&self) -> Option<PoolId> {
        match self.roles {
            Roles::Aggregated { .. } => None,
            Roles::Disagg { decode, .. } => Some(decode),
        }
    }

    fn role_for_pool(&self, pool: PoolId) -> PoolRole {
        match self.roles {
            Roles::Aggregated { .. } => PoolRole::Aggregated,
            Roles::Disagg {
                prefill, decode, ..
            } => {
                if pool == prefill {
                    PoolRole::DisaggPrefill
                } else if pool == decode {
                    PoolRole::DisaggDecode
                } else {
                    PoolRole::Aggregated
                }
            }
        }
    }
}

#[derive(Debug)]
enum EventKind {
    Arrival(Box<Request>),
    WorkerReady {
        pool: PoolId,
        worker: usize,
    },
    PpBatchStart {
        pool: PoolId,
        worker: usize,
    },
    /// SPOTLAB: PP. A released hop intent: start the hop of batch `seq`
    /// out of stage `boundary` at the settled NIC caps.
    PpHopStart {
        pool: PoolId,
        worker: usize,
        seq: u64,
        boundary: usize,
    },
    /// SPOTLAB: PP. A released compute intent: stage `stage` starts
    /// computing batch `seq`.
    PpComputeStart {
        pool: PoolId,
        worker: usize,
        seq: u64,
        stage: usize,
    },
    /// SPOTLAB: PP. Stage `stage` finished computing batch `seq`.
    PpStageDone {
        pool: PoolId,
        worker: usize,
        seq: u64,
        stage: usize,
    },
    /// SPOTLAB: PP. The hop of batch `seq` out of stage `boundary` finished.
    PpHopDone {
        pool: PoolId,
        worker: usize,
        seq: u64,
        boundary: usize,
    },
    /// The next transfer on the memory graph (a hand-off or a tier
    /// promotion) is due to complete under the rates in force when it was
    /// scheduled. `generation` invalidates events made stale by a later
    /// change to the in-flight set.
    FlowDrain {
        generation: u64,
    },
    /// A request's prefill finishes at this instant on the P pool: pick its
    /// decode worker and put its KV on the hand-off link. Its own event (not
    /// done inside the iteration that produced it) so the link is advanced
    /// to a time no later than any transfer's pending drain event. The
    /// request waits in `Engine::queued_handoffs`.
    HandoffStart(String),
    /// A worker's next prefetch plan is due: wake it if idle. Its own
    /// event (not a `WorkerReady` armed ahead of time) so an idle worker
    /// still wakes for arrivals in between.
    PrefetchDue {
        pool: PoolId,
        worker: usize,
    },
    /// A started replica is ready: it joins routing. `worker` is its first
    /// rank's slot.
    WorkerJoin {
        pool: PoolId,
        worker: usize,
    },
    /// A draining worker holds nothing more: it leaves the pool.
    WorkerRetire {
        pool: PoolId,
        worker: usize,
    },
    /// A worker was killed (already removed, its requests failed): report
    /// it as a step.
    WorkerKilled {
        pool: PoolId,
        worker: WorkerId,
        /// SPOTLAB: patch 17. Its final preemption count.
        preemptions: u64,
    },
    /// SPOTLAB: patch 8. A change the caller made between steps (an
    /// eviction) to report in a step at the current time.
    Report,
}

#[derive(Debug)]
struct TimedEvent {
    time: f64,
    /// Pops before every ordinary event at its time: the report of a
    /// change the caller made between steps.
    first: bool,
    seq: u64,
    kind: EventKind,
}

impl PartialEq for TimedEvent {
    fn eq(&self, other: &Self) -> bool {
        self.time == other.time && self.first == other.first && self.seq == other.seq
    }
}
impl Eq for TimedEvent {}
impl PartialOrd for TimedEvent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for TimedEvent {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap is max-heap; reverse so smaller time pops first.
        other
            .time
            .partial_cmp(&self.time)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.first.cmp(&other.first))
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

/// Per-request progress yielded by a worker iteration.
#[derive(Debug, Clone)]
pub struct RequestProgress {
    pub request_id: String,
    /// Whether the request was in prefill phase BEFORE this iteration ran.
    pub was_prefill: bool,
    /// Positions resident before the iteration: with `num_tokens`, the
    /// context the iteration's positions attend (what a linear step cost
    /// charges a decoding request as attended KV tokens).
    pub context_tokens: u32,
    /// Positions computed for this request in the iteration: the prefill
    /// chunk, or the decode verify width (`1 + draft`).
    pub num_tokens: u32,
    /// Output tokens the iteration produced for this request: 1 when it
    /// completed prefill, `1 + accepted` for a decode step, 0 otherwise.
    pub num_output: u32,
}

/// Information about the iteration that ran during a `step` call. Present
/// when the popped event was a `WorkerReady` that resulted in scheduled work.
#[derive(Debug, Clone)]
pub struct IterationInfo {
    pub pool: PoolId,
    /// The worker's index in its pool: the order workers were added to it
    /// (a fixed topology's replica index). For DP-attention, the replica's
    /// leader.
    pub worker: usize,
    pub worker_id: WorkerId,
    pub start_time: f64,
    pub end_time: f64,
    pub iteration_time: f64,
    pub batch_size: usize,
    pub bandwidth_util: f64,
    pub flops_util: f64,
    pub progress: Vec<RequestProgress>,
    /// SPOTLAB: per-pass tables (schemas §6.7.9). Entries of a pipelined PP pass whose request was
    /// cancelled or preempted while the pass was in flight: computed and priced at submission,
    /// no output (`num_output` 0). Not in `progress`; empty for every other pass.
    pub dropped: Vec<(RequestProgress, PassEntryEnd)>,
    /// SPOTLAB: per-pass tables. The stage times of a retired pipelined PP pass; `None` otherwise.
    pub stages: Option<Box<PassStageTimes>>,
}

/// SPOTLAB: per-pass tables (schemas §6.7.9). How an entry of a retired pipelined PP pass ended
/// when its attempt was no longer live at retirement (`IterationInfo::dropped`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassEntryEnd {
    /// Its request was preempted while the entry was in flight; `num_output` is the sampled
    /// token still delivered to it (0 or 1).
    Stale,
    /// Its request was cancelled (timeout, abort) while the entry was in flight.
    Cancelled,
    /// Async V2: its request finished (EOS) before this decode, formed past the stop, retired.
    Wasted,
}

/// SPOTLAB: per-pass tables (schemas §6.7.9). Stage times of one retired batch.
#[derive(Debug, Clone, PartialEq)]
pub struct PassStageTimes {
    /// Submission sequence on the worker.
    pub seq: u64,
    /// Async V2: the scheduler step that formed the batch (`None` under sync V1). Zero-row steps
    /// form no batch, so they are the gaps in the steps of a worker's passes.
    pub step: Option<u64>,
    /// Planned per-stage compute times `τ_s`.
    pub taus: Vec<f64>,
    /// Per-stage compute `[start, end]`.
    pub compute: Vec<(f64, f64)>,
    /// Per-boundary hop `[start, end]` out of stage `s`.
    pub hops: Vec<(f64, f64)>,
    /// Bytes of each hop across the TP slices.
    pub wire_bytes: u64,
}

/// Perf-gate counters of the batch pipe (docs/design/convergence.md §2b): at `P = 1` with no
/// spin, `pass_events <= passes_retired`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PassEventStats {
    /// Engine events popped for batch execution (`BatchRetire`, `StageDone`, `HopDone`).
    /// `WorkerWake` events are not counted.
    pub pass_events: u64,
    /// Non-empty batches retired.
    pub passes_retired: u64,
}

/// Old name of [`PassStageTimes`].
pub type PpPassTimes = PassStageTimes;

/// What kind of event drove this step. Useful for drivers that want to filter
/// (e.g. throttle progress callbacks to iteration ends only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepKind {
    Arrival,
    Iteration,
    LinkComplete,
    HandoffStart,
    PrefetchDue,
    /// A replica added with [`Engine::add_worker`] became ready.
    WorkerJoined,
    /// A replica left its pool: drained, or killed.
    WorkerRemoved,
    /// SPOTLAB: patch 8. A report of a change made between steps (an
    /// eviction's failure).
    Report,
}

/// Where a replica (and so each of its ranks) is in its life in a pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerState {
    /// Added and not yet ready: its KV cache and compute exist, it takes
    /// no work and routers do not see it.
    Starting,
    /// Takes new requests.
    Active,
    /// Takes no new requests; finishes those it holds (and hand-offs in
    /// flight to or from it), then leaves the pool.
    Draining,
}

/// A change to a pool's membership, reported by the step that made it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerEvent {
    /// A started replica became ready and joined routing; `worker` names
    /// it (its first rank).
    Joined { pool: PoolId, worker: WorkerId },
    /// A replica left its pool with all its ranks: drained of its work, or
    /// killed.
    Removed {
        pool: PoolId,
        worker: WorkerId,
        killed: bool,
        /// SPOTLAB: patch 17. The replica's final preemption count (Σ over
        /// its ranks of `Scheduler::num_preemptions`) at its removal.
        preemptions: u64,
    },
}

/// SPOTLAB: patch 17. A live replica's load as of the engine's last step
/// (see [`Engine::worker_gauges`]); counts are summed over its DP ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerGauge {
    /// The replica's first rank (its id in [`WorkerEvent`]s).
    pub leader: WorkerId,
    pub pool: PoolId,
    /// Requests in the running set (`Scheduler::num_running`); migration
    /// inbound shells are not among them.
    pub running: u32,
    /// Queued requests, including those waiting on a tier transfer or a
    /// storage read (`Scheduler::num_waiting`).
    pub waiting: u32,
    /// Decode-migration inbound shells held (`Scheduler::num_inbound`).
    pub inbound: u32,
    /// HBM KV blocks in use, referenced or reserved (total − free), and
    /// the total; `used / total` is `KVCacheManager::utilization`.
    pub kv_used_blocks: u64,
    pub kv_total_blocks: u64,
    /// Preemptions so far (`Scheduler::num_preemptions`).
    pub preemptions: u64,
}

/// Why the engine handed a request back unfinished.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureReason {
    /// The worker holding it was killed — or, mid hand-off, the prefill
    /// worker its KV was leaving or the decode worker it was going to.
    WorkerKilled,
    /// The pool it had to enter had no worker taking new work.
    NoWorker,
    /// SPOTLAB: patch 8. [`Engine::evict_request`] took it out.
    Evicted,
}

/// A request the engine handed back unfinished.
#[derive(Debug, Clone)]
pub struct FailedRequest {
    /// The request, holding no KV anywhere (see [`Request::lose_worker`]):
    /// resubmit it to carry it on elsewhere, or count it.
    pub request: Request,
    /// The pool it was in, or had to enter.
    pub pool: PoolId,
    /// The worker (DP-attention rank) it was on or bound for; `None` if it
    /// never got one.
    pub worker: Option<WorkerId>,
    pub reason: FailureReason,
    pub time: f64,
}

/// SPOTLAB: patch 15. How a P/D hand-off flow ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandoffEnd {
    /// Drained; the request went on to its decode worker.
    Delivered,
    /// Removed by [`Engine::cancel_request`] while on the link.
    Cancelled,
    /// Its prefill (source) worker was killed mid-transfer.
    SourceKilled,
    /// Its decode (destination) worker was killed mid-transfer.
    DestinationKilled,
}

/// SPOTLAB: patch 15. One P/D hand-off flow (the KV of `request_id` from
/// prefill worker `from` to decode worker `to`, memory-graph ids). Reported
/// in [`StepOutcome::handoffs`] when it ends; [`Engine::handoff_flows_in_flight`]
/// lists the open ones (`end`, `outcome` = `None`).
#[derive(Debug, Clone, PartialEq)]
pub struct HandoffFlow {
    pub request_id: String,
    pub from: usize,
    pub to: usize,
    pub bytes: u64,
    /// The flow crosses both nodes' NICs ([`crate::kv_cache::MemoryGraph::handoff_via_nics`]).
    pub via_nics: bool,
    pub start: f64,
    pub end: Option<f64>,
    pub outcome: Option<HandoffEnd>,
    /// SPOTLAB: patch 7. The deadline of a noticed source worker
    /// ([`Engine::set_worker_deadline`]) as of the end; `None` = none.
    pub deadline_t: Option<f64>,
    /// SPOTLAB: patch 7. For a delivered hand-off: deadline met and slack
    /// (`deadline_t − end`; `None` without a deadline), and slowdown
    /// (actual ÷ alone-on-path at submission). `None` otherwise.
    pub deadline_met: Option<bool>,
    pub slack_at_completion: Option<f64>,
    pub slowdown: Option<f64>,
    /// SPOTLAB: PP package 4. A layer-sliced (PP) hand-off's legs, one per
    /// prefill stage, with the bytes each moved by the end; empty for a
    /// single-flow hand-off.
    pub legs: Vec<crate::kv_cache::KvLeg>,
}

#[derive(Debug)]
pub struct StepOutcome {
    pub time: f64,
    pub kind: StepKind,
    pub iteration: Option<IterationInfo>,
    pub completions: Vec<RequestTiming>,
    /// Requests handed back unfinished since the previous step.
    pub failed: Vec<FailedRequest>,
    /// The membership change this step made, if any.
    pub worker_event: Option<WorkerEvent>,
    /// SPOTLAB: patch 11. Output tokens that reached the client since the
    /// previous step, in commit order (see [`CommittedTokens`]).
    pub committed: Vec<CommittedTokens>,
    /// SPOTLAB: patch 10. Requests whose cancellation completed since the
    /// previous step ([`Engine::cancel_request`]), in completion order.
    pub cancelled: Vec<String>,
    /// SPOTLAB: patch 4. Driver flows ([`Engine::submit_flow`]) that
    /// completed since the previous step, by id, sorted.
    pub flow_completions: Vec<String>,
    /// SPOTLAB: patch 8. Decode migrations' freezes, deliveries and aborts
    /// since the previous step, in the order they happened.
    pub migrations: Vec<MigrationEvent>,
    /// SPOTLAB: patch 15. P/D hand-off flows that ended since the previous
    /// step, in end order.
    pub handoffs: Vec<HandoffFlow>,
}

impl StepOutcome {
    fn new(time: f64, kind: StepKind) -> Self {
        Self {
            time,
            kind,
            iteration: None,
            completions: Vec::new(),
            failed: Vec::new(),
            worker_event: None,
            committed: Vec::new(),
            cancelled: Vec::new(),
            flow_completions: Vec::new(),
            migrations: Vec::new(),
            handoffs: Vec::new(),
        }
    }
}

/// SPOTLAB: patch 10. Where [`Engine::cancel_request`] found a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelLocation {
    /// Submitted, its arrival not yet processed.
    Arrival,
    /// In a worker's waiting queue (new, preempted, or with a promoted
    /// prefix landed).
    Waiting,
    /// In a worker's running set.
    Running,
    /// Waiting on a KV promotion into its worker's HBM.
    Promoting,
    /// Waiting on a storage stage (a prefetch towards its worker).
    Staging,
    /// Refused at submission, not yet handed back.
    Refused,
    /// Its prefill pass is running on the P pool; its hand-off starts when
    /// the pass ends.
    QueuedHandoff,
    /// Its KV is on the link from the P pool to the D pool.
    Handoff,
    /// SPOTLAB: patch 8. Frozen in a decode migration (in no queue).
    Migrating,
}

/// SPOTLAB: patch 10. What [`Engine::cancel_request`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelOutcome {
    /// Removed now, everything it held released.
    Removed(CancelLocation),
    /// Removed at its worker's next pass boundary (a pass using its KV is
    /// running, or its promotion is still landing), with no further token
    /// committed. Either way the next step after the removal lists it in
    /// [`StepOutcome::cancelled`].
    Deferred(CancelLocation),
}

/// SPOTLAB: patch 11. Output tokens of one request that committed at
/// `t_end`: the end of the pass that produced them, reported once that
/// pass is over and was not rolled back by a kill. On a disaggregated
/// topology the first token commits with the request's first completed
/// hand-off (patch 1), not with the prefill pass. Per request, the
/// `tokens` of every report sum to the output it delivered: its
/// [`RequestTiming::num_output_tokens`] when it completes, or a failed
/// request's [`Request::num_output_tokens`].
#[derive(Debug, Clone, PartialEq)]
pub struct CommittedTokens {
    pub request_id: String,
    pub tokens: u32,
    pub t_end: f64,
}

/// SPOTLAB: patch 11. The output tokens a pass of the group led by
/// `(pool, leader)` produces, held until the pass ends (or a kill rolls
/// them back).
#[derive(Debug)]
struct PendingPass {
    pool: PoolId,
    leader: usize,
    t_end: f64,
    /// `(request id, tokens)` per request that produced output.
    tokens: Vec<(String, u32)>,
    /// An overlap scheduler's deferred first token: produced by a pass
    /// that already ended, so a kill does not take it back (it commits at
    /// the kill instead).
    produced: bool,
}

/// SPOTLAB: patch 3. Where [`Engine::add_worker_at`] puts a new replica's
/// GPUs in the memory graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement<'a> {
    /// An unallocated node (one instance per node: a freshly
    /// launched instance). A replica wider than a node spills onto further
    /// fresh nodes, as [`Engine::add_worker`] would.
    FreshNode,
    /// Node `n`, reserved for this pool or holding one of its live workers.
    /// It must have no workers from other pools and room for every rank.
    Node(usize),
    /// Ordered live nodes of a configured PP pool, one free stage each.
    MemberNodes(&'a [usize]),
    /// The member nodes of one replica of any width `W = nodes.len() >= 1` (convergence.md
    /// §2b): one node is [`Placement::Node`], two or more are [`Placement::MemberNodes`].
    Nodes(&'a [usize]),
}

pub struct Engine {
    topology: Topology,
    /// Worker-independent NIC nodes and the pools allowed to place workers on them.
    reserved_nodes: HashMap<usize, PoolId>,
    events: BinaryHeap<TimedEvent>,
    /// Requests whose prefill pass on the P pool is under way, to start
    /// their hand-off when it ends (their `HandoffStart`).
    queued_handoffs: HashMap<String, Request>,
    /// Requests that finished prefill on the P pool and are mid-handoff over
    /// the link, with the decode worker (slot) each was routed to when the
    /// transfer began.
    parked: HashMap<String, (Request, usize)>,
    /// Memory-graph id of the prefill worker each in-flight hand-off left.
    handoff_source: HashMap<String, usize>,
    /// SPOTLAB: patch 15. In-flight hand-off flows, by request; and those
    /// that ended since the previous step.
    handoff_flows: HashMap<String, HandoffFlow>,
    handoffs_ended: Vec<HandoffFlow>,
    /// SPOTLAB: PP package 4. Layer-sliced P/D transport state.
    pd: pd::PdState,
    /// Generation of the scheduled `FlowDrain` event and the time it is
    /// due; only the event carrying the current generation is acted on.
    flow_generation: u64,
    flow_due: Option<f64>,
    /// `worker_busy[pool][worker]` is true iff an evaluation for that
    /// worker is currently scheduled in the queue.
    worker_busy: Vec<Vec<bool>>,
    /// PP evaluations eligible after the current time's queued events.
    pp_batch_starts: VecDeque<PpStart>,
    /// SPOTLAB: PP. Opt-in stage-event trace ([`Engine::enable_pp_trace`]).
    pp_trace: Option<PpTrace>,
    /// Per worker: the time of its armed `PrefetchDue` event, if any.
    prefetch_armed: Vec<Vec<Option<f64>>>,
    /// Hand-off transfers started, bytes moved, and bytes skipped because
    /// the chosen decoder already held the prompt prefix.
    handoff_stats: HandoffStats,
    /// Joint prefill/decode residency of reusable session prefixes, one
    /// counter set per decode worker slot.
    reusable_kv_by_decode_worker: Vec<ReusableKvStats>,
    /// Unique prompt positions computed by the prefill pool, partitioned by
    /// their role in the session turn.
    session_prefill_work: SessionPrefillWorkStats,
    /// Per-pool (∑ batch·dt, ∑ dt) for time-weighted mean batch size.
    pool_batch_acc: Vec<(f64, f64)>,
    current_time: f64,
    seq_counter: u64,
    /// Speculative decoding planner. `None` = no speculation.
    /// SPOTLAB: patch 16 (spec). One per pool (a role speculates or not).
    spec: Vec<Option<SpecPlanner>>,
    /// Optional affine step-time correction (alpha, beta seconds).
    time_correction: Option<(f64, f64)>,
    /// Requests handed back unfinished, and requests that completed outside
    /// an iteration (on a worker killed as they finished), for the next
    /// step's outcome.
    failed: Vec<FailedRequest>,
    completed: Vec<RequestTiming>,
    /// Draining workers `(pool, slot)`, checked after every step for
    /// having nothing left.
    draining: Vec<(PoolId, usize)>,
    /// Buffers every iteration fills and empties, kept so a step allocates
    /// only what it hands back.
    scratch: IterationScratch,
    /// SPOTLAB: patch 11. Passes whose tokens have not committed yet, and
    /// tokens committed since the last step.
    pending_passes: Vec<PendingPass>,
    committed: Vec<CommittedTokens>,
    /// SPOTLAB: patch 10. Cancellations waiting for a pass boundary: the
    /// request and where it is (`None` for a queued hand-off); and the
    /// cancellations completed since the last step.
    cancelling: HashMap<String, Option<(PoolId, usize)>>,
    cancelled: Vec<String>,
    /// SPOTLAB: patch 12. Tokens a resumed recompute sampled on the prefill
    /// pool for a request already streaming, delivered with its hand-off.
    handoff_carry: HashMap<String, u32>,
    /// SPOTLAB: patch 4. Driver flows completed since the last step.
    flow_completions: Vec<String>,
    /// SPOTLAB: patch 8. Decode migrations.
    mig: migration::MigrationState,
    /// Earliest pending external event time the driver reported
    /// ([`Engine::set_external_fence`]); `None` = none pending.
    external_fence: Option<f64>,
}

/// Per-iteration working buffers (see [`Engine::run_iteration`]); empty
/// between steps.
#[derive(Default)]
struct IterationScratch {
    /// The stepping group's members, for [`Engine::handle_worker_ready`].
    group: Vec<usize>,
    /// The same, for [`Engine::run_iteration`].
    members: Vec<usize>,
    /// `(member, index into its running set, tokens)` per batch entry.
    entries: Vec<(usize, usize, u32)>,
    active_members: Vec<usize>,
    /// Verify width (decode) or chunk (prefill) per batch entry.
    cost_tokens: Vec<u32>,
    was_prefill: Vec<bool>,
    round_commits: Vec<Option<u32>>,
    accepted_extra: Vec<u32>,
    draft_widths: Vec<u32>,
    /// Decode requests per member, in member order.
    decode_counts: Vec<usize>,
    draft_plans: Vec<DraftPlan>,
    plans: Vec<(u32, Option<u32>)>,
    /// SPOTLAB: patch 16 (spec). Per batch entry: positions past the known
    /// sequence, valid drafts, and output tokens before the pass.
    spec_work: Vec<(u32, u32, u32)>,
}

impl Engine {
    pub fn new(topology: Topology) -> Self {
        let mut worker_busy = Vec::with_capacity(topology.pools.len());
        let mut prefetch_armed = Vec::with_capacity(topology.pools.len());
        for pool in &topology.pools {
            worker_busy.push(vec![false; pool.slots.len()]);
            prefetch_armed.push(vec![None; pool.slots.len()]);
        }
        let pool_batch_acc = vec![(0.0_f64, 0.0_f64); topology.pools.len()];
        let n_pools = topology.pools.len();
        let decode_workers = match topology.roles {
            Roles::Disagg { decode, .. } => topology.pools[decode].slots.len(),
            Roles::Aggregated { .. } => 0,
        };
        Self {
            topology,
            reserved_nodes: HashMap::new(),
            events: BinaryHeap::new(),
            queued_handoffs: HashMap::new(),
            parked: HashMap::new(),
            handoff_source: HashMap::new(),
            handoff_flows: HashMap::new(),
            handoffs_ended: Vec::new(),
            pd: pd::PdState::default(),
            flow_generation: 0,
            flow_due: None,
            worker_busy,
            pp_batch_starts: VecDeque::new(),
            pp_trace: None,
            prefetch_armed,
            handoff_stats: HandoffStats::default(),
            reusable_kv_by_decode_worker: vec![ReusableKvStats::default(); decode_workers],
            session_prefill_work: SessionPrefillWorkStats::default(),
            pool_batch_acc,
            current_time: 0.0,
            seq_counter: 0,
            spec: (0..n_pools).map(|_| None).collect(),
            time_correction: None,
            failed: Vec::new(),
            completed: Vec::new(),
            draining: Vec::new(),
            scratch: IterationScratch::default(),
            pending_passes: Vec::new(),
            committed: Vec::new(),
            cancelling: HashMap::new(),
            cancelled: Vec::new(),
            handoff_carry: HashMap::new(),
            flow_completions: Vec::new(),
            mig: migration::MigrationState::default(),
            external_fence: None,
        }
    }

    /// Apply an affine empirical correction to every roofline-priced
    /// iteration time: `t = alpha * t_model + beta`. `alpha` captures the
    /// kernel-efficiency gap to the roofline (dominant at large batch);
    /// `beta` captures fixed per-iteration overhead — scheduler, CPU, launch
    /// latency (dominant at small batch). Applied to the actual step time
    /// only, never to policy candidate pricing (so speculative width choices
    /// stay model-relative) and never on top of a measured step-cost table.
    /// Config: `[hardware.<name>] time_correction = { alpha, beta }`.
    pub fn set_time_correction(&mut self, alpha: f64, beta: f64) {
        self.time_correction = Some((alpha, beta));
    }

    /// Enable speculative decoding. Decode steps then verify `gamma + 1` tokens
    /// (cost) and advance by `accepted + 1` (progress) per the acceptance model.
    /// Under DP-attention each rank verifies its own requests' drafts within
    /// the replica's lockstep step, and the draft depths are planned for the
    /// replica's whole decode batch, as SGLang's DP-attention EAGLE runs.
    /// Loads the trace bank / measured cost table the config names; a bad
    /// path is returned as an error.
    pub fn enable_speculative(&mut self, cfg: SpeculativeConfig, seed: u64) -> Result<(), String> {
        // SPOTLAB (patch 2): a measured step-cost table and an external step
        // pricer would both claim the step time.
        if cfg.measured_cost.is_some()
            && self
                .topology
                .pools
                .iter()
                .any(|p| p.spec.cluster.pricer.is_some())
        {
            return Err(
                "a speculative measured_cost table and a step pricer are mutually exclusive".into(),
            );
        }
        // SPOTLAB: patch 16 (spec). Every pool speculates alike, with no
        // lookahead KV (IL's standalone behavior).
        for pool in 0..self.topology.pools.len() {
            self.enable_speculative_on(pool, cfg.clone(), seed, 0)?;
        }
        Ok(())
    }

    /// SPOTLAB: patch 16 (spec). Enable speculative decoding on `pool`
    /// alone, drawing acceptance keyed by `seed` and reserving `lookahead`
    /// KV slots past every pass (docs/design/specdec.md §3). Under a step
    /// pricer only fixed-width speculation with an analytic acceptance
    /// model is priceable: adaptive policies, `TraceRounds`, a measured
    /// table and an IL drafter model are rejected here, before any step;
    /// so is a decode-capable pool whose pricer verifies at another width.
    pub fn enable_speculative_on(
        &mut self,
        pool: PoolId,
        cfg: SpeculativeConfig,
        seed: u64,
        lookahead: u32,
    ) -> Result<(), String> {
        let p = self
            .topology
            .pools
            .get(pool)
            .ok_or_else(|| format!("no pool {pool}"))?;
        if p.spec.cluster.pricer.is_some() {
            if cfg.measured_cost.is_some() {
                return Err(
                    "a speculative measured_cost table and a step pricer are mutually exclusive"
                        .into(),
                );
            }
            if cfg.policy != GammaPolicy::Fixed {
                return Err(format!(
                    "speculative policy {:?} is not priceable under a step pricer (fixed width only)",
                    cfg.policy
                ));
            }
            if matches!(cfg.acceptance, AcceptanceModel::TraceRounds { .. }) {
                return Err("TraceRounds acceptance is not supported under a step pricer".into());
            }
            if cfg.drafter.is_some() {
                return Err(
                    "an IL drafter model is not supported under a step pricer (the compiled spec prices the drafter)"
                        .into(),
                );
            }
        }
        let gamma = cfg.gamma;
        let planner = SpecPlanner::new(cfg, seed)?.with_lookahead(lookahead);
        self.spec[pool] = Some(planner);
        for w in self.topology.pools[pool].slots.iter_mut().flatten() {
            w.scheduler.set_speculation(gamma, lookahead);
        }
        self.check_speculation_setup()
    }

    /// SPOTLAB: patch 16 (spec). Every decode-capable pool's step pricer
    /// that fixes a verify width must verify at `nextn + 1` (1 without
    /// speculation): AISim prices every decode request at the width its
    /// spec was compiled for.
    pub fn check_speculation_setup(&self) -> Result<(), String> {
        for (pool, p) in self.topology.pools.iter().enumerate() {
            if matches!(self.topology.role_for_pool(pool), PoolRole::DisaggPrefill) {
                continue;
            }
            let want = self.spec[pool].as_ref().map_or(1, |s| s.config().gamma + 1);
            if let Some(v) = p
                .spec
                .cluster
                .pricer
                .as_ref()
                .and_then(|pr| pr.verify_width())
            {
                if v != want {
                    return Err(format!(
                        "pool {pool}: the step pricer verifies {v} positions per decode request, \
                         the pool's speculation {want} (nextn + 1)"
                    ));
                }
            }
        }
        Ok(())
    }

    fn record_session_prefill_work(&mut self, req: &Request) {
        let Some(step) = req.session.as_ref() else {
            return;
        };
        let prompt = req.num_prompt_tokens;
        let shared = step.shared_tokens.min(prompt);
        let parent_prefill = step.shared_prefill_tokens.min(shared);
        let parent_decode_end = parent_prefill
            .saturating_add(step.shared_decode_tokens)
            .min(shared);
        let cached = req.num_cached_tokens.min(prompt);
        let cached_inherited = cached.min(shared);
        let amount = |start: u32, end: u32| KvAmountStats {
            tokens: end.saturating_sub(start) as u64,
            bytes: self
                .topology
                .model
                .kv_storage_bytes(end)
                .saturating_sub(self.topology.model.kv_storage_bytes(start)),
        };
        self.session_prefill_work += SessionPrefillWorkStats {
            new_prompt: amount(cached.max(shared), prompt),
            parent_prefill_recompute: amount(cached_inherited, parent_prefill),
            parent_decode_recompute: amount(
                cached_inherited.max(parent_prefill),
                parent_decode_end,
            ),
            unattributed_recompute: amount(cached_inherited.max(parent_decode_end), shared),
        };
    }

    pub fn current_time(&self) -> f64 {
        self.current_time
    }

    /// Push the clock forward to `at_time` if it's strictly larger. Useful for
    /// real-time drivers that want sim-time to track wall-time when there is
    /// no event to advance through.
    pub fn advance_to(&mut self, at_time: f64) {
        if at_time > self.current_time {
            self.current_time = at_time;
        }
    }

    /// Time of the next standalone step, including eligible PP batch starts.
    pub fn next_event_time(&self) -> Option<f64> {
        let queued = self.next_queued_event_time();
        if self.pp_batch_pending() && queued.is_none_or(|at| at > self.current_time) {
            return Some(self.current_time);
        }
        queued
    }

    /// Time of the next heap event. A driver with external events uses this
    /// until it can release pending PP starts with [`Self::release_pp_batch`].
    pub fn next_queued_event_time(&self) -> Option<f64> {
        self.events.peek().map(|e| e.time)
    }

    /// Submit a request for arrival at `req.arrival_time`. The request is
    /// enqueued as an `Arrival` event; it does not enter any worker until a
    /// `step()` call processes that event. If `arrival_time` is in the past
    /// (relative to the engine clock) the event fires immediately at `now`;
    /// the request keeps its own `arrival_time`, so TTFT is still computed
    /// against the intended emission moment.
    pub fn submit(&mut self, req: Request) {
        let when = req.arrival_time.max(self.current_time);
        self.push(when, EventKind::Arrival(Box::new(req)));
    }

    // ------------------------------------------------------------------
    // Pool membership

    /// Number of pools: one aggregated, or prefill then decode.
    pub fn num_pools(&self) -> usize {
        self.topology.num_pools()
    }

    /// The pool arrivals enter: the aggregated pool, or the prefill pool.
    pub fn entry_pool(&self) -> PoolId {
        self.topology.entry_pool()
    }

    /// The decode pool of a disaggregated topology.
    pub fn decode_pool(&self) -> Option<PoolId> {
        self.topology.decode_pool()
    }

    /// The replicas in `pool` and their states, in the order they were
    /// added to it; replicas that left are absent. A replica is one worker,
    /// or under DP-attention its rank group, named by its first rank's id
    /// (see [`Self::replica_ranks`]).
    pub fn pool_members(&self, pool: PoolId) -> Vec<(WorkerId, WorkerState)> {
        self.topology.pools.get(pool).map_or_else(Vec::new, |p| {
            p.replicas().map(|w| (w.id(), w.state)).collect()
        })
    }

    /// The ranks of the replica `worker` belongs to (`worker` may name any
    /// of them), in rank order: consecutive ids from the replica's own, one
    /// id for a replica without DP-attention. Each rank is routed to, and
    /// reported, by its own id. `None` once the replica has left.
    pub fn replica_ranks(&self, worker: WorkerId) -> Option<Vec<WorkerId>> {
        let &(pool, slot) = self.topology.slot_of.get(&worker)?;
        let p = &self.topology.pools[pool];
        Some(
            p.members_of(slot)
                .iter()
                .map(|&m| p.worker(m).id())
                .collect(),
        )
    }

    /// `worker`'s state (its replica's); `None` once it has left its pool.
    pub fn worker_state(&self, worker: WorkerId) -> Option<WorkerState> {
        let &(pool, slot) = self.topology.slot_of.get(&worker)?;
        Some(self.topology.pools[pool].worker(slot).state)
    }

    /// The sequence hash of every block `worker`'s HBM prefix cache holds,
    /// sorted: what a KV-event consumer's index of it should contain. Each
    /// DP-attention rank has its own. `None` once the worker has left.
    pub fn worker_cached_blocks(&self, worker: WorkerId) -> Option<Vec<u64>> {
        let &(pool, slot) = self.topology.slot_of.get(&worker)?;
        Some(
            self.topology.pools[pool]
                .worker(slot)
                .scheduler
                .kv_cache_manager()
                .resident_block_hashes(),
        )
    }

    /// Add a replica to `pool`, built as the pool's own (hardware, parallel
    /// layout, KV tiers, scheduler, step cost): one worker, or under
    /// DP-attention a group of `tp` one-GPU ranks stepping in lockstep. Its
    /// KV caches and compute exist from now, and it joins routing at
    /// `ready_at_s` (or now, if that has passed) — the `WorkerJoined` step.
    /// Until then it is [`WorkerState::Starting`]. Its GPUs go on the
    /// pool's newest node while that has free ones, then on fresh nodes.
    /// Returns the replica's id, its first rank's; the other ranks follow
    /// it consecutively.
    pub fn add_worker(&mut self, pool: PoolId, ready_at_s: f64) -> Result<WorkerId, String> {
        let p = self
            .topology
            .pools
            .get(pool)
            .ok_or_else(|| format!("no pool {pool}"))?;
        if p.spec.pp.is_some() {
            return Err(format!("PP pool {pool} requires explicit member-node placement"));
        }
        let start = p.last_node;
        // An empty pool's initial placement hint can predate a node reservation.
        let start = (start.1 != 0 || !self.reserved_nodes.contains_key(&start.0)).then_some(start);
        self.add_worker_from(pool, start, Some(ready_at_s))
    }

    /// Reserve a node with the pool's NIC. Its [`Endpoint::Node`] can send and receive
    /// flows immediately. Attach through `Placement::MemberNodes` on PP pools
    /// and `Placement::Node` on legacy pools.
    pub fn reserve_node(&mut self, pool: PoolId) -> Result<usize, String> {
        let p = self.topology.pools.get(pool).ok_or_else(|| format!("no pool {pool}"))?;
        let nic = p.spec.cluster.hardware.memory
            .as_ref()
            .and_then(|t| t.nic.as_ref())
            .ok_or_else(|| format!("pool {pool} has no NIC template"))?;
        let mut graph = self.topology.memory.lock().unwrap();
        if p.spec.pp.is_some() {
            #[allow(deprecated)]
            return Ok(graph.reserve_pp_node(pool, nic));
        }
        let node = graph.reserve_node(pool, nic);
        self.reserved_nodes.insert(node, pool);
        Ok(node)
    }

    /// End the physical instance on `node`. The caller cancels incident
    /// transfers and retires every worker on `node` first. The node ID and NIC
    /// edges remain for read-only estimates while rejecting new placement,
    /// routes, flow submission, and capacity updates.
    pub fn end_node(&mut self, node: usize) -> Result<(), String> {
        self.topology.memory.lock().unwrap().end_node(node)?;
        self.reserved_nodes.remove(&node);
        Ok(())
    }

    /// Deprecated alias for [`Self::end_node`].
    #[deprecated(note = "use Engine::end_node")]
    pub fn end_pp_node(&mut self, node: usize) -> Result<(), String> {
        #[allow(deprecated)]
        self.topology.memory.lock().unwrap().end_pp_node(node)?;
        self.reserved_nodes.remove(&node);
        Ok(())
    }

    /// SPOTLAB: patch 3. [`Self::add_worker`] with explicit placement and an
    /// optional ready time. `placement` picks the replica's node (see
    /// [`Placement`]); `ready_at = Some(t)` schedules its join at `t` (or
    /// now, if that has passed), and `None` leaves it
    /// [`WorkerState::Starting`] — no work, invisible to routers — until
    /// [`Self::join_worker_at`] schedules the join. Errors on an unknown
    /// pool or an invalid placement.
    pub fn add_worker_at(
        &mut self,
        pool: PoolId,
        placement: Placement<'_>,
        ready_at: Option<f64>,
    ) -> Result<WorkerId, String> {
        let placement = match placement {
            Placement::Nodes([]) => return Err("Placement::Nodes needs at least one node".into()),
            Placement::Nodes(&[n]) => Placement::Node(n),
            Placement::Nodes(nodes) => Placement::MemberNodes(nodes),
            other => other,
        };
        let p = self
            .topology
            .pools
            .get(pool)
            .ok_or_else(|| format!("no pool {pool}"))?;
        if let Some(stages) = p.spec.pp {
            let Placement::MemberNodes(nodes) = placement else {
                return Err(format!("PP pool {pool} requires explicit member-node placement"));
            };
            // SPOTLAB: PP recovery. A prevalidated narrower layout attaches
            // on fewer member nodes; any other width is rejected below.
            let width = u32::try_from(nodes.len()).unwrap_or(u32::MAX);
            let spec = p.spec.pp_width(width);
            let worker = {
                let mut graph = self.topology.memory.lock().unwrap();
                // An unconfigured width fails here with the configured width's message.
                graph.validate_pp_placement(pool, if spec.is_some() { width } else { stages }, nodes)?;
                let spec = spec.expect("validated width");
                let mut worker = Worker::new(
                    &spec.cluster,
                    self.topology.model.clone(),
                    spec.scheduler.clone(),
                    None,
                    graph.num_workers(),
                    0,
                    1,
                )?;
                spec.install_pp(&mut worker);
                graph.attach_worker(pool, &spec.cluster, nodes)?;
                worker
            };
            return Ok(self.register_starting_workers(pool, vec![worker], None, ready_at));
        }
        let start = match placement {
            Placement::MemberNodes(_) => {
                return Err(format!("pool {pool} is not configured for PP"));
            }
            Placement::Nodes(_) => unreachable!("normalized above"),
            Placement::FreshNode => None,
            Placement::Node(n) => {
                let ranks = p.spec.cluster.kv_ranks().max(1) as usize;
                let per_node = p.spec.cluster.graph_workers_per_node();
                let g = self.topology.memory.lock().unwrap();
                if g.node_live(n) == Some(false) {
                    return Err(format!("node {n} is dead"));
                }
                let on_node = |w: &Worker| g.node_of(w.global_id) == n;
                let mine = p.live().filter(|w| on_node(w)).count();
                let foreign = self
                    .topology
                    .pools
                    .iter()
                    .enumerate()
                    .any(|(q, other)| q != pool && other.live().any(|w| on_node(w)));
                let reserved = self.reserved_nodes.get(&n);
                if foreign || reserved.is_some_and(|&q| q != pool)
                    || (mine == 0 && reserved.is_none())
                {
                    return Err(format!("node {n} holds no live worker of pool {pool} only"));
                }
                if mine + ranks > per_node {
                    return Err(format!(
                        "node {n} has {} free worker slots, the replica needs {ranks}",
                        per_node.saturating_sub(mine)
                    ));
                }
                Some((n, mine))
            }
        };
        self.add_worker_from(pool, start, ready_at)
    }

    /// SPOTLAB: patch 3. Schedule the join of the starting replica `worker`
    /// names (any of its ranks) at `t` (or now, if that has passed): the
    /// `WorkerJoined` step. Errors if it is not in the topology, not
    /// [`WorkerState::Starting`], or already has its join scheduled.
    pub fn join_worker_at(&mut self, worker: WorkerId, t: f64) -> Result<(), String> {
        let &(pool, slot) = self
            .topology
            .slot_of
            .get(&worker)
            .ok_or_else(|| format!("no worker {worker} in the topology"))?;
        let leader = self.topology.pools[pool].leader_of(slot);
        let state = self.topology.pools[pool].worker(leader).state;
        if state != WorkerState::Starting {
            return Err(format!("worker {worker} is {state:?}, not Starting"));
        }
        let scheduled = self.events.iter().any(|e| {
            matches!(e.kind, EventKind::WorkerJoin { pool: p, worker: w } if p == pool && w == leader)
        });
        if scheduled {
            return Err(format!("worker {worker} already has its join scheduled"));
        }
        self.push(
            t.max(self.current_time),
            EventKind::WorkerJoin {
                pool,
                worker: leader,
            },
        );
        Ok(())
    }

    /// Publish a PP worker at the driver's start fence, after the physical
    /// events and NIC updates at the current engine timestamp have settled.
    pub fn activate_pp_worker(&mut self, worker: WorkerId) -> Result<(), String> {
        let &(pool, slot) = self.topology.slot_of.get(&worker)
            .ok_or_else(|| format!("no worker {worker} in the topology"))?;
        let p = &self.topology.pools[pool];
        if p.spec.pp.is_none() {
            return Err(format!("worker {worker} is not a PP worker"));
        }
        let graph = self.topology.memory.lock().unwrap();
        if !graph.member_nodes(worker.0 as usize).is_some_and(|nodes| {
            nodes.iter().all(|&node| graph.pp_node_live(node) == Some(true))
        }) {
            return Err(format!("worker {worker} has a dead PP member"));
        }
        drop(graph);
        self.join_worker(pool, p.leader_of(slot))
            .ok_or_else(|| format!("PP worker {worker} is not Starting"))?;
        Ok(())
    }

    /// SPOTLAB: patch 5. Take back from the replica `worker` names (every
    /// rank of it) the requests queued there that have not started in
    /// their current attempt — waiting for admission, no pass run, no KV
    /// held or being promoted or staged for them (see
    /// [`Scheduler::take_unstarted`]) — so the caller can resubmit them
    /// elsewhere with [`Self::submit`]. Each comes back as from a kill
    /// ([`Request::lose_worker`]): holding nothing, its delivered tokens
    /// and first-token time kept. The pool's router hears each one leave
    /// ([`Router::on_request_complete`]). Everything else the replica holds
    /// stays and runs on. Call [`Self::drain_worker`] first, or the router
    /// may send it new work; a draining replica left with nothing then
    /// retires as usual.
    ///
    /// On the decode pool of a disaggregated topology nothing is
    /// unstarted: every request there arrived with its KV by a completed
    /// hand-off (its first token delivered), and a hand-off still on the
    /// link is held by the engine, not the worker. So this returns none.
    pub fn take_unstarted(
        &mut self,
        pool: PoolId,
        worker: WorkerId,
    ) -> Result<Vec<Request>, String> {
        let leader = self.lifecycle_slot(pool, worker)?;
        if self.topology.decode_pool() == Some(pool) {
            return Ok(Vec::new());
        }
        let now = self.current_time;
        let p = &mut self.topology.pools[pool];
        let mut taken = Vec::new();
        for m in p.members_of(leader).to_vec() {
            let w = p.worker_mut(m);
            let rank = w.id();
            for mut req in w.scheduler.take_unstarted() {
                p.router.on_request_complete(&req.request_id, rank, now);
                req.lose_worker(now);
                taken.push(req);
            }
        }
        self.check_draining();
        Ok(taken)
    }

    /// SPOTLAB: patch 10. Cancel request `id` wherever it is in the engine
    /// (a timeout, an abandoned session): its KV, any hand-off and its
    /// routers' load accounting are released, and it never completes or
    /// fails. Removed at once when nothing is using what it holds: a
    /// pending arrival, a waiting or staging (its stage abandoned) or
    /// refused request, a hand-off on the link (the transfer cancelled, its
    /// source's KV freed). Deferred to the next pass boundary of its worker
    /// otherwise — running (the pass in flight uses its KV; that pass's
    /// tokens never commit), its prefill pass running with its hand-off
    /// queued, or parked on a KV promotion (it leaves once the promotion
    /// lands). A kill before that boundary completes the cancellation
    /// instead of failing the request. Errors, changing nothing, for an id
    /// the engine does not hold (unknown, completed, failed, or already
    /// cancelled or being cancelled).
    pub fn cancel_request(&mut self, id: &str) -> Result<CancelOutcome, String> {
        if self.cancelling.contains_key(id) {
            return Err(format!("request {id} is already being cancelled"));
        }
        // SPOTLAB: patch 8. A migrating request: checked before `locate`
        // (a frozen request is in no queue).
        if let Some(done) = self.cancel_migrating(id) {
            return Ok(done);
        }
        let now = self.current_time;
        // A pending arrival.
        let before = self.events.len();
        self.events
            .retain(|e| !matches!(&e.kind, EventKind::Arrival(r) if r.request_id == id));
        if self.events.len() < before {
            self.cancelled.push(id.to_string());
            return Ok(CancelOutcome::Removed(CancelLocation::Arrival));
        }
        // A prefill pass running, its hand-off queued behind it.
        if self.queued_handoffs.contains_key(id) {
            self.cancelling.insert(id.to_string(), None);
            return Ok(CancelOutcome::Deferred(CancelLocation::QueuedHandoff));
        }
        // On the link.
        if let Some((mut req, decode_slot)) = self.parked.remove(id) {
            self.handoff_carry.remove(id);
            self.abandon_handoff(id, HandoffEnd::Cancelled);
            self.release_handoff_pin(id, decode_slot);
            if let Some((sp, si)) = self
                .handoff_source
                .remove(id)
                .and_then(|g| self.locate_worker(g))
            {
                self.release_handoff_source(sp, si, &mut req);
                self.flush_kv_events(sp, si);
            }
            if let Some(decode) = self.topology.decode_pool() {
                let d = &mut self.topology.pools[decode];
                if let Some(target) = d.slots[decode_slot].as_ref().map(Worker::id) {
                    d.router.on_request_complete(id, target, now);
                }
            }
            self.cancelled.push(id.to_string());
            self.rearm_flows();
            self.check_draining();
            return Ok(CancelOutcome::Removed(CancelLocation::Handoff));
        }
        // SPOTLAB: detection delay (arch §8.9). Parked on a dead rank.
        let parked = self.topology.pools.iter().enumerate().find_map(|(p, pool)| {
            pool.slots.iter().enumerate().find_map(|(s, w)| {
                let d = w.as_ref()?.dead.as_ref()?;
                let i = d.requests.iter().position(|r| r.request_id == id)?;
                Some((p, s, i))
            })
        });
        if let Some((p, s, i)) = parked {
            let w = self.topology.pools[p].worker_mut(s);
            w.dead.as_mut().expect("dead").requests.remove(i);
            self.handoff_carry.remove(id);
            self.cancelled.push(id.to_string());
            return Ok(CancelOutcome::Removed(CancelLocation::Waiting));
        }
        // On a worker.
        let found = self
            .topology
            .pools
            .iter()
            .enumerate()
            .find_map(|(p, pool)| {
                pool.slots.iter().enumerate().find_map(|(s, w)| {
                    w.as_ref()
                        .and_then(|w| w.scheduler.locate(id))
                        .map(|held| (p, s, held))
                })
            });
        let Some((pool, slot, held)) = found else {
            return Err(format!("no request {id} in the engine"));
        };
        let location = match held {
            Held::Waiting => CancelLocation::Waiting,
            Held::Running => CancelLocation::Running,
            Held::Promoting => CancelLocation::Promoting,
            Held::Staging => CancelLocation::Staging,
            Held::Refused => CancelLocation::Refused,
        };
        // SPOTLAB: PP. A pipelined worker drops the attempt now: its
        // in-flight entries keep their timing and KV pins but commit nothing.
        if held == Held::Running && self.topology.pools[pool].worker(slot).pp.is_some() {
            let w = self.topology.pools[pool].worker_mut(slot);
            w.scheduler
                .pp_cancel_running(id)
                .ok_or_else(|| format!("request {id} could not be removed"))?;
            let asynch = w.scheduler.pp_is_async();
            self.forget_removed_id(pool, slot, id, true, true);
            if asynch {
                // pp.md §3.3 A8: the abort id rides the next (cleanup) step.
                self.pp_wake(pool, slot);
            }
            self.check_draining();
            return Ok(CancelOutcome::Removed(location));
        }
        if matches!(held, Held::Running | Held::Promoting) {
            self.cancelling.insert(id.to_string(), Some((pool, slot)));
            // The pass in flight never commits for it.
            for p in self.pending_passes.iter_mut().filter(|p| p.t_end > now) {
                p.tokens.retain(|(r, _)| r != id);
            }
            if held == Held::Running {
                self.maybe_wake_worker(pool, slot, now);
            }
            return Ok(CancelOutcome::Deferred(location));
        }
        let w = self.topology.pools[pool].worker_mut(slot);
        let req = w
            .scheduler
            .cancel_request(id, now)
            .ok_or_else(|| format!("request {id} could not be removed"))?;
        if held == Held::Waiting && w.pp.is_some() {
            // SPOTLAB: PP. Drop its async state; the abort id rides the
            // next (cleanup) step under async V2 (pp.md §3.3 A8).
            w.scheduler.pp_forget_cancelled(&req);
            if w.scheduler.pp_is_async() {
                self.pp_wake(pool, slot);
            }
        }
        self.forget_removed(pool, slot, &req, true, true);
        self.check_draining();
        Ok(CancelOutcome::Removed(location))
    }

    /// SPOTLAB: patch 10. At a pass boundary of the group `members` of
    /// `pool`: remove its requests being cancelled (one still promoting
    /// stays until its promotion lands).
    fn remove_cancelled(&mut self, pool: PoolId, members: &[usize]) {
        let now = self.current_time;
        let mut due: Vec<(String, usize)> = self
            .cancelling
            .iter()
            .filter_map(|(id, at)| match at {
                Some((p, s)) if *p == pool && members.contains(s) => Some((id.clone(), *s)),
                _ => None,
            })
            .collect();
        if due.is_empty() {
            return;
        }
        due.sort();
        for (id, slot) in due {
            let w = self.topology.pools[pool].worker_mut(slot);
            let rank = w.id();
            let Some(req) = w.scheduler.cancel_request(&id, now) else {
                continue;
            };
            // SPOTLAB: patch 8. An eviction fails the request instead.
            if self.mig.evicting.contains_key(&id) {
                self.forget_removed(pool, slot, &req, false, false);
                self.fail(req, pool, Some(rank), FailureReason::Evicted);
                continue;
            }
            self.cancelling.remove(&id);
            // The group is about to schedule: no wake.
            self.forget_removed(pool, slot, &req, false, true);
        }
        self.check_draining();
    }

    /// SPOTLAB: patch 10. `req`, just taken off `(pool, slot)`, is
    /// cancelled (or, patch 8, evicted): the router forgets it, nothing
    /// more is committed for it, and with `wake` the worker is woken in
    /// case the KV it freed lets others in. With `cancelled` it is listed
    /// as cancelled.
    fn forget_removed(
        &mut self,
        pool: PoolId,
        slot: usize,
        req: &Request,
        wake: bool,
        cancelled: bool,
    ) {
        self.forget_removed_id(pool, slot, &req.request_id, wake, cancelled);
    }

    fn forget_removed_id(
        &mut self,
        pool: PoolId,
        slot: usize,
        id: &str,
        wake: bool,
        cancelled: bool,
    ) {
        let now = self.current_time;
        let p = &mut self.topology.pools[pool];
        let w = p.worker_mut(slot);
        let rank = w.id();
        w.prefilled.retain(|r| r != id);
        w.overlap_first_tokens.retain(|r| r != id);
        p.router.on_request_complete(id, rank, now);
        for pass in self.pending_passes.iter_mut().filter(|p| p.t_end > now) {
            pass.tokens.retain(|(r, _)| r != id);
        }
        self.flush_kv_events(pool, slot);
        let sched = &self.topology.pools[pool].worker(slot).scheduler;
        if wake && (sched.num_waiting() > 0 || sched.num_running() > 0) {
            self.maybe_wake_worker(pool, slot, now);
        }
        if cancelled {
            self.cancelled.push(id.to_string());
        }
    }

    /// SPOTLAB: patch 4. Start the driver flow `id` (namespaced: `wl:…`
    /// weight load, `rec:…` recovery) of `bytes` from `src` to `dst` over
    /// [`MemoryGraph::path`], with an optional per-flow cap (e.g. a
    /// per-client object-store throughput), at the engine's current time.
    /// It shares every edge max-min with everything else in flight. The
    /// graph is first brought to now, and the drain event re-armed, so
    /// [`Self::next_event_time`] covers its completion; the step at that
    /// time lists it in [`StepOutcome::flow_completions`]. A duplicate id,
    /// or no route, is an error. Flows touching a killed worker are the
    /// driver's to cancel.
    pub fn submit_flow(
        &mut self,
        id: &str,
        src: Endpoint,
        dst: Endpoint,
        bytes: u64,
        cap_bytes_per_s: Option<f64>,
    ) -> Result<(), String> {
        self.submit_flow_via(id, src, dst, bytes, cap_bytes_per_s, None)
    }

    /// SPOTLAB: patch 4. [`Self::submit_flow`] on an explicit NIC
    /// `protocol` ([`MemoryGraph::path_via`]).
    pub fn submit_flow_via(
        &mut self,
        id: &str,
        src: Endpoint,
        dst: Endpoint,
        bytes: u64,
        cap_bytes_per_s: Option<f64>,
        protocol: Option<&str>,
    ) -> Result<(), String> {
        let now = self.current_time;
        {
            let mut g = self.topology.memory.lock().unwrap();
            let path = g.path_via(&src, &dst, protocol)?;
            g.advance(now);
            g.submit_external(id, path, bytes, cap_bytes_per_s, now)?;
        }
        self.rearm_flows();
        Ok(())
    }

    /// SPOTLAB: PP recovery (b). Start the driver flow `id` from node `src` to node `dst` over
    /// the PP fabric path ([`MemoryGraph::pp_fabric_route`]): protocol sub-cap and core edge
    /// included, unlike the generic node route of [`Self::submit_flow`].
    pub fn submit_pp_fabric_flow(
        &mut self,
        id: &str,
        src: usize,
        dst: usize,
        bytes: u64,
        protocol: Option<&str>,
        cap_bytes_per_s: Option<f64>,
    ) -> Result<(), String> {
        let now = self.current_time;
        {
            let mut g = self.topology.memory.lock().unwrap();
            let (path, cap) = g.pp_fabric_route(src, dst, protocol, cap_bytes_per_s)?;
            g.advance(now);
            g.submit_external(id, path, bytes, cap, now)?;
        }
        self.rearm_flows();
        Ok(())
    }

    /// SPOTLAB: patch 4. Abandon the driver flow `id` now; the others are
    /// reallocated. An error if no such driver flow is in flight (unknown,
    /// completed, or already cancelled).
    pub fn cancel_flow(&mut self, id: &str) -> Result<(), String> {
        let now = self.current_time;
        {
            let mut g = self.topology.memory.lock().unwrap();
            g.advance(now);
            g.cancel_external(id)?;
        }
        self.rearm_flows();
        Ok(())
    }

    /// SPOTLAB: [`Self::cancel_flow`] returning the bytes the flow had not
    /// yet moved (bytes moved = submitted − returned), for transfer billing.
    pub fn cancel_flow_remaining(&mut self, id: &str) -> Result<f64, String> {
        let now = self.current_time;
        let rem = {
            let mut g = self.topology.memory.lock().unwrap();
            g.advance(now);
            g.cancel_external_remaining(id)?
        };
        self.rearm_flows();
        Ok(rem)
    }

    /// SPOTLAB: patch 4. Set memory-graph edge `edge`'s capacity now (a
    /// driver-scheduled NIC capacity change: a burst ending, a degraded
    /// link). Flows in flight are reallocated; their bytes up to now moved
    /// at the old rates.
    pub fn set_edge_capacity(&mut self, edge: EdgeId, bytes_per_s: f64) -> Result<(), String> {
        let now = self.current_time;
        {
            let mut g = self.topology.memory.lock().unwrap();
            g.advance(now);
            g.set_edge_capacity(edge, bytes_per_s)?;
        }
        self.rearm_flows();
        Ok(())
    }

    /// SPOTLAB: patch 7. Set the flow-sharing policy (`[network] sharing`)
    /// now; flows in flight are reallocated, their bytes up to now moved at
    /// the old rates.
    pub fn set_flow_sharing(&mut self, sharing: SharingPolicy) -> Result<(), String> {
        let now = self.current_time;
        {
            let mut g = self.topology.memory.lock().unwrap();
            g.advance(now);
            g.set_sharing(sharing)?;
        }
        self.rearm_flows();
        Ok(())
    }

    /// SPOTLAB: patch 7. Worker `worker` (global id) is noticed and must be
    /// empty by `t`: KV hand-offs leaving it, in flight and future, carry
    /// `deadline_t = t` (used by `edf_within_class`, and their
    /// deadline_met / slack accounting).
    pub fn set_worker_deadline(&mut self, worker: usize, t: f64) {
        let now = self.current_time;
        {
            let mut g = self.topology.memory.lock().unwrap();
            g.advance(now);
            g.set_worker_deadline(worker, t);
        }
        self.rearm_flows();
    }

    /// SPOTLAB: patch 7. Give the in-flight flow `id` the deadline `t`
    /// (the earlier one if already tagged).
    pub fn set_flow_deadline(&mut self, id: &str, t: f64) -> Result<(), String> {
        let now = self.current_time;
        {
            let mut g = self.topology.memory.lock().unwrap();
            g.advance(now);
            g.set_flow_deadline(id, t)?;
        }
        self.rearm_flows();
        Ok(())
    }

    /// SPOTLAB: patch 7. The completion record (class, deadline, slowdown,
    /// slack) of the completed driver flow `id`, drained.
    pub fn take_flow_stat(&mut self, id: &str) -> Option<FlowStat> {
        self.topology
            .memory
            .lock()
            .unwrap()
            .flows_mut()
            .take_flow_stat(id)
    }

    /// SPOTLAB: patch 7. Per-class flow accounting (NIC-seconds,
    /// starvation, slowdown) up to the graph's last advance (the last step
    /// or flow call).
    pub fn flow_class_stats(&self) -> [(FlowClass, ClassStats); FlowClass::COUNT] {
        self.topology.memory.lock().unwrap().flows().class_stats()
    }

    /// SPOTLAB: patch 6. The topology's shared memory graph (for placement
    /// checks through [`MemoryGraph::node_of`], and the driver's flows).
    pub fn memory(&self) -> &SharedMemoryGraph {
        self.topology.memory()
    }

    /// Build and add a replica to `pool`. Its ranks are placed from
    /// `start` = (node, workers of the pool already on it), spilling onto
    /// fresh nodes once a node is full; `None` starts on a fresh node. Its
    /// join is scheduled at `ready_at` if given.
    fn add_worker_from(
        &mut self,
        pool: PoolId,
        start: Option<(usize, usize)>,
        ready_at: Option<f64>,
    ) -> Result<WorkerId, String> {
        let p = &self.topology.pools[pool];
        let spec = p.spec.clone();
        let ranks = spec.cluster.kv_ranks().max(1) as usize;
        let per_node = spec.cluster.graph_workers_per_node();
        let mut placement = match start {
            Some(start) => start,
            None => (self.topology.memory.lock().unwrap().next_node(), 0),
        };
        // A disaggregated pool's ranks must reach, or be reached from,
        // every live rank of the other pool. SPOTLAB: arch §8.9. A dead,
        // not yet removed rank stays routable but has left the memory
        // graph: no hand-off ever runs to or from it, so it is skipped.
        let role = self.topology.role_for_pool(pool);
        let other = match (role, self.topology.decode_pool()) {
            (PoolRole::DisaggPrefill, Some(decode)) => Some(decode),
            (PoolRole::DisaggDecode, _) => Some(self.topology.entry_pool()),
            _ => None,
        };
        let others: Vec<usize> = other.map_or_else(Vec::new, |o| {
            self.topology.pools[o]
                .live()
                .filter(|w| w.dead.is_none())
                .map(|w| w.global_id)
                .collect()
        });
        let gids = {
            let mut g = self.topology.memory.lock().unwrap();
            let mut gids = Vec::with_capacity(ranks);
            for _ in 0..ranks {
                let node = if placement.1 < per_node {
                    placement.0
                } else {
                    g.next_node()
                };
                let placed = g.add_worker(&spec.cluster, node).and_then(|gid| {
                    gids.push(gid);
                    others.iter().try_for_each(|&o| {
                        let (from, to) = match role {
                            PoolRole::DisaggPrefill => (gid, o),
                            _ => (o, gid),
                        };
                        g.handoff_path(from, to).map(|_| ())
                    })
                });
                if let Err(e) = placed {
                    for &gid in &gids {
                        g.retire_worker(gid);
                    }
                    return Err(e);
                }
                placement = if node == placement.0 {
                    (node, placement.1 + 1)
                } else {
                    (node, 1)
                };
            }
            gids
        };
        let mut workers = Vec::with_capacity(ranks);
        for (rank, &gid) in gids.iter().enumerate() {
            let built = Worker::new(
                &spec.cluster,
                self.topology.model.clone(),
                spec.scheduler.clone(),
                Some(&self.topology.memory),
                gid,
                rank,
                ranks,
            );
            match built {
                Ok(w) => workers.push(w),
                Err(e) => {
                    let mut g = self.topology.memory.lock().unwrap();
                    for &gid in &gids {
                        g.retire_worker(gid);
                    }
                    return Err(e);
                }
            }
        }
        Ok(self.register_starting_workers(pool, workers, Some(placement), ready_at))
    }

    fn register_starting_workers(
        &mut self,
        pool: PoolId,
        workers: Vec<Worker>,
        last_placement: Option<(usize, usize)>,
        ready_at: Option<f64>,
    ) -> WorkerId {
        let role = self.topology.role_for_pool(pool);
        let ranks = workers.len();
        let id = workers[0].id();
        let p = &mut self.topology.pools[pool];
        let kv_events = p.router.wants_kv_events();
        let first = p.slots.len();
        let group = p.groups.len();
        // SPOTLAB: patch 16 (spec).
        let spec = self.spec[pool]
            .as_ref()
            .map_or((0, 0), |s| (s.config().gamma, s.lookahead()));
        for mut w in workers {
            w.state = WorkerState::Starting;
            w.joined = false;
            w.scheduler.kv_cache_manager_mut().set_kv_events(kv_events);
            w.scheduler.set_speculation(spec.0, spec.1);
            self.topology.slot_of.insert(w.id(), (pool, p.slots.len()));
            p.slots.push(Some(w));
            p.group_of.push(group);
            p.router_stats.per_worker.push(0);
            self.worker_busy[pool].push(false);
            self.prefetch_armed[pool].push(None);
            if matches!(role, PoolRole::DisaggDecode) {
                self.reusable_kv_by_decode_worker
                    .push(ReusableKvStats::default());
            }
        }
        p.groups.push((first..first + ranks).collect());
        // SPOTLAB: patch 3. Only a placement at or past the pool's newest
        // node moves it (`add_worker` alone always does).
        if let Some(placement) = last_placement.filter(|placement| placement.0 >= p.last_node.0) {
            p.last_node = placement;
        }
        if let Some(ready_at) = ready_at {
            self.push(
                ready_at.max(self.current_time),
                EventKind::WorkerJoin {
                    pool,
                    worker: first,
                },
            );
        }
        id
    }

    /// Stop routing new requests to the replica `worker` names (any of its
    /// ranks) now. It finishes what it holds — running and queued requests
    /// on every rank, and hand-offs in flight to or from them — and then
    /// leaves the pool: a `WorkerRemoved` step, and
    /// [`Router::on_worker_removed`]. A starting replica leaves at once.
    /// Draining a draining replica does nothing.
    pub fn drain_worker(&mut self, pool: PoolId, worker: WorkerId) -> Result<(), String> {
        let leader = self.lifecycle_slot(pool, worker)?;
        let p = &mut self.topology.pools[pool];
        let was = p.worker(leader).state;
        if was == WorkerState::Draining {
            return Ok(());
        }
        for m in p.members_of(leader).to_vec() {
            p.worker_mut(m).state = WorkerState::Draining;
        }
        if was == WorkerState::Active {
            p.refresh_routing();
        }
        self.draining.push((pool, leader));
        self.check_draining();
        Ok(())
    }

    /// Remove the replica `worker` names (any of its ranks) now, as a crash
    /// would. Every request it held — in a rank's queues, in a pass still
    /// running, or in a hand-off to or from a rank — fails. The next step
    /// is the `WorkerRemoved` report, and its [`StepOutcome::failed`]
    /// carries them (reason [`FailureReason::WorkerKilled`], `worker` the
    /// rank), free to be resubmitted. The router hears
    /// [`Router::on_worker_removed`] at once, and the replica's pending
    /// events are dropped. A replica already dead
    /// ([`Engine::kill_worker_deferred`]) is removed as
    /// [`Engine::finish_removal`] does: what was routed to it fails too.
    pub fn kill_worker(&mut self, pool: PoolId, worker: WorkerId) -> Result<(), String> {
        let leader = self.lifecycle_slot(pool, worker)?;
        if self.topology.pools[pool].worker(leader).dead.is_some() {
            return self.finish_removal(pool, worker).map(|_| ());
        }
        let queued = self.fail_replica_work(pool, leader);
        let (replica, preemptions) = self.remove_worker(pool, leader, &queued);
        self.push_first(EventKind::WorkerKilled {
            pool,
            worker: replica,
            preemptions,
        });
        Ok(())
    }

    /// SPOTLAB: detection delay (arch §8.9). Kill the active replica
    /// `worker` names (any of its ranks) now, as [`Engine::kill_worker`]
    /// does — everything it holds fails, its hand-offs and migrations are
    /// cancelled, its HBM leaves the memory graph and its pending events
    /// are dropped — but keep it in its pool, `Active` and routable, until
    /// [`Engine::finish_removal`]: the router has not noticed yet. Requests
    /// routed to it meanwhile park in its inbox and never run; it reports
    /// as idle and empty. The next step is a [`StepKind::Report`] whose
    /// [`StepOutcome::failed`] carries the failures. A replica that is not
    /// active (starting, draining) is not routable: it is killed at once
    /// with [`Engine::kill_worker`]. Killing a dead replica does nothing.
    /// A pipelined (PP) worker's batches in flight roll back as with
    /// [`Engine::kill_worker`] and its pipe empties.
    pub fn kill_worker_deferred(&mut self, pool: PoolId, worker: WorkerId) -> Result<(), String> {
        let leader = self.lifecycle_slot(pool, worker)?;
        let w = self.topology.pools[pool].worker(leader);
        if w.dead.is_some() {
            return Ok(());
        }
        if w.state != WorkerState::Active {
            return self.kill_worker(pool, worker);
        }
        let queued = self.fail_replica_work(pool, leader);
        let members = self.topology.pools[pool].members_of(leader).to_vec();
        let mut ids = Vec::with_capacity(members.len());
        for &m in &members {
            let w = self.topology.pools[pool].worker_mut(m);
            w.scheduler.abandon_transfers();
            // Its private KV and batch state go now; the id, the router's
            // view and the counters stay until `finish_removal`.
            w.scheduler.tear_down_after_kill();
            if let Some(pipe) = w.pp.as_mut() {
                pipe.clear();
            }
            w.dead = Some(DeadInbox::default());
            ids.push(w.id());
            self.worker_busy[pool][m] = false;
            self.prefetch_armed[pool][m] = None;
        }
        {
            let mut g = self.topology.memory.lock().unwrap();
            for rank in &ids {
                g.retire_worker(rank.0 as usize);
            }
        }
        self.drop_replica_events(pool, leader, &members, &queued);
        self.push_first(EventKind::Report);
        Ok(())
    }

    /// SPOTLAB: detection delay (arch §8.9). The router noticed that the
    /// replica `worker` names, killed with
    /// [`Engine::kill_worker_deferred`], is dead: every request parked in
    /// its ranks' inboxes fails ([`FailureReason::WorkerKilled`]) and the
    /// replica leaves the pool as a killed one would (the next step is its
    /// `WorkerRemoved` report). Returns how many deliveries it received
    /// while dead.
    pub fn finish_removal(&mut self, pool: PoolId, worker: WorkerId) -> Result<u64, String> {
        let leader = self.lifecycle_slot(pool, worker)?;
        if self.topology.pools[pool].worker(leader).dead.is_none() {
            return Err(format!("finish_removal({worker}): the replica is not dead"));
        }
        let members = self.topology.pools[pool].members_of(leader).to_vec();
        let mut routed = 0;
        for &m in &members {
            let w = self.topology.pools[pool].worker_mut(m);
            let rank = w.id();
            let inbox = w.dead.take().unwrap_or_default();
            routed += inbox.routed;
            for req in inbox.requests {
                self.fail(req, pool, Some(rank), FailureReason::WorkerKilled);
            }
        }
        let (replica, preemptions) = self.remove_worker(pool, leader, &[]);
        self.push_first(EventKind::WorkerKilled {
            pool,
            worker: replica,
            preemptions,
        });
        Ok(routed)
    }

    /// SPOTLAB: detection delay (arch §8.9). Requests parked on dead,
    /// not yet removed replicas.
    pub fn dead_parked(&self) -> usize {
        self.topology
            .pools
            .iter()
            .flat_map(|p| p.live())
            .filter_map(|w| w.dead.as_ref())
            .map(|d| d.requests.len())
            .sum()
    }

    /// SPOTLAB: detection delay (arch §8.9). Whether `worker` is a rank of a
    /// dead, not yet removed replica.
    pub fn worker_dead(&self, worker: WorkerId) -> bool {
        self.topology
            .slot_of
            .get(&worker)
            .is_some_and(|&(p, s)| self.topology.pools[p].worker(s).dead.is_some())
    }

    /// Fail everything the replica led by `(pool, leader)` holds, as a crash
    /// would (the body of [`Engine::kill_worker`]): passes ended by now
    /// commit, the running one rolls back, its requests and its hand-offs
    /// in either direction fail, its migrations end. Returns the hand-offs
    /// still queued on its prefill passes, whose start events must go.
    fn fail_replica_work(&mut self, pool: PoolId, leader: usize) -> Vec<String> {
        let now = self.current_time;
        // SPOTLAB: patch 11. Passes ended by now committed; the one still
        // running never does.
        self.settle_passes(pool, leader, true);
        let members = self.topology.pools[pool].members_of(leader).to_vec();
        let ranks: Vec<WorkerId> = members
            .iter()
            .map(|&m| self.topology.pools[pool].worker(m).id())
            .collect();
        // SPOTLAB: patch 8. Migrations touching its ranks first.
        self.migrations_on_kill(pool, &ranks);
        for (&m, &rank) in members.iter().zip(&ranks) {
            // First tokens of an iteration that ended by now were produced.
            self.report_first_tokens(pool, m);
            let scheduler = &mut self.topology.pools[pool].worker_mut(m).scheduler;
            scheduler.abandon_transfers();
            let held = scheduler.take_all_requests();
            for mut req in held {
                // A request whose last pass ended by now finished (or was
                // refused) before the kill, its completion merely not yet
                // collected: it completes. The rest fail.
                let finished = req.is_finished() && req.last_pass.is_none_or(|(end, _)| end <= now);
                // SPOTLAB: patch 10. One being cancelled is gone either way
                // (patch 8: one being evicted fails, as evicted).
                if !self.mig.evicting.contains_key(&req.request_id)
                    && self.cancelling.remove(&req.request_id).is_some()
                {
                    self.cancelled.push(req.request_id);
                    continue;
                }
                if req.rejected || finished {
                    // SPOTLAB: patch 8.
                    if self.mig.evicting.remove(&req.request_id).is_some() {
                        self.cancelling.remove(&req.request_id);
                    }
                    req.last_pass = None;
                    self.topology.pools[pool].router.on_request_complete(
                        &req.request_id,
                        rank,
                        now,
                    );
                    let timing = self.finalise(req, now);
                    self.completed.push(timing);
                } else {
                    self.fail(req, pool, Some(rank), FailureReason::WorkerKilled);
                }
            }
        }
        // Hand-offs bound for its ranks: their prefill workers let the KV
        // go.
        if self.topology.decode_pool() == Some(pool) {
            let mut bound: Vec<(String, WorkerId)> = self
                .parked
                .iter()
                .filter_map(|(id, (_, s))| {
                    let i = members.iter().position(|m| m == s)?;
                    Some((id.clone(), ranks[i]))
                })
                .collect();
            bound.sort();
            for (id, rank) in bound {
                let (mut req, _) = self.parked.remove(&id).expect("parked");
                self.abandon_handoff(&id, HandoffEnd::DestinationKilled);
                if let Some(source) = self.handoff_source.remove(&id) {
                    if let Some((sp, si)) = self.locate_worker(source) {
                        self.release_handoff_source(sp, si, &mut req);
                    }
                }
                self.fail(req, pool, Some(rank), FailureReason::WorkerKilled);
            }
        }
        let from_ranks = |g: usize| ranks.contains(&WorkerId(g as u32));
        // Hand-offs queued on its prefill passes: those passes never end.
        let mut queued: Vec<(String, usize)> = self
            .handoff_source
            .iter()
            .filter(|&(id, &g)| from_ranks(g) && self.queued_handoffs.contains_key(id))
            .map(|(id, &g)| (id.clone(), g))
            .collect();
        queued.sort();
        for (id, g) in &queued {
            let req = self.queued_handoffs.remove(id).expect("queued");
            self.handoff_source.remove(id);
            self.fail(
                req,
                pool,
                Some(WorkerId(*g as u32)),
                FailureReason::WorkerKilled,
            );
        }
        // Hand-offs leaving its ranks: the KV they carry is gone.
        let mut leaving: Vec<(String, usize)> = self
            .handoff_source
            .iter()
            .filter(|&(id, &g)| from_ranks(g) && self.parked.contains_key(id))
            .map(|(id, &g)| (id.clone(), g))
            .collect();
        leaving.sort();
        for (id, g) in leaving {
            let (req, decode_slot) = self.parked.remove(&id).expect("parked");
            self.handoff_source.remove(&id);
            self.abandon_handoff(&id, HandoffEnd::SourceKilled);
            self.release_handoff_pin(&id, decode_slot);
            if let Some(decode) = self.topology.decode_pool() {
                let d = &mut self.topology.pools[decode];
                if let Some(target) = d.slots[decode_slot].as_ref().map(Worker::id) {
                    d.router.on_request_complete(&id, target, now);
                }
            }
            self.fail(
                req,
                pool,
                Some(WorkerId(g as u32)),
                FailureReason::WorkerKilled,
            );
        }
        queued.into_iter().map(|(id, _)| id).collect()
    }

    /// The slot of the first rank of the replica `worker` names, which must
    /// be live in `pool`.
    fn lifecycle_slot(&self, pool: PoolId, worker: WorkerId) -> Result<usize, String> {
        let &(p, slot) = self
            .topology
            .slot_of
            .get(&worker)
            .ok_or_else(|| format!("no worker {worker} in the topology"))?;
        if p != pool {
            return Err(format!("worker {worker} is in pool {p}, not pool {pool}"));
        }
        Ok(self.topology.pools[pool].leader_of(slot))
    }

    /// A started replica's ready time: it joins routing.
    fn join_worker(&mut self, pool: PoolId, leader: usize) -> Option<WorkerEvent> {
        let now = self.current_time;
        let p = &mut self.topology.pools[pool];
        if !p.is_live(leader) || p.worker(leader).state != WorkerState::Starting {
            return None;
        }
        let members = p.members_of(leader).to_vec();
        for &m in &members {
            let w = p.worker_mut(m);
            w.state = WorkerState::Active;
            w.joined = true;
        }
        let id = p.worker(leader).id();
        p.refresh_routing();
        p.router.on_worker_added(id, members.len() as u32, now);
        Some(WorkerEvent::Joined { pool, worker: id })
    }

    /// Whether the replica led by `(pool, leader)` holds nothing: no
    /// request on any rank, and no hand-off in flight to or from one.
    fn holds_nothing(&self, pool: PoolId, leader: usize) -> bool {
        let p = &self.topology.pools[pool];
        let decode = self.topology.decode_pool() == Some(pool);
        p.members_of(leader).iter().all(|&m| {
            let w = p.worker(m);
            let gid = w.global_id;
            w.scheduler.is_drained()
                // SPOTLAB: PP. No submitted batch in flight.
                && w.pp.as_ref().is_none_or(|p| p.in_flight() == 0)
                // SPOTLAB: patch 8. Its KV is still being copied out.
                && !self.mig.frozen_from(w.id())
                && !(decode && self.parked.values().any(|&(_, s)| s == m))
                && !self.handoff_source.values().any(|&g| g == gid)
        })
    }

    /// Schedule the removal of every draining replica left with nothing.
    fn check_draining(&mut self) {
        let now = self.current_time;
        for i in 0..self.draining.len() {
            let (pool, slot) = self.draining[i];
            if !self.topology.pools[pool].worker(slot).retiring && self.holds_nothing(pool, slot) {
                self.topology.pools[pool].worker_mut(slot).retiring = true;
                self.push(now, EventKind::WorkerRetire { pool, worker: slot });
            }
        }
    }

    /// A draining replica's retirement is due: remove it if it still holds
    /// nothing.
    fn retire_drained_worker(&mut self, pool: PoolId, leader: usize) -> Option<WorkerEvent> {
        if !self.topology.pools[pool].is_live(leader) {
            return None;
        }
        if !self.holds_nothing(pool, leader) {
            self.topology.pools[pool].worker_mut(leader).retiring = false;
            return None;
        }
        let (worker, preemptions) = self.remove_worker(pool, leader, &[]);
        Some(WorkerEvent::Removed {
            pool,
            worker,
            killed: false,
            preemptions,
        })
    }

    /// Take the replica led by `(pool, leader)` out of the topology: its
    /// ranks' state is dropped, their HBM leaves the memory graph's tree,
    /// and the router hears the replica left (if it had heard it joined).
    /// Its pending events go too — and the hand-off starts of `handoffs` —
    /// so the clock never runs on for a replica that is gone. Its cancelled
    /// transfers may have moved the next drain, so the drain event is
    /// re-armed by the step's flow pump. Returns the replica's id and
    /// (SPOTLAB: patch 17) its final preemption count.
    fn remove_worker(
        &mut self,
        pool: PoolId,
        leader: usize,
        handoffs: &[String],
    ) -> (WorkerId, u64) {
        let now = self.current_time;
        let p = &mut self.topology.pools[pool];
        let members = p.members_of(leader).to_vec();
        // Every rank lets go of its sources before any rank's HBM leaves.
        let mut removed = Vec::with_capacity(members.len());
        for &m in &members {
            let mut w = p.slots[m].take().expect("a live worker");
            w.scheduler.abandon_transfers();
            removed.push(w);
        }
        let id = removed[0].id();
        // SPOTLAB: patch 17. Read before the ranks are dropped.
        let preemptions: u64 = removed.iter().map(|w| w.scheduler.num_preemptions()).sum();
        p.refresh_routing();
        if removed[0].joined {
            p.router.on_worker_removed(id, now);
        }
        let ids: Vec<WorkerId> = removed.iter().map(Worker::id).collect();
        drop(removed);
        {
            let mut g = self.topology.memory.lock().unwrap();
            for rank in &ids {
                g.retire_worker(rank.0 as usize);
            }
        }
        for rank in &ids {
            self.topology.slot_of.remove(rank);
        }
        for &m in &members {
            self.worker_busy[pool][m] = false;
            self.prefetch_armed[pool][m] = None;
        }
        self.draining.retain(|&d| d != (pool, leader));
        self.drop_replica_events(pool, leader, &members, handoffs);
        (id, preemptions)
    }

    /// Drop the pending events of the replica led by `(pool, leader)` with
    /// ranks `members`, and the hand-off starts of `handoffs`, so the clock
    /// never runs on for it. Its cancelled transfers may have moved the next
    /// drain, so the drain event is re-armed by the step's flow pump.
    fn drop_replica_events(
        &mut self,
        pool: PoolId,
        leader: usize,
        members: &[usize],
        handoffs: &[String],
    ) {
        // SPOTLAB: patch 11. Settled by a kill; a drained replica has none.
        self.pending_passes
            .retain(|p| p.pool != pool || p.leader != leader);
        self.events.retain(|e| match &e.kind {
            EventKind::WorkerReady { pool: p, worker: w }
            | EventKind::PpBatchStart { pool: p, worker: w }
            | EventKind::PrefetchDue { pool: p, worker: w }
            | EventKind::WorkerJoin { pool: p, worker: w }
            | EventKind::WorkerRetire { pool: p, worker: w }
            | EventKind::PpHopStart { pool: p, worker: w, .. }
            | EventKind::PpComputeStart { pool: p, worker: w, .. }
            | EventKind::PpStageDone { pool: p, worker: w, .. }
            | EventKind::PpHopDone { pool: p, worker: w, .. } => *p != pool || !members.contains(w),
            EventKind::HandoffStart(id) => !handoffs.contains(id),
            EventKind::FlowDrain { .. } => false,
            _ => true,
        });
        self.pp_batch_starts.retain(|s| !s.on(pool, leader));
        self.flow_due = None;
    }

    fn push(&mut self, time: f64, kind: EventKind) {
        self.seq_counter += 1;
        self.events.push(TimedEvent {
            time,
            first: false,
            seq: self.seq_counter,
            kind,
        });
    }

    /// Push `kind` to be the next event processed.
    fn push_first(&mut self, kind: EventKind) {
        self.seq_counter += 1;
        self.events.push(TimedEvent {
            time: self.current_time,
            first: true,
            seq: self.seq_counter,
            kind,
        });
    }

    /// Time-weighted mean batch size per pool, across the wall-clock the
    /// engine has run so far. `None` for pools that never ran an iteration.
    pub fn pool_batch_means(&self) -> Vec<Option<f64>> {
        self.pool_batch_acc
            .iter()
            .map(|&(num, den)| if den > 0.0 { Some(num / den) } else { None })
            .collect()
    }

    /// Sum of `running` across all pools (for progress reporting). This
    /// counts requests currently held by any worker, including those mid-iter.
    pub fn aggregate_running(&self) -> usize {
        self.topology
            .pools
            .iter()
            .flat_map(|p| p.live())
            .map(|w| w.scheduler.num_running())
            .sum::<usize>()
            + self.parked.len()
    }

    /// One line per worker holding work, for a stall report: what is
    /// waiting, parked, and free.
    pub fn describe_stuck_workers(&self) -> String {
        let mut out = String::new();
        for (p, pool) in self.topology.pools.iter().enumerate() {
            for (i, w) in pool.slots.iter().enumerate() {
                let Some(w) = w else { continue };
                let s = &w.scheduler;
                if s.num_running() == 0 && s.num_waiting() == 0 {
                    continue;
                }
                let mgr = s.kv_cache_manager();
                let parked = s.pending_transfers();
                let first_parked = parked.first().map(|r| {
                    format!(
                        "{}(cached {}, ready_at {:?}, blocks {})",
                        r.request_id,
                        r.num_cached_tokens,
                        r.ready_at,
                        r.kv_blocks.len()
                    )
                });
                let first_waiting = s.waiting().front().map(|r| {
                    let l = mgr.peek_prefix_cache(r);
                    format!(
                        "{}(prompt {}, computed {}, blocks {}, needs {} blocks; lookup: cached {}, hbm {}, in_flight {}, promote {:?}, needs_staging {}, abandoned {}, ready_at {:?})",
                        r.request_id,
                        r.num_prompt_tokens,
                        r.num_computed_tokens,
                        r.kv_blocks.len(),
                        mgr.blocks_for_context(r.planned_positions()),
                        l.total_cached_tokens,
                        l.hbm_tokens,
                        l.in_flight_tokens,
                        l.promote_tokens_per_tier,
                        mgr.needs_staging(&l),
                        r.storage_prefetch_abandoned,
                        r.ready_at,
                    )
                });
                let staging = s.pending_storage();
                let first_staging = staging.first().map(|r| {
                    format!(
                        "{}(cached {}, ready_at {:?}, abandoned {}, lookups {:?})",
                        r.request_id,
                        r.num_cached_tokens,
                        r.ready_at,
                        r.storage_prefetch_abandoned,
                        r.lookup.as_ref().map(|l| l.lookups)
                    )
                });
                let (held, refs, free) = mgr.ref_summary();
                let by_queue = s.held_blocks_by_queue();
                out.push_str(&format!(
                    "\n  staging {}: [0] {:?}",
                    staging.len(),
                    first_staging
                ));
                out.push_str(&format!(
                    "\n  refs: {held} blocks referenced ({refs} refs), {free} free; held by (running, waiting, parked, prefetches) = {by_queue:?}"
                ));
                out.push_str(&format!(
                    "\n  pool {p} worker {i} (gid {}): running {}, waiting {}, parked {}, free {}/{} blocks, busy {}; parked[0] {:?}; waiting[0] {:?}",
                    w.global_id,
                    s.num_running(),
                    s.num_waiting(),
                    parked.len(),
                    mgr.num_free_blocks(),
                    mgr.total_blocks(),
                    self.worker_busy[p][pool.leader_of(i)],
                    first_parked,
                    first_waiting
                ));
            }
        }
        out
    }

    /// SPOTLAB: patch 17. One gauge per live replica (starting, active or
    /// draining), by pool, then in the order the replicas were added (as
    /// [`Self::pool_members`]): its load as of the last step, summed over
    /// its DP ranks. Read-only: no event, RNG or lazy state moves.
    pub fn worker_gauges(&self) -> Vec<WorkerGauge> {
        let mut out = Vec::new();
        for (pool, p) in self.topology.pools.iter().enumerate() {
            for group in p.groups.iter().filter(|g| p.is_live(g[0])) {
                let mut g = WorkerGauge {
                    leader: p.worker(group[0]).id(),
                    pool,
                    running: 0,
                    waiting: 0,
                    inbound: 0,
                    kv_used_blocks: 0,
                    kv_total_blocks: 0,
                    preemptions: 0,
                };
                for &m in group {
                    let s = &p.worker(m).scheduler;
                    let kv = s.kv_cache_manager();
                    let total = kv.total_blocks() as u64;
                    g.running += s.num_running() as u32;
                    g.waiting += s.num_waiting() as u32;
                    g.inbound += s.num_inbound() as u32;
                    g.kv_used_blocks += total.saturating_sub(kv.num_free_blocks() as u64);
                    g.kv_total_blocks += total;
                    g.preemptions += s.num_preemptions();
                }
                out.push(g);
            }
        }
        out
    }

    /// SPOTLAB: patch 17. [`Self::flow_class_stats`] as a drain of the
    /// flows to `t` would leave it, indexed by [`FlowClass::idx`], without
    /// advancing or draining them ([`crate::kv_cache::Flows::class_stats_at`]).
    /// Valid for `t` from the last step up to the next event.
    pub fn flow_class_stats_at(&self, t: f64) -> [ClassStats; FlowClass::COUNT] {
        self.topology.memory.lock().unwrap().flows().class_stats_at(t)
    }

    /// Total preemptions across all pools.
    pub fn aggregate_preemptions(&self) -> u64 {
        self.topology
            .pools
            .iter()
            .flat_map(|p| p.live())
            .map(|w| w.scheduler.num_preemptions())
            .sum()
    }

    /// Retune the per-worker concurrency cap across every pool: the
    /// serve-mode scale up/down. Admission reads the cap live, so this
    /// takes effect from each worker's next iteration and never evicts an
    /// already-running request (see [`Scheduler::set_max_num_seqs`]).
    pub fn set_max_num_seqs(&mut self, max_num_seqs: u32) {
        for pool in &mut self.topology.pools {
            pool.spec.scheduler.max_num_seqs = max_num_seqs;
            for worker in pool.live_mut() {
                worker.scheduler.set_max_num_seqs(max_num_seqs);
            }
        }
    }

    /// The concurrency cap of the first worker. Every worker in a topology
    /// is built from the same `SchedulerConfig`, and `set_max_num_seqs`
    /// writes all of them, so this is the topology-wide value.
    pub fn max_num_seqs(&self) -> u32 {
        self.topology
            .pools
            .iter()
            .flat_map(|p| p.live())
            .map(|w| w.scheduler.max_num_seqs())
            .next()
            .unwrap_or(0)
    }

    /// Sum of `waiting` across all pools.
    pub fn aggregate_waiting(&self) -> usize {
        self.topology
            .pools
            .iter()
            .flat_map(|p| p.live())
            .map(|w| w.scheduler.num_waiting())
            .sum()
    }

    /// Number of running requests currently in the prefill phase, summed
    /// across every worker. Used by drivers that report prefill/decode
    /// breakdown in their progress streams.
    pub fn aggregate_prefilling(&self) -> usize {
        self.topology
            .pools
            .iter()
            .flat_map(|p| p.live())
            .map(|w| {
                w.scheduler
                    .running()
                    .iter()
                    .filter(|r| r.is_prefill())
                    .count()
            })
            .sum()
    }

    /// Per-second speculative draft-depth series; empty when speculation is
    /// off.
    pub fn spec_depth_series(&self) -> Vec<DepthSample> {
        // SPOTLAB: patch 16 (spec). Planners are per pool; only decode-
        // capable pools decide drafts, so the series are concatenated.
        let mut out: Vec<DepthSample> = self
            .spec
            .iter()
            .flatten()
            .flat_map(|s| s.depth_series())
            .collect();
        out.sort_by_key(|d| d.second);
        out
    }

    /// Routing statistics for the pool arrivals enter (the prefill pool on
    /// a disaggregated topology).
    pub fn router_stats(&self) -> &RouterStats {
        &self.topology.pools[self.topology.entry_pool()].router_stats
    }

    /// Routing statistics per pool, in pool order (prefill then decode on a
    /// disaggregated topology).
    pub fn pool_router_stats(&self) -> Vec<&RouterStats> {
        self.topology
            .pools
            .iter()
            .map(|p| &p.router_stats)
            .collect()
    }

    /// Routing statistics for the decode pool of a disaggregated topology.
    pub fn decode_router_stats(&self) -> Option<&RouterStats> {
        match self.topology.roles {
            Roles::Disagg { decode, .. } => Some(&self.topology.pools[decode].router_stats),
            Roles::Aggregated { .. } => None,
        }
    }

    /// Hand-off transfer totals (zero on an aggregated topology).
    pub fn handoff_stats(&self) -> HandoffStats {
        self.handoff_stats
    }

    pub fn handoffs_in_flight(&self) -> usize {
        self.parked.len()
    }

    /// Joint reusable-prefix residency totals and per-decode-worker detail.
    pub fn reusable_kv_stats(
        &self,
    ) -> Option<(
        ReusableKvStats,
        Vec<RankReusableKvStats>,
        SessionPrefillWorkStats,
    )> {
        let decode = match self.topology.roles {
            Roles::Disagg { decode, .. } => decode,
            Roles::Aggregated { .. } => return None,
        };
        // Totals cover every decode worker the run had; the detail, the
        // ones still in the pool.
        let mut total = ReusableKvStats::default();
        for stats in &self.reusable_kv_by_decode_worker {
            total += *stats;
        }
        let ranks = self.topology.pools[decode]
            .slots
            .iter()
            .zip(&self.reusable_kv_by_decode_worker)
            .filter_map(|(worker, stats)| {
                worker.as_ref().map(|worker| RankReusableKvStats {
                    worker: worker.global_id as u32,
                    rank: worker.rank as u32,
                    stats: *stats,
                })
            })
            .collect();
        Some((total, ranks, self.session_prefill_work))
    }

    /// HBM state and eviction accounting by topology pool and worker.
    pub fn hbm_pool_stats(&self) -> Vec<HbmPoolStats> {
        self.topology
            .pools
            .iter()
            .enumerate()
            .map(|(pool_id, pool)| {
                let role = match self.topology.role_for_pool(pool_id) {
                    PoolRole::Aggregated => "aggregated",
                    PoolRole::DisaggPrefill => "prefill",
                    PoolRole::DisaggDecode => "decode",
                }
                .to_string();
                let workers = pool
                    .live()
                    .map(|worker| {
                        let manager = worker.scheduler.kv_cache_manager();
                        HbmWorkerStats {
                            worker: worker.global_id as u32,
                            rank: worker.rank as u32,
                            running: worker.scheduler.num_running() as u64,
                            waiting: worker.scheduler.num_waiting() as u64,
                            capacity_bytes: manager.capacity_bytes(),
                            resident_prefix_bytes: manager.resident_prefix_bytes(),
                            active_or_reserved_bytes: manager.active_or_reserved_bytes(),
                            eviction_events: manager.hbm_eviction_events(),
                            evicted_bytes: manager.hbm_evicted_bytes(),
                        }
                    })
                    .collect();
                HbmPoolStats { role, workers }
            })
            .collect()
    }

    /// The memory graph's stores and links over the run so far, `None`
    /// when no worker has tiers.
    pub fn memory_metrics(&self) -> Option<crate::metrics::MemoryMetrics> {
        let g = self.topology.memory.lock().unwrap();
        let tiered = (0..g.num_workers()).any(|w| g.num_tiers(w) > 0);
        if !tiered {
            return None;
        }
        let elapsed = self.current_time.max(f64::MIN_POSITIVE);
        let stores = g
            .store_totals()
            .into_iter()
            .map(|(name, t)| crate::metrics::StoreMetrics {
                name,
                instances: t.instances,
                capacity_blocks: t.capacity_blocks,
                held_blocks: t.held_blocks,
                bytes_written: t.bytes_written,
                bytes_read: t.bytes_read,
                dead_bytes: t.dead_bytes,
                evictions: t.evictions,
                expired: t.expired,
            })
            .collect();
        let links = g
            .edge_totals()
            .into_iter()
            .map(|(name, t)| crate::metrics::EdgeMetrics {
                name,
                instances: t.instances,
                capacity: t.capacity,
                bytes_moved: t.bytes_moved,
                utilisation: if t.capacity > 0.0 && t.instances > 0 {
                    // `instances` counts both directions of each link.
                    t.bytes_moved / (t.instances as f64 * t.capacity * elapsed)
                } else {
                    0.0
                },
            })
            .collect();
        let write_policy = g.write_policy(0).name().to_string();
        let eviction_policy = g
            .stores()
            .first()
            .map(|s| s.eviction.name().to_string())
            .unwrap_or_default();
        Some(crate::metrics::MemoryMetrics {
            write_policy,
            eviction_policy,
            stores,
            links,
            bytes_written: g.flows().bytes_submitted_write,
            bytes_promoted: g.flows().bytes_submitted_worker,
            write_race_waits: g.write_race_waits,
            peak_transfers_in_flight: g.flows().peak_in_flight() as u64,
            peer_hbm_bytes_promoted: g.peer_hbm_bytes_promoted,
            pin_stalls: g.pin_stalls(),
            partial_landings: g.partial_landings,
        })
    }

    /// Prefix-cache lookup statistics summed over every worker's KV manager.
    pub fn aggregate_prefix_cache(&self) -> PrefixCacheStats {
        let mut total = PrefixCacheStats::default();
        for pool in &self.topology.pools {
            for worker in pool.live() {
                total += worker.scheduler.kv_cache_manager().prefix_cache_stats();
            }
        }
        total
    }

    /// Aggregate KV cache utilisation across pools, weighted by capacity.
    /// Returns 0.0 if no KV cache is configured anywhere.
    /// KV bytes written into HBM so far, summed over workers: every fresh
    /// block allocation, whether for computed or promoted content. Monotone;
    /// the difference between two readings is the distinct content that
    /// entered the caches in between (a reuse distance, in bytes).
    pub fn kv_bytes_written(&self) -> u64 {
        self.topology
            .pools
            .iter()
            .flat_map(|p| p.live())
            .map(|w| w.scheduler.kv_cache_manager().bytes_written())
            .sum()
    }

    /// `kv_bytes_written` plus the bytes of free (evictable) blocks that
    /// prefix hits pulled back into use, summed over workers. Fresh writes
    /// alone undercount the LRU stack distance: a hit moves its content to
    /// the recently-used end too. The two readings bracket it.
    pub fn kv_bytes_touched(&self) -> u64 {
        self.topology
            .pools
            .iter()
            .flat_map(|p| p.live())
            .map(|w| w.scheduler.kv_cache_manager().bytes_touched())
            .sum()
    }

    pub fn kv_cache_util(&self) -> f64 {
        let mut used = 0.0_f64;
        let mut total = 0.0_f64;
        for pool in &self.topology.pools {
            // SPOTLAB: arch §8.9. A dead replica's HBM is retired.
            for worker in pool.live().filter(|w| w.dead.is_none()) {
                let mgr = worker.scheduler.kv_cache_manager();
                let u = mgr.utilization();
                let cap = mgr.total_blocks() as f64;
                used += u * cap;
                total += cap;
            }
        }
        if total > 0.0 {
            used / total
        } else {
            0.0
        }
    }

    /// Whether there are no queued events, pending PP starts, requests,
    /// parked handoffs, migrations or requests parked on dead replicas.
    pub fn is_idle(&self) -> bool {
        self.events.is_empty()
            && self.dead_parked() == 0
            && !self.pp_batch_pending()
            && self.parked.is_empty()
            && self.mig.is_empty()
            && self.aggregate_running() == 0
            && self.aggregate_waiting() == 0
    }

    /// Process the next event, releasing a PP start if the queued events at
    /// the current time have settled. Returns any completed requests.
    pub fn step(&mut self) -> Result<StepOutcome, String> {
        if self.pp_batch_pending()
            && self.next_queued_event_time().is_none_or(|at| at > self.current_time)
        {
            self.release_pp_batch();
        }
        let ev = self.events.pop().ok_or_else(|| {
            format!(
                "step called with empty event queue (running={}, waiting={}, parked={}, t={})",
                self.aggregate_running(),
                self.aggregate_waiting(),
                self.parked.len(),
                self.current_time
            )
        })?;
        if ev.time + 1e-9 < self.current_time {
            return Err(format!(
                "event at t={} earlier than clock t={}",
                ev.time, self.current_time
            ));
        }
        self.current_time = ev.time;

        let now = self.current_time;
        let mut outcome = match ev.kind {
            EventKind::Arrival(mut req) => {
                if let Some(step) = &mut req.session {
                    if let Some(at_parent) = step.parent_bytes_written {
                        step.reuse_distance_bytes =
                            Some(self.kv_bytes_written().saturating_sub(at_parent));
                    }
                    if let Some(at_parent) = step.parent_bytes_touched {
                        step.reuse_touched_bytes =
                            Some(self.kv_bytes_touched().saturating_sub(at_parent));
                    }
                }
                self.handle_arrival(*req)?;
                StepOutcome::new(now, StepKind::Arrival)
            }
            EventKind::WorkerReady { pool, worker } | EventKind::PpBatchStart { pool, worker } => {
                let start = matches!(ev.kind, EventKind::PpBatchStart { .. });
                let (iteration, completions) = self.handle_worker_ready(pool, worker, start);
                StepOutcome {
                    iteration,
                    completions,
                    ..StepOutcome::new(now, StepKind::Iteration)
                }
            }
            EventKind::PpHopStart { pool, worker, seq, boundary } => {
                self.pp_start_hop(pool, worker, seq, boundary)?;
                StepOutcome::new(now, StepKind::Iteration)
            }
            EventKind::PpHopDone { pool, worker, seq, boundary } => {
                self.pp_hop_done(pool, worker, seq, boundary);
                StepOutcome::new(now, StepKind::Iteration)
            }
            EventKind::PpComputeStart { pool, worker, seq, stage } => {
                self.pp_start_compute(pool, worker, seq, stage);
                StepOutcome::new(now, StepKind::Iteration)
            }
            EventKind::PpStageDone { pool, worker, seq, stage } => {
                let (iteration, completions) = self.pp_stage_done(pool, worker, seq, stage);
                StepOutcome {
                    iteration,
                    completions,
                    ..StepOutcome::new(now, StepKind::Iteration)
                }
            }
            EventKind::FlowDrain { generation } => {
                if generation == self.flow_generation {
                    self.flow_due = None;
                }
                StepOutcome::new(now, StepKind::LinkComplete)
            }
            EventKind::PrefetchDue { pool, worker } => {
                self.prefetch_armed[pool][worker] = None;
                if self.topology.pools[pool].is_live(worker) {
                    self.maybe_wake_worker(pool, worker, now);
                }
                StepOutcome::new(now, StepKind::PrefetchDue)
            }
            EventKind::HandoffStart(id) => {
                let mut req = self
                    .queued_handoffs
                    .remove(&id)
                    .ok_or_else(|| format!("hand-off of {id} was never queued"))?;
                // SPOTLAB: patch 10. A cancelled request's prefill pass is
                // over: its source lets the KV go instead of sending it.
                if self.cancelling.remove(&id).is_some() {
                    self.handoff_carry.remove(&id);
                    let source = self.handoff_source.remove(&id);
                    if let Some((sp, si)) = source.and_then(|g| self.locate_worker(g)) {
                        self.release_handoff_source(sp, si, &mut req);
                        self.flush_kv_events(sp, si);
                    }
                    self.cancelled.push(id);
                } else {
                    self.start_handoff(req)?;
                }
                StepOutcome::new(now, StepKind::HandoffStart)
            }
            EventKind::WorkerJoin { pool, worker } => StepOutcome {
                worker_event: self.join_worker(pool, worker),
                ..StepOutcome::new(now, StepKind::WorkerJoined)
            },
            EventKind::WorkerRetire { pool, worker } => StepOutcome {
                worker_event: self.retire_drained_worker(pool, worker),
                ..StepOutcome::new(now, StepKind::WorkerRemoved)
            },
            EventKind::Report => StepOutcome::new(now, StepKind::Report),
            EventKind::WorkerKilled {
                pool,
                worker,
                preemptions,
            } => StepOutcome {
                worker_event: Some(WorkerEvent::Removed {
                    pool,
                    worker,
                    killed: true,
                    preemptions,
                }),
                ..StepOutcome::new(now, StepKind::WorkerRemoved)
            },
        };
        // Whatever the event was, move the memory graph's transfers to now,
        // hand finished hand-offs to their decode workers, wake workers with
        // finished promotions, and re-arm the drain event.
        self.pump_flows()?;
        self.check_draining();
        outcome.failed = std::mem::take(&mut self.failed);
        outcome.completions.append(&mut self.completed);
        outcome.committed = std::mem::take(&mut self.committed);
        outcome.cancelled = std::mem::take(&mut self.cancelled);
        outcome.flow_completions = std::mem::take(&mut self.flow_completions);
        outcome.migrations = std::mem::take(&mut self.mig.events);
        outcome.handoffs = std::mem::take(&mut self.handoffs_ended);
        Ok(outcome)
    }

    /// Bring the memory graph to `now`; deliver completed hand-offs; wake
    /// workers whose promotions completed (their next `schedule()` collects
    /// them); (re)schedule the `FlowDrain` for the next completion.
    fn pump_flows(&mut self) -> Result<(), String> {
        let now = self.current_time;
        let (owners, next) = {
            let mut g = self.topology.memory.lock().unwrap();
            g.advance(now);
            (g.owners_with_completions(), g.next_completion_delay())
        };
        for owner in owners {
            match owner {
                Owner::Handoff => {
                    let done = self
                        .topology
                        .memory
                        .lock()
                        .unwrap()
                        .take_completed(Owner::Handoff);
                    if let Some(done) = done {
                        self.deliver_drained(done, now)?;
                    }
                }
                Owner::Worker(w) => match self.locate_worker(w) {
                    Some((pool, idx)) => self.maybe_wake_worker(pool, idx, now),
                    // A removed worker's transfers drain unobserved.
                    None => {
                        self.topology.memory.lock().unwrap().take_completed(owner);
                    }
                },
                // Writes land inside the graph's own `advance`.
                Owner::Write => {}
                // SPOTLAB: patch 4. The driver's flows: reported to it.
                Owner::External => {
                    let done = self
                        .topology
                        .memory
                        .lock()
                        .unwrap()
                        .take_completed(Owner::External);
                    if let Some(done) = done {
                        let mut done: Vec<String> = done.into_iter().collect();
                        done.sort();
                        self.flow_completions.extend(done);
                    }
                }
                // SPOTLAB: patch 8. Decode migrations' copies.
                Owner::Migration => {
                    let done = self
                        .topology
                        .memory
                        .lock()
                        .unwrap()
                        .take_completed(Owner::Migration);
                    if let Some(done) = done {
                        self.migration_flows_done(done.into_iter().collect());
                    }
                }
            }
        }
        // SPOTLAB: patch 8. A migration flow started or stopped since
        // `next` was read: read it again.
        let next = if std::mem::take(&mut self.mig.flows_changed) {
            let mut g = self.topology.memory.lock().unwrap();
            g.advance(now);
            g.next_completion_delay()
        } else {
            next
        };
        self.arm_flow_drain(next);
        Ok(())
    }

    /// (Re)schedule the `FlowDrain` for the next completion, `next` from
    /// now.
    fn arm_flow_drain(&mut self, next: Option<f64>) {
        let now = self.current_time;
        match next {
            Some(delay) => {
                let due = now + delay;
                if self.flow_due.is_none_or(|t| (t - due).abs() > 1e-12) {
                    self.flow_generation += 1;
                    self.flow_due = Some(due);
                    self.push(
                        due,
                        EventKind::FlowDrain {
                            generation: self.flow_generation,
                        },
                    );
                }
            }
            None => {
                if self.flow_due.is_some() {
                    self.flow_generation += 1;
                    self.flow_due = None;
                }
            }
        }
    }

    /// SPOTLAB: patches 4 and 10. The in-flight transfer set changed
    /// between steps (a flow submitted or cancelled, a capacity changed):
    /// bring the graph to now and re-arm the drain event for the new next
    /// completion — at once if a transfer completed by now, so a step
    /// collects it.
    fn rearm_flows(&mut self) {
        let now = self.current_time;
        // Drop the stale drain event too, so `next_event_time` is the new
        // completion (only here: a step's own re-arm leaves stale events to
        // pop as no-ops rather than scan the heap).
        self.events
            .retain(|e| !matches!(e.kind, EventKind::FlowDrain { .. }));
        self.flow_due = None;
        let (pending, next) = {
            let mut g = self.topology.memory.lock().unwrap();
            g.advance(now);
            (
                !g.owners_with_completions().is_empty(),
                g.next_completion_delay(),
            )
        };
        if pending {
            self.flow_generation += 1;
            self.flow_due = Some(now);
            self.push(
                now,
                EventKind::FlowDrain {
                    generation: self.flow_generation,
                },
            );
        } else {
            self.arm_flow_drain(next);
        }
    }

    /// `(pool, slot)` of the live worker with memory-graph id `global`.
    fn locate_worker(&self, global: usize) -> Option<(PoolId, usize)> {
        self.topology.slot_of.get(&WorkerId(global as u32)).copied()
    }

    fn handle_arrival(&mut self, req: Request) -> Result<(), String> {
        let entry = self.topology.entry_pool();
        let now = self.current_time;
        match self.topology.pools[entry].pick(&req, now)? {
            Some(slot) => self.deliver_to_worker(entry, slot, req),
            None => self.fail(req, entry, None, FailureReason::NoWorker),
        }
        Ok(())
    }

    fn deliver_to_worker(&mut self, pool_id: PoolId, worker_idx: usize, req: Request) {
        // SPOTLAB: detection delay (arch §8.9). A dead rank keeps it, inert.
        let Some(mut req) = self.park_on_dead(pool_id, worker_idx, req) else {
            return;
        };
        // SPOTLAB: patch 16 (spec). A request delivered with its context
        // resident (a P/D decode arrival) is padded on its first
        // speculative schedule; it carries no drafts from elsewhere.
        if req.num_computed_tokens > 0 && self.spec[pool_id].is_some() {
            req.spec_pad = true;
            req.pending_draft_len = 0;
            req.pending_round_commits = None;
        }
        // SPOTLAB: PP package 4. A NIXL prefill call's one-token limit.
        self.pd_prefill_entry(pool_id, &mut req);
        let worker = self.topology.pools[pool_id].worker_mut(worker_idx);
        req.worker = Some(worker.global_id as u32);
        worker.scheduler.add_request_at(req, self.current_time);
        self.flush_kv_events(pool_id, worker_idx);
        self.maybe_wake_worker(pool_id, worker_idx, self.current_time);
    }

    /// SPOTLAB: detection delay (arch §8.9). If `(pool, slot)` is a dead
    /// rank, park `req` in its inbox; otherwise hand it back.
    fn park_on_dead(&mut self, pool: PoolId, slot: usize, mut req: Request) -> Option<Request> {
        let w = self.topology.pools[pool].worker_mut(slot);
        let gid = w.global_id as u32;
        let Some(dead) = w.dead.as_mut() else {
            return Some(req);
        };
        req.worker = Some(gid);
        dead.routed += 1;
        dead.requests.push(req);
        None
    }

    /// Hand `req` back unfinished in the next step's outcome.
    fn fail(
        &mut self,
        mut req: Request,
        pool: PoolId,
        worker: Option<WorkerId>,
        reason: FailureReason,
    ) {
        // SPOTLAB: patch 10. A request being cancelled is not handed back:
        // its cancellation completes.
        let carried = self.handoff_carry.remove(&req.request_id);
        // SPOTLAB: patch 8. An eviction fails the request as evicted; the
        // pass it was in when evicted never commits.
        let mut reason = reason;
        if let Some(at) = self.mig.evicting.remove(&req.request_id) {
            self.cancelling.remove(&req.request_id);
            req.lose_worker(at);
            reason = FailureReason::Evicted;
        } else if self.cancelling.remove(&req.request_id).is_some() {
            self.cancelled.push(req.request_id);
            return;
        }
        // SPOTLAB: patch 12. Tokens sampled on the prefill side whose
        // hand-off never completed never reached the client. A pass still
        // running is rolled back by `lose_worker` itself.
        let pass_over = req
            .last_pass
            .is_none_or(|(end, _)| end <= self.current_time);
        req.lose_worker(self.current_time);
        if let (Some(n), true) = (carried, pass_over) {
            req.num_output_tokens -= n.min(req.num_output_tokens);
        }
        // SPOTLAB: PP package 4. A NIXL prefill-side token never reached the client.
        Self::pd_forget_internal(&mut req);
        // SPOTLAB: patch 1. On a disaggregated topology the first token
        // travels with the KV (see `deliver_drained`): until a hand-off of
        // the request has completed, the client has received no token, even
        // though the prefill pass that produced one ended. So a request
        // failing before its first hand-off drained (prefill worker killed
        // with the hand-off queued or on the link, decoder killed while it
        // was bound for it, or no decoder taking work) hands back no output
        // and no first-token time; its resubmission regenerates the token.
        // Once a hand-off has drained, the delivered tokens survive as on an
        // aggregated topology.
        if matches!(self.topology.roles, Roles::Disagg { .. }) && req.handoff_done_time.is_none() {
            req.forget_undelivered_output();
        }
        self.failed.push(FailedRequest {
            request: req,
            pool,
            worker,
            reason,
            time: self.current_time,
        });
    }

    /// Tell the router of the first tokens `slot`'s last iteration
    /// produced, if that iteration has ended by now; forget them either
    /// way.
    fn report_first_tokens(&mut self, pool: PoolId, slot: usize) {
        let now = self.current_time;
        let WorkerPool { slots, router, .. } = &mut self.topology.pools[pool];
        let w = slots[slot].as_mut().expect("a live worker");
        let id = w.id();
        let ended = w.prefilled_at <= now;
        for request_id in w.prefilled.drain(..) {
            if ended {
                router.on_prefill_complete(&request_id, id, now);
            }
        }
    }

    /// Report `slot`'s recorded prefix-cache changes to its pool's router.
    fn flush_kv_events(&mut self, pool: PoolId, slot: usize) {
        let now = self.current_time;
        let WorkerPool { slots, router, .. } = &mut self.topology.pools[pool];
        let Some(worker) = slots[slot].as_mut() else {
            return;
        };
        let events = worker.scheduler.kv_cache_manager_mut().take_kv_events();
        let id = worker.id();
        for event in events {
            match event {
                KvEvent::Stored { parent, blocks } => router.on_kv_stored(id, parent, &blocks, now),
                KvEvent::Removed { sequence_hashes } => {
                    router.on_kv_removed(id, &sequence_hashes, now)
                }
            }
        }
    }

    /// Wake `worker`'s lockstep group (through its leader) at `when`,
    /// unless it is already busy or armed.
    fn maybe_wake_worker(&mut self, pool: PoolId, worker: usize, when: f64) {
        // SPOTLAB: detection delay (arch §8.9). A dead rank never runs.
        if self.topology.pools[pool].worker(worker).dead.is_some() {
            return;
        }
        // SPOTLAB: PP. A pipelined worker queues a formation intent.
        if self.topology.pools[pool].worker(worker).pp.is_some() {
            self.pp_wake(pool, worker);
            return;
        }
        let leader = self.topology.pools[pool].leader_of(worker);
        if !self.worker_busy[pool][leader] {
            self.worker_busy[pool][leader] = true;
            self.push(
                when,
                EventKind::WorkerReady {
                    pool,
                    worker: leader,
                },
            );
        }
    }

    // ---- Convergence façades (docs/design/convergence.md §2b) --------------------------------
    //
    // The final engine ↔ driver signatures for every pipeline width. Until the unified batch
    // pipe lands they delegate to the per-width code that exists today.

    /// Activate the [`WorkerState::Starting`] replica `worker` names now, at the driver's start
    /// fence (after the physical events and NIC updates at the current time have settled).
    pub fn activate_worker(&mut self, worker: WorkerId) -> Result<(), String> {
        let &(pool, slot) = self
            .topology
            .slot_of
            .get(&worker)
            .ok_or_else(|| format!("no worker {worker} in the topology"))?;
        let p = &self.topology.pools[pool];
        if p.spec.pp.is_some() {
            return self.activate_pp_worker(worker);
        }
        let leader = p.leader_of(slot);
        self.join_worker(pool, leader)
            .ok_or_else(|| format!("worker {worker} is not Starting"))?;
        Ok(())
    }

    /// Stop forming new batches on `worker`; batches in flight retire, then
    /// [`Self::worker_quiesced`] turns true. Routing and admission are the caller's to close.
    pub fn freeze_worker(&mut self, worker: WorkerId) -> Result<(), String> {
        self.freeze_pp_worker(worker)
    }

    /// A frozen worker with no batch in flight.
    pub fn worker_quiesced(&self, worker: WorkerId) -> bool {
        self.pp_quiesced(worker)
    }

    /// Tell the engine the earliest pending external event time, excluding its own pending
    /// starts (`None` = none pending). Stored only for now: the unified pipe reads it to decide
    /// whether a retiring `P = 1` batch may chain straight into the next formation.
    pub fn set_external_fence(&mut self, t_ext: Option<f64>) {
        self.external_fence = t_ext;
    }

    /// The fence last set by [`Self::set_external_fence`].
    pub fn external_fence(&self) -> Option<f64> {
        self.external_fence
    }

    /// Whether a start is held back until the events queued at the current time have settled.
    pub fn has_pending_starts(&self) -> bool {
        self.pp_batch_pending()
    }

    /// Whether any live worker has a submitted batch still in flight.
    pub fn has_batches_in_flight(&self) -> bool {
        self.pp_batches_in_flight()
    }

    /// Run one held start at the current time. `Ok(None)` when none is pending, else the
    /// outcome of running it (possibly empty).
    pub fn flush_next_start(&mut self) -> Result<Option<StepOutcome>, String> {
        if !self.has_pending_starts() {
            return Ok(None);
        }
        self.release_pp_batch();
        self.step().map(Some)
    }

    /// Perf-gate counters of the unified pipe. Zeros until it lands.
    pub fn pass_event_stats(&self) -> PassEventStats {
        PassEventStats::default()
    }

    /// SPOTLAB: PP. Whether any live pipelined worker has a submitted batch
    /// still in flight (e.g. a cancelled request's, A5): its stage events
    /// must run to retirement before the run may end.
    pub fn pp_batches_in_flight(&self) -> bool {
        self.topology
            .pools
            .iter()
            .any(|p| p.live().any(|w| w.pp.as_ref().is_some_and(|pp| pp.in_flight() > 0)))
    }

    pub fn pp_batch_pending(&self) -> bool {
        !self.pp_batch_starts.is_empty()
    }

    /// Release one fixed-timing PP batch evaluation after settling external
    /// events at the current time. Step again before releasing another one.
    pub fn release_pp_batch(&mut self) {
        match self.pp_batch_starts.pop_front() {
            Some(PpStart::Batch(pool, worker)) => {
                self.push(self.current_time, EventKind::PpBatchStart { pool, worker })
            }
            Some(PpStart::Hop { pool, worker, seq, boundary }) => self.push(
                self.current_time,
                EventKind::PpHopStart { pool, worker, seq, boundary },
            ),
            Some(PpStart::Compute { pool, worker, seq, stage }) => self.push(
                self.current_time,
                EventKind::PpComputeStart { pool, worker, seq, stage },
            ),
            None => {}
        }
    }

    fn handle_worker_ready(
        &mut self,
        pool: PoolId,
        worker: usize,
        start: bool,
    ) -> (Option<IterationInfo>, Vec<RequestTiming>) {
        // `WorkerReady` fires at the END of the worker's prior iteration (or
        // at t=0 when the worker first wakes). Mark idle and re-evaluate.
        self.worker_busy[pool][worker] = false;
        if !self.topology.pools[pool].is_live(worker) {
            return (None, Vec::new());
        }
        // SPOTLAB: PP. A pipelined worker forms batches on its own intents.
        if self.topology.pools[pool].worker(worker).pp.is_some() {
            if start {
                return (None, self.pp_submit(pool, worker));
            }
            self.pp_wake(pool, worker);
            return (None, Vec::new());
        }
        let now = self.current_time;
        let role = self.topology.role_for_pool(pool);
        let mut members = std::mem::take(&mut self.scratch.group);
        members.clear();
        members.extend_from_slice(self.topology.pools[pool].members_of(worker));
        // The group is at its boundary now: a wake of this leader from the
        // boundary work below (a migration abort advancing the source queue)
        // is this very evaluation. Absorb it, or a second `WorkerReady`
        // chain would run overlapping passes on one group.
        self.worker_busy[pool][worker] = true;
        // SPOTLAB: patch 10. A pass boundary: cancelled requests leave.
        if !self.cancelling.is_empty() {
            self.remove_cancelled(pool, &members);
        }
        // SPOTLAB: patch 8. Then migration freezes, before the schedule.
        if !self.mig.is_empty() {
            self.migration_boundary(pool, &members);
        }
        self.worker_busy[pool][worker] = false;

        if self.topology.pools[pool].spec.pp.is_some() && !start {
            // Commit the prior pass and publish its completions. Leave
            // retained and waiting requests with the scheduler until the
            // driver settles member losses, notices and cancellations.
            let mut completed = Vec::new();
            for &m in &members {
                let w = self.topology.pools[pool].worker_mut(m);
                w.scheduler.reap_finished(now, &mut completed);
                self.report_first_tokens(pool, m);
                self.flush_kv_events(pool, m);
            }
            self.settle_passes(pool, worker, false);
            let timings = self.finish_worker_requests(pool, role, now, completed);
            self.scratch.group = members;
            self.worker_busy[pool][worker] = true;
            self.pp_batch_starts.push_back(PpStart::Batch(pool, worker));
            return (None, timings);
        }

        // Under an overlap scheduler the previous iteration's first tokens
        // wait for this iteration (below); the rest are out now.
        let any_overlapped = members.iter().any(|&m| {
            !self.topology.pools[pool]
                .worker(m)
                .overlap_first_tokens
                .is_empty()
        });
        let overlapped: Vec<(usize, Vec<String>)> = if any_overlapped {
            members
                .iter()
                .map(|&m| {
                    let w = self.topology.pools[pool].worker_mut(m);
                    let ids = std::mem::take(&mut w.overlap_first_tokens);
                    w.prefilled.retain(|id| !ids.contains(id));
                    (m, ids)
                })
                .collect()
        } else {
            Vec::new()
        };
        // First tokens the previous iteration produced: it ends now.
        for &m in &members {
            self.report_first_tokens(pool, m);
        }

        // SPOTLAB: patch 8. Preemptions while holding an inbound shell.
        let shell_preemptions = (!self.mig.is_empty()
            && self.mig.shells_on(pool, &members))
        .then(|| self.group_preemptions(pool, &members));
        let outcome = self.run_iteration(pool, worker, role, now);
        if let Some(before) = shell_preemptions {
            self.mig.dst_preemptions += self.group_preemptions(pool, &members) - before;
        }
        // An overlap scheduler emits the last iteration's first tokens once
        // it has launched this one, which a busy engine has done when this
        // one ends; an idle engine emits them now.
        let next_end = outcome.iteration.as_ref().map(|i| i.end_time);
        for (m, ids) in overlapped {
            if ids.is_empty() {
                continue;
            }
            let w = self.topology.pools[pool].worker_mut(m);
            match next_end {
                Some(end) => {
                    for id in &ids {
                        w.scheduler.defer_first_token(id, end);
                    }
                    // SPOTLAB: patch 11. The first token commits when the
                    // client sees it.
                    for id in &ids {
                        self.defer_commit(pool, worker, id, end);
                    }
                    let w = self.topology.pools[pool].worker_mut(m);
                    w.prefilled.extend(ids);
                    w.prefilled_at = end;
                }
                None => {
                    let gid = WorkerId(w.global_id as u32);
                    let router = &mut self.topology.pools[pool].router;
                    for id in ids {
                        router.on_prefill_complete(&id, gid, now);
                    }
                }
            }
        }

        // Completions from `schedule()` finished at the end of the *previous*
        // iteration, i.e. `now`. Handoffs finished prefill in the iter that
        // ran *during* this step, so they start at `end_time`: each gets its
        // own event there (queued before this worker's next `WorkerReady`,
        // so it fires first at that instant).
        let timings = self.finish_worker_requests(pool, role, now, outcome.completed);
        // The schedules' allocations and evictions happened now too.
        for &m in &members {
            self.flush_kv_events(pool, m);
        }
        let handoff_time = outcome
            .iteration
            .as_ref()
            .map(|i| i.end_time)
            .unwrap_or(now);
        for (source, req) in outcome.handed_off {
            let id = req.request_id.clone();
            self.handoff_source.insert(id.clone(), source);
            self.queued_handoffs.insert(id.clone(), req);
            self.push(handoff_time, EventKind::HandoffStart(id));
        }
        if let Some(end) = outcome
            .iteration
            .as_ref()
            .map(|i| i.end_time)
            .or(outcome.spin_until)
        {
            self.worker_busy[pool][worker] = true;
            self.push(end, EventKind::WorkerReady { pool, worker });
        } else if outcome.preempted {
            // The scheduler preempted but ran nothing (e.g. every runner was
            // preempted, which also blocks admission for the step). State
            // changed, so re-arm immediately; otherwise the worker only
            // wakes on a new arrival and the engine can stall with work
            // queued. This can't loop at one timestamp: a preempt-only pass
            // empties `running`, and the re-run either schedules something
            // or preempts nothing.
            let p = &self.topology.pools[pool];
            let has_work = p.members_of(worker).iter().any(|&m| {
                let sch = &p.worker(m).scheduler;
                sch.num_running() > 0 || sch.num_waiting() > 0
            });
            if has_work {
                self.maybe_wake_worker(pool, worker, now);
            }
        }
        // Requests parked on a KV promotion need no timer: the memory
        // graph's `FlowDrain` wakes this group when the transfer completes.
        // Arm each member's next prefetch plan as its own event, so it
        // fires whether or not the group is busy then.
        for &m in &members {
            if let Some(t) = self.topology.pools[pool]
                .worker(m)
                .scheduler
                .next_prefetch_at()
            {
                if t > now && self.prefetch_armed[pool][m] != Some(t) {
                    self.prefetch_armed[pool][m] = Some(t);
                    self.push(t, EventKind::PrefetchDue { pool, worker: m });
                }
            }
        }
        self.scratch.group = members;
        // SPOTLAB: patch 11. The previous pass ended now: its tokens commit.
        if !start {
            self.settle_passes(pool, worker, false);
        }
        (outcome.iteration, timings)
    }

    fn finish_worker_requests(
        &mut self,
        pool: PoolId,
        role: PoolRole,
        now: f64,
        completed: Vec<Request>,
    ) -> Vec<RequestTiming> {
        completed.into_iter().map(|req| {
            if matches!(role, PoolRole::DisaggPrefill) {
                self.record_session_prefill_work(&req);
            }
            if let Some(on) = req.worker {
                self.topology.pools[pool].router.on_request_complete(
                    &req.request_id,
                    WorkerId(on),
                    now,
                );
            }
            self.finalise(req, now)
        }).collect()
    }

    /// SPOTLAB: patch 8. Preemptions so far on the group `members`.
    fn group_preemptions(&self, pool: PoolId, members: &[usize]) -> u64 {
        members
            .iter()
            .map(|&m| self.topology.pools[pool].worker(m).scheduler.num_preemptions())
            .sum()
    }

    /// SPOTLAB: patch 11. Commit the tokens of the passes of the group led
    /// by `(pool, leader)` that ended by now. With `killed` (the group is
    /// gone), take back the rest, as [`Request::lose_worker`] does, except
    /// an overlap scheduler's deferred first tokens: produced by a pass
    /// that ended, they commit at the kill.
    fn settle_passes(&mut self, pool: PoolId, leader: usize, killed: bool) {
        let now = self.current_time;
        let mut i = 0;
        while i < self.pending_passes.len() {
            let p = &self.pending_passes[i];
            if p.pool != pool || p.leader != leader || (p.t_end > now && !killed) {
                i += 1;
                continue;
            }
            let p = self.pending_passes.remove(i);
            let at = if p.t_end <= now {
                p.t_end
            } else if p.produced {
                now
            } else {
                continue;
            };
            self.committed
                .extend(
                    p.tokens
                        .into_iter()
                        .map(|(request_id, tokens)| CommittedTokens {
                            request_id,
                            tokens,
                            t_end: at,
                        }),
                );
        }
    }

    /// SPOTLAB: patch 11. Under an overlap scheduler, `id`'s first token,
    /// produced by the group's pass that ended now, reaches the client at
    /// `at` (see [`Scheduler::defer_first_token`]): commit it then.
    fn defer_commit(&mut self, pool: PoolId, leader: usize, id: &str, at: f64) {
        let now = self.current_time;
        for p in self.pending_passes.iter_mut() {
            if p.pool != pool || p.leader != leader || p.t_end > now {
                continue;
            }
            if let Some(k) = p.tokens.iter().position(|(r, _)| r == id) {
                let (request_id, tokens) = p.tokens.remove(k);
                self.pending_passes.push(PendingPass {
                    pool,
                    leader,
                    t_end: at,
                    tokens: vec![(request_id, tokens)],
                    produced: true,
                });
                return;
            }
        }
    }

    /// The step kinds a DP replica tries, in order, for its next lockstep
    /// step: a prefill step on every rank (admitting new prompts unless the
    /// prefill delayer holds them), and failing that a decode step; and
    /// whether the pass takes the scheduler's `idle_pass_s` when neither
    /// runs (the replica spins while it holds prompts back). Advances the
    /// delayer's count: a pass that held new prompts back counts, a pass
    /// that admits them resets it. In a long prompt's decode interval no
    /// rank prefills; while a long prompt continues on a rank, every rank's
    /// new prompts prefill with its chunk (SGLang's delayer, told to allow).
    fn replica_step_plans(
        &mut self,
        pool: PoolId,
        leader: usize,
        members: &[usize],
    ) -> (Vec<StepPlan>, bool) {
        let ws = &self.topology.pools[pool];
        let config = ws.worker(leader).scheduler.config();
        let (max_passes, idle_pass_s) = (config.prefill_delayer_max_passes, config.idle_pass_s);
        let long_min =
            (config.long_prefill_decode_interval > 0).then_some(config.long_prefill_min_tokens);
        let (mut with_prefill, mut chunking, mut decoding, mut long) =
            (0usize, false, false, false);
        for &m in members {
            let sched = &ws.worker(m).scheduler;
            with_prefill += usize::from(sched.has_prefill_work());
            chunking |= sched.has_chunk_in_progress();
            decoding |= sched.has_decode_work();
            if let Some(min) = long_min {
                long |= sched.has_chunk_of_prompt_at_least(min);
            }
        }
        let w = self.topology.pools[pool].worker_mut(leader);
        if w.defer_passes > 0 {
            if decoding || idle_pass_s > 0.0 {
                w.defer_passes -= 1;
                return (vec![StepPlan::Decode], true);
            }
            // Passes that run nothing take no time: the interval is over.
            w.defer_passes = 0;
        }
        let mixed = with_prefill > 0 && with_prefill < members.len();
        // Held back: some ranks have prefill and some don't, no long prompt
        // continues, the count is short of the limit, and the pass does
        // something or takes time (one that runs nothing in no time would
        // spin all its passes at once).
        let hold = max_passes > 0
            && mixed
            && !long
            && w.delay_passes + 1 < max_passes
            && (decoding || chunking || idle_pass_s > 0.0);
        if hold {
            w.delay_passes += 1;
        } else if with_prefill > 0 {
            w.delay_passes = 0;
        }
        (
            vec![StepPlan::Prefill { admit: !hold }, StepPlan::Decode],
            hold,
        )
    }

    /// One iteration of `worker`'s lockstep group (a whole replica, or the
    /// `tp` ranks of a DP-attention replica stepped together). Members with
    /// no local work or queued transfer completion are skipped;
    /// the remaining schedules form a union batch priced on the replica-wide
    /// roofline, plus — with more than one rank — the attention skew: the
    /// slowest rank's own-GPU attention time over the mean rank's, since
    /// the ranks meet at every layer's FFN collective.
    fn run_iteration(
        &mut self,
        pool: PoolId,
        worker: usize,
        role: PoolRole,
        now: f64,
    ) -> RunIterationOutcome {
        let mut scratch = std::mem::take(&mut self.scratch);
        let outcome = self.run_iteration_in(&mut scratch, pool, worker, role, now);
        self.scratch = scratch;
        outcome
    }

    fn run_iteration_in(
        &mut self,
        scratch: &mut IterationScratch,
        pool: PoolId,
        worker: usize,
        role: PoolRole,
        now: f64,
    ) -> RunIterationOutcome {
        let IterationScratch {
            members,
            entries,
            active_members,
            cost_tokens,
            was_prefill,
            round_commits,
            accepted_extra,
            draft_widths,
            decode_counts,
            draft_plans,
            plans,
            spec_work,
            ..
        } = scratch;
        let correction = self.time_correction;
        members.clear();
        members.extend_from_slice(self.topology.pools[pool].members_of(worker));
        let members = &*members;
        let grouped = members.len() > 1;

        // Every member's schedule used to advance the shared graph before
        // collecting its own completions. Advance once up front so a
        // completion landing exactly at `now` is visible before deciding an
        // otherwise-empty rank can be skipped; inspect without draining so
        // the live rank's schedule remains the sole collector.
        let completed_owners = if grouped {
            let mut graph = self.topology.memory.lock().unwrap();
            graph.advance(now);
            graph.owners_with_completions()
        } else {
            Vec::new()
        };

        // Schedule each live member; the batch is the union, each entry
        // tagged with its member and index into that member's running set.
        let mut completed = Vec::new();
        let mut preempted = false;
        entries.clear();
        active_members.clear();
        // A DP replica without mixed batches runs one kind of step on every
        // rank (SGLang under speculation: a rank's prefill idles the rest).
        let replica_plans = grouped
            && !self.topology.pools[pool]
                .worker(worker)
                .scheduler
                .mixes_prefill_with_decode();
        let (step_plans, spins) = if replica_plans {
            self.replica_step_plans(pool, worker, members)
        } else {
            (vec![StepPlan::Auto], false)
        };
        for plan in step_plans {
            for &m in members {
                let w = self.topology.pools[pool].worker_mut(m);
                if grouped && w.can_skip_schedule(now, &completed_owners) {
                    continue;
                }
                let decision = w.scheduler.schedule_step(now, plan);
                if !decision.batch.is_empty() {
                    active_members.push(m);
                }
                completed.extend(decision.completed);
                preempted |= decision.num_preempted > 0;
                entries.extend(decision.batch.iter().map(|s| (m, s.idx, s.num_tokens)));
                w.scheduler.recycle_batch(decision.batch);
            }
            if !entries.is_empty() {
                break;
            }
        }
        if entries.is_empty() {
            let idle_pass_s = self.topology.pools[pool]
                .worker(worker)
                .scheduler
                .config()
                .idle_pass_s;
            return RunIterationOutcome {
                iteration: None,
                completed,
                handed_off: Vec::new(),
                preempted,
                spin_until: (spins && idle_pass_s > 0.0).then_some(now + idle_pass_s),
            };
        }
        let batch_size = entries.len();

        // Capture per-request progress (and was_prefill) before mutating.
        let mut progress = Vec::with_capacity(batch_size);
        round_commits.clear();
        spec_work.clear();
        {
            let ws = &self.topology.pools[pool];
            for &(m, idx, tokens) in entries.iter() {
                let req = &ws.worker(m).scheduler.running()[idx];
                progress.push(RequestProgress {
                    request_id: req.request_id.clone(),
                    was_prefill: req.is_prefill(),
                    context_tokens: req.num_computed_tokens,
                    num_tokens: tokens,
                    num_output: 0,
                });
                round_commits.push(req.pending_round_commits);
                // SPOTLAB: patch 16 (spec).
                spec_work.push((
                    req.spec_extra.min(tokens),
                    req.spec_valid_drafts,
                    req.num_output_tokens,
                ));
            }
        }

        // Speculative decoding (vLLM-faithful). Each decode request's draft
        // length was decided at the END of the previous iteration and stored
        // as `pending_draft_len`; the scheduler has already reserved a
        // `1 + draft` verify pass in the token budget and KV (trimming `draft`
        // to fit if capacity was tight), which is exactly what the batch's
        // `num_tokens` now carries. So here we only realise the *outcome*:
        // how many of the reserved draft tokens are accepted, and advance by
        // `accepted + 1`. The verify pass itself (`1 + draft` tokens) is the
        // cost. Prefill and chunked-prefill continuations (was_prefill) are
        // never speculated. Under DP-attention the batch is every rank's, each
        // request verified on its own rank within the lockstep step.
        // Verify width per request.
        cost_tokens.clear();
        cost_tokens.extend(entries.iter().map(|e| e.2));
        accepted_extra.clear();
        accepted_extra.resize(batch_size, 0);
        draft_widths.clear(); // decode sequences only
        if let Some(spec) = &self.spec[pool] {
            for j in 0..batch_size {
                if progress[j].was_prefill {
                    continue;
                }
                // SPOTLAB: patch 16 (spec). Only valid drafts (trimmed to
                // the budget; none when padded) can be accepted, drawn
                // keyed by position.
                let (_, valid, n_out) = spec_work[j];
                draft_widths.push(cost_tokens[j].saturating_sub(1));
                accepted_extra[j] =
                    spec.verify_accepted(&progress[j].request_id, n_out, valid, round_commits[j]);
            }
        }

        let (mut iter_time, calibrated, bandwidth_util, flops_util) = {
            let ws = &self.topology.pools[pool];
            let batch_refs: Vec<&Request> = entries
                .iter()
                .map(|&(m, idx, _)| &ws.worker(m).scheduler.running()[idx])
                .collect();
            was_prefill.clear();
            was_prefill.extend(progress.iter().map(|p| p.was_prefill));
            let ce = &ws.worker(worker).compute_engine;
            // SPOTLAB: patch 2b. A step pricer prices a DP-attention
            // replica's pass from each rank's own batch (`members` are the
            // ranks in rank order), idle ranks included.
            let rank_of: Vec<usize> = if grouped && ce.pricer().is_some() {
                entries
                    .iter()
                    .map(|e| {
                        members
                            .iter()
                            .position(|&m| m == e.0)
                            .expect("a batch entry's member is in its group")
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let ranks = (!rank_of.is_empty()).then_some((rank_of.as_slice(), members.len()));
            let (mut t, calibrated, bw_util, fl_util) = Self::price_step(
                self.spec[pool].as_ref(),
                ce,
                &batch_refs,
                cost_tokens,
                was_prefill,
                correction,
                ranks,
            );
            if grouped && !calibrated {
                // Attention skew across the ranks: max own-GPU attention
                // time minus the mean the union pricing already charged.
                // Empty ranks contribute exactly zero. The common one-live-
                // rank case can reuse the union vectors and avoid building
                // and filtering one pair of vectors per replica rank.
                let (max, sum) = if active_members.len() == 1 {
                    let attention = ce.attention_seconds_on_one_gpu(&batch_refs, cost_tokens);
                    (attention, attention)
                } else {
                    let mut max = 0.0_f64;
                    let mut sum = 0.0_f64;
                    for &m in active_members.iter() {
                        let refs: Vec<&Request> = entries
                            .iter()
                            .filter(|e| e.0 == m)
                            .map(|&(_, idx, _)| &ws.worker(m).scheduler.running()[idx])
                            .collect();
                        let toks: Vec<u32> =
                            entries.iter().filter(|e| e.0 == m).map(|e| e.2).collect();
                        let attention = ce.attention_seconds_on_one_gpu(&refs, &toks);
                        max = max.max(attention);
                        sum += attention;
                    }
                    (max, sum)
                };
                let mean = sum / members.len() as f64;
                t += (max - mean).max(0.0);
            }
            // A DP replica's prefill step that a captured graph can run:
            // pure prefill, no rank over the graph's size.
            if let Some(lin) = ce
                .linear_step_cost()
                .filter(|l| l.graph_prefill_max_tokens > 0 && ce.pricer().is_none())
            {
                if grouped && calibrated && was_prefill.iter().all(|&p| p) {
                    let per_member = |m: usize| -> u32 {
                        entries.iter().filter(|e| e.0 == m).map(|e| e.2).sum()
                    };
                    if members
                        .iter()
                        .all(|&m| per_member(m) <= lin.graph_prefill_max_tokens)
                    {
                        // Never below what the step had left after any load
                        // overlap credit.
                        t = (t + lin.t0p_graph - lin.t0p).max(t.min(lin.t0 + lin.t0p_graph));
                    }
                }
            }
            (t, calibrated, bw_util, fl_util)
        };
        if let Some(spec) = &mut self.spec[pool] {
            let ce = &self.topology.pools[pool].worker(worker).compute_engine;
            // Drafter overhead on roofline-priced speculated steps, for the
            // whole batch on the replica's GPUs (every rank's drafts, under
            // DP-attention, as the verify is priced). Table- and fit-priced
            // steps skip this — the measured wall gap already embodies the
            // full engine step, drafter included.
            if !calibrated && draft_widths.iter().any(|&d| d > 0) {
                let peak = ce.bf16_peak_flops();
                let bw = ce.mem_bandwidth();
                iter_time += spec.drafter_seconds(draft_widths, peak, bw, iter_time);
            }
            // Constrained-GatedAggregate per-switch stall: a width change
            // decided at the end of the previous round costs the engine a
            // rebuild on the first round executed at the new width.
            iter_time += spec.take_pending_switch_cost((pool, worker));
        }
        let end_time = now + iter_time;

        // SPOTLAB: patch 11. The output this pass produces, committed when
        // it ends.
        let mut pass_tokens: Vec<(String, u32)> = Vec::new();
        for (j, &(m, idx, tokens)) in entries.iter().enumerate() {
            // Decode: advance by the verified tokens (bonus + accepted), NOT
            // the verify width (`num_tokens` = 1 + draft, the cost). Prefill
            // (including chunked continuations and recompute after
            // preemption): advance by the scheduled chunk.
            // SPOTLAB: patch 16 (spec). Positions past the known sequence
            // (drafts, padding) never advance a pass by themselves; a decode
            // commits its bonus token plus the accepted drafts, capped at
            // the output still to produce.
            let (extra, _, n_out) = spec_work[j];
            let w = self.topology.pools[pool].worker_mut(m);
            let adv = if progress[j].was_prefill {
                tokens - extra
            } else {
                let req = &w.scheduler.running()[idx];
                let mut target = req.target_output_tokens;
                // vLLM truncates accepted tokens at the length limit
                // (`check_stop`): never commit past `max_model_len` (the
                // NIXL prefill call is exempt, as in `pp_length_stop`). The
                // verify stays priced at its scheduled width.
                if let (Some(m), None) = (w.scheduler.config().max_model_len, req.pd_base) {
                    target = target.min(m.saturating_sub(req.num_prompt_tokens));
                }
                (tokens - extra + accepted_extra[j]).min(target.saturating_sub(n_out).max(1))
            };
            progress[j].num_output = w.scheduler.record_progress(idx, adv, end_time);
            // SPOTLAB: patch 11. A prefill pool's first token travels with
            // the hand-off (committed by `deliver_drained`), unless the
            // request ends here.
            if progress[j].num_output > 0
                && (!matches!(role, PoolRole::DisaggPrefill)
                    || w.scheduler.running()[idx].is_finished())
            {
                pass_tokens.push((progress[j].request_id.clone(), progress[j].num_output));
            } else if progress[j].num_output > 0
                && w.scheduler.running()[idx].handoff_done_time.is_some()
            {
                // SPOTLAB: patch 12. A resubmitted request already streaming
                // (an earlier hand-off delivered) sampled a token in a
                // resumed recompute on the prefill pool: it reaches the
                // client with this hand-off.
                *self
                    .handoff_carry
                    .entry(progress[j].request_id.clone())
                    .or_default() += progress[j].num_output;
            }
            // A first token: the router hears of it when the pass ends. A
            // prefill pool's hand-offs report theirs as they leave.
            if progress[j].was_prefill && progress[j].num_output > 0 {
                let req = &w.scheduler.running()[idx];
                if !matches!(role, PoolRole::DisaggPrefill) || req.is_finished() {
                    let id = req.request_id.clone();
                    if w.scheduler.overlap_schedule() && !req.is_finished() {
                        w.overlap_first_tokens.push(id.clone());
                    }
                    w.prefilled.push(id);
                    w.prefilled_at = end_time;
                }
            }
        }

        if !pass_tokens.is_empty() {
            self.pending_passes.push(PendingPass {
                pool,
                leader: worker,
                t_end: end_time,
                tokens: pass_tokens,
                produced: false,
            });
        }

        // A chunk of a long prompt with chunks left: no rank prefills for the
        // decode interval that follows.
        if replica_plans {
            let p = &self.topology.pools[pool];
            let config = p.worker(worker).scheduler.config();
            let (interval, min) = (
                config.long_prefill_decode_interval,
                config.long_prefill_min_tokens,
            );
            if interval > 0
                && entries
                    .iter()
                    .zip(progress.iter())
                    .any(|(&(m, idx, _), done)| {
                        let req = &p.worker(m).scheduler.running()[idx];
                        done.was_prefill && req.is_prefill() && req.num_prompt_tokens >= min
                    })
            {
                self.topology.pools[pool].worker_mut(worker).defer_passes = interval;
            }
        }

        let mut handed_off = Vec::new();
        if matches!(role, PoolRole::DisaggPrefill) {
            // Anything whose prefill is now complete leaves its worker via
            // the link; its KV stays allocated here until the transfer
            // drains (`deliver_drained`).
            for &m in members {
                let w = self.topology.pools[pool].worker_mut(m);
                let gid = w.global_id;
                handed_off.extend(
                    w.scheduler
                        .take_prefill_complete()
                        .into_iter()
                        .map(|r| (gid, r)),
                );
            }
        }

        // Decide the decode batch's draft depth for its NEXT step. Drafting
        // happens here, at the end of the step -- the one instant when the
        // drafter is about to run AND the carry-over decode set is known.
        // The next scheduler pass reads `pending_draft_len` and reserves
        // `1 + draft` of budget + KV.
        //
        // Under DP-attention the decode set is every rank's, member by
        // member: the replica drafts and verifies them in one lockstep step,
        // so its depths are planned over the whole batch and handed back to
        // each rank for its own requests.
        if let Some(spec) = &mut self.spec[pool] {
            let p = &self.topology.pools[pool];
            // The decode set, member by member, and how many each holds.
            let mut dec: Vec<&Request> = Vec::new();
            decode_counts.clear();
            for &m in members {
                let before = dec.len();
                dec.extend(
                    p.worker(m)
                        .scheduler
                        .running()
                        .iter()
                        .filter(|r| !r.is_prefill() && !r.is_finished()),
                );
                decode_counts.push(dec.len() - before);
            }
            let w = p.worker(worker);
            // The measured table's KV-length correction (0 without a table
            // or ref_seq_len): width-independent, but it moves the argmax.
            let kv_delta = match (spec.ref_seq_len(), spec.measured_cost()) {
                (Some(ref_len), Some(_)) => {
                    w.compute_engine.kv_read_seq_delta_seconds(&dec, ref_len)
                }
                _ => 0.0,
            };
            // Analytic verify cost of the decode sub-batch at width 1 + g,
            // through the real roofline (MoE-coupon- and MLA-aware), and
            // across DP-attention ranks the attention skew the step will
            // pay. Prefill is deliberately not priced in: the mandatory
            // prefill is proportional to committed output, so it cancels in
            // the argmax, and routing prefill tokens through the cost model
            // trips the MoE coupon (verify looks free).
            let ce = &w.compute_engine;
            let mut rest = dec.as_slice();
            let part_refs: Vec<&[&Request]> = decode_counts
                .iter()
                .map(|&count| {
                    let (part, others) = rest.split_at(count);
                    rest = others;
                    part
                })
                .collect();
            let roofline = |g: u32| lockstep_verify_seconds(ce, &part_refs, g + 1);
            let costs = PlanCosts {
                roofline: &roofline,
                kv_delta,
                peak: ce.bf16_peak_flops(),
                bw: ce.mem_bandwidth(),
            };
            spec.plan_into((pool, worker), &dec, &costs, end_time, draft_plans);
            plans.clear();
            plans.extend(draft_plans.iter().map(|p| (p.draft_len, Some(p.commits))));
            let mut rest = plans.as_slice();
            for (&m, &count) in members.iter().zip(decode_counts.iter()) {
                let (mine, others) = rest.split_at(count);
                self.topology.pools[pool]
                    .worker_mut(m)
                    .scheduler
                    .set_draft_plans(mine);
                rest = others;
            }
        }

        // Time-weighted batch accumulator.
        let dt = (end_time - now).max(0.0);
        let acc = &mut self.pool_batch_acc[pool];
        acc.0 += batch_size as f64 * dt;
        acc.1 += dt;

        RunIterationOutcome {
            preempted,
            spin_until: None,
            iteration: Some(IterationInfo {
                pool,
                worker,
                worker_id: self.topology.pools[pool].worker(worker).id(),
                start_time: now,
                end_time,
                iteration_time: iter_time,
                batch_size,
                bandwidth_util,
                flops_util,
                progress,
                dropped: Vec::new(),
                stages: None,
            }),
            completed,
            handed_off,
        }
    }

    /// Wall-clock time of a step, plus utilisation figures.
    ///
    /// When a measured step-cost table is present, the step's DECODE portion
    /// is priced from the table at (decode batch size, mean decode verify
    /// width) — the same source the policy's C(g) consults — so speculative
    /// and plain-decode steps are priced commensurately (a no-spec step reads
    /// the table's plain-decode rows, not the analytic roofline). Ragged
    /// verify widths interpolate between the nearest *measured* draft-length
    /// cells; a mean width outside the table's measured range falls back to
    /// the roofline for the whole step. Prefill tokens sharing the step are
    /// priced as the roofline time of the prefill sub-batch alone and ADDED
    /// to the table-priced decode portion (the table embodies a full decode
    /// step; the roofline supplies the prefill increment). Pure-prefill steps
    /// always price through the roofline. When the table declares the
    /// sequence length it was benchmarked at (`ref_seq_len`), the decode
    /// portion also gets a bandwidth-roofline KV-read correction for the live
    /// batch's actual KV lengths, floored at 25% of the table value.
    ///
    /// A worker with a linear step-cost model prices the step from the fit
    /// (the compute engine's step time), and the affine `time_correction`
    /// does not apply on top: the fit is already calibrated.
    ///
    /// Returns `(iteration_time, calibrated, bandwidth_util, flops_util)`,
    /// `calibrated` when the price came from a measured table or a fit and
    /// so already embodies the engine's overheads.
    ///
    /// SPOTLAB: patch 2b. `ranks` (`rank_of` per batch entry, rank count)
    /// names each request's attention rank in a DP-attention replica's
    /// lockstep pass: an external step pricer then gets one batch per rank.
    fn price_step(
        spec: Option<&SpecPlanner>,
        ce: &ComputeEngine,
        batch_refs: &[&Request],
        cost_tokens: &[u32],
        was_prefill: &[bool],
        correction: Option<(f64, f64)>,
        ranks: Option<(&[usize], usize)>,
    ) -> (f64, bool, f64, f64) {
        // The step time of the batch entries `idx`, on their own ranks.
        let time_of = |idx: &[usize]| -> f64 {
            let refs: Vec<&Request> = idx.iter().map(|&i| batch_refs[i]).collect();
            let tokens: Vec<u32> = idx.iter().map(|&i| cost_tokens[i]).collect();
            let rank_of: Option<Vec<usize>> =
                ranks.map(|(rank_of, _)| idx.iter().map(|&i| rank_of[i]).collect());
            let sub = rank_of.as_deref().zip(ranks.map(|r| r.1));
            ce.step_cost_ranked(&refs, &tokens, sub).time
        };
        let batch_size = batch_refs.len();
        assert!(
            ce.pricer().is_none() || spec.and_then(|s| s.measured_cost()).is_none(),
            "a speculative measured_cost table and a step pricer are mutually exclusive"
        );
        let measured_time: Option<f64> = spec.and_then(|spec| {
            let table = spec.measured_cost()?;
            let dec_idx: Vec<usize> = (0..batch_size).filter(|&j| !was_prefill[j]).collect();
            if dec_idx.is_empty() {
                return None; // pure prefill: roofline
            }
            let mean_w: f64 =
                dec_idx.iter().map(|&j| cost_tokens[j] as f64).sum::<f64>() / dec_idx.len() as f64;
            let g = (mean_w - 1.0).max(0.0);
            let mut t_dec = table.step_time_frac(dec_idx.len() as u32, g)?;
            if let Some(ref_len) = spec.ref_seq_len() {
                let dec_refs: Vec<&Request> = dec_idx.iter().map(|&j| batch_refs[j]).collect();
                let delta = ce.kv_read_seq_delta_seconds(&dec_refs, ref_len);
                // Recontextualisation, not a license to price below any
                // plausible step: floor at 25% of the table value.
                t_dec = (t_dec + delta).max(0.25 * t_dec);
            }
            let t_pre = if dec_idx.len() < batch_size {
                let pre_refs: Vec<&Request> = (0..batch_size)
                    .filter(|&j| was_prefill[j])
                    .map(|j| batch_refs[j])
                    .collect();
                let pre_tokens: Vec<u32> = (0..batch_size)
                    .filter(|&j| was_prefill[j])
                    .map(|j| cost_tokens[j])
                    .collect();
                ce.calculate_iteration_time(&pre_refs, &pre_tokens)
            } else {
                0.0
            };
            Some(t_dec + t_pre)
        });
        let cost = ce.step_cost_ranked(batch_refs, cost_tokens, ranks);
        // A measured table or a linear fit already embodies the engine's
        // overheads; the correction calibrates roofline-priced steps only.
        let linear = ce.prices_linearly();
        let mut iter_time = match (measured_time, correction) {
            (Some(t), _) => t,
            (None, _) if linear => cost.time,
            (None, Some((alpha, beta))) => alpha * cost.time + beta,
            (None, None) => cost.time,
        };
        let overlap_credit = batch_refs
            .iter()
            .zip(was_prefill)
            .filter(|(_, prefill)| **prefill)
            .map(|(request, _)| request.load_overlap_credit)
            .fold(0.0_f64, f64::max);
        if overlap_credit > 0.0 {
            let pre_idx: Vec<usize> = (0..batch_size).filter(|&i| was_prefill[i]).collect();
            let pre_time = time_of(&pre_idx);
            let dec_idx: Vec<usize> = (0..batch_size).filter(|&i| !was_prefill[i]).collect();
            let decode_floor = if dec_idx.is_empty() {
                0.0
            } else {
                time_of(&dec_idx)
            };
            iter_time = (iter_time - overlap_credit.min(pre_time)).max(decode_floor);
        }
        let bw = ce.bandwidth_utilization(&cost, iter_time);
        let flops = ce.flops_utilization(&cost, iter_time);
        (iter_time, measured_time.is_some() || linear, bw, flops)
    }

    /// A request's prefill on the P pool finishes now. Pick its decode
    /// worker (the router sees the decode pool's load and, for the KV-aware
    /// policies, which decoders already hold part of this context), size the
    /// transfer at the context minus the prompt prefix that decoder already
    /// has resident, and start it on the hand-off link. The request is
    /// delivered to that worker when the transfer drains.
    fn start_handoff(&mut self, mut req: Request) -> Result<(), String> {
        self.record_session_prefill_work(&req);
        let prefill_done_at = self.current_time;
        req.prefill_done_time = Some(prefill_done_at);
        let decode = match self.topology.roles {
            Roles::Disagg { decode, .. } => decode,
            _ => return Err("hand-off on an aggregated topology".to_string()),
        };
        let id = req.request_id.clone();
        let from = self
            .handoff_source
            .get(&id)
            .copied()
            .ok_or_else(|| format!("hand-off of {id} has no source worker"))?;
        let source_id = WorkerId(from as u32);
        // A killed source fails its queued hand-offs with it.
        let (sp, si) = self
            .locate_worker(from)
            .ok_or_else(|| format!("hand-off source worker {from} not found"))?;
        self.topology.pools[sp]
            .router
            .on_prefill_complete(&id, source_id, prefill_done_at);
        let Some(worker_idx) = self.topology.pools[decode].pick(&req, prefill_done_at)? else {
            // No decoder takes work: the prefill worker lets the KV go.
            self.handoff_source.remove(&id);
            self.release_handoff_source(sp, si, &mut req);
            self.fail(req, decode, None, FailureReason::NoWorker);
            return Ok(());
        };
        // SPOTLAB: detection delay (arch §8.9). A dead decoder: no flow
        // starts; the prefill worker lets the KV go (a real pull would hold
        // it until its abort timeout) and the request waits, inert, in the
        // decoder's inbox until the router notices.
        if self.topology.pools[decode].worker(worker_idx).dead.is_some() {
            self.handoff_source.remove(&id);
            self.release_handoff_source(sp, si, &mut req);
            let parked = self.park_on_dead(decode, worker_idx, req);
            debug_assert!(parked.is_none());
            return Ok(());
        }
        let resident = self.topology.pools[decode]
            .worker(worker_idx)
            .scheduler
            .kv_cache_manager()
            .hbm_prefix_tokens(&req.prompt_block_hashes)
            .min(req.num_computed_tokens);
        // SPOTLAB: PP package 4 (review). The decoder holds the prefix the
        // transfer skips until it admits the request (a real decoder
        // allocates its blocks before the transfer), so it cannot be evicted
        // meanwhile. One it cannot hold is sent. Cleanup w2: legacy P/D too
        // (it skipped the prefix unheld; an eviction before landing left the
        // transfer short of what the decoder then lacked). Review r3: NIXL's
        // skip is vLLM's local hit, capped at the decoder's token count less
        // one, block-aligned (`get_computed_blocks`), so a full hit still
        // pulls the block whose last row the decoder recomputes and the hold
        // never covers it.
        let resident = if self.handoff_connector() == HandoffConnector::Nixl {
            let bs = self.topology.pools[decode].worker(worker_idx).scheduler.kv_cache_manager().block_size().max(1);
            let known = req.num_prompt_tokens + req.pd_base.unwrap_or(req.num_output_tokens);
            resident.min(known.saturating_sub(1) / bs * bs)
        } else {
            resident
        };
        let resident = if self.topology.pools[decode]
            .worker_mut(worker_idx)
            .scheduler
            .pin_handoff_prefix(&req, resident)
        {
            resident
        } else {
            0
        };
        req.decode_cached_tokens = Some(resident);
        if let Some(step) = req.session.as_ref() {
            let shared = step.shared_tokens.min(req.num_computed_tokens);
            let parent_prefill = step.shared_prefill_tokens.min(shared);
            let parent_decode = step.shared_decode_tokens.min(shared);
            let prefill = req
                .lookup
                .map(|lookup| lookup.hbm_tokens + lookup.tier_tokens)
                .unwrap_or(req.num_cached_tokens)
                .min(req.num_computed_tokens);
            let decoder = resident.min(shared);
            self.reusable_kv_by_decode_worker[worker_idx] += classify_reusable_kv(
                &self.topology.model,
                ReusableKvObservation {
                    prompt: req.num_computed_tokens,
                    shared,
                    prefill,
                    decoder,
                    parent_prefill,
                    parent_decode,
                },
            );
        }
        // SPOTLAB: patch 8. Sized per the prefill worker's `handoff_bytes`.
        let src_sched = &self.topology.pools[sp].worker(si).scheduler;
        let (full_bytes, kv_bytes) = match src_sched.config().handoff_bytes {
            HandoffBytes::Sequence => {
                let mgr = src_sched.kv_cache_manager();
                let full = mgr.sequence_transfer_bytes(req.num_computed_tokens);
                let skip = mgr.content_blocks_for_tokens(resident) as u64 * mgr.bytes_per_block();
                (full, full.saturating_sub(skip))
            }
            HandoffBytes::Legacy => {
                let full = self
                    .topology
                    .model
                    .kv_storage_bytes(req.num_computed_tokens);
                (
                    full,
                    full.saturating_sub(self.topology.model.kv_storage_bytes(resident)),
                )
            }
        };
        self.handoff_stats.transfers += 1;
        self.handoff_stats.bytes += kv_bytes;
        self.handoff_stats.bytes_skipped += full_bytes - kv_bytes;
        let to = self.topology.pools[decode].worker(worker_idx).global_id;
        // SPOTLAB: PP package 4 & convergence WP3. Every P/D hand-off goes
        // through the unified KV transport (`submit_kv_transfer`). Review r3:
        // a submission error is fatal to the run; the decoder's hold goes
        // first so no state outlives it.
        let via_nics = match self.pd_submit_handoff(&id, (sp, from), (decode, to), kv_bytes, prefill_done_at) {
            Ok(v) => v,
            Err(e) => {
                self.release_handoff_pin(&id, worker_idx);
                return Err(e);
            }
        };
        // SPOTLAB: patch 15. Open its flow record.
        self.handoff_flows.insert(
            id.clone(),
            HandoffFlow {
                request_id: id.clone(),
                from,
                to,
                bytes: kv_bytes,
                via_nics,
                start: prefill_done_at,
                end: None,
                outcome: None,
                deadline_t: None,
                deadline_met: None,
                slack_at_completion: None,
                slowdown: None,
                legs: Vec::new(),
            },
        );
        self.parked.insert(id, (req, worker_idx));
        Ok(())
    }

    /// SPOTLAB: PP package 4 (review). Abandon `id`'s hand-off now: the
    /// graph settles to the current time first, so its legs end with the
    /// bytes they moved until now, and then the record closes with them.
    fn abandon_handoff(&mut self, id: &str, outcome: HandoffEnd) {
        {
            let mut g = self.topology.memory.lock().unwrap();
            g.advance(self.current_time);
            g.cancel_handoff(id);
        }
        self.end_handoff_flow(id, outcome);
    }

    /// SPOTLAB: PP package 4 (review). Decode worker `slot` lets go of the
    /// prefix it held for `id`'s abandoned hand-off (a queue blocked on
    /// those blocks wakes).
    fn release_handoff_pin(&mut self, id: &str, slot: usize) {
        let Some(decode) = self.topology.decode_pool() else {
            return;
        };
        let now = self.current_time;
        let Some(w) = self.topology.pools[decode].slots[slot].as_mut() else {
            return;
        };
        if w.scheduler.release_handoff_pin(id) {
            self.flush_kv_events(decode, slot);
            if self.topology.pools[decode].worker(slot).scheduler.num_waiting() > 0 {
                self.maybe_wake_worker(decode, slot, now);
            }
        }
    }

    /// SPOTLAB: patch 15. Close `id`'s hand-off flow record now.
    fn end_handoff_flow(&mut self, id: &str, outcome: HandoffEnd) {
        if let Some(mut f) = self.handoff_flows.remove(id) {
            f.end = Some(self.current_time);
            f.outcome = Some(outcome);
            // SPOTLAB: patch 7. Deadline outcome and slowdown from the
            // flow allocator's completion record (delivered hand-offs).
            let mut g = self.topology.memory.lock().unwrap();
            f.deadline_t = g.worker_deadline(f.from);
            // SPOTLAB: PP package 4. A layer-sliced hand-off: its legs, and
            // their completion records folded.
            f.legs = g.take_kv_legs(id).unwrap_or_default();
            if let Some(s) = g.take_transfer_stat(id) {
                if outcome == HandoffEnd::Delivered {
                    f.deadline_t = s.deadline_t.or(f.deadline_t);
                    f.deadline_met = s.deadline_met;
                    f.slack_at_completion = s.slack_at_completion;
                    f.slowdown = Some(s.slowdown);
                }
            }
            drop(g);
            self.handoffs_ended.push(f);
        }
    }

    /// SPOTLAB: patch 15. The hand-off flows on the link now, by request id.
    pub fn handoff_flows_in_flight(&self) -> Vec<HandoffFlow> {
        let mut v: Vec<HandoffFlow> = self.handoff_flows.values().cloned().collect();
        v.sort_by(|a, b| a.request_id.cmp(&b.request_id));
        v
    }

    /// The prefill worker in `(pool, slot)` lets go of the KV it held for
    /// `req`'s hand-off: the transfer drained, or will never run. Its
    /// hashes stay hittable there.
    fn release_handoff_source(&mut self, pool: PoolId, slot: usize, req: &mut Request) {
        let now = self.current_time;
        let w = self.topology.pools[pool].worker_mut(slot);
        w.scheduler.release_handed_off(req);
        let id = w.id();
        // Those blocks may be what its queue was waiting for; nothing else
        // wakes it (the next arrival would, some time later).
        let waiting = w.scheduler.num_waiting() > 0;
        self.topology.pools[pool]
            .router
            .on_request_complete(&req.request_id, id, now);
        if waiting {
            self.maybe_wake_worker(pool, slot, now);
        }
    }

    /// Deliver drained hand-offs, in a deterministic order, each to the
    /// decode worker chosen when its transfer began.
    fn deliver_drained(
        &mut self,
        done: std::collections::HashSet<String>,
        now: f64,
    ) -> Result<(), String> {
        let decode_pool = match self.topology.roles {
            Roles::Disagg { decode, .. } => decode,
            _ => return Err("hand-off drain on an aggregated topology".to_string()),
        };
        let mut done: Vec<String> = done.into_iter().collect();
        done.sort();
        for request_id in done {
            let (mut req, worker_idx) = self
                .parked
                .remove(&request_id)
                .ok_or_else(|| format!("hand-off complete for unknown request {request_id}"))?;
            self.end_handoff_flow(&request_id, HandoffEnd::Delivered);
            // The prefill worker held the request's KV for the transfer;
            // release it there now.
            let source = self
                .handoff_source
                .remove(&request_id)
                .ok_or_else(|| format!("hand-off of {request_id} has no source worker"))?;
            let (sp, si) = self
                .locate_worker(source)
                .ok_or_else(|| format!("hand-off source worker {source} not found"))?;
            self.release_handoff_source(sp, si, &mut req);
            // Review r3: a hold given up to unblock the decoder's queue may
            // have let the skipped prefix go; the decoder then recomputes
            // from what is still resident (labeled approximation; cleanup
            // w2: legacy P/D too).
            let skipped = req.decode_cached_tokens.unwrap_or(0);
            if skipped > 0 {
                let have = self.topology.pools[decode_pool]
                    .worker(worker_idx)
                    .scheduler
                    .kv_cache_manager()
                    .hbm_prefix_tokens(&req.prompt_block_hashes)
                    .min(skipped);
                if have < skipped {
                    req.num_computed_tokens = req.num_computed_tokens.min(have);
                }
            }
            // SPOTLAB: PP package 4. NIXL: the KV is ready; no client token.
            // The decoder recomputes the last input position and samples.
            if self.handoff_connector() == HandoffConnector::Nixl {
                Self::pd_land_nixl(&mut req, now);
                self.handoff_carry.remove(&request_id);
                self.deliver_to_worker(decode_pool, worker_idx, req);
                continue;
            }
            // SPOTLAB: patch 1. Only the request's first completed hand-off
            // delivers its first token. A request resubmitted after its
            // decode worker was killed re-prefills and hands off again, but
            // the client already holds that token: keep its original time.
            let first = req.handoff_done_time.is_none();
            req.handoff_done_time = Some(now);
            // The first token travels with the KV: the decode side emits it
            // on receipt (Dynamo / sglang PD), so that is when the client
            // sees it. Decode-side TPOT then runs from here.
            if first {
                req.first_token_time = Some(now);
                // SPOTLAB: patch 11. The first token commits with the KV.
                if req.num_output_tokens > 0 {
                    self.committed.push(CommittedTokens {
                        request_id: request_id.clone(),
                        tokens: req.num_output_tokens,
                        t_end: now,
                    });
                }
            } else if let Some(tokens) = self.handoff_carry.remove(&request_id) {
                // SPOTLAB: patch 12. Tokens sampled on the prefill side.
                self.committed.push(CommittedTokens {
                    request_id: request_id.clone(),
                    tokens,
                    t_end: now,
                });
            }
            self.deliver_to_worker(decode_pool, worker_idx, req);
        }
        Ok(())
    }

    fn finalise(&mut self, req: Request, completion_time: f64) -> RequestTiming {
        let first_token = req.first_token_time.unwrap_or(completion_time);
        // On an aggregated topology the prefill pass produces the first
        // token, so prefill ends when the first token is produced.
        let prefill_done = req.prefill_done_time.unwrap_or(first_token);
        let handoff_done = req.handoff_done_time.unwrap_or(prefill_done);
        RequestTiming {
            request_id: req.request_id,
            arrival_time: req.arrival_time,
            prefill_done_time: prefill_done,
            handoff_done_time: handoff_done,
            first_token_time: first_token,
            completion_time,
            num_prompt_tokens: req.num_prompt_tokens,
            num_output_tokens: req.num_output_tokens,
            num_cached_tokens: req.num_cached_tokens,
            decode_cached_tokens: req.decode_cached_tokens,
            session: req.session,
            worker: req.worker,
            num_preemptions: req.num_preemptions,
            rejected: req.rejected,
            lookup: req.lookup,
        }
    }
}

/// Hand-off transfer totals over the run.
#[derive(Debug, Clone, Copy, Default)]
pub struct HandoffStats {
    pub transfers: u64,
    /// Bytes put on the hand-off link.
    pub bytes: u64,
    /// Bytes not transferred because the chosen decoder already held that
    /// prompt prefix in HBM.
    pub bytes_skipped: u64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct KvAmountStats {
    pub tokens: u64,
    pub bytes: u64,
}

impl std::ops::AddAssign for KvAmountStats {
    fn add_assign(&mut self, other: Self) {
        self.tokens += other.tokens;
        self.bytes += other.bytes;
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ReusableKvStats {
    pub requests: u64,
    pub reusable: KvAmountStats,
    pub both: KvAmountStats,
    pub decoder_only: KvAmountStats,
    pub prefill_only: KvAmountStats,
    pub neither: KvAmountStats,
    pub prefiller_miss_parent_prefill: KvAmountStats,
    pub prefiller_miss_parent_decode: KvAmountStats,
    pub prefiller_miss_unattributed: KvAmountStats,
}

impl std::ops::AddAssign for ReusableKvStats {
    fn add_assign(&mut self, other: Self) {
        self.requests += other.requests;
        self.reusable += other.reusable;
        self.both += other.both;
        self.decoder_only += other.decoder_only;
        self.prefill_only += other.prefill_only;
        self.neither += other.neither;
        self.prefiller_miss_parent_prefill += other.prefiller_miss_parent_prefill;
        self.prefiller_miss_parent_decode += other.prefiller_miss_parent_decode;
        self.prefiller_miss_unattributed += other.prefiller_miss_unattributed;
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RankReusableKvStats {
    pub worker: u32,
    pub rank: u32,
    pub stats: ReusableKvStats,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SessionPrefillWorkStats {
    pub new_prompt: KvAmountStats,
    pub parent_prefill_recompute: KvAmountStats,
    pub parent_decode_recompute: KvAmountStats,
    pub unattributed_recompute: KvAmountStats,
}

impl std::ops::AddAssign for SessionPrefillWorkStats {
    fn add_assign(&mut self, other: Self) {
        self.new_prompt += other.new_prompt;
        self.parent_prefill_recompute += other.parent_prefill_recompute;
        self.parent_decode_recompute += other.parent_decode_recompute;
        self.unattributed_recompute += other.unattributed_recompute;
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct HbmWorkerStats {
    pub worker: u32,
    pub rank: u32,
    pub running: u64,
    pub waiting: u64,
    pub capacity_bytes: u64,
    pub resident_prefix_bytes: u64,
    pub active_or_reserved_bytes: u64,
    pub eviction_events: u64,
    pub evicted_bytes: u64,
}

#[derive(Debug, Clone, Default)]
pub struct HbmPoolStats {
    pub role: String,
    pub workers: Vec<HbmWorkerStats>,
}

#[derive(Debug, Clone, Copy)]
struct ReusableKvObservation {
    prompt: u32,
    shared: u32,
    prefill: u32,
    decoder: u32,
    parent_prefill: u32,
    parent_decode: u32,
}

fn classify_reusable_kv(model: &ModelSpec, observation: ReusableKvObservation) -> ReusableKvStats {
    let ReusableKvObservation {
        prompt,
        shared,
        prefill,
        decoder,
        parent_prefill,
        parent_decode,
    } = observation;
    let prompt = prompt.max(shared);
    let prefill_total = prefill.min(prompt);
    let prefill = prefill_total.min(shared);
    let decoder = decoder.min(shared);
    let parent_prefill = parent_prefill.min(shared);
    let parent_decode_end = parent_prefill.saturating_add(parent_decode).min(shared);
    let lo = prefill.min(decoder);
    let hi = prefill.max(decoder);
    let amount = |start: u32, end: u32| KvAmountStats {
        tokens: end.saturating_sub(start) as u64,
        bytes: model
            .kv_storage_bytes(end)
            .saturating_sub(model.kv_storage_bytes(start)),
    };
    let mut stats = ReusableKvStats {
        requests: u64::from(shared > 0),
        reusable: amount(0, shared),
        both: amount(0, lo),
        neither: amount(hi, shared),
        prefiller_miss_parent_prefill: amount(prefill, parent_prefill),
        prefiller_miss_parent_decode: amount(prefill.max(parent_prefill), parent_decode_end),
        prefiller_miss_unattributed: amount(prefill.max(parent_decode_end), shared),
        ..Default::default()
    };
    if decoder > prefill {
        stats.decoder_only = amount(lo, hi);
    } else {
        stats.prefill_only = amount(lo, hi);
    }
    stats
}

/// Roofline seconds of a lockstep step in which rank `m` verifies its
/// decode requests `parts[m]` at `width` positions each: the union batch on
/// the replica's step cost plus, across DP-attention ranks priced on the
/// roofline, the attention skew — the slowest rank's own-GPU attention over
/// the mean rank's — as [`Engine::run_iteration`] charges it. One part is a
/// replica without DP-attention. What the draft planner weighs each
/// candidate depth by. SPOTLAB: patch 2b. A step pricer prices the parts
/// as the replica's ranks, one batch each.
fn lockstep_verify_seconds(ce: &ComputeEngine, parts: &[&[&Request]], width: u32) -> f64 {
    let all: Vec<&Request> = parts.iter().flat_map(|p| p.iter().copied()).collect();
    let rank_of: Vec<usize> = if parts.len() > 1 && ce.pricer().is_some() {
        parts
            .iter()
            .enumerate()
            .flat_map(|(r, p)| std::iter::repeat_n(r, p.len()))
            .collect()
    } else {
        Vec::new()
    };
    let ranks = (!rank_of.is_empty()).then_some((rank_of.as_slice(), parts.len()));
    let mut seconds = ce
        .step_cost_ranked(&all, &vec![width; all.len()], ranks)
        .time;
    if parts.len() > 1 && !ce.prices_linearly() {
        let (mut max, mut sum) = (0.0_f64, 0.0_f64);
        for part in parts.iter().filter(|p| !p.is_empty()) {
            let attention = ce.attention_seconds_on_one_gpu(part, &vec![width; part.len()]);
            max = max.max(attention);
            sum += attention;
        }
        seconds += (max - sum / parts.len() as f64).max(0.0);
    }
    seconds
}

struct RunIterationOutcome {
    iteration: Option<IterationInfo>,
    completed: Vec<Request>,
    /// Requests whose prefill finished, with the memory-graph id of the
    /// worker they leave.
    handed_off: Vec<(usize, Request)>,
    /// The scheduler preempted at least one request this pass. Relevant when
    /// `iteration` is `None`: state changed even though nothing ran, so the
    /// worker must be re-armed rather than left to wait for a new arrival.
    preempted: bool,
    /// A DP replica's pass that ran nothing but held prompts back: it ends
    /// then, and the replica passes again.
    spin_until: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, FabricConfig, FabricLink, SpeculativeConfig};

    #[test]
    fn reusable_kv_classification_is_a_complete_joint_partition() {
        let model = Config::test_default().model;
        let observe = |prompt, shared, prefill, decoder, parent_prefill, parent_decode| {
            ReusableKvObservation {
                prompt,
                shared,
                prefill,
                decoder,
                parent_prefill,
                parent_decode,
            }
        };
        let p_longer = classify_reusable_kv(&model, observe(125, 100, 70, 40, 80, 20));
        assert_eq!(p_longer.requests, 1);
        assert_eq!(p_longer.reusable.tokens, 100);
        assert_eq!(p_longer.both.tokens, 40);
        assert_eq!(p_longer.prefill_only.tokens, 30);
        assert_eq!(p_longer.decoder_only.tokens, 0);
        assert_eq!(p_longer.neither.tokens, 30);
        assert_eq!(p_longer.prefiller_miss_parent_prefill.tokens, 10);
        assert_eq!(p_longer.prefiller_miss_parent_decode.tokens, 20);
        assert_eq!(p_longer.prefiller_miss_unattributed.tokens, 0);
        assert_eq!(
            p_longer.reusable.bytes,
            p_longer.both.bytes
                + p_longer.prefill_only.bytes
                + p_longer.decoder_only.bytes
                + p_longer.neither.bytes
        );
        assert_eq!(
            p_longer.decoder_only.bytes + p_longer.neither.bytes,
            p_longer.prefiller_miss_parent_prefill.bytes
                + p_longer.prefiller_miss_parent_decode.bytes
                + p_longer.prefiller_miss_unattributed.bytes
        );

        let d_longer = classify_reusable_kv(&model, observe(125, 100, 30, 80, 60, 40));
        assert_eq!(d_longer.both.tokens, 30);
        assert_eq!(d_longer.decoder_only.tokens, 50);
        assert_eq!(d_longer.prefill_only.tokens, 0);
        assert_eq!(d_longer.neither.tokens, 20);
        assert_eq!(d_longer.prefiller_miss_parent_prefill.tokens, 30);
        assert_eq!(d_longer.prefiller_miss_parent_decode.tokens, 40);
        assert_eq!(d_longer.prefiller_miss_unattributed.tokens, 0);

        let inherited = classify_reusable_kv(&model, observe(125, 100, 0, 0, 0, 0));
        assert_eq!(inherited.prefiller_miss_unattributed.tokens, 100);
    }

    /// One replica of `tp` GPUs with a fabric, DP-attention on or off.
    fn cluster(tp: u32, dp_attention: bool) -> (ClusterSpec, ModelSpec, SchedulerConfig) {
        let base = Config::test_default();
        let mut cluster = base.cluster();
        cluster.hardware.fabric = Some(FabricConfig {
            gpus_per_node: 8,
            scale_up: FabricLink {
                bandwidth: 1e12,
                latency: 1e-6,
                in_network_reduction: false,
            },
            scale_out: None,
        });
        cluster.parallel.tp = tp;
        cluster.parallel.dp_attention = dp_attention;
        cluster.num_workers = 1;
        (cluster, base.model.clone(), base.scheduler.clone())
    }

    fn engine(tp: u32, dp_attention: bool) -> Engine {
        let (c, m, s) = cluster(tp, dp_attention);
        Engine::new(Topology::aggregated(c, m, s).unwrap())
    }

    /// Run until idle; return every iteration in order.
    fn run(engine: &mut Engine) -> Vec<IterationInfo> {
        let mut iters = Vec::new();
        while !engine.is_idle() {
            if let Some(it) = engine.step().unwrap().iteration {
                iters.push(it);
            }
        }
        iters
    }

    fn pp_fixture() -> (ClusterSpec, ModelSpec, SchedulerConfig) {
        let (mut cluster, model, mut scheduler) = cluster(2, false);
        cluster.hardware.fabric.as_mut().unwrap().gpus_per_node = 2;
        cluster.hardware.memory = Some(
            toml::from_str(
                "[nic]\nbandwidth = 1e9\ndefault_protocol = 'ip'\nhandoff_protocol = 'ip'\n[nic.protocols]\nip = 5e8\n",
            )
            .unwrap(),
        );
        scheduler.kv_cache_capacity =
            64 * KVCacheManager::content_curve(&model, scheduler.block_size)(scheduler.block_size);
        (cluster, model, scheduler)
    }

    #[test]
    fn pp_warm_nodes_are_ordered_and_disjoint_from_the_next_pool() {
        let (mut prefill, model, scheduler) = pp_fixture();
        prefill.num_workers = 2;
        let mut decode = prefill.clone();
        decode.num_workers = 1;
        let topology = Topology::from_disagg_per_pool_with_pp(
            &DisaggTopology { prefill, decode, kv_link_bw: Some(1e9) },
            model,
            scheduler.clone(),
            scheduler,
            [Some(2), None],
        )
        .unwrap();
        let engine = Engine::new(topology);
        assert_eq!(engine.worker_gpus(WorkerId(0)), Some(4));
        assert_eq!(engine.worker_gpus(WorkerId(2)), Some(2));
        let graph = engine.memory().lock().unwrap();
        assert_eq!(graph.num_workers(), 3);
        assert_eq!(graph.member_nodes(0), Some([0, 1].as_slice()));
        assert_eq!(graph.member_nodes(1), Some([2, 3].as_slice()));
        assert_eq!(graph.member_nodes(2), Some([4].as_slice()));
        assert_eq!(graph.node_of(1), 2);
        assert_eq!(graph.next_node(), 5);
        assert!((0..5).all(|node| graph.nic(node).is_some()));
        assert!((0..4).all(|node| graph.pp_node_live(node) == Some(true)));
        assert_eq!(graph.pp_node_live(4), None);
    }

    #[test]
    fn pp_retired_worker_releases_live_members_for_reattachment() {
        let (cluster, model, scheduler) = pp_fixture();
        let mut engine = Engine::new(Topology::aggregated_pp(cluster, model, scheduler, 2).unwrap());
        assert!(engine.end_pp_node(1).is_err());
        engine.kill_worker(0, WorkerId(0)).unwrap();
        assert_eq!(engine.memory().lock().unwrap().pp_node_live(1), Some(true));
        let replacement = engine.reserve_node(0).unwrap();
        assert_eq!(replacement, 2);
        let worker = engine
            .add_worker_at(0, Placement::MemberNodes(&[replacement, 1]), None)
            .unwrap();
        assert_eq!(engine.worker_state(worker), Some(WorkerState::Starting));
        let graph = engine.memory().lock().unwrap();
        assert_eq!(graph.member_nodes(0), Some([0, 1].as_slice()));
        assert_eq!(graph.member_nodes(worker.0 as usize), Some([2, 1].as_slice()));
    }

    /// SPOTLAB: PP recovery. A survivor restarts alone on a registered
    /// narrower layout with that layout's KV capacity; unregistered widths
    /// keep the configured width's rejection.
    #[test]
    fn pp_variant_attaches_narrower_worker_on_survivors() {
        let (cluster, model, scheduler) = pp_fixture();
        let full = scheduler.kv_cache_capacity;
        let topology = Topology::aggregated_pp(cluster, model, scheduler, 2)
            .unwrap()
            .with_pp_variant(0, PpVariant { stages: 1, kv_cache_capacity: full / 2, timing: None })
            .unwrap();
        assert!(Topology::aggregated_pp(pp_fixture().0, pp_fixture().1, pp_fixture().2, 2)
            .unwrap()
            .with_pp_variant(0, PpVariant { stages: 2, kv_cache_capacity: 1, timing: None })
            .is_err());
        let mut engine = Engine::new(topology);
        engine.kill_worker(0, WorkerId(0)).unwrap();
        let spare = engine.reserve_node(0).unwrap();
        let err = engine
            .add_worker_at(0, Placement::MemberNodes(&[spare, 1, 0]), None)
            .unwrap_err();
        assert!(err.contains("needs 2 member nodes"), "{err}");
        let narrow = engine.add_worker_at(0, Placement::MemberNodes(&[1]), None).unwrap();
        assert_eq!(engine.worker_gpus(narrow), Some(2));
        let blocks = |engine: &Engine, w: WorkerId| {
            let (pool, slot) = engine.topology.slot_of[&w];
            engine.topology.pools[pool].worker(slot).scheduler.kv_cache_manager().total_blocks()
        };
        let (pool, slot) = engine.topology.slot_of[&narrow];
        assert!(engine.topology.pools[pool].worker(slot).pp.is_none());
        assert_eq!(blocks(&engine, narrow), 32);
        // The configured width still attaches after the narrow worker retires.
        engine.kill_worker(0, narrow).unwrap();
        let full_worker = engine.add_worker_at(0, Placement::MemberNodes(&[spare, 1]), None).unwrap();
        assert_eq!(blocks(&engine, full_worker), 64);
        assert_eq!(engine.worker_gpus(full_worker), Some(4));
    }

    /// SPOTLAB: PP recovery (pp.md §9). A survivor restarted at P = 1 from
    /// an async V2 PP pool keeps vLLM's async admission refusal: a prompt of
    /// max_model_len is refused, one shorter admitted.
    #[test]
    fn pp_variant_p1_of_an_async_pool_keeps_the_prompt_refusal() {
        let (cluster, model, mut scheduler) = pp_fixture();
        scheduler.max_model_len = Some(24);
        scheduler.pipeline.runner = Some(crate::config::PpRunner::AsyncV2);
        let full = scheduler.kv_cache_capacity;
        let topology = Topology::aggregated_pp(cluster, model, scheduler, 2)
            .unwrap()
            .with_pp_variant(0, PpVariant { stages: 1, kv_cache_capacity: full / 2, timing: None })
            .unwrap();
        let mut engine = Engine::new(topology);
        engine.kill_worker(0, WorkerId(0)).unwrap();
        let narrow = engine.add_worker_at(0, Placement::MemberNodes(&[1]), None).unwrap();
        let (pool, slot) = engine.topology.slot_of[&narrow];
        let s = &mut engine.topology.pools[pool].worker_mut(slot).scheduler;
        s.add_request_at(Request::new("at_len".into(), 0, 0.0, 24, 1), 0.0);
        s.add_request_at(Request::new("below".into(), 0, 0.0, 23, 1), 0.0);
        let d = s.schedule(0.0);
        let refused: Vec<&str> =
            d.completed.iter().filter(|r| r.rejected).map(|r| r.request_id.as_str()).collect();
        assert_eq!(refused, vec!["at_len"]);
        assert_eq!(d.batch.len(), 1);
    }

    #[test]
    fn pp_dead_nodes_reject_placement_routes_and_stale_nic_edges() {
        let (cluster, model, scheduler) = pp_fixture();
        let topology = Topology::from_disagg_per_pool_with_pp(
            &DisaggTopology { prefill: cluster.clone(), decode: cluster, kv_link_bw: Some(1e9) },
            model,
            scheduler.clone(),
            scheduler,
            [Some(2), Some(1)],
        )
        .unwrap();
        let mut engine = Engine::new(topology);
        let (dead_node_path, survivor_path, cached_src, cached_dst, tx) = {
            let mut graph = engine.memory().lock().unwrap();
            graph.migration_path(0, 1).unwrap();
            (
                graph.path(&Endpoint::Node(1), &Endpoint::Network).unwrap(),
                graph.path(&Endpoint::Node(0), &Endpoint::Network).unwrap(),
                graph.path(&Endpoint::Gpu(0), &Endpoint::Network).unwrap(),
                graph.path(&Endpoint::Network, &Endpoint::Gpu(0)).unwrap(),
                graph.nic(1).unwrap().tx.total,
            )
        };
        assert_eq!(survivor_path.edges, cached_src.edges);
        engine.kill_worker(0, WorkerId(0)).unwrap();
        {
            let mut graph = engine.memory().lock().unwrap();
            assert!(graph.submit_external("retired", cached_src.clone(), 1, None, 0.0).is_err());
        }
        engine.end_pp_node(1).unwrap();
        let error = engine
            .add_worker_at(0, Placement::MemberNodes(&[0, 1]), None)
            .unwrap_err();
        assert!(error.contains("dead"), "{error}");
        assert!(engine.set_edge_capacity(tx, 1e9).is_err());
        let mut graph = engine.memory().lock().unwrap();
        assert_eq!(graph.pp_node_live(1), Some(false));
        assert_eq!(graph.next_node(), 3);
        assert_eq!(graph.nic(1).unwrap().tx.total, tx);
        assert!(graph.estimate_flow(&Endpoint::Network, &Endpoint::Node(1), 1, None).unwrap().is_finite());
        assert!(graph.submit_external("dead-node", dead_node_path, 1, None, 0.0).is_err());
        assert!(graph.submit_external("stale-src", cached_src, 1, None, 0.0).is_err());
        assert!(graph.submit_external("stale-dst", cached_dst, 1, None, 0.0).is_err());
        graph.submit_external("survivor", survivor_path, 1, None, 0.0).unwrap();
        assert!(graph.submit_handoff("handoff", 0, 1, 1, 0.0).is_err());
        assert!(graph.submit_migration("migration", 0, 1, 1, 0.0, None, 0.0).is_err());
        assert!(graph.estimate_handoff(0, 1, 1).unwrap().is_finite());
        assert!(graph.estimate_migration(0, 1, 1, None, None).unwrap().is_finite());
    }

    #[test]
    fn pp_invalid_placement_does_not_consume_workers_nodes_or_events() {
        let (cluster, model, scheduler) = pp_fixture();
        let mut engine = Engine::new(
            Topology::from_disagg_per_pool_with_pp(
                &DisaggTopology { prefill: cluster.clone(), decode: cluster, kv_link_bw: Some(1e9) },
                model,
                scheduler.clone(),
                scheduler,
                [Some(2), Some(1)],
            )
            .unwrap(),
        );
        let a = engine.reserve_node(0).unwrap();
        let b = engine.reserve_node(0).unwrap();
        let foreign = engine.reserve_node(1).unwrap();
        let graph_size = |engine: &Engine| {
            let graph = engine.memory().lock().unwrap();
            (graph.num_workers(), graph.next_node(), graph.flows().edges().len())
        };
        let before = graph_size(&engine);
        for nodes in [&[a][..], &[a, a], &[a, 1], &[a, foreign], &[a, foreign + 1]] {
            assert!(engine.add_worker_at(0, Placement::MemberNodes(nodes), Some(5.0)).is_err());
            assert_eq!(graph_size(&engine), before);
            assert_eq!(engine.pool_members(0), [(WorkerId(0), WorkerState::Active)]);
            assert!(engine.events.is_empty());
        }
        assert_eq!(
            engine.add_worker_at(0, Placement::MemberNodes(&[a, b]), None).unwrap(),
            WorkerId(2),
        );
        assert_eq!(
            engine.add_worker_at(1, Placement::MemberNodes(&[foreign]), None).unwrap(),
            WorkerId(3),
        );
        assert_eq!(engine.worker_gpus(WorkerId(3)), Some(2));
    }

    #[test]
    fn pp_fixture_preserves_explicit_kv_and_fixed_pricer_on_attach() {
        #[derive(Debug)]
        struct Fixed;
        impl crate::compute::StepPricer for Fixed {
            fn step_time_s(&self, _: &[crate::compute::RankBatch]) -> Result<f64, String> {
                Ok(0.125)
            }
        }
        let (mut cluster, model, scheduler) = pp_fixture();
        cluster.pricer = Some(std::sync::Arc::new(Fixed));
        let mut engine = Engine::new(Topology::aggregated_pp(cluster, model, scheduler, 2).unwrap());
        let slots = |engine: &Engine, slot| {
            engine.topology.pools[0].worker(slot).scheduler.kv_cache_manager().total_blocks()
        };
        assert_eq!(slots(&engine, 0), 64);
        engine.kill_worker(0, WorkerId(0)).unwrap();
        let worker = engine.add_worker_at(0, Placement::MemberNodes(&[1, 0]), None).unwrap();
        assert_eq!(slots(&engine, 1), 64);
        engine.join_worker_at(worker, 0.0).unwrap();
        run(&mut engine);
        engine.submit(Request::new("pp-fixture".into(), 0, 0.0, 16, 1));
        let iterations = run(&mut engine);
        assert_eq!(iterations.len(), 1);
        assert_eq!(iterations[0].iteration_time, 0.125);
    }

    #[test]
    fn next_event_time_exposes_pending_pp_batch_start() {
        let (cluster, model, scheduler) = pp_fixture();
        let mut engine = Engine::new(Topology::aggregated_pp(cluster, model, scheduler, 2).unwrap());
        engine.submit(Request::new("first".into(), 0, 0.0, 16, 1));
        assert_eq!(engine.step().unwrap().kind, StepKind::Arrival);
        assert!(engine.step().unwrap().iteration.is_none());
        assert!(engine.pp_batch_pending());
        assert!(!engine.is_idle());
        assert_eq!(engine.next_queued_event_time(), None);
        assert_eq!(engine.next_event_time(), Some(0.0));

        engine.submit(Request::new("future".into(), 0, 10.0, 16, 1));
        assert_eq!(engine.next_queued_event_time(), Some(10.0));
        assert_eq!(engine.next_event_time(), Some(0.0));
        engine.submit(Request::new("same-time".into(), 0, 0.0, 16, 1));
        assert_eq!(engine.step().unwrap().kind, StepKind::Arrival);
        assert_eq!(engine.next_event_time(), Some(0.0));
        assert!(engine.step().unwrap().iteration.is_some());

        let mut completed = 0;
        while let Some(at) = engine.next_event_time() {
            let outcome = engine.step().unwrap();
            assert_eq!(outcome.time, at);
            completed += outcome.completions.len();
        }
        assert_eq!(completed, 3);
        assert!(engine.is_idle());
    }

    #[test]
    fn dp_attention_replica_is_tp_rank_workers_stepped_as_one_group() {
        let e = engine(2, true);
        let pool = &e.topology.pools[0];
        assert_eq!(pool.slots.len(), 2, "one worker per rank");
        assert_eq!(pool.groups, vec![vec![0, 1]]);
        assert!(pool.groups.iter().any(|g| g.len() > 1));
        assert_eq!(pool.worker(0).global_id, 0);
        assert_eq!(pool.worker(1).global_id, 1);
        // Each rank holds half the replica's KV.
        let (c, m, s) = cluster(2, true);
        let whole = c.kv_cache_capacity(&s, c.resident_weight_bytes(&m));
        let per_block = m.kv_storage_bytes(s.block_size);
        let rank_blocks = pool.worker(0).scheduler.kv_cache_manager().total_blocks() as u64;
        assert_eq!(rank_blocks, whole / 2 / per_block);
        // Without DP-attention the same tp is one worker with all of it.
        let e1 = engine(2, false);
        assert_eq!(e1.topology.pools[0].slots.len(), 1);
        assert!(e1.topology.pools[0].groups.iter().all(|g| g.len() == 1));
        assert_eq!(
            e1.topology.pools[0]
                .worker(0)
                .scheduler
                .kv_cache_manager()
                .total_blocks() as u64,
            whole / per_block
        );
    }

    #[test]
    fn idle_rank_skip_guard_includes_graph_completions() {
        let e = engine(2, true);
        let rank = e.topology.pools[0].worker(1);
        assert!(rank.can_skip_schedule(0.0, &[]));
        assert!(!rank.can_skip_schedule(0.0, &[Owner::Worker(rank.global_id)]));
    }

    #[test]
    fn ranks_route_flat_and_an_iteration_covers_every_rank() {
        let mut e = engine(2, true);
        for i in 0..4 {
            e.submit(Request::new(format!("r{i}"), 0, 0.0, 64, 4));
        }
        let iters = run(&mut e);
        // Round-robin over ranks: 2 each.
        assert_eq!(e.router_stats().per_worker, vec![2, 2]);
        // The first iteration is one group step carrying all four prefills,
        // reported under the leader.
        let first = &iters[0];
        assert_eq!(first.worker, 0);
        assert_eq!(first.batch_size, 4);
        assert!(
            iters.iter().all(|i| i.worker == 0),
            "events ride the leader"
        );
    }

    #[test]
    fn a_lopsided_rank_pays_the_attention_skew() {
        // One long prefill on a 2-rank replica lands on one rank: the step
        // costs the union price plus (max − mean) of the ranks' own-GPU
        // attention time = a/2 for one loaded rank and one idle one.
        let mut e = engine(2, true);
        e.submit(Request::new("long".into(), 0, 0.0, 4096, 1));
        let iters = run(&mut e);
        let step = &iters[0];
        assert_eq!(step.batch_size, 1);
        // The first step is the first prefill chunk (chunked prefill).
        let chunk = step.progress[0].num_tokens;
        let (c, m, _) = cluster(2, true);
        let ce = c.compute_engine(m);
        let req = Request::new("probe".into(), 0, 0.0, 4096, 1);
        let union = ce.calculate_iteration_time(&[&req], &[chunk]);
        let a = ce.attention_seconds_on_one_gpu(&[&req], &[chunk]);
        assert!(a > 0.0);
        assert!(
            (step.iteration_time - (union + a / 2.0)).abs() < 1e-12,
            "{} vs {} + {}",
            step.iteration_time,
            union,
            a
        );
        // Two equal prefills, one per rank: no skew — the union price alone.
        let mut e = engine(2, true);
        e.submit(Request::new("a".into(), 0, 0.0, 4096, 1));
        e.submit(Request::new("b".into(), 0, 0.0, 4096, 1));
        let iters = run(&mut e);
        let step = &iters[0];
        assert_eq!(step.batch_size, 2);
        let (ca, cb) = (step.progress[0].num_tokens, step.progress[1].num_tokens);
        assert_eq!(ca, cb);
        let r2 = Request::new("p".into(), 0, 0.0, 4096, 1);
        let union2 = ce.calculate_iteration_time(&[&r2, &r2], &[ca, cb]);
        assert!((step.iteration_time - union2).abs() < 1e-12);
    }

    /// The draft planner weighs a depth by what the lockstep step will
    /// charge for it: on a lopsided DP replica, the union price plus the
    /// idle rank's share of the attention skew.
    #[test]
    fn a_dp_draft_is_planned_at_the_price_its_step_pays() {
        let mut e = engine(2, true);
        let spec: SpeculativeConfig =
            toml::from_str("gamma = 3\n[acceptance]\nkind = \"constant\"\nalpha = 0.7\n").unwrap();
        e.enable_speculative(spec, 1).unwrap();
        // One request: rank 0 decodes, rank 1 idles.
        e.submit(Request::new("r".into(), 0, 0.0, 512, 32));
        let (c, m, _) = cluster(2, true);
        let ce = c.compute_engine(m);
        let mut checked = 0;
        for it in run(&mut e) {
            let p = &it.progress[0];
            if p.was_prefill || p.num_tokens != 4 {
                continue;
            }
            let mut probe = Request::new("p".into(), 0, 0.0, 512, 32);
            probe.record_generated_tokens(p.context_tokens, 0.0);
            assert!(!probe.is_prefill());
            let planned = lockstep_verify_seconds(&ce, &[&[&probe], &[]], 4);
            let alone = lockstep_verify_seconds(&ce, &[&[&probe]], 4);
            assert!(planned > alone, "the skew is in the plan");
            assert!(
                (it.iteration_time - planned).abs() < 1e-15,
                "{} vs {planned}",
                it.iteration_time
            );
            checked += 1;
        }
        assert!(checked > 3, "{checked}");
    }

    #[test]
    fn layerwise_load_credit_prices_load_and_prefill_as_a_pipeline() {
        let (cluster, model, _) = cluster(1, false);
        let ce = cluster.compute_engine(model);
        let mut request = Request::new("prefill".into(), 0, 0.0, 1024, 1);
        let tokens = 512;
        let compute = ce.calculate_iteration_time(&[&request], &[tokens]);

        let load = compute * 0.4;
        request.load_overlap_credit = load;
        let (after_load, ..) = Engine::price_step(None, &ce, &[&request], &[tokens], &[true], None, None);
        assert!((load + after_load - compute).abs() < 1e-12);

        let load = compute * 2.0;
        request.load_overlap_credit = load;
        let (after_load, ..) = Engine::price_step(None, &ce, &[&request], &[tokens], &[true], None, None);
        assert!(after_load.abs() < 1e-12);
        assert!((load + after_load - load.max(compute)).abs() < 1e-12);
    }
}

// SPOTLAB: tests of the SpotLab patches.
#[cfg(test)]
#[path = "spotlab_tests.rs"]
mod spotlab_tests;

// SPOTLAB: patch 8 tests (decode migration, eviction, hand-off bytes).
#[cfg(test)]
#[path = "migration_tests.rs"]
mod migration_tests;
