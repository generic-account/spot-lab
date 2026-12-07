//! PP membership, stage-event timing, shrink-restart tests (pp.md §6-§8), ported from
//! `tests.rs::pp_tests` to the replica-keyed traits. The scripted policy and its log are kept;
//! `on_replica_lost` replaces `on_pp_failure` (its `failures` replace `failed`), `reconfigure`
//! replaces `reconfigure_pp`, and a standby assignment is a plan with `PromoteStandby`. The
//! SpotServe tests are in `tests_reshard.rs`.

use super::*;
use inference_lab::request::Request;
use spotlab_core::{
    ActionError, Cutover, LaunchDecision, LaunchKey, LaunchRequest, LayoutId, PhysicalLossKind, Plan,
    PlanScope, ReplicaPlan, ReplicaTarget, RetirementKind, SlotTarget, UnavailReason,
};

/// Request ids of a loss's failures, in replay order.
fn failed(f: &ReplicaLost) -> Vec<RequestId> {
    lost_ids(f)
}

/// The legacy `vllm_restart` baseline: the v3 drain policy under that name.
fn vllm_restart(at: ReplaceAt) -> Drain {
    Drain::named("vllm_restart", at)
}

#[derive(Default)]
struct PpLog {
    failure: Vec<(Time, ReplicaLost)>,
    ready: Vec<(Time, ExecutionKey)>,
    drained: Vec<(Time, ExecutionKey)>,
    actions: Vec<ActionOutcome>,
    /// `on_request_failed` calls (request-only failures).
    legacy_failed: usize,
}

/// A legacy standby assignment: `instance` (a standby) into `slot` of `execution`; the other
/// slots keep their reservations (`keep`).
struct Assign {
    execution: ExecutionKey,
    slot: usize,
    instance: InstanceId,
    keep: Vec<SlotTarget>,
}

enum Command {
    Plans(Vec<Plan>),
    Assign(Assign),
    Terminate(InstanceId),
    KillWorkers(InstanceId),
}

struct Policy {
    baseline: Option<Drain>,
    log: Arc<Mutex<PpLog>>,
    commands: BTreeMap<u64, Command>,
}

impl RecoveryPolicy for Policy {
    fn name(&self) -> &'static str {
        "vllm_restart"
    }
    fn on_member_notice(&mut self, c: &mut dyn Ctx, e: Option<ExecutionKey>, id: InstanceId, deadline: Time) {
        if let Some(p) = &mut self.baseline {
            p.on_member_notice(c, e, id, deadline);
        }
    }
    fn on_request_failed(&mut self, c: &mut dyn Ctx, f: &[FailedInfo]) {
        self.log.lock().unwrap().legacy_failed += 1;
        resubmit_now(c, f.iter().map(|x| x.id.clone()).collect());
    }
    fn on_replica_lost(&mut self, c: &mut dyn Ctx, f: &ReplicaLost) {
        // `failure` holds execution losses (the legacy `on_failure`); losses of instances
        // outside any execution (reservations, standbys, drained members) are new reports.
        if f.failed_execution.is_some() {
            self.log.lock().unwrap().failure.push((c.now(), f.clone()));
        }
        match &mut self.baseline {
            Some(p) => p.on_replica_lost(c, f),
            // The policy owns replay (spec §1 item 6): resubmit now, as the legacy driver did.
            None => resubmit_now(c, lost_ids(f)),
        }
    }
    fn on_replica_ready(&mut self, c: &mut dyn Ctx, key: Option<ExecutionKey>, _: Option<InstanceId>) {
        if let Some(key) = key {
            self.log.lock().unwrap().ready.push((c.now(), key));
        }
    }
    fn on_replica_drained(&mut self, c: &mut dyn Ctx, key: ExecutionKey) {
        self.log.lock().unwrap().drained.push((c.now(), key));
        if let Some(p) = &mut self.baseline {
            p.on_replica_drained(c, key);
        }
    }
    fn on_action(&mut self, _: &mut dyn Ctx, _: ActionId, result: &ActionOutcome) {
        self.log.lock().unwrap().actions.push(result.clone());
    }
    fn on_timer(&mut self, c: &mut dyn Ctx, tag: u64) {
        match self.commands.remove(&tag).unwrap() {
            Command::Plans(ps) => {
                for p in ps {
                    c.reconfigure(p).unwrap();
                }
            }
            Command::Assign(a) => {
                let mut slots = a.keep;
                slots[a.slot] = SlotTarget::PromoteStandby(a.instance);
                c.reconfigure(Plan {
                    role: Role::Aggregated,
                    scope: PlanScope::Single,
                    cutover: Cutover::WhenStopped,
                    replicas: vec![ReplicaPlan { target: ReplicaTarget::Existing(a.execution), slots, layout: LayoutId(12) }],
                })
                .unwrap();
            }
            Command::Terminate(id) => c.terminate(id),
            Command::KillWorkers(id) => {
                for k in c.instance_replicas(id) {
                    c.kill_workers(k);
                }
            }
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
        baseline: baseline.map(vllm_restart), log: Arc::clone(&log), commands,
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

fn plan(target: ReplicaTarget, slots: Vec<SlotTarget>) -> Plan {
    Plan {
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

fn victims(f: &ReplicaLost) -> Vec<(u64, Option<u64>, PhysicalLossKind)> {
    let LossCause::PhysicalLoss { victims, .. } = &f.cause else { panic!("{f:?}") };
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
        assert!(matches!(loss.cause, LossCause::Retirement(RetirementKind::StartupNotice)) == (lead > 0.0));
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
    assert!(log.lock().unwrap().failure[0].1.failures.is_empty());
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
    assert_eq!(victims(f), vec![(0, Some(90), PhysicalLossKind::ProviderKill), (1, Some(91), PhysicalLossKind::ProviderKill)]);
    assert_eq!(failed(f), d.requests().iter().map(|r| r.id.clone()).collect::<Vec<_>>());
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
    assert_eq!(victims(f), vec![(0, Some(90), PhysicalLossKind::ProviderKill), (1, Some(91), PhysicalLossKind::ProviderKill)]);
    assert!(f.failures.is_empty());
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
    assert_eq!(victims(f), vec![(0, Some(4), PhysicalLossKind::ProviderKill)]);
    assert!(f.failures.is_empty());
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
            assert_eq!(victims(&log.failure[0].1), vec![(0, Some(90), PhysicalLossKind::ProviderKill)]);
            assert_eq!(log.failure[0].1.failures.len(), 1);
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
    // The other slot keeps the launch reserved for it (instance 1, then its replacement 2).
    let stand = |generation: u64| Command::Assign(Assign {
        execution: key(generation), slot: 0, instance: InstanceId(0),
        keep: vec![SlotTarget::Vacant, SlotTarget::KeepReservation(InstanceId(1 + generation))],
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
#[ignore = "converge: no visible pre-detection action supersedes the hidden successor while the hold lasts: terminating the survivor at 3 makes the loss of key(0) visible at 3 (UserTerminate merges the earlier zero-lead kill, expected_repair key(1)), so the 7.0 detection never happens (rt-16). Needs a lead scenario decision"]
fn replay_hold_survives_duplicate_deferred_resubmit_timeout_and_superseding_generation() {
    let mut fx = fixtures(2);
    fx.fleet.extend(vec![active(Market::OnDemand); 2]);
    fx.detect_s = 5.0;
    fx.reqs = vec![(0.0, 64, 10), (0.0, 64, 10), (0.1, 64, 10)];
    fx.max_num_seqs = 1;
    fx.t_abandon = 4.0;
    // converge (spec visibility): before the detection at 7 the policy sees only the masked
    // replica (key(0), both members), so it names no hidden successor. It terminates the
    // survivor at 3 (the loss then expects no repair); after the detection it repairs the now
    // visible key(1) (launches 4 and 5) and terminating launch 4 supersedes that generation.
    let repair = plan(ReplicaTarget::Existing(key(1)), vec![launch(), launch()]);
    let (mut d, log) = scenario(fx, None, &[(1, 2.0, &[1], 0.0)], vec![
        (3.0, Command::Terminate(InstanceId(0))),
        (7.5, Command::Plans(vec![repair])),
        (7.75, Command::Terminate(InstanceId(4))),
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
        && f.failed_execution == Some(key(0)) && f.expected_repair.is_none()), "{:?}", log.lock().unwrap().failure);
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
            .filter(|(_, f)| matches!(f.cause, LossCause::PhysicalLoss { .. })).collect();
        assert_eq!(physical.len(), 1, "{:?}", log.failure);
        let (t, f) = physical[0];
        let late = &d.requests()[1];
        if lead > 0.0 {
            assert_eq!((*t, f.occurred_at, f.detect_at), (5.0, 5.0, 5.0));
            assert_eq!(failed(f), vec![d.requests()[0].id.clone()]);
            assert_eq!(late.attempts, 1);
        } else {
            assert_eq!((*t, f.occurred_at, f.detect_at), (7.0, 2.0, 7.0));
            let mut want = vec![d.requests()[0].id.clone(), late.id.clone()];
            want.sort();
            assert_eq!(failed(f), want);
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
        assert_eq!(f.failures.len(), 1);
        if user {
            assert_eq!(d.insts[&InstanceId(1)].end, Some((2.0, EndKind::UserTerminate)));
            assert_eq!(victims(f), vec![(1, None, PhysicalLossKind::UserTerminate)]);
        } else {
            assert_eq!(f.cause, LossCause::Retirement(RetirementKind::PolicyKillWorkers));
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
    // A request-only failure bypasses the loss pipeline (spec §3.2): one `on_request_failed`,
    // no `ReplicaLost`, no membership repair.
    assert!(log.failure.is_empty(), "{:?}", log.failure);
    assert_eq!(log.legacy_failed, 1);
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
    assert_eq!(log.actions[1], ActionOutcome::Applied { keys: vec![key(1)], transaction: None });
    assert_eq!(log.actions[2], ActionOutcome::Rejected(ActionError::StaleGeneration));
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
    assert_eq!(d.rt.worker_to_exec[&WorkerId(0)].key.generation, 0);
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
    assert_eq!(victims(&log.failure[0].1), vec![(1, Some(2), PhysicalLossKind::ProviderKill)]);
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
    use crate::policy::v3::shrink::ShrinkRestart;
    use crate::policy::{PpRestore, ShrinkParams};

    struct Logged<P: RecoveryPolicy> { inner: P, log: Arc<Mutex<PpLog>> }

    impl<P: RecoveryPolicy> RecoveryPolicy for Logged<P> {
        fn name(&self) -> &'static str {
            self.inner.name()
        }
        fn on_member_notice(&mut self, c: &mut dyn Ctx, e: Option<ExecutionKey>, id: InstanceId, d: Time) {
            self.inner.on_member_notice(c, e, id, d)
        }
        fn on_timer(&mut self, c: &mut dyn Ctx, tag: u64) {
            self.inner.on_timer(c, tag)
        }
        fn on_request_failed(&mut self, c: &mut dyn Ctx, f: &[FailedInfo]) {
            self.log.lock().unwrap().legacy_failed += 1;
            self.inner.on_request_failed(c, f);
        }
        fn on_replica_lost(&mut self, c: &mut dyn Ctx, f: &ReplicaLost) {
            // `failure` holds execution losses (the legacy `on_failure`); losses of instances
        // outside any execution (reservations, standbys, drained members) are new reports.
        if f.failed_execution.is_some() {
            self.log.lock().unwrap().failure.push((c.now(), f.clone()));
        }
            self.inner.on_replica_lost(c, f);
        }
        fn on_replica_ready(&mut self, c: &mut dyn Ctx, key: Option<ExecutionKey>, sb: Option<InstanceId>) {
            if let Some(k) = key {
                self.log.lock().unwrap().ready.push((c.now(), k));
            }
            self.inner.on_replica_ready(c, key, sb);
        }
        fn on_replica_drained(&mut self, c: &mut dyn Ctx, key: ExecutionKey) {
            self.log.lock().unwrap().drained.push((c.now(), key));
            self.inner.on_replica_drained(c, key);
        }
        fn on_action(&mut self, c: &mut dyn Ctx, id: ActionId, r: &ActionOutcome) {
            self.log.lock().unwrap().actions.push(r.clone());
            self.inner.on_action(c, id, r);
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
            Some(p) => Box::new(Logged { inner: ShrinkRestart::new(at, p), log: Arc::clone(&log) }),
            None => Box::new(Logged { inner: vllm_restart(at), log: Arc::clone(&log) }),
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
        assert!(clog.lock().unwrap().actions.iter().all(|r| matches!(r, ActionOutcome::Applied { .. })));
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
    /// 13-14. Survivor 0 dies at 13.5 (init): the restore fails, 4 stays reserved on its
    /// slot (1) of the stopped replica, and the repair counts it as a replacement, launching
    /// one more (5, 13.5 -> booted 18.5), not two; P = 4 ([5,4,2,3]: 5 takes the vacant slot
    /// 0) loads 18.5-21.5, inits, joins at 22.5. Six instances, no idle billed standby left.
    #[test]
    fn interrupted_restore_keeps_its_standby() {
        let (c, _) = run(fx4(&[3]), Some(ShrinkParams::default()), &[(1, 5.0, &[1], 0.0), (2, 13.5, &[0], 0.0)]);
        assert_eq!(joined(&c), vec![(0.0, 4), (9.0, 3), (22.5, 4)], "{:?}", widths(&c));
        assert_eq!(c.insts.len(), 6);
        assert_eq!(c.insts[&InstanceId(5)].launched_s, 13.5);
        let m: Vec<u64> = c.rt.replicas[0].members.iter().map(|m| m.instance.0).collect();
        assert_eq!(m, vec![5, 4, 2, 3]);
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
                LossCause::Retirement(RetirementKind::PolicyKillWorkers))).collect();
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
                    assert_eq!(failed(&retired[0].1), vec![r.id.clone()]);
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
