//! Detection delay of zero-lead kills of width-1 roles (arch §8.9), hand-calculated. Ported to
//! the replica-keyed traits: one `on_replica_lost` at `t_d` carries the kill-time and window
//! failures (it replaces the legacy `on_kill` + `on_failed` pair).
//!
//! Fixture: round-robin router, lifecycle pending 0 + boot 5 + load 3 + init 5 = 13 s, so a
//! replacement launched at t is ready at t + 13. One zero-lead event kills the spot instance 0
//! (IL worker 0) at t_k = 1; with `detect_s = d` the router notices at t_d = 1 + d.

use super::*;

fn fx(fleet: Vec<FleetEntry>, reqs: Vec<(f64, u32, u32)>, detect_s: f64) -> Fx {
    Fx {
        fleet,
        reqs,
        events: vec![ev(1, 1.0, spot_pool(), 1.0)],
        notice: Some(Arc::new(LeadZero)),
        detect_s,
        ..Fx::default()
    }
}

fn kinds(d: &Driver, inst: u64) -> Vec<(f64, &'static str)> {
    d.instance_events().iter().filter(|e| e.instance == Some(InstanceId(inst))).map(|e| (e.t, e.kind)).collect()
}

fn req_at(d: &Driver, t: f64) -> &buffer::LReq {
    d.requests()
        .iter()
        .find(|r| r.release_t == t)
        .unwrap_or_else(|| panic!("no request released at {t}"))
}

fn marks(r: &buffer::LReq, kind: &str) -> Vec<f64> {
    r.recovery.iter().filter(|m| m.kind == kind).map(|m| m.t).collect()
}

fn detection(d: &Driver) -> serde_json::Value {
    crate::driver::outputs::detection_summary(&crate::driver::readout::RuntimeReadout::detect_stats(d)).expect("summary.detection with detect_s > 0")
}

/// A lone request in flight at the kill fails at t_k = 1, is held, and reaches the policy with
/// the kill at t_d = 6; the replacement launches at 6 and is ready at 19. The instance's
/// lifetime (and so its bill) ends at the kill.
#[test]
fn lone_request_in_flight_at_kill_reaches_policy_at_detection() {
    let (pol, log) = logged(drain(), false);
    let out = driver(fx(vec![active(Market::Spot)], vec![(0.0, 64, 2000)], 5.0), pol)
        .run()
        .unwrap();
    let d = &out.driver;
    assert_eq!(kinds(d, 0), vec![(1.0, "notice"), (1.0, "kill"), (6.0, "detect")]);
    assert_eq!(kinds(d, 1), vec![(6.0, "launch"), (19.0, "ready_join")]);
    let r = req_at(d, 0.0);
    assert_eq!(marks(r, "failed"), vec![1.0]);
    let log = log.lock().unwrap();
    let k = log.iter().position(|s| s.starts_with("on_lost:")).unwrap();
    assert_eq!(log[k], "on_lost:0:true:1@6", "{log:?}");
    assert!(!log.iter().any(|s| s.starts_with("on_failed")), "{log:?}");
    let i0 = d.instances().find(|i| i.id() == InstanceId(0)).unwrap();
    assert_eq!(i0.end.map(|e| e.0), Some(1.0));
    let det = detection(d);
    assert_eq!(det["deferred_kills"], 1);
    assert_eq!(det["routed_to_dead"], 0);
    assert_eq!(det["failed_at_detect"], 0);
    let ev = d.instance_events().iter().find(|e| e.kind == "detect").unwrap();
    assert_eq!(ev.details["kill_s"], 1.0);
    assert_eq!(ev.details["failed_at_kill"], 1);
    assert_no_dup_or_loss(d);
}

/// Round robin over [worker 0 (dead from 1), worker 1]: A@0 → 0, B@2 → 1, C@3 → 0 (dead:
/// parked), D@4 → 1. A fails at the kill (1), C at detection (6); B and D never fail. The policy
/// hears both at 6.
#[test]
fn arrival_during_window_fails_at_detection() {
    let (pol, log) = logged(drain(), false);
    let reqs = vec![(0.0, 64, 2000), (2.0, 64, 2000), (3.0, 64, 2000), (4.0, 64, 2000)];
    let out = driver(fx(vec![active(Market::Spot), active(Market::OnDemand)], reqs, 5.0), pol)
        .run()
        .unwrap();
    let d = &out.driver;
    assert_eq!(marks(req_at(d, 0.0), "failed"), vec![1.0]);
    assert_eq!(marks(req_at(d, 2.0), "failed"), Vec::<f64>::new());
    assert_eq!(marks(req_at(d, 3.0), "failed"), vec![6.0]);
    assert_eq!(marks(req_at(d, 4.0), "failed"), Vec::<f64>::new());
    let c = req_at(d, 3.0);
    assert_eq!(c.recovery.iter().find(|m| m.kind == "failed").unwrap().instance, Some(InstanceId(0)));
    let log = log.lock().unwrap();
    assert!(log.contains(&"on_lost:0:true:2@6".to_string()), "{log:?}");
    assert!(!log.iter().any(|s| s.starts_with("on_lost") && !s.ends_with("@6")), "{log:?}");
    let det = detection(d);
    assert_eq!(det["routed_to_dead"], 1);
    assert_eq!(det["failed_at_detect"], 1);
    assert_eq!(kinds(d, 2), vec![(6.0, "launch"), (19.0, "ready_join")]);
    assert_no_dup_or_loss(d);
}

/// Timeouts inside the window [1, 61): A (in flight at the kill, first token delivered) is held
/// and its gap timeout (last commit + 5 < 61) ends it; B@2 is parked on the dead replica and
/// abandons at 2 + 10 = 12, leaving the inbox at once. At 61 nothing is left for the policy:
/// `on_replica_lost` reports no failures and `on_request_failed` is not called.
#[test]
fn timeouts_during_window_stay_final() {
    let (pol, log) = logged(drain(), false);
    let mut f = fx(vec![active(Market::Spot)], vec![(0.0, 64, 2000), (2.0, 64, 2000)], 60.0);
    f.t_abandon = 10.0;
    f.t_gap = 5.0;
    let out = driver(f, pol).run().unwrap();
    let d = &out.driver;
    let a = req_at(d, 0.0);
    assert_eq!(a.status, Status::TimedOut);
    assert_eq!(marks(a, "failed"), vec![1.0]);
    let a_end = a.final_t.unwrap();
    assert!(a_end > 1.0 && a_end < 6.0 + 1e-9, "A ends by its gap timeout: {a_end}");
    let b = req_at(d, 2.0);
    assert_eq!(b.status, Status::TimedOut);
    assert_eq!(b.final_t, Some(12.0));
    assert!(marks(b, "failed").is_empty());
    let log = log.lock().unwrap();
    assert!(log.contains(&"on_lost:0:true:0@61".to_string()), "{log:?}");
    assert!(!log.iter().any(|s| s.starts_with("on_failed")), "{log:?}");
    let det = detection(d);
    assert_eq!(det["routed_to_dead"], 1);
    assert_eq!(det["failed_at_detect"], 0);
    assert_eq!(kinds(d, 1), vec![(61.0, "launch"), (74.0, "ready_join")]);
    assert_engine_empty(d);
}

/// `detect_s = 0` keeps the immediate path: no detect rows, no summary key, on_replica_lost at
/// the kill.
#[test]
fn zero_detect_s_is_the_immediate_path() {
    let (pol, log) = logged(drain(), false);
    let out = driver(fx(vec![active(Market::Spot)], vec![(0.0, 64, 2000)], 0.0), pol)
        .run()
        .unwrap();
    let d = &out.driver;
    assert_eq!(kinds(d, 0), vec![(1.0, "notice"), (1.0, "kill")]);
    assert_eq!(kinds(d, 1), vec![(1.0, "launch"), (14.0, "ready_join")]);
    assert!(crate::driver::outputs::detection_summary(&crate::driver::readout::RuntimeReadout::detect_stats(d)).is_none());
    assert!(log.lock().unwrap().contains(&"on_lost:0:true:1@1".to_string()));
}

/// At t = 1 one event hits both spot instances: instance 0 (slot 0) with zero lead, deferred to
/// t_d = 6; instance 1 with a 120 s notice. `on_member_notice(1)` at 1 tries to resubmit the
/// request held since instance 0's kill: the hold makes that a no-op (§3.2), and the request is
/// resubmitted only from `on_replica_lost` at its detection, 6, to the on-demand instance 2.
fn eager_resubmit() -> Script {
    Script::new("eager")
        .on_notice(|ctx, _, _, _| ctx.resubmit(&[RequestId("0/00000000".into())], ctx.now()))
        .on_lost(|ctx, lost| resubmit_now(ctx, lost_ids(lost)))
}

#[test]
fn held_failure_is_not_resubmitted_before_detection() {
    let fleet = vec![active(Market::Spot), active(Market::Spot), active(Market::OnDemand)];
    let mut f = fx(fleet, vec![(0.0, 64, 2000)], 5.0);
    f.notice = Some(Arc::new(LeadBySlot));
    let out = driver(f, eager_resubmit().boxed()).run().unwrap();
    let r = req_at(&out.driver, 0.0);
    assert_eq!(r.id.0, "0/00000000");
    assert_eq!(marks(r, "failed"), vec![1.0], "{:?}", r.recovery);
    assert_eq!(marks(r, "resubmit"), vec![6.0], "{:?}", r.recovery);
    assert_eq!(r.status, Status::Completed);
}

/// The pass in flight at the kill is cut at the kill in the outputs. One request A@0 keeps
/// instance 0 busy back to back from 0; the kill at 1 rolls the running pass back. A's gap
/// timeout (t_gap 5) ends it inside the window [1, 61), so nothing runs after the kill
/// (the replacement launched at 61 gets no work): the summed pass time is exactly 1 - 0 = 1,
/// not the rolled-back pass's scheduled end.
#[test]
fn killed_pass_is_cut_at_the_kill_not_at_detection() {
    let (pol, _log) = logged(drain(), false);
    let mut f = fx(vec![active(Market::Spot)], vec![(0.0, 64, 2000)], 60.0);
    f.t_gap = 5.0;
    let out = driver(f, pol).run().unwrap();
    let d = &out.driver;
    assert_eq!(req_at(d, 0.0).status, Status::TimedOut);
    assert_eq!(kinds(d, 0), vec![(1.0, "notice"), (1.0, "kill"), (61.0, "detect")]);
    let pass_time = d.observer().pass_time;
    assert!((pass_time - 1.0).abs() < 1e-9, "pass time {pass_time}");
}

/// A detection pending past `t_end` keeps the refund tail alive. t_end = 600, the zero-lead
/// kill is at 700 (in the tail, by the environment event), detect_s = 60: the detection at 760
/// must run and launch the replacement. (Without it the run stopped at 700.)
#[test]
fn pending_detection_keeps_the_idle_tail() {
    let (pol, log) = logged(drain(), false);
    let mut f = fx(vec![active(Market::Spot)], vec![(0.0, 64, 200)], 60.0);
    f.t_end = 600.0;
    f.events = vec![ev(1, 700.0, spot_pool(), 1.0)];
    let out = driver(f, pol).run().unwrap();
    let d = &out.driver;
    assert_eq!(kinds(d, 0), vec![(700.0, "notice"), (700.0, "kill"), (760.0, "detect")]);
    // Nothing is pending after the detection, so the idle tail ends before the replacement is
    // ready (773): only its launch is in the run.
    assert_eq!(kinds(d, 1), vec![(760.0, "launch")]);
    assert!(log.lock().unwrap().contains(&"on_lost:0:true:0@760".to_string()));
    assert!(out.sim_end >= 760.0, "{}", out.sim_end);
}

/// A kill just inside the refund horizon whose detection lands past it. t_end = 600, horizon
/// 3600 s, so the tail ends at 4200; the zero-lead kill is at 4190 and detect_s = 60 puts the
/// detection at 4250 > 4200: it must still run (and launch the replacement at 4250).
#[test]
fn detection_past_the_refund_horizon_is_processed() {
    let (pol, log) = logged(drain(), false);
    let mut f = fx(vec![active(Market::Spot)], vec![(0.0, 64, 200)], 60.0);
    f.t_end = 600.0;
    f.events = vec![ev(1, 4190.0, spot_pool(), 1.0)];
    let out = driver(f, pol).run().unwrap();
    let d = &out.driver;
    assert_eq!(kinds(d, 0), vec![(4190.0, "notice"), (4190.0, "kill"), (4250.0, "detect")]);
    assert_eq!(kinds(d, 1), vec![(4250.0, "launch")]);
    assert!(log.lock().unwrap().contains(&"on_lost:0:true:0@4250".to_string()));
}

/// An arrival exactly at the kill time (t = 1). Round robin over [worker 0 (spot), worker 1
/// (on-demand)]: A@0 → 0, B@0.5 → 1, C@1 → 0. The kill (§8.2 step 2) comes before arrivals at
/// the same t (step 7), so C is not in flight at the kill. With d = 5 the router still sees
/// worker 0: C parks on the dead replica and fails at detection, 6. With d = 0 worker 0 is gone
/// when C arrives: C goes to worker 1 and never fails; only A fails, at 1.
#[test]
fn arrival_at_the_kill_time_is_not_in_flight() {
    let reqs = || vec![(0.0, 64, 2000), (0.5, 64, 2000), (1.0, 64, 2000)];
    let fleet = || vec![active(Market::Spot), active(Market::OnDemand)];
    for (dly, c_fails) in [(5.0, vec![6.0]), (0.0, vec![])] {
        let (pol, _log) = logged(drain(), false);
        let out = driver(fx(fleet(), reqs(), dly), pol).run().unwrap();
        let d = &out.driver;
        assert_eq!(marks(req_at(d, 0.0), "failed"), vec![1.0], "d = {dly}");
        assert_eq!(marks(req_at(d, 0.5), "failed"), Vec::<f64>::new(), "d = {dly}");
        assert_eq!(marks(req_at(d, 1.0), "failed"), c_fails, "d = {dly}");
        if dly > 0.0 {
            let det = detection(d);
            assert_eq!(det["routed_to_dead"], 1);
            assert_eq!(det["failed_at_detect"], 1);
        }
        assert_no_dup_or_loss(d);
    }
}

/// Mixed notice and deferred kill in one event (arch §8.2 step 3 with §8.9). Fleet: spot slot 0
/// (zero lead, deferred kill, d = 5), spot slot 1 (120 s notice), on-demand; one sequence per
/// worker. Round robin at 0 sends r0..r5 to workers 0,1,2,0,1,2; r3, r4, r5 wait. At t = 1, r0
/// and r3 fail with worker 0 (held). Worker 1's waiting r4 is re-routed at the notice and
/// resubmitted at 1; the router still sees worker 0 (not yet detected) and round robin's next
/// slot is worker 0, so r4 parks there and fails at its detection, 6.
#[test]
fn notice_reroute_can_land_on_an_undetected_dead_replica() {
    let (pol, _log) = logged(drain(), false);
    let fleet = vec![active(Market::Spot), active(Market::Spot), active(Market::OnDemand)];
    let mut f = fx(fleet, (0..6).map(|_| (0.0, 64, 2000)).collect(), 5.0);
    f.notice = Some(Arc::new(LeadBySlot));
    f.max_num_seqs = 1;
    let out = driver(f, pol).run().unwrap();
    let d = &out.driver;
    let by_id = |n: usize| {
        d.requests()
            .iter()
            .find(|r| r.id.0 == format!("0/{n:08}"))
            .unwrap_or_else(|| panic!("no request {n}"))
    };
    assert_eq!(marks(by_id(0), "failed"), vec![1.0]);
    assert_eq!(marks(by_id(3), "failed"), vec![1.0]);
    let r4 = by_id(4);
    assert_eq!(marks(r4, "reroute"), vec![1.0], "{:?}", r4.recovery);
    assert_eq!(marks(r4, "failed"), vec![6.0], "{:?}", r4.recovery);
    let f4 = r4.recovery.iter().find(|m| m.kind == "failed").unwrap();
    assert_eq!(f4.instance, Some(InstanceId(0)));
    let det = detection(d);
    assert_eq!(det["routed_to_dead"], 1);
    assert_eq!(det["failed_at_detect"], 1);
    assert_no_dup_or_loss(d);
}

/// Notice lead by pool: spot zero (a deferred kill under `detect_s > 0`), on-demand 50 s.
struct LeadByPool;
impl NoticeModel for LeadByPool {
    fn notice(&self, ev: &PoolEvent, _: &InstanceSlot, _: u64) -> Notice {
        Notice {
            lead_s: if ev.pool == spot_pool() { 0.0 } else { 50.0 },
            action: spotlab_core::DeadlineAction::Terminate,
            early_signal_s: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum MigEv {
    Lost(Time),
    Mig(u64, spotlab_core::MigrationKind, Time),
}

/// At the on-demand notice (5) migrates one decode request to the spot instance's worker and,
/// from a timer at 5.5 (after that instance's hidden kill at 5.5), a second one.
struct MigToHidden {
    log: Arc<Mutex<Vec<MigEv>>>,
    dst: Option<spotlab_core::WorkerRef>,
    second: Option<RequestId>,
}

impl RecoveryPolicy for MigToHidden {
    fn name(&self) -> &'static str {
        "mig_to_hidden"
    }
    fn on_member_notice(&mut self, ctx: &mut dyn Ctx, _: Option<ExecutionKey>, inst: InstanceId, _: Time) {
        if self.dst.is_some() {
            return;
        }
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
        ctx.migrate(&reqs[0].id, dst);
        self.dst = Some(dst);
        self.second = Some(reqs[1].id.clone());
        ctx.set_timer(5.5, 1);
    }
    fn on_timer(&mut self, ctx: &mut dyn Ctx, _: u64) {
        ctx.migrate(self.second.as_ref().unwrap(), self.dst.unwrap());
    }
    fn on_replica_lost(&mut self, ctx: &mut dyn Ctx, lost: &ReplicaLost) {
        self.log.lock().unwrap().push(MigEv::Lost(ctx.now()));
        let ids: Vec<_> = lost.failures.iter().map(|f| f.id.clone()).collect();
        ctx.drop_requests(&ids);
    }
    fn on_request_failed(&mut self, ctx: &mut dyn Ctx, failed: &[FailedInfo]) {
        let ids: Vec<_> = failed.iter().map(|f| f.id.clone()).collect();
        ctx.drop_requests(&ids);
    }
    fn on_migration(&mut self, ctx: &mut dyn Ctx, ev: &MigrationReport) {
        self.log.lock().unwrap().push(MigEv::Mig(ev.id.0, ev.kind.clone(), ctx.now()));
    }
}

/// Review finding 4 (spec §3.3): migration reports caused by a hidden kill wait for its
/// detection. Fleet: on-demand (noticed at 5, 50 s lead) and spot (zero-lead kill at 5.5,
/// detect_s = 20, so t_d = 25.5). Migration 0 (begun at 5, a ~1 s copy at 1e8 B/s) is in
/// flight when its destination dies; migration 1 is issued at 5.5 to the masked destination.
/// Both abort `DestKilled`, and both reports reach `on_migration` at 25.5, after
/// `on_replica_lost` (before the fix: at 5.5, the second as an immediate `Precondition`).
#[test]
fn migration_reports_of_a_hidden_dest_kill_wait_for_detection() {
    let log: Arc<Mutex<Vec<MigEv>>> = Arc::default();
    let f = Fx {
        fleet: vec![active(Market::OnDemand), active(Market::Spot)],
        events: vec![ev(1, 5.0, od_pool(), 1.0), ev(2, 5.5, spot_pool(), 1.0)],
        reqs: (0..8).map(|k| (0.01 * k as f64, 3000, 4000)).collect(),
        t_end: 100.0,
        net: Some((1e8, 1e8, 1e12)),
        nic_handoff: true,
        notice: Some(Arc::new(LeadByPool)),
        kv_blocks: 4096,
        detect_s: 20.0,
        ..Fx::default()
    };
    let p = MigToHidden { log: log.clone(), dst: None, second: None };
    driver(f, Box::new(p)).run().unwrap();
    let log = log.lock().unwrap().clone();
    let lost_at = log
        .iter()
        .position(|e| *e == MigEv::Lost(25.5))
        .unwrap_or_else(|| panic!("no on_replica_lost at t_d: {log:?}"));
    let aborts: Vec<(usize, u64, spotlab_core::AbortReason, Time)> = log
        .iter()
        .enumerate()
        .filter_map(|(i, e)| match e {
            MigEv::Mig(id, spotlab_core::MigrationKind::Aborted { reason, .. }, now) => {
                Some((i, *id, *reason, *now))
            }
            _ => None,
        })
        .collect();
    assert_eq!(aborts.iter().map(|a| a.1).collect::<Vec<_>>(), vec![0, 1], "{log:?}");
    for (i, _, reason, now) in aborts {
        assert_eq!(reason, spotlab_core::AbortReason::DestKilled, "{log:?}");
        assert_eq!(now, 25.5, "held until detection: {log:?}");
        assert!(i > lost_at, "after on_replica_lost: {log:?}");
    }
}

/// Review finding 6 (spec §3.3 / §7 choice 3): a hidden kill keeps its CRN slot until
/// detection. Spot slot 0 dies with zero lead at 1 (t_d = 6); spot slot 1 is noticed at 1 and
/// replaced at the notice: the replacement takes slot 2, not the hidden victim's slot 0. The
/// victim's own replacement, launched at its detection, reuses slot 0.
#[test]
fn hidden_kill_keeps_its_crn_slot_until_detection() {
    let fleet = vec![active(Market::Spot), active(Market::Spot), active(Market::OnDemand)];
    let mut f = fx(fleet, vec![(0.0, 64, 2000)], 5.0);
    f.notice = Some(Arc::new(LeadBySlot));
    let d = driver(f, Box::new(Drain::new(ReplaceAt::Notice))).run().unwrap().driver;
    let replacement_of = |victim: u64| {
        d.instances()
            .find(|i| i.cause_instance == Some(InstanceId(victim)))
            .unwrap_or_else(|| panic!("no replacement of instance {victim}"))
    };
    let r1 = replacement_of(1);
    assert_eq!(kinds(&d, r1.id().0)[0], (1.0, "launch"));
    assert_eq!(r1.phys.market, Market::Spot);
    assert_eq!(r1.phys.slot.slot, 2, "slot 0 is held by the undetected victim");
    let r0 = replacement_of(0);
    assert_eq!(kinds(&d, r0.id().0)[0], (6.0, "launch"));
    assert_eq!(r0.phys.slot.slot, 0, "freed at detection");
}
