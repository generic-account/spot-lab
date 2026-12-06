//! Detection delay of zero-lead kills of legacy roles (arch §8.9), hand-calculated.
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
    d.detection_summary().expect("summary.detection with detect_s > 0")
}

/// A lone request in flight at the kill fails at t_k = 1, is held, and reaches the policy with
/// the kill at t_d = 6; the replacement launches at 6 and is ready at 19. The instance's
/// lifetime (and so its bill) ends at the kill.
#[test]
fn lone_request_in_flight_at_kill_reaches_policy_at_detection() {
    let (pol, log) = logged(Drain::default(), false);
    let out = driver(fx(vec![active(Market::Spot)], vec![(0.0, 64, 2000)], 5.0), pol)
        .run()
        .unwrap();
    let d = &out.driver;
    assert_eq!(kinds(d, 0), vec![(1.0, "notice"), (1.0, "kill"), (6.0, "detect")]);
    assert_eq!(kinds(d, 1), vec![(6.0, "launch"), (19.0, "ready_join")]);
    let r = req_at(d, 0.0);
    assert_eq!(marks(r, "failed"), vec![1.0]);
    let log = log.lock().unwrap();
    let k = log.iter().position(|s| s.starts_with("on_kill:")).unwrap();
    assert_eq!(log[k], "on_kill:0:true:1@6", "{log:?}");
    assert_eq!(log[k + 1], "on_failed:1:Some(WorkerKilled)@6", "{log:?}");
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
    let (pol, log) = logged(Drain::default(), false);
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
    assert!(log.contains(&"on_kill:0:true:2@6".to_string()), "{log:?}");
    assert!(log.contains(&"on_failed:2:Some(WorkerKilled)@6".to_string()), "{log:?}");
    assert!(!log.iter().any(|s| s.starts_with("on_kill") && !s.ends_with("@6")), "{log:?}");
    let det = detection(d);
    assert_eq!(det["routed_to_dead"], 1);
    assert_eq!(det["failed_at_detect"], 1);
    assert_eq!(kinds(d, 2), vec![(6.0, "launch"), (19.0, "ready_join")]);
    assert_no_dup_or_loss(d);
}

/// Timeouts inside the window [1, 61): A (in flight at the kill, first token delivered) is held
/// and its gap timeout (last commit + 5 < 61) ends it; B@2 is parked on the dead replica and
/// abandons at 2 + 10 = 12, leaving the inbox at once. At 61 nothing is left for the policy:
/// `on_kill` reports no failures and `on_failed` is not called.
#[test]
fn timeouts_during_window_stay_final() {
    let (pol, log) = logged(Drain::default(), false);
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
    assert!(log.contains(&"on_kill:0:true:0@61".to_string()), "{log:?}");
    assert!(!log.iter().any(|s| s.starts_with("on_failed")), "{log:?}");
    let det = detection(d);
    assert_eq!(det["routed_to_dead"], 1);
    assert_eq!(det["failed_at_detect"], 0);
    assert_eq!(kinds(d, 1), vec![(61.0, "launch"), (74.0, "ready_join")]);
    assert_engine_empty(d);
}

/// `detect_s = 0` keeps the immediate path: no detect rows, no summary key, on_kill at the kill.
#[test]
fn zero_detect_s_is_the_immediate_path() {
    let (pol, log) = logged(Drain::default(), false);
    let out = driver(fx(vec![active(Market::Spot)], vec![(0.0, 64, 2000)], 0.0), pol)
        .run()
        .unwrap();
    let d = &out.driver;
    assert_eq!(kinds(d, 0), vec![(1.0, "notice"), (1.0, "kill")]);
    assert_eq!(kinds(d, 1), vec![(1.0, "launch"), (14.0, "ready_join")]);
    assert!(d.detection_summary().is_none());
    assert!(log.lock().unwrap().contains(&"on_kill:0:true:1@1".to_string()));
}

/// At t = 1 one event hits both spot instances: instance 0 (slot 0) with zero lead, deferred to
/// t_d = 6; instance 1 with a 120 s notice. `on_notice(1)` at 1 tries to resubmit the request
/// held since instance 0's kill: the hold makes that a no-op, and the request is resubmitted only
/// from `on_failed` at its detection, 6, to the on-demand instance 2.
struct EagerResubmit;
impl RecoveryPolicy for EagerResubmit {
    fn name(&self) -> &'static str {
        "eager"
    }
    fn on_notice(&mut self, ctx: &mut dyn Ctx, _: InstanceId, _: Time) {
        ctx.resubmit(&[RequestId("0/00000000".into())], ctx.now());
    }
    fn on_kill(&mut self, _: &mut dyn Ctx, _: InstanceId, _: &[RequestId], _: bool) {}
    fn on_failed(&mut self, ctx: &mut dyn Ctx, failed: &[FailedInfo]) {
        let ids: Vec<_> = failed.iter().map(|f| f.id.clone()).collect();
        ctx.resubmit(&ids, ctx.now());
    }
    fn on_ready(&mut self, _: &mut dyn Ctx, _: InstanceId) {}
}

#[test]
fn held_failure_is_not_resubmitted_before_detection() {
    let fleet = vec![active(Market::Spot), active(Market::Spot), active(Market::OnDemand)];
    let mut f = fx(fleet, vec![(0.0, 64, 2000)], 5.0);
    f.notice = Some(Arc::new(LeadBySlot));
    let out = driver(f, Box::new(EagerResubmit)).run().unwrap();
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
    let (pol, _log) = logged(Drain::default(), false);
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
    let (pol, log) = logged(Drain::default(), false);
    let mut f = fx(vec![active(Market::Spot)], vec![(0.0, 64, 200)], 60.0);
    f.t_end = 600.0;
    f.events = vec![ev(1, 700.0, spot_pool(), 1.0)];
    let out = driver(f, pol).run().unwrap();
    let d = &out.driver;
    assert_eq!(kinds(d, 0), vec![(700.0, "notice"), (700.0, "kill"), (760.0, "detect")]);
    // Nothing is pending after the detection, so the idle tail ends before the replacement is
    // ready (773): only its launch is in the run.
    assert_eq!(kinds(d, 1), vec![(760.0, "launch")]);
    assert!(log.lock().unwrap().contains(&"on_kill:0:true:0@760".to_string()));
    assert!(out.sim_end >= 760.0, "{}", out.sim_end);
}
