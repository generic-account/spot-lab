//! WP R3 (availability.md rev. 7, §7 R3 row): refusal probes and details, drain completion
//! (§3.5.4), typed notes, `summary.{availability, fleet_mix, event_stream, subwindows}` (§5).

use std::collections::BTreeMap;

use serde_json::Value;
use sha2::{Digest, Sha256};
use spotlab_core::env::{DurationDist, Trigger, WindowParams, WindowStart};
use spotlab_core::{
    LaunchDecision, LaunchKey, LaunchOutcome, LaunchPurpose, LaunchRequest, NoteReason, PolicyNote, RebalanceTransition,
    RecoveryOutcome, RecoveryPhase, WindowOutcome,
};

use super::*;

// ---------------------------------------------------------------------------------------------
// fixtures

/// A scripted policy for driver mechanics: drains, terminates, launches and notes at timers,
/// drains at `on_ready`, and (with `track`) terminates on `on_drained`.
#[derive(Default)]
struct Tracker {
    track: bool,
    log: Log,
    /// Timer tag → instances to drain.
    timer_drains: BTreeMap<u64, Vec<u64>>,
    timer_worker_kills: BTreeMap<u64, Vec<u64>>,
    /// Timer tag → instances to terminate.
    timer_terminates: BTreeMap<u64, Vec<u64>>,
    /// Timer tag → standbys to promote (after that timer's drains).
    timer_promotes: BTreeMap<u64, Vec<u64>>,
    /// Timer tag → an active launch in this market.
    timer_launch: BTreeMap<u64, Market>,
    /// Drained at the first `on_ready`, followed by `set_timer(now, 99)`.
    ready_drains: Vec<u64>,
    /// `on_drained(a)` also terminates these.
    drained_terminates: BTreeMap<u64, Vec<u64>>,
    /// Timer tag that calls `set_timer(NaN)` / `fail`.
    nan_timer: Option<u64>,
    fail_timer: Option<u64>,
    /// `on_drained` also launches an on-demand instance, then arms `set_timer(now, 98)`.
    drained_launch_timer: bool,
    /// `on_drained` leaves the instance alive (no terminate).
    drained_keep: bool,
    ready_done: bool,
}

impl RecoveryPolicy for Tracker {
    fn name(&self) -> &'static str {
        "tracker"
    }
    fn on_notice(&mut self, _: &mut dyn Ctx, _: InstanceId, _: Time) {}
    fn on_kill(&mut self, _: &mut dyn Ctx, _: InstanceId, _: &[RequestId], _: bool) {}
    fn on_ready(&mut self, ctx: &mut dyn Ctx, inst: InstanceId) {
        self.log.lock().unwrap().push(format!("on_ready:{}@{}", inst.0, ctx.now()));
        if !self.ready_done && !self.ready_drains.is_empty() {
            self.ready_done = true;
            for &i in &self.ready_drains {
                ctx.drain(InstanceId(i));
            }
            let now = ctx.now();
            ctx.set_timer(now, 99);
        }
    }
    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        self.log.lock().unwrap().push(format!("on_timer:{tag}@{}", ctx.now()));
        for &i in self.timer_drains.get(&tag).into_iter().flatten() {
            ctx.drain(InstanceId(i));
        }
        for &i in self.timer_worker_kills.get(&tag).into_iter().flatten() {
            ctx.kill_workers(InstanceId(i));
        }
        for &i in self.timer_terminates.get(&tag).into_iter().flatten() {
            ctx.terminate(InstanceId(i));
        }
        for &i in self.timer_promotes.get(&tag).into_iter().flatten() {
            ctx.promote_standby(InstanceId(i));
        }
        if let Some(&m) = self.timer_launch.get(&tag) {
            ctx.launch(LaunchRequest {
                role: Role::Aggregated,
                instance_type: TY.into(),
                market: m,
                standby: false,
                weights_resident: false,
                purpose: LaunchPurpose::Replacement,
            });
        }
        if self.nan_timer == Some(tag) {
            ctx.set_timer(f64::NAN, 5);
        }
        if self.fail_timer == Some(tag) {
            ctx.fail("boom".into());
        }
    }
    fn on_drained(&mut self, ctx: &mut dyn Ctx, inst: InstanceId) {
        self.log.lock().unwrap().push(format!("on_drained:{}@{}", inst.0, ctx.now()));
        let v = ctx.instance(inst).unwrap();
        assert!(v.draining_since.is_some(), "view exposes draining_since");
        if !self.drained_keep {
            ctx.terminate(inst);
        }
        for &i in self.drained_terminates.get(&inst.0).into_iter().flatten() {
            ctx.terminate(InstanceId(i));
        }
        if self.drained_launch_timer {
            ctx.launch(LaunchRequest {
                role: Role::Aggregated,
                instance_type: TY.into(),
                market: Market::OnDemand,
                standby: false,
                weights_resident: false,
                purpose: LaunchPurpose::Replacement,
            });
            let now = ctx.now();
            ctx.set_timer(now, 98);
        }
    }
    fn wants_drained(&self) -> bool {
        self.track
    }
    fn set_role_targets(&mut self, targets: &BTreeMap<Role, u32>) {
        self.log.lock().unwrap().push(format!("targets:{targets:?}"));
    }
}

/// R3 review minor: the policy gets the recorder's N_target (warm non-standby, both markets) once,
/// at construction, before any callback.
#[test]
fn policy_gets_role_targets_at_construction() {
    let (p, log) = tracker(|_| {});
    let fleet = vec![active(Market::Spot), active(Market::OnDemand), standby(Market::Spot)];
    let d = driver(Fx { fleet, ..Fx::default() }, p);
    assert_eq!(lines(&log), vec!["targets:{Aggregated: 2}".to_string()]);
    assert_eq!(d.n_target.get(&Role::Aggregated), Some(&2));
}

fn tracker(f: impl FnOnce(&mut Tracker)) -> (Box<dyn RecoveryPolicy>, Log) {
    let mut t = Tracker::default();
    f(&mut t);
    let log = t.log.clone();
    (Box::new(t), log)
}

/// Pushes a policy timer `tag` at `t` (subject none) before the run.
fn timer(d: &mut Driver, t: Time, tag: u64) {
    d.ext_push(t, C_TIMER, 0, Ext::Timer { tag, subject: None });
}

fn lines(log: &Log) -> Vec<String> {
    log.lock().unwrap().clone()
}

fn at(log: &[String], pat: &str) -> usize {
    log.iter().position(|s| s == pat).unwrap_or_else(|| panic!("{pat:?} not in {log:#?}"))
}

/// Episode-window availability: `trigger`, one parameter set "pooled" of `dist`, scale 1.
fn windowed(trigger: Trigger, dist: DurationDist, od_in_spot_window: Option<f64>) -> Box<dyn spotlab_core::Availability> {
    let params = WindowParams {
        trigger,
        overlap: Default::default(),
        scale: 1.0,
        sets: [("pooled".into(), dist)].into_iter().collect(),
        default_set: Some("pooled".into()),
        pool_map: BTreeMap::new(),
        shock_coupled: false,
    };
    let spec = WindowedSpec {
        nominal_lead_s: 120.0,
        window_start: WindowStart::Event,
        fallback: Default::default(),
        spot: Default::default(),
        on_demand: Default::default(),
        respect_cap: true,
        params: Some(params),
        od_in_spot_window,
    };
    Box::new(Windowed::new(spec, 42, (0.0, 2000.0)).unwrap())
}

fn one_k() -> DurationDist {
    DurationDist::Empirical { samples_s: vec![1000.0] }
}

fn rows<'a>(d: &'a Driver, kind: &str) -> Vec<&'a InstanceEvent> {
    d.instance_events().iter().filter(|e| e.kind == kind).collect()
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

// ---------------------------------------------------------------------------------------------
// refusal probe and launch_unavailable details (§3.4, §5)

fn probe_fx(probe: Option<f64>) -> Fx {
    Fx {
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        events: vec![ev(1, 100.0, spot_pool(), 1.0)],
        t_end: 2000.0,
        availability: Some(windowed(Trigger::EveryEvent, one_k(), None)),
        probe_s: probe,
        avail_out: AvailOutputs { details: true, ..Default::default() },
        ..Fx::default()
    }
}

/// The window opens at the notice (100) and ends at 100 + 120 + 1000 = 1220. A refused
/// replacement at the kill (220) is told `until = now + 180` and probes every 180 s; the first
/// probe after 1220 (1300) launches. Each row carries the true end, the probe time, the reason,
/// the opener and the namespace.
#[test]
fn refusals_probe_every_180_s_with_details() {
    let d = driver(probe_fx(Some(180.0)), Box::<Drain>::default()).run().unwrap().driver;
    let ts: Vec<f64> = rows(&d, "launch_unavailable").iter().map(|e| e.t).collect();
    assert_eq!(ts, vec![220.0, 400.0, 580.0, 760.0, 940.0, 1120.0]);
    for e in rows(&d, "launch_unavailable") {
        let x = &e.details;
        assert_eq!(f(&x["until_s"]), 1220.0, "{x}");
        assert_eq!(f(&x["retry_at_s"]), e.t + 180.0, "{x}");
        assert_eq!(x["reason"], "window");
        assert_eq!(x["window_event_id"], 1);
        assert_eq!(x["key_ns"], "active:aggregated");
    }
    let launches: Vec<f64> = rows(&d, "launch").iter().map(|e| e.t).collect();
    assert_eq!(launches, vec![1300.0]);
    // Review minor: without `unavailable.params` the refusal rows keep the legacy keys only.
    let legacy = Fx { avail_out: AvailOutputs::default(), ..probe_fx(None) };
    let l = driver(legacy, Box::<Drain>::default()).run().unwrap().driver;
    let keys: Vec<Vec<String>> =
        rows(&l, "launch_unavailable").iter().map(|e| e.details.as_object().unwrap().keys().cloned().collect()).collect();
    assert!(!keys.is_empty());
    assert!(keys.iter().all(|k| k == &["attempt", "cause_instance", "pool", "slot", "until_s"]), "{keys:?}");
    // details.window of the opener; summary.availability counters.
    let w = &rows(&d, "pool_event")[0].details["window"];
    assert_eq!(w["outcome"], "opened");
    assert_eq!((f(&w["start_s"]), f(&w["end_s"]), f(&w["end1_s"]), f(&w["d_s"])), (100.0, 1220.0, 1220.0, 1000.0));
    assert_eq!(w["set"], "pooled");
    let a = d.artifacts(false);
    let c = &a.summary["availability"]["per_pool"][spot_pool().to_string()];
    assert_eq!(c["events_window"], 1);
    assert_eq!(c["opened_run"], 1);
    assert_eq!(c["refusals_window"], 6);
    assert_eq!(c["refusals_run"], 6);
    // One entry per summary.per_pool pool, the instantiated on-demand pool (no events) included.
    let keys = |v: &Value| v.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
    assert_eq!(keys(&a.summary["availability"]["per_pool"]), keys(&a.summary["per_pool"]));
    assert!(keys(&a.summary["per_pool"]).iter().any(|k| k.ends_with("|on_demand")));
    // ... also with an explicit pool universe that omits the instantiated on-demand market.
    let mut d = driver(probe_fx(Some(180.0)), Box::<Drain>::default());
    d.p.pool_universe = vec![spot_pool()];
    let a = d.run().unwrap().driver.artifacts(false);
    assert_eq!(keys(&a.summary["availability"]["per_pool"]), keys(&a.summary["per_pool"]));
    assert!(a.summary["availability"]["per_pool"].get(od_pool().to_string()).is_some());
    assert_eq!(f(&c["coverage_s_window"]), 1120.0);
    let od = &a.summary["availability"]["per_pool"][od_pool().to_string()];
    assert_eq!(od["events_run"], 0);
    // The oracle: the true end, one refusal, the launch at 1220.
    let d = driver(probe_fx(None), Box::<Drain>::default()).run().unwrap().driver;
    let r = rows(&d, "launch_unavailable");
    assert_eq!(r.len(), 1);
    assert_eq!(f(&r[0].details["retry_at_s"]), 1220.0);
    assert_eq!(rows(&d, "launch").iter().map(|e| e.t).collect::<Vec<_>>(), vec![1220.0]);
}

/// Refusal reasons: a window refuses spot; with `od_in_spot_window` the on-demand fallback is
/// refused too (`od_in_spot_window`, attributed to the spot opener); a failed launch draw is
/// `launch_draw` without an opener.
#[test]
fn refusal_reasons() {
    let mut fx = probe_fx(Some(180.0));
    fx.availability = Some(windowed(Trigger::EveryEvent, one_k(), Some(0.0)));
    let d = driver(fx, Box::new(OverprovisionFallback::new(true))).run().unwrap().driver;
    let r = rows(&d, "launch_unavailable");
    assert_eq!(r[0].details["reason"], "window");
    assert_eq!(r[1].details["reason"], "od_in_spot_window");
    assert_eq!(r[1].details["window_event_id"], 1);
    assert!(r[1].details["pool"].as_str().unwrap().ends_with("|on_demand"));
    // launch draw: spot never available, no windows.
    let mut fx = probe_fx(Some(180.0));
    let spec = WindowedSpec {
        nominal_lead_s: 120.0,
        window_start: WindowStart::Event,
        fallback: Default::default(),
        spot: spotlab_core::env::LaunchParams { p_available: 0.0, delay_s: 0.0, retry_s: 60.0 },
        on_demand: Default::default(),
        respect_cap: true,
        params: Some(WindowParams {
            trigger: Trigger::ReferenceLoss { n_ref: 1 },
            overlap: Default::default(),
            scale: 1.0,
            sets: [("pooled".into(), one_k())].into_iter().collect(),
            default_set: Some("pooled".into()),
            pool_map: BTreeMap::new(),
            shock_coupled: false,
        }),
        od_in_spot_window: None,
    };
    fx.availability = Some(Box::new(Windowed::new(spec, 42, (0.0, 2000.0)).unwrap()));
    fx.events = Vec::new();
    fx.t_end = 500.0;
    let (p, _) = tracker(|t| {
        t.timer_launch.insert(1, Market::Spot);
    });
    let mut d = driver(fx, p);
    timer(&mut d, 10.0, 1);
    let d = d.run().unwrap().driver;
    let r = rows(&d, "launch_unavailable");
    assert_eq!(r.len(), 1);
    let first = r.iter().find(|e| e.details["reason"] == "launch_draw").expect("a launch_draw refusal");
    assert!(first.details["window_event_id"].is_null());
}

/// `details.window` is a function of (seed, pool, events) only: two candidates with different
/// policies and fleets see the same window outcomes, event by event.
#[test]
fn window_details_are_common_random_numbers() {
    let evs: Vec<PoolEvent> = (0..12).map(|k| ev(k + 1, 50.0 + 137.0 * k as f64, spot_pool(), 0.3)).collect();
    let run = |fleet: Vec<FleetEntry>, p: Box<dyn RecoveryPolicy>| {
        let fx = Fx {
            fleet,
            events: evs.clone(),
            t_end: 2000.0,
            availability: Some(windowed(
                Trigger::ReferenceLoss { n_ref: 4 },
                DurationDist::Lognormal { mu: 5.0, sigma: 1.0 },
                None,
            )),
            probe_s: Some(180.0),
            avail_out: AvailOutputs { details: true, ..Default::default() },
            ..Fx::default()
        };
        let d = driver(fx, p).run().unwrap().driver;
        d.events.iter().filter(|e| e.kind == "pool_event").map(|e| e.details["window"].clone()).collect::<Vec<_>>()
    };
    let a = run(vec![active(Market::Spot), active(Market::OnDemand)], Box::<Drain>::default());
    let b = run(vec![active(Market::Spot), active(Market::Spot), active(Market::Spot)], Box::<Replay>::default());
    assert_eq!(a.len(), 12);
    assert_eq!(a, b);
    let kinds: std::collections::BTreeSet<_> = a.iter().map(|w| w["outcome"].as_str().unwrap().to_string()).collect();
    assert!(kinds.contains("opened") && kinds.len() >= 2, "{kinds:?}");
}

// ---------------------------------------------------------------------------------------------
// error channel (§3.5.3, rev. 7)

#[test]
fn set_timer_nan_and_fail_are_policy_errors() {
    for nan in [true, false] {
        let (p, _) = tracker(|t| {
            if nan {
                t.nan_timer = Some(1);
            } else {
                t.fail_timer = Some(1);
            }
        });
        let mut d = driver(Fx { t_end: 4000.0, ..Fx::default() }, p);
        timer(&mut d, 3600.0, 1);
        let e = d.run().err().expect("policy error");
        assert!(e.starts_with("policy error:"), "{e}");
        if !nan {
            assert!(e.contains("boom"), "{e}");
        }
    }
}

// ---------------------------------------------------------------------------------------------
// drain completion (§3.5.4)

/// Test 1: a busy instance drained at a timer retires when its last request completes (an engine
/// step, no external event then): `on_drained` and the terminate happen at that t, once.
#[test]
fn drained_isolated_retirement() {
    let (p, log) = tracker(|t| {
        t.track = true;
        t.timer_drains.insert(1, vec![0]);
    });
    let mut d = driver(Fx { reqs: busy_reqs(6, 0.0, 0.2), ..Fx::default() }, p);
    timer(&mut d, 1.0, 1);
    let d = d.run().unwrap().driver;
    assert_no_dup_or_loss(&d);
    let log = lines(&log);
    let ds: Vec<&String> = log.iter().filter(|s| s.starts_with("on_drained:")).collect();
    assert_eq!(ds.len(), 1, "{log:#?}");
    let t: f64 = ds[0].split('@').nth(1).unwrap().parse().unwrap();
    let last = d
        .requests()
        .iter()
        .filter(|r| r.instance == Some(InstanceId(0)))
        .filter_map(|r| r.completion_t)
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(last > 1.0, "instance 0 still had work at the drain");
    assert!(t >= last, "on_drained at {t} before its last completion {last}");
    let i0 = d.instances().find(|i| i.id() == InstanceId(0)).unwrap();
    assert_eq!(i0.end, Some((t, EndKind::UserTerminate)));
    // No external event at t: the wake came from the engine step.
    assert!(!log.iter().any(|s| s.starts_with("on_timer:") && s.ends_with(&format!("@{t}"))));
    assert!(pos(&d.trace, "drained:0") < pos(&d.trace, "on_drained:0"));
}

/// Test 2 and the step-6a batch: `on_ready` at t drains three idle instances and arms a timer at
/// t. The barrier absorbs the retirements, so both live completions are dispatched at t before
/// the timer, once each; the third, terminated by the first `on_drained`, is a stale wake
/// consumed without a callback.
#[test]
fn drained_during_external_step_before_same_t_timer() {
    let (p, log) = tracker(|t| {
        t.track = true;
        t.timer_launch.insert(1, Market::OnDemand);
        t.ready_drains = vec![0, 1, 2];
        t.drained_terminates.insert(0, vec![2]);
    });
    let mut d = driver(
        Fx { fleet: vec![active(Market::Spot), active(Market::Spot), active(Market::Spot)], ..Fx::default() },
        p,
    );
    timer(&mut d, 1.0, 1);
    let d = d.run().unwrap().driver;
    let log = lines(&log);
    let tr = "14"; // launch at 1 + boot 5 + load 3 + init 5
    let r = at(&log, &format!("on_ready:3@{tr}"));
    let a = at(&log, &format!("on_drained:0@{tr}"));
    let b = at(&log, &format!("on_drained:1@{tr}"));
    let tm = at(&log, &format!("on_timer:99@{tr}"));
    assert!(r < a && a < b && b < tm, "{log:#?}");
    assert!(!log.iter().any(|s| s.starts_with("on_drained:2")), "{log:#?}");
    for id in [0, 1, 2] {
        let i = d.instances().find(|i| i.id() == InstanceId(id)).unwrap();
        assert_eq!(i.end, Some((14.0, EndKind::UserTerminate)));
    }
    assert!(d.ext.is_empty() || d.ext.keys().all(|k| k.1 != C_DRAINED));
}

/// Review M1: an `on_drained` callback that launches with zero pending and boot delays (a same-t stage
/// key ahead of the timer class) and arms a timer at t: the due timer still runs in that pass,
/// before the new instance's first stage and before step 7.
#[test]
fn drained_callback_stage_does_not_defer_due_timer() {
    let (p, log) = tracker(|t| {
        t.track = true;
        t.timer_drains.insert(1, vec![0]);
        t.drained_launch_timer = true;
    });
    let lifecycle = Lifecycle { pending_s: 0.0, boot_s: 0.0, ..Fx::default().lifecycle };
    let mut d = driver(Fx { lifecycle, ..Fx::default() }, p);
    timer(&mut d, 1.0, 1);
    let d = d.run().unwrap().driver;
    let log = lines(&log);
    assert!(at(&log, "on_drained:0@1") < at(&log, "on_timer:98@1"), "{log:#?}");
    let new = d.instances().map(|i| i.id().0).max().unwrap();
    let stage = d.trace.iter().position(|s| s.starts_with(&format!("stage:{new}:"))).expect("stage");
    assert!(pos(&d.trace, "timer:98") < stage, "{:#?}", d.trace);
}

/// Review M2: a tracked drain fences startup. A pending launch (no replica yet) and a booting
/// one are drained; `on_drained` keeps both alive. Their pending stages are void: the pending
/// one never gets replicas, neither ever joins, and each completion is reported once.
#[test]
fn drained_fences_pending_and_starting_launches() {
    for (pending_s, drain_t) in [(10.0, 2.0), (0.0, 3.0)] {
        let (p, log) = tracker(|t| {
            t.track = true;
            t.drained_keep = true;
            t.timer_launch.insert(1, Market::OnDemand);
            t.timer_drains.insert(2, vec![2]);
        });
        let fx = Fx { lifecycle: Lifecycle { pending_s, ..Fx::default().lifecycle }, ..Fx::default() };
        assert_eq!(fx.fleet.len(), 2, "the launch is instance 2");
        let mut d = driver(fx, p);
        timer(&mut d, 1.0, 1);
        timer(&mut d, drain_t, 2);
        let d = d.run().unwrap().driver;
        let log = lines(&log);
        let ds: Vec<&String> = log.iter().filter(|s| s.starts_with("on_drained:")).collect();
        assert_eq!(ds.len(), 1, "{log:#?}");
        assert!(!log.iter().any(|s| s.starts_with("on_ready:2")), "{log:#?}");
        let i2 = d.instances().find(|i| i.id() == InstanceId(2)).unwrap();
        let workers = d.inst_workers(i2.id());
        assert!(i2.end.is_none() && workers.is_empty(), "{workers:?}");
        if pending_s > 0.0 {
            assert!(!d.trace.iter().any(|s| s.starts_with("stage:2:")), "{:#?}", d.trace);
            assert_eq!(ds[0], &format!("on_drained:2@{drain_t}"));
        }
        assert!(!d.trace.iter().any(|s| s.starts_with("joined:")));
    }
}

/// Confirmation review M1: a tracked drain is terminal except for terminate. Promoting a drained
/// standby (resident: PromoteDone would join retired replicas; nonresident: a weight load for no
/// worker) or one drained earlier in the same callback is a policy error, with no new stage.
#[test]
fn drained_standby_cannot_be_promoted() {
    for (resident, same_callback) in [(true, false), (false, false), (true, true), (false, true)] {
        let (p, log) = tracker(|t| {
            t.track = true;
            t.drained_keep = true;
            t.timer_drains.insert(1, vec![1]);
            t.timer_promotes.insert(if same_callback { 1 } else { 2 }, vec![1]);
        });
        let sb = FleetEntry { weights_resident: resident, ..standby(Market::Spot) };
        let fx = Fx {
            fleet: vec![active(Market::Spot), sb],
            lifecycle: Lifecycle { standby_weights_resident: resident, ..Fx::default().lifecycle },
            ..Fx::default()
        };
        let mut d = driver(fx, p);
        timer(&mut d, 20.0, 1);
        timer(&mut d, 30.0, 2);
        let e = d.run().err().unwrap_or_else(|| panic!("promotion accepted (resident {resident})"));
        assert!(e.starts_with("policy error: promote_standby(1)") && e.contains("draining"), "{e}");
        if !same_callback {
            assert!(lines(&log).iter().any(|s| s.starts_with("on_drained:1@20")), "{:#?}", lines(&log));
        }
    }
}

/// R4 follow-up: reject worker kills on draining and drained instances, including when the
/// drain is buffered earlier in the same callback.
#[test]
fn tracked_draining_or_drained_workers_cannot_be_killed() {
    for (same_callback, busy) in [(true, false), (false, false), (false, true)] {
        let (p, log) = tracker(|t| {
            t.track = true;
            t.drained_keep = true;
            t.timer_drains.insert(1, vec![0]);
            t.timer_worker_kills.insert(if same_callback { 1 } else { 2 }, vec![0]);
        });
        let reqs = if busy { busy_reqs(6, 0.0, 0.2) } else { vec![] };
        let mut d = driver(Fx { reqs, ..Fx::default() }, p);
        timer(&mut d, 1.0, 1);
        timer(&mut d, 1.001, 2);
        let err = d.run().err().expect("worker kill rejected");
        assert!(err.starts_with("policy error: kill_workers(0)") && err.contains("draining"), "{err}");
        if !same_callback {
            assert_eq!(lines(&log).iter().any(|s| s.starts_with("on_drained:0")), !busy);
        }
    }
}

/// Test 4: a terminate (`killed: true`) of a draining instance never yields `on_drained`.
#[test]
fn drained_never_after_a_kill() {
    let (p, log) = tracker(|t| {
        t.track = true;
        t.timer_drains.insert(1, vec![0]);
        t.timer_terminates.insert(2, vec![0]);
    });
    let mut d = driver(Fx { reqs: busy_reqs(6, 0.0, 0.2), ..Fx::default() }, p);
    timer(&mut d, 1.0, 1);
    timer(&mut d, 1.5, 2);
    let d = d.run().unwrap().driver;
    assert!(!lines(&log).iter().any(|s| s.starts_with("on_drained")));
    assert!(!d.trace.iter().any(|s| s.starts_with("drained:")));
}

/// Test 5: without tracked drains (the policy does not opt in) the driver adds nothing: no wake,
/// no barrier, no `on_drained` (the goldens pin byte identity of every legacy output).
#[test]
fn drained_legacy_untracked_adds_nothing() {
    let run = |track: bool| {
        let (p, log) = tracker(|t| {
            t.track = track;
            t.timer_drains.insert(1, vec![0]);
        });
        let mut d = driver(Fx { reqs: busy_reqs(6, 0.0, 0.2), ..Fx::default() }, p);
        timer(&mut d, 1.0, 1);
        (d.run().unwrap().driver, lines(&log))
    };
    let (d, log) = run(false);
    assert!(!log.iter().any(|s| s.starts_with("on_drained")));
    assert!(!d.trace.iter().any(|s| s.starts_with("drained:") || s.starts_with("on_drained:")));
    // The instance keeps running (no terminate) and every request completes.
    assert!(d.instances().find(|i| i.id() == InstanceId(0)).unwrap().end.is_none());
    assert_no_dup_or_loss(&d);
    // Tracking changes only the added lines and what the callback does.
    let (t, _) = run(true);
    let strip = |v: &[String]| -> Vec<String> {
        v.iter().filter(|s| !s.starts_with("drained:") && !s.starts_with("on_drained:")).cloned().collect()
    };
    let (a, b) = (strip(&d.trace), strip(&t.trace));
    let n = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    assert!(n > 0 && b.len() > n);
}

// ---------------------------------------------------------------------------------------------
// typed notes (§3.5.3 wire contract)

/// Grants `At(now + 5)` to spot launches and `Now` to on-demand.
struct SpotLater;
impl spotlab_core::Availability for SpotLater {
    fn on_event(&mut self, _: &PoolEvent) -> WindowOutcome {
        WindowOutcome::NotApplicable
    }
    fn can_launch(&mut self, t: Time, key: &LaunchKey, _: u32) -> LaunchDecision {
        if key.pool.market == Market::Spot {
            LaunchDecision::At(t + 5.0)
        } else {
            LaunchDecision::Now
        }
    }
}

/// Launches (immediate and scheduled), promotes, drains and terminates at timer 1, noting each
/// right after its action.
struct Noter;
impl RecoveryPolicy for Noter {
    fn name(&self) -> &'static str {
        "noter"
    }
    fn on_notice(&mut self, _: &mut dyn Ctx, _: InstanceId, _: Time) {}
    fn on_kill(&mut self, _: &mut dyn Ctx, _: InstanceId, _: &[RequestId], _: bool) {}
    fn on_ready(&mut self, _: &mut dyn Ctx, _: InstanceId) {}
    fn on_timer(&mut self, ctx: &mut dyn Ctx, _: u64) {
        let req = |m: Market, p: LaunchPurpose| LaunchRequest {
            role: Role::Aggregated,
            instance_type: TY.into(),
            market: m,
            standby: false,
            weights_resident: false,
            purpose: p,
        };
        let LaunchOutcome::Scheduled { id: r, .. } = ctx.launch(req(Market::Spot, LaunchPurpose::Rebalance)) else {
            panic!("scheduled")
        };
        ctx.note(PolicyNote::Rebalance {
            od: InstanceId(0),
            spot: Some(r),
            transition: RebalanceTransition::PrespinStarted,
            reason: NoteReason::None,
        });
        let LaunchOutcome::Launched(o) = ctx.launch(req(Market::OnDemand, LaunchPurpose::Fallback)) else {
            panic!("launched")
        };
        ctx.note(PolicyNote::Recovery {
            victim: InstanceId(1),
            phase: RecoveryPhase::Retry,
            outcome: RecoveryOutcome::Launched { inst: o, market: Market::OnDemand },
        });
        ctx.promote_standby(InstanceId(2));
        ctx.note(PolicyNote::Recovery {
            victim: InstanceId(1),
            phase: RecoveryPhase::Notice,
            outcome: RecoveryOutcome::Promoted { standby: InstanceId(2) },
        });
        ctx.drain(InstanceId(0));
        ctx.note(PolicyNote::Rebalance {
            od: InstanceId(0),
            spot: Some(r),
            transition: RebalanceTransition::Committed,
            reason: NoteReason::None,
        });
        ctx.terminate(InstanceId(1));
        ctx.note(PolicyNote::Recovery {
            victim: InstanceId(1),
            phase: RecoveryPhase::Retry,
            outcome: RecoveryOutcome::Retry { at: ctx.now() + 180.0 },
        });
    }
}

#[test]
fn note_rows_follow_their_action_rows() {
    let fx = Fx {
        fleet: vec![active(Market::OnDemand), active(Market::Spot), standby(Market::Spot)],
        availability: Some(Box::new(SpotLater)),
        avail_out: AvailOutputs { policy_notes: true, fleet_mix: true, ..Default::default() },
        ..Fx::default()
    };
    let mut d = driver(fx, Box::new(Noter));
    timer(&mut d, 10.0, 1);
    let d = d.run().unwrap().driver;
    let a = d.artifacts(false);
    let ev: Vec<&Value> = a.instance_events.iter().collect();
    let notes: Vec<usize> = (0..ev.len()).filter(|&k| ev[k]["kind"] == "opf_note").collect();
    assert_eq!(notes.len(), 5);
    let before: Vec<&str> = notes.iter().map(|&k| ev[k - 1]["kind"].as_str().unwrap()).collect();
    assert_eq!(before, vec!["launch_scheduled", "launch", "promote", "drain", "terminate"]);
    assert_eq!(ev[notes[0]]["details"]["transition"], "prespin_started");
    assert_eq!(ev[notes[1]]["details"]["outcome"], "launched");
    assert_eq!(ev[notes[1]]["details"]["market"], "on_demand");
    assert_eq!(ev[notes[4]]["details"]["at"], 190.0);
    assert_eq!(ev[notes[0]]["instance"], 0);
    // Not policy_action rows (5 actions + 5 notes → 5 rows).
    assert_eq!(d.obs.actions.iter().filter(|r| r.kind == "policy_action").count(), 5);
    // fleet_mix counts the transitions; purpose in instances.jsonl.
    let rb = &a.summary["fleet_mix"]["aggregated"]["rebalance"];
    assert_eq!((rb["prespin_started"].as_u64(), rb["committed"].as_u64()), (Some(1), Some(1)));
    let purposes: Vec<&str> = a.instances.iter().map(|i| i["purpose"].as_str().unwrap()).collect();
    assert_eq!(purposes, vec!["initial", "initial", "initial", "rebalance", "fallback"]);
    // Without the flags: no rows, no purpose.
    let fx = Fx {
        fleet: vec![active(Market::OnDemand), active(Market::Spot), standby(Market::Spot)],
        availability: Some(Box::new(SpotLater)),
        ..Fx::default()
    };
    let mut d = driver(fx, Box::new(Noter));
    timer(&mut d, 10.0, 1);
    let a = d.run().unwrap().driver.artifacts(false);
    assert!(a.instance_events.iter().all(|e| e["kind"] != "opf_note"));
    assert!(a.instances.iter().all(|i| i.get("purpose").is_none()));
    assert!(a.summary.get("fleet_mix").is_none());
}

// ---------------------------------------------------------------------------------------------
// fleet_mix (§3.5.3 instrumentation)

/// Both spot instances are noticed at 100 (lead 120) and replaced at their kill (220, ready
/// 233). The share excludes noticed instances: numerator spot Serving 2·100 + 2·167, denominator
/// that plus the on-demand 400. Deficit: two of three missing on [100, 220).
#[test]
fn spot_share_excludes_noticed_instances() {
    let fx = Fx {
        fleet: vec![active(Market::Spot), active(Market::Spot), active(Market::OnDemand)],
        events: vec![ev(1, 100.0, spot_pool(), 1.0)],
        t_end: 400.0,
        avail_out: AvailOutputs { fleet_mix: true, subwindow_s: Some(200.0), ..Default::default() },
        ..Fx::default()
    };
    let d = driver(fx, Box::<Drain>::default()).run().unwrap().driver;
    let a = d.artifacts(false);
    let m = &a.summary["fleet_mix"]["aggregated"];
    let num = 2.0 * 100.0 + 2.0 * 167.0;
    assert!((f(&m["realized_spot_share"]) - num / (num + 400.0)).abs() < 1e-12, "{m}");
    assert!((f(&m["deficit_s"]) - 240.0).abs() < 1e-9, "{m}");
    assert_eq!(f(&m["od_fallback_instance_s"]), 0.0);
    let s = m["subwindows"].as_array().unwrap();
    assert_eq!(s.len(), 2);
    // [0, 200): spot 200 of 200 + 200 (od); [200, 400): spot 2·167 of that + 200.
    assert!((f(&s[0]["realized_spot_share"]) - 0.5).abs() < 1e-12);
    assert!((f(&s[1]["realized_spot_share"]) - 334.0 / 534.0).abs() < 1e-12);
    assert!((f(&s[0]["deficit_s"]) - 200.0).abs() < 1e-9 && (f(&s[1]["deficit_s"]) - 40.0).abs() < 1e-9);
}

/// Zero serving capacity in the window: the share is null, the deficit the whole target.
#[test]
fn spot_share_null_at_zero_capacity() {
    let fx = Fx {
        fleet: vec![active(Market::Spot)],
        events: vec![ev(1, 0.0, spot_pool(), 1.0)],
        notice: Some(Arc::new(LeadBySlot)),
        t_end: 100.0,
        avail_out: AvailOutputs { fleet_mix: true, ..Default::default() },
        ..Fx::default()
    };
    let (p, _) = tracker(|_| {});
    let d = driver(fx, p).run().unwrap().driver;
    let m = &d.artifacts(false).summary["fleet_mix"]["aggregated"];
    assert!(m["realized_spot_share"].is_null(), "{m}");
    assert_eq!(f(&m["deficit_s"]), 100.0);
    assert_eq!(m["subwindows"], serde_json::json!([]));
}

#[test]
fn deficit_integral_clips_and_floors() {
    use crate::driver::record::integrate_deficit;
    assert_eq!(integrate_deficit(2.0, &[], 0.0, 10.0), 20.0);
    assert_eq!(integrate_deficit(1.0, &[(-5.0, 4.0, 1.0), (2.0, 20.0, 1.0), (3.0, 6.0, 1.0)], 0.0, 10.0), 0.0);
    assert_eq!(integrate_deficit(2.0, &[(2.0, 4.0, 1.0)], 0.0, 10.0), 2.0 * 8.0 + 2.0);
    assert_eq!(integrate_deficit(2.0, &[(0.0, 10.0, 1.0)], 5.0, 5.0), 0.0);
}

// ---------------------------------------------------------------------------------------------
// event stream (§5)

/// Two candidates whose used pools differ (spot only vs on-demand only) keep different
/// `pool_event` rows but the same digest, which equals the hand-built stream.
#[test]
fn event_digest_equal_across_used_pools() {
    let evs = vec![
        ev(1, 10.0, spot_pool(), 0.5),
        PoolEvent { shock_id: Some(7), unavailable_s: Some(60.0), ..ev(2, 20.0, od_pool(), 0.25) },
        PoolEvent { severity: Severity::CapTo(3), ..ev(3, 20.0, spot_pool(), 0.0) },
        ev(4, 5000.0, spot_pool(), 0.5), // after t_end
    ];
    let run = |m: Market| {
        let fx = Fx {
            fleet: vec![active(m), active(m)],
            events: evs.clone(),
            avail_out: AvailOutputs { event_digest: true, ..Default::default() },
            ..Fx::default()
        };
        let mut d = driver(fx, Box::<Drain>::default());
        d.skip_idle_tail = false;
        d.run().unwrap().driver.artifacts(false)
    };
    let (a, b) = (run(Market::Spot), run(Market::OnDemand));
    let pe = |x: &crate::driver::record::Artifacts| x.instance_events.iter().filter(|e| e["kind"] == "pool_event").count();
    assert_ne!(pe(&a), pe(&b));
    assert_eq!(a.summary["event_stream"], b.summary["event_stream"]);
    let mut h = Sha256::new();
    for e in &evs[..3] {
        h.update(event_stream_line(e, e.t));
    }
    let want: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    let es = &a.summary["event_stream"];
    assert_eq!(es["sha256"], want.as_str());
    assert_eq!(es["n_events"], 3);
    assert_eq!(es["version"], "pool_event_stream.v1");
    assert_eq!(es["cutoff_s"], 1000.0);
    assert_eq!(
        event_stream_line(&evs[1], 20.0),
        format!("{}\t2\t{:016x}\t{{\"kind\":\"fraction\",\"value\":0.25}}\t60.0\t7\n", od_pool(), 20.0f64.to_bits())
    );
}

// ---------------------------------------------------------------------------------------------
// sub-windows (§5 boundary test)

/// One replacement (id 2) lives 100–130 across the boundary at 120 and is killed by the provider
/// at age 30: a 30 s minimum top-up in the second sub-window and a full refund in both. A
/// weight-load flow (started 119) and a migration (delivered 300) are charged where they start or
/// end. Every sub-window equals the billing rules by hand; the residual is 0.
#[test]
fn subwindow_boundary_bills_by_hand() {
    let fx = Fx {
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        events: vec![ev(1, 100.0, spot_pool(), 1.0), ev(2, 130.0, spot_pool(), 1.0)],
        notice: Some(Arc::new(LeadBySlot)),
        t_end: 400.0,
        avail_out: AvailOutputs { subwindow_s: Some(120.0), ..Default::default() },
        ..Fx::default()
    };
    let mut d = driver(fx, Box::<Drain>::default()).run().unwrap().driver;
    // Instance 2: launched at 100, killed at 130; instance 3 from 130 on.
    let i2 = d.instances().find(|i| i.id() == InstanceId(2)).unwrap();
    assert_eq!(i2.end, Some((130.0, EndKind::ProviderKill)));
    d.provider.transfer.same_zone_per_gb = 0.5;
    let gib = spotlab_core::provider::BYTES_PER_GB as u64;
    d.flows.push(FlowRec {
        id: "w:test".into(),
        class: "weights",
        instance: InstanceId(2),
        src: "s3".into(),
        dst: "instance:2".into(),
        worker: Some(0),
        bytes: 2 * gib,
        start: 119.0,
        end: Some(125.0),
        cancelled: false,
        deadline_t: None,
        stat: None,
        moved: None,
    });
    d.mig_stats.delivered.push((300.0, 4 * gib));
    let a = d.artifacts(false);
    let sw = &a.summary["subwindows"];
    let it = sw["items"].as_array().unwrap();
    assert_eq!(it.len(), 4);
    let (s, od) = (3.6 * 0.4 / 3600.0, 3.6 / 3600.0);
    // (serving, startup, refunded, transfer) by hand.
    let want = [
        // [0,120): i0 serving 100 (spot), i1 120 (od), i2 startup 13 + serving 7, refunded 20.
        (100.0 * s + 120.0 * od + 7.0 * s, 13.0 * s, 20.0 * s, 1.0),
        // [120,240): i1 120 od, i2 serving 10 + top-up 30 (refunded 40), i3 startup 13 + serving 97.
        (120.0 * od + 10.0 * s + 97.0 * s, 30.0 * s + 13.0 * s, 40.0 * s, 0.0),
        // [240,360): i1 120 od, i3 120 spot; the migration.
        (120.0 * od + 120.0 * s, 0.0, 0.0, 2.0),
        // [360,400).
        (40.0 * od + 40.0 * s, 0.0, 0.0, 0.0),
    ];
    let mut sum = 0.0;
    for (k, (sv, su, rf, tr)) in want.iter().enumerate() {
        let b = &it[k]["bill"];
        let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
        assert!(close(f(&b["serving"]), *sv), "{k}: {b}");
        assert!(close(f(&b["startup"]), *su), "{k}: {b}");
        assert!(close(f(&b["refunded"]), *rf), "{k}: {b}");
        assert!(close(f(&b["transfer"]), *tr), "{k}: {b}");
        assert!(close(f(&b["total"]), sv + su - rf + tr), "{k}: {b}");
        assert_eq!(f(&it[k]["t0_s"]), 120.0 * k as f64);
        sum += f(&it[k]["cost"]);
    }
    assert_eq!(f(&it[3]["t1_s"]), 400.0);
    let total = f(&a.summary["bill"]["total"]);
    assert!((f(&sw["residual_cost"]) - (total - sum)).abs() < 1e-12);
    assert!(f(&sw["residual_cost"]).abs() < 1e-9);
    // summary.daily (one partial day) is the same code path at Δ = 1 day.
    assert!((f(&a.summary["daily"][0]["cost"]) - total).abs() < 1e-9);
}

// ---------------------------------------------------------------------------------------------
// outputs fixture (availability.md §4.0 (i); R3 owns `tests/fixtures/avail_outputs_v1/`)

/// A miniature of the OPF rebalance flow (WP R4's semantics, scripted here only to exercise the
/// outputs): refused spot replacement → on-demand fallback; a probe 600 s later re-launches spot
/// (refused while the window lasts, `until = now + 180`); at its readiness the fallback is
/// drained and terminated on `on_drained`. Every step is noted.
#[derive(Default)]
struct MiniOpf {
    owner: BTreeMap<InstanceId, InstanceId>,
}

impl MiniOpf {
    fn req(m: Market, p: LaunchPurpose) -> LaunchRequest {
        LaunchRequest {
            role: Role::Aggregated,
            instance_type: TY.into(),
            market: m,
            standby: false,
            weights_resident: false,
            purpose: p,
        }
    }
}

impl RecoveryPolicy for MiniOpf {
    fn name(&self) -> &'static str {
        "mini_opf"
    }
    fn on_notice(&mut self, _: &mut dyn Ctx, _: InstanceId, _: Time) {}
    fn on_kill(&mut self, ctx: &mut dyn Ctx, v: InstanceId, _: &[RequestId], _: bool) {
        if let LaunchOutcome::Launched(r) = ctx.launch(Self::req(Market::Spot, LaunchPurpose::Replacement)) {
            ctx.note(PolicyNote::Recovery {
                victim: v,
                phase: RecoveryPhase::Kill,
                outcome: RecoveryOutcome::Launched { inst: r, market: Market::Spot },
            });
            return;
        }
        if let LaunchOutcome::Launched(o) = ctx.launch(Self::req(Market::OnDemand, LaunchPurpose::Fallback)) {
            ctx.note(PolicyNote::Recovery {
                victim: v,
                phase: RecoveryPhase::Kill,
                outcome: RecoveryOutcome::Launched { inst: o, market: Market::OnDemand },
            });
            ctx.note(PolicyNote::Rebalance {
                od: o,
                spot: None,
                transition: RebalanceTransition::FallbackCreated,
                reason: NoteReason::Refused,
            });
            let t = ctx.now() + 600.0;
            ctx.set_timer(t, o.0);
        }
    }
    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        let o = InstanceId(tag);
        match ctx.launch(Self::req(Market::Spot, LaunchPurpose::Rebalance)) {
            LaunchOutcome::Launched(r) | LaunchOutcome::Scheduled { id: r, .. } => {
                self.owner.insert(r, o);
                ctx.note(PolicyNote::Rebalance {
                    od: o,
                    spot: Some(r),
                    transition: RebalanceTransition::PrespinStarted,
                    reason: NoteReason::None,
                });
            }
            LaunchOutcome::Unavailable { until } => ctx.set_timer(until, tag),
        }
    }
    fn on_ready(&mut self, ctx: &mut dyn Ctx, r: InstanceId) {
        if let Some(o) = self.owner.remove(&r) {
            ctx.drain(o);
            ctx.note(PolicyNote::Rebalance {
                od: o,
                spot: Some(r),
                transition: RebalanceTransition::Committed,
                reason: NoteReason::None,
            });
        }
    }
    fn on_drained(&mut self, ctx: &mut dyn Ctx, o: InstanceId) {
        ctx.terminate(o);
        ctx.note(PolicyNote::Rebalance {
            od: o,
            spot: None,
            transition: RebalanceTransition::Drained,
            reason: NoteReason::None,
        });
    }
    fn wants_drained(&self) -> bool {
        true
    }
}

/// Review M3: fractional sub-windows. One boundary sequence: no zero-width last item when
/// t_warm + nΔ rounds to t_end, and work at a reported t0_s lands in that item.
#[test]
fn subwindow_bounds_are_exact_in_floating_point() {
    use crate::driver::record::subwindow_bounds;
    let b = subwindow_bounds(0.0, 0.30000000000000004, 0.1);
    assert_eq!(b.len(), 4, "{b:?}"); // three items
    assert!(b.windows(2).all(|w| w[0] < w[1]), "{b:?}");
    assert_eq!(*b.last().unwrap(), 0.30000000000000004);
    assert!(subwindow_bounds(5.0, 5.0, 1.0).is_empty());
    assert_eq!(subwindow_bounds(0.0, 3.0, 1.0), vec![0.0, 1.0, 2.0, 3.0]);
    assert_eq!(subwindow_bounds(0.0, 2.5, 1.0), vec![0.0, 1.0, 2.0, 2.5]);
    // Confirmation review minor 1: Δ below the spacing of doubles near t_warm: one item, not five
    // zero-width items before it.
    assert_eq!(subwindow_bounds(1000000.0, 1000000.0000000001, 1e-11), vec![1000000.0, 1000000.0000000001]);

    // A unit starting exactly at item 3's reported t0_s (50 + 3 * 0.1) is attributed to item 3,
    // although (t - t_warm) / Δ = 2.9999999999999716.
    let t0 = 50.0 + 3.0 * 0.1;
    assert!(((t0 - 50.0) / 0.1) < 3.0);
    let fx = Fx {
        reqs: vec![(t0, 8, 1)],
        t_warm: 50.0,
        t_end: 50.5,
        avail_out: AvailOutputs { subwindow_s: Some(0.1), ..Default::default() },
        ..Fx::default()
    };
    let d = driver(fx, Box::<Drain>::default()).run().unwrap().driver;
    let s = d.artifacts(false).summary;
    let items = s["subwindows"]["items"].as_array().unwrap().clone();
    assert_eq!(items.len(), 5);
    assert_eq!(items[3]["t0_s"].as_f64().unwrap(), t0);
    for w in items.windows(2) {
        assert_eq!(w[0]["t1_s"], w[1]["t0_s"]);
    }
    let n: Vec<u64> = items.iter().map(|i| i["n_counted"].as_u64().unwrap()).collect();
    assert_eq!(s["n_counted"].as_u64().unwrap(), 1, "the unit is counted");
    assert_eq!(n, vec![0, 0, 0, 1, 0]);
}

/// Confirmation review M2: `summary.daily` keeps the pre-R3 quotient attribution bit for bit
/// (only the sub-window outputs use `subwindow_bounds`). With t_warm = 100000.1 a unit at
/// t_warm + 2 days has (t − t_warm)/day = 1.9999999999999996: daily day 1 as before R3.
#[test]
fn daily_attribution_is_the_pre_r3_arithmetic() {
    let t_warm: f64 = 100000.1;
    let t = t_warm + 2.0 * 86400.0;
    assert_eq!(((t - t_warm) / 86400.0).floor(), 1.0);
    let fx = Fx {
        reqs: vec![(t, 8, 1)],
        t_warm,
        t_end: t_warm + 3.0 * 86400.0,
        avail_out: AvailOutputs { subwindow_s: Some(86400.0), ..Default::default() },
        ..Fx::default()
    };
    let s = driver(fx, Box::<Drain>::default()).run().unwrap().driver.artifacts(false).summary;
    assert_eq!(s["n_counted"], 1);
    let daily: Vec<u64> = s["daily"].as_array().unwrap().iter().map(|d| d["n_counted"].as_u64().unwrap()).collect();
    assert_eq!(daily, vec![0, 1, 0]);
    // The sub-windows attribute by their serialized bounds: t equals item 2's t0_s.
    let items = s["subwindows"]["items"].as_array().unwrap();
    assert_eq!(items[2]["t0_s"].as_f64().unwrap(), t);
    let sw: Vec<u64> = items.iter().map(|d| d["n_counted"].as_u64().unwrap()).collect();
    assert_eq!(sw, vec![0, 0, 1]);
}

/// The fixture events (`t_warm` = 50, `t_end` = 3,050): a near-zero fraction before `t_warm`
/// (not triggered, run scope only); a spot reference loss at 100 that notices the spot instance
/// and opens a window to 1,220 (lead 120, d = 1,000); while it is open, a full-fraction event
/// with no exposed spot instance (suppressed); a near-zero fraction (not triggered); an explicit
/// `unavailable_s = 60` at 1,250 (opened with no draw: `u` and `set` null, to 1,430); a `cap_to`
/// (not applicable).
fn fixture_events() -> Vec<PoolEvent> {
    vec![
        ev(1, 20.0, spot_pool(), 1e-4),
        PoolEvent { severity: Severity::Count(1), ..ev(2, 100.0, spot_pool(), 0.0) },
        ev(3, 500.0, spot_pool(), 1.0),
        ev(4, 600.0, spot_pool(), 1e-4),
        PoolEvent { unavailable_s: Some(60.0), ..ev(5, 1250.0, spot_pool(), 1.0) },
        PoolEvent { severity: Severity::CapTo(8), ..ev(6, 2000.0, spot_pool(), 0.0) },
    ]
}

/// The fixture run: one spot and one on-demand active, `MiniOpf`, probe 180 s, every
/// `[outputs]` flag on, `subwindow_s = 1000`.
fn fixture_run() -> (crate::driver::record::Artifacts, f64) {
    let params = WindowParams {
        trigger: Trigger::ReferenceLoss { n_ref: 4 },
        overlap: Default::default(),
        scale: 1.0,
        sets: [("pooled".into(), one_k())].into_iter().collect(),
        default_set: Some("pooled".into()),
        pool_map: BTreeMap::new(),
        shock_coupled: false,
    };
    let spec = WindowedSpec {
        nominal_lead_s: 120.0,
        window_start: WindowStart::Event,
        fallback: Default::default(),
        spot: Default::default(),
        on_demand: Default::default(),
        respect_cap: true,
        params: Some(params),
        od_in_spot_window: None,
    };
    let fx = Fx {
        fleet: vec![active(Market::Spot), active(Market::OnDemand)],
        events: fixture_events(),
        reqs: (0..150).map(|k| (20.0 * k as f64, 64, 200)).collect(),
        t_warm: 50.0,
        t_end: 3050.0,
        availability: Some(Box::new(Windowed::new(spec, 42, (50.0, 3050.0)).unwrap())),
        probe_s: Some(180.0),
        avail_out: AvailOutputs {
            details: true,
            fleet_mix: true,
            policy_notes: true,
            event_digest: true,
            subwindow_s: Some(1000.0),
        },
        ..Fx::default()
    };
    let out = driver(fx, Box::<MiniOpf>::default()).run().unwrap();
    (out.driver.artifacts(false), out.sim_end)
}

fn fixture_files() -> Vec<(&'static str, String)> {
    let (a, sim_end) = fixture_run();
    let jsonl = |rows: &[Value]| rows.iter().map(|r| format!("{r}\n")).collect::<String>();
    let stream: String =
        fixture_events().iter().filter(|e| e.t < 3050.0).map(|e| event_stream_line(e, e.t)).collect();
    vec![
        ("summary.json", serde_json::to_string_pretty(&a.summary).unwrap() + "\n"),
        ("instance_events.jsonl", jsonl(&a.instance_events)),
        ("instances.jsonl", jsonl(&a.instances)),
        ("event_stream.txt", stream),
        ("sim_end.json", format!("{{\"sim_end_s\": {}}}\n", serde_json::to_string(&sim_end).unwrap())),
    ]
}

/// The committed outputs fixture is exactly what this binary writes for the fixture run
/// (regenerate with `SPOTLAB_WRITE_AVAIL_FIXTURE=1`), and the run shows the §5 shapes.
#[test]
fn avail_outputs_fixture_is_current() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/avail_outputs_v1");
    let files = fixture_files();
    if std::env::var_os("SPOTLAB_WRITE_AVAIL_FIXTURE").is_some() {
        std::fs::create_dir_all(&dir).unwrap();
        for (name, text) in &files {
            std::fs::write(dir.join(name), text).unwrap();
        }
    }
    for (name, text) in &files {
        let have = std::fs::read_to_string(dir.join(name)).unwrap_or_default();
        assert!(&have == text, "{name} is stale: rerun with SPOTLAB_WRITE_AVAIL_FIXTURE=1");
    }
    let (a, _) = fixture_run();
    let s = &a.summary;
    let kinds: Vec<&str> = a.instance_events.iter().map(|e| e["kind"].as_str().unwrap()).collect();
    for k in ["pool_event", "launch_unavailable", "opf_note", "drain", "terminate", "launch"] {
        assert!(kinds.contains(&k), "{k} missing: {kinds:?}");
    }
    let rb = &s["fleet_mix"]["aggregated"]["rebalance"];
    let n = |k: &str| rb[k].as_u64().unwrap();
    assert_eq!((n("prespin_started"), n("committed"), n("drained")), (1, 1, 1));
    assert!(f(&s["fleet_mix"]["aggregated"]["od_fallback_instance_s"]) > 0.0);
    let c = &s["availability"]["per_pool"][spot_pool().to_string()];
    let n = |k: &str| c[k].as_u64().unwrap();
    let w = ["opened", "suppressed", "not_triggered", "not_applicable"].map(|o| n(&format!("{o}_window")));
    assert_eq!(w, [2, 1, 1, 1]);
    assert_eq!((n("events_run"), n("not_triggered_run")), (6, 2));
    assert_eq!(s["subwindows"]["items"].as_array().unwrap().len(), 3);
    // The digest is the SHA-256 of event_stream.txt.
    let stream = &files.iter().find(|f| f.0 == "event_stream.txt").unwrap().1;
    let h: String = Sha256::digest(stream.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(s["event_stream"]["sha256"], h.as_str());
}
