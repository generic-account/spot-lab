//! OPF integration tests, numbered in docs/design/availability.md §7 (R4).

use super::*;
use crate::policy::{OpfParams, Rebalance};
use spotlab_core::{Availability, LaunchDecision, LaunchKey, UnavailReason, WindowOutcome};

#[derive(Default)]
struct ScriptedLaunch {
    /// Each interval refuses one market. Times are half-open; the refusal returns the end.
    refuses: Vec<(Market, Time, Time)>,
    delays: Vec<(Market, Time, Time)>,
}

impl Availability for ScriptedLaunch {
    fn on_event(&mut self, _: &PoolEvent) -> WindowOutcome {
        WindowOutcome::NotApplicable
    }

    fn can_launch(&mut self, t: Time, key: &LaunchKey, _: u32) -> LaunchDecision {
        let market = key.pool.market;
        if let Some(&(_, _, end)) = self
            .refuses
            .iter()
            .find(|&&(m, start, end)| m == market && start <= t && t < end)
        {
            LaunchDecision::Unavailable {
                until: end,
                reason: UnavailReason::LaunchDraw,
                window_event: None,
            }
        } else if let Some(&(_, _, start)) = self
            .delays
            .iter()
            .find(|&&(m, at, _)| m == market && at == t)
        {
            LaunchDecision::At(start)
        } else {
            LaunchDecision::Now
        }
    }
}

struct LeadByEvent(Vec<(u64, Time)>);

impl NoticeModel for LeadByEvent {
    fn notice(&self, ev: &PoolEvent, _: &InstanceSlot, _: u64) -> Notice {
        Notice {
            lead_s: self
                .0
                .iter()
                .find(|(id, _)| *id == ev.id.0)
                .map_or(0.0, |&(_, t)| t),
            action: spotlab_core::DeadlineAction::Terminate,
            early_signal_s: None,
        }
    }
}

fn hedge() -> OpfParams {
    OpfParams {
        rebalance: Rebalance::Spothedge,
        rebalance_probe_s: 20.0,
        ..OpfParams::default()
    }
}

fn fixture(events: Vec<PoolEvent>, lead: Vec<(u64, Time)>, launch: ScriptedLaunch) -> Fx {
    Fx {
        fleet: vec![active(Market::Spot)],
        events,
        notice: Some(Arc::new(LeadByEvent(lead))),
        availability: Some(Box::new(launch)),
        avail_out: AvailOutputs {
            policy_notes: true,
            fleet_mix: true,
            ..Default::default()
        },
        ..Fx::default()
    }
}

fn fallback_fixture(extra: Vec<PoolEvent>, lead: Vec<(u64, Time)>) -> Fx {
    let mut events = vec![ev(1, 10.0, spot_pool(), 1.0)];
    events.extend(extra);
    fixture(
        events,
        lead,
        ScriptedLaunch {
            refuses: vec![(Market::Spot, 10.0, 29.0)],
            ..Default::default()
        },
    )
}

fn run(f: Fx, params: OpfParams) -> Driver {
    driver(
        f,
        Box::new(OverprovisionFallback::new(
            true,
            ReplaceAt::Notice,
            params,
        )),
    )
    .run()
    .unwrap()
    .driver
}

/// A shared handle on a policy, so the test can inspect it after the run.
struct Shared<P>(Arc<Mutex<P>>);

impl<P: RecoveryPolicy> RecoveryPolicy for Shared<P> {
    fn name(&self) -> &'static str {
        self.0.lock().unwrap().name()
    }
    fn on_member_notice(&mut self, c: &mut dyn Ctx, e: Option<ExecutionKey>, i: InstanceId, t: Time) {
        self.0.lock().unwrap().on_member_notice(c, e, i, t)
    }
    fn on_replica_lost(&mut self, c: &mut dyn Ctx, l: &ReplicaLost) {
        self.0.lock().unwrap().on_replica_lost(c, l)
    }
    fn on_request_failed(&mut self, c: &mut dyn Ctx, f: &[FailedInfo]) {
        self.0.lock().unwrap().on_request_failed(c, f)
    }
    fn on_replica_ready(&mut self, c: &mut dyn Ctx, e: Option<ExecutionKey>, s: Option<InstanceId>) {
        self.0.lock().unwrap().on_replica_ready(c, e, s)
    }
    fn on_replica_drained(&mut self, c: &mut dyn Ctx, e: ExecutionKey) {
        self.0.lock().unwrap().on_replica_drained(c, e)
    }
    fn on_timer(&mut self, c: &mut dyn Ctx, tag: u64) {
        self.0.lock().unwrap().on_timer(c, tag)
    }
    fn on_migration(&mut self, c: &mut dyn Ctx, ev: &MigrationReport) {
        self.0.lock().unwrap().on_migration(c, ev)
    }
    fn on_action(&mut self, c: &mut dyn Ctx, id: ActionId, o: &ActionOutcome) {
        self.0.lock().unwrap().on_action(c, id, o)
    }
    fn set_role_targets(&mut self, t: &BTreeMap<Role, u32>) {
        self.0.lock().unwrap().set_role_targets(t)
    }
    fn probe_deferrals(&self, role: Role) -> spotlab_core::ProbeDeferrals {
        self.0.lock().unwrap().probe_deferrals(role)
    }
}

/// The run, the policy (for its bookkeeping assertions), and the request failures by reason in
/// callback order: kill-time and window failures reach the policy inside `on_replica_lost`,
/// request-only ones through `on_request_failed` (the legacy `on_failed` heard both).
fn run_inspected(f: Fx, params: OpfParams) -> (Driver, Arc<Mutex<OverprovisionFallback>>, Vec<FailKind>) {
    let p = Arc::new(Mutex::new(OverprovisionFallback::new(true, ReplaceAt::Notice, params)));
    let (policy, _, calls) = recorded(Shared(p.clone()), false);
    let d = driver(f, policy).run().unwrap().driver;
    let failures = calls
        .lock()
        .unwrap()
        .iter()
        .flat_map(|c| match c {
            Call::Lost { lost, .. } => lost.failures.iter().map(|f| f.reason).collect::<Vec<_>>(),
            Call::Failed { failed, .. } => failed.iter().map(|f| f.reason).collect(),
            _ => Vec::new(),
        })
        .collect();
    (d, p, failures)
}

fn transitions(d: &Driver) -> Vec<&str> {
    d.instance_events()
        .iter()
        .filter_map(|e| e.details["transition"].as_str())
        .collect()
}

fn recovery_rows(d: &Driver, victim: u64) -> Vec<(&str, &str, Time)> {
    d.instance_events()
        .iter()
        .filter_map(|e| {
            (e.details["victim"] == victim).then(|| {
                (
                    e.details["phase"].as_str().unwrap(),
                    e.details["outcome"].as_str().unwrap(),
                    e.t,
                )
            })
        })
        .collect()
}

fn launch_rows(d: &Driver) -> Vec<(u64, Time)> {
    d.instance_events()
        .iter()
        .filter(|e| matches!(e.kind, "launch" | "launch_scheduled"))
        .map(|e| (e.instance.unwrap().0, e.t))
        .collect()
}

fn bill(d: &Driver, id: u64) -> spotlab_core::Bill {
    d.bill(&d.insts[&InstanceId(id)], (0.0, d.p.t_end))
}

fn legacy_params() -> OpfParams {
    OpfParams::default()
}

/// Position of the policy's loss callback for the kill `kill:{id}` (the legacy `on_kill:{id}`;
/// v3 traces `on_replica_lost:*` after the kill).
fn loss_callback(trace: &[String], id: u64) -> usize {
    let kill = pos(trace, &format!("kill:{id}"));
    kill + trace[kill..].iter().position(|e| e.starts_with("on_replica_lost:")).unwrap_or_else(|| panic!("no loss callback after kill:{id}: {trace:#?}"))
}

/// Tests 1–3 and 18. The kill occurs at 15 while the obligation awaits its timer at 40.
#[test]
fn opf_notice_retry_survives_kill() {
    use spotlab_core::env::{DurationDist, Trigger, WindowParams, WindowStart};
    for (allow_od, spot_refuse_after_window) in [(true, false), (true, true), (false, false)] {
        let mut f = fixture(
            vec![PoolEvent {
                unavailable_s: Some(25.0),
                ..ev(1, 10.0, spot_pool(), 1.0)
            }],
            vec![(1, 5.0)],
            ScriptedLaunch::default(),
        );
        f.avail_out.details = true;
        let windowed = Windowed::new(
            WindowedSpec {
                nominal_lead_s: 5.0,
                window_start: WindowStart::Event,
                fallback: Default::default(),
                spot: Default::default(),
                on_demand: Default::default(),
                respect_cap: true,
                params: Some(WindowParams {
                    trigger: Trigger::EveryEvent,
                    overlap: Default::default(),
                    scale: 1.0,
                    sets: [(
                        "test".into(),
                        DurationDist::Empirical {
                            samples_s: vec![25.0],
                        },
                    )]
                    .into(),
                    default_set: Some("test".into()),
                    pool_map: BTreeMap::new(),
                    shock_coupled: false,
                }),
                od_in_spot_window: Some(0.0),
            },
            42,
            (0.0, 1000.0),
        )
        .unwrap();
        struct RefuseSpotAfterWindow(Windowed, bool);
        impl Availability for RefuseSpotAfterWindow {
            fn on_event(&mut self, ev: &PoolEvent) -> WindowOutcome {
                self.0.on_event(ev)
            }

            fn can_launch(&mut self, t: Time, key: &LaunchKey, attempt: u32) -> LaunchDecision {
                if self.1 && t >= 40.0 && key.pool.market == Market::Spot {
                    return LaunchDecision::Unavailable {
                        until: 100.0,
                        reason: UnavailReason::Cap,
                        window_event: None,
                    };
                }
                self.0.can_launch(t, key, attempt)
            }
        }
        f.t_end = 50.0; // Leave the fallback's first probe outside this run.
        f.availability = Some(Box::new(RefuseSpotAfterWindow(
            windowed,
            spot_refuse_after_window,
        )));
        let d = run(
            f,
            OpfParams {
                od_fallback: allow_od,
                ..hedge()
            },
        );
        assert_eq!(launch_rows(&d), [(1, 40.0)]);
        assert_eq!(
            d.insts[&InstanceId(1)].phys.market,
            if spot_refuse_after_window {
                Market::OnDemand
            } else {
                Market::Spot
            }
        );
        assert_eq!(
            recovery_rows(&d, 0),
            [("notice", "retry", 10.0), ("retry", "launched", 40.0)]
        );
        assert_eq!(
            transitions(&d),
            if spot_refuse_after_window {
                vec!["fallback_created"]
            } else {
                vec![]
            }
        );
        let od_refusals = d
            .instance_events()
            .iter()
            .filter(|e| e.details["reason"] == "od_in_spot_window")
            .count();
        assert_eq!(od_refusals, usize::from(allow_od));
    }
}

/// Test 4. A not-yet-ready replacement has its own obligation.
#[test]
fn opf_interrupted_replacement_has_own_obligation() {
    let d = run(
        fixture(
            vec![ev(1, 10.0, spot_pool(), 1.0), ev(2, 11.0, spot_pool(), 1.0)],
            vec![(1, 120.0), (2, 120.0)],
            ScriptedLaunch::default(),
        ),
        legacy_params(),
    );
    assert_eq!(launch_rows(&d), [(1, 10.0), (2, 11.0)]);
    assert_eq!(recovery_rows(&d, 0), [("notice", "launched", 10.0)]);
    // converge: the noticed pending replacement ends its rebuild (StartupNotice), so the loss
    // (spec §3.1 Phase 5a) precedes the notice (5c) and the recovery is labelled "kill"; the
    // launch time is unchanged.
    assert_eq!(recovery_rows(&d, 1), [("kill", "launched", 11.0)]);
}

/// Test 5. The warm standby serves capacity before the kill; replenish only at the kill.
#[test]
fn opf_promote_then_replenish_once() {
    let mut f = fixture(
        vec![ev(1, 10.0, spot_pool(), 0.5)],
        vec![(1, 120.0)],
        ScriptedLaunch::default(),
    );
    f.fleet.push(standby(Market::Spot));
    f.victim = Some(Box::new(FirstSlots(vec![(1, vec![0])])));
    let d = run(f, legacy_params());
    assert_eq!(recovery_rows(&d, 0), [("notice", "promoted", 10.0)]);
    assert_eq!(launch_rows(&d), [(2, 130.0)]);
    assert!(d.insts[&InstanceId(2)].standby);
}

struct FirstSlots(Vec<(u64, Vec<u64>)>);
impl spotlab_core::VictimModel for FirstSlots {
    fn select(&mut self, ev: &PoolEvent, exposed: &[InstanceSlot], _: u64) -> Vec<InstanceId> {
        let ids = &self.0.iter().find(|(id, _)| *id == ev.id.0).unwrap().1;
        exposed
            .iter()
            .map(|s| s.instance)
            .filter(|id| ids.contains(&id.0))
            .collect()
    }
    fn crn_keys(&self) -> &'static str {
        "scripted id"
    }
}

/// Tests 6, 13 and 19. Check the drain/terminate ordering and the stale timeout.
#[test]
fn opf_commits_drains_and_fences_timeout() {
    let d = run(fallback_fixture(vec![], vec![]), hedge());
    assert_eq!(
        transitions(&d),
        [
            "fallback_created",
            "prespin_started",
            "committed",
            "drained"
        ]
    );
    assert_eq!(launch_rows(&d), [(1, 10.0), (2, 30.0)]);
    assert_eq!(
        d.insts[&InstanceId(1)].end,
        Some((43.0, EndKind::UserTerminate))
    );
    // converge: the drain completes in the engine at 43 and `on_replica_drained` follows at
    // that same t (replica-keyed trace); the drain-timeout timer (the last timer) fires later,
    // fenced.
    let drained = pos(&d.trace, "on_replica_drained:0");
    assert!(pos(&d.trace, "engine:WorkerRemoved@43") < drained);
    assert!(drained < pos(&d.trace, "terminate:1"));
    let last_timer = d.trace.iter().rposition(|s| s.starts_with("timer:")).unwrap();
    assert!(pos(&d.trace, "terminate:1") < last_timer);
}

fn check_abandoned(lead: Time) {
    let (d, p, _) = run_inspected(
        fallback_fixture(vec![ev(2, 31.0, spot_pool(), 1.0)], vec![(2, lead)]),
        hedge(),
    );
    p.lock().unwrap().assert_no_recovery_bookkeeping();
    assert_eq!(
        transitions(&d),
        [
            "fallback_created",
            "prespin_started",
            "abandoned",
            "prespin_started",
            "committed",
            "drained"
        ]
    );
    assert_eq!(launch_rows(&d), [(1, 10.0), (2, 30.0), (3, 51.0)]);
    assert_eq!(
        d.insts[&InstanceId(2)].end,
        Some((31.0 + lead, EndKind::ProviderKill))
    );
    assert!(bill(&d, 2).refunded > 0.0);
    assert!(recovery_rows(&d, 2).is_empty());
    // The pre-spin's kill reaches the policy (legacy `on_kill:2`).
    loss_callback(&d.trace, 2);
    let close = d
        .instance_events()
        .iter()
        .find(|e| e.details["transition"] == "abandoned")
        .unwrap();
    assert_eq!(close.details["spot"], 2);
    assert_eq!(
        close.details["reason"],
        if lead == 0.0 { "kill" } else { "notice" }
    );
    assert_eq!(d.owned[&InstanceId(2)], [(30.0, Some(31.0))]);
}

/// Tests 7 and 25.
#[test]
fn opf_notice_abandons_and_keeps_provider_refund() {
    check_abandoned(120.0);
}

/// Test 8.
#[test]
fn opf_zero_lead_kill_abandons() {
    check_abandoned(0.0);
}

/// Test 9.
#[test]
fn opf_committed_spot_has_ordinary_recovery() {
    let d = run(
        fallback_fixture(vec![ev(2, 50.0, spot_pool(), 1.0)], vec![(2, 120.0)]),
        hedge(),
    );
    assert_eq!(launch_rows(&d), [(1, 10.0), (2, 30.0), (3, 50.0)]);
    // converge: 2 is still initializing in the replica when noticed, so the notice ends that
    // rebuild (StartupNotice); the loss (spec §3.1 Phase 5a) precedes the notice (5c) and the
    // recovery is labelled "kill"; the launch time is unchanged.
    assert_eq!(recovery_rows(&d, 2), [("kill", "launched", 50.0)]);
    assert_eq!(
        d.insts[&InstanceId(1)].end,
        Some((43.0, EndKind::UserTerminate))
    );
}

/// Test 10. Probe timing starts at acceptance of a scheduled fallback.
#[test]
fn opf_commit_terminates_starting_fallback() {
    let mut f = fallback_fixture(vec![], vec![]);
    f.availability = Some(Box::new(ScriptedLaunch {
        refuses: vec![(Market::Spot, 10.0, 29.0)],
        delays: vec![(Market::OnDemand, 10.0, 40.0)],
    }));
    let d = run(f, hedge());
    assert_eq!(
        transitions(&d),
        [
            "fallback_created",
            "prespin_started",
            "committed_od_terminated"
        ]
    );
    assert_eq!(
        d.insts[&InstanceId(1)].end,
        Some((43.0, EndKind::UserTerminate))
    );
    assert!(d.insts[&InstanceId(1)].draining_since.is_none());
    assert_eq!(launch_rows(&d), [(1, 10.0), (2, 30.0)]);
}

/// Test 11. Recovery pressure blocks new probes while an accepted prespin still commits.
#[test]
fn opf_recovery_priority_applies_only_at_probe() {
    for (loss, one_target) in [(29.0, false), (29.0, true), (31.0, false)] {
        let mut f = fallback_fixture(vec![ev(2, loss, spot_pool(), 1.0)], vec![]);
        f.fleet.push(active(Market::Spot));
        f.victim = Some(Box::new(FirstSlots(vec![(1, vec![0]), (2, vec![1])])));
        f.availability = Some(Box::new(ScriptedLaunch {
            refuses: vec![
                (Market::Spot, 10.0, 29.0),
                (Market::Spot, loss, if loss < 30.0 { 51.0 } else { 50.0 }),
                (Market::OnDemand, loss, 51.0),
            ],
            ..Default::default()
        }));
        let mut d = driver(
            f,
            Box::new(OverprovisionFallback::new(
                true,
                ReplaceAt::Notice,
                hedge(),
            )),
        );
        if one_target {
            // Leave enough active capacity to isolate the Retry check from the deficit check.
            d.policy
                .as_mut()
                .unwrap()
                .set_role_targets(&[(Role::Aggregated, 1)].into());
        }
        let d = d.run().unwrap().driver;
        assert_eq!(recovery_rows(&d, 1)[0], ("kill", "retry", loss));
        let commit = d
            .instance_events()
            .iter()
            .find(|e| e.details["transition"] == "committed")
            .unwrap();
        assert_eq!(commit.t, if loss < 30.0 { 83.0 } else { 43.0 });
        if loss < 30.0 {
            assert_eq!(
                d.policy
                    .as_ref()
                    .unwrap()
                    .probe_deferrals(Role::Aggregated)
                    .deficit,
                2
            );
        }
    }
}

/// Test 12. Two simultaneous probes and a 2-instance target distinguish ceil(.5*N) from ceil(1*N).
#[test]
fn opf_rebalance_budget_uses_configured_fraction() {
    for (fraction, second_start) in [(0.5, 50.0), (1.0, 30.0)] {
        let mut f = fallback_fixture(vec![], vec![]);
        f.fleet.push(active(Market::Spot));
        let d = run(
            f,
            OpfParams {
                rebalance_budget_frac: fraction,
                ..hedge()
            },
        );
        let start: Vec<_> = d
            .instance_events()
            .iter()
            .filter(|e| e.details["transition"] == "prespin_started")
            .map(|e| e.t)
            .collect();
        assert_eq!(start, [30.0, second_start]);
        assert_eq!(
            d.policy
                .as_ref()
                .unwrap()
                .probe_deferrals(Role::Aggregated)
                .budget,
            u64::from(fraction == 0.5)
        );
    }
}

/// Tests 14 and 20 (Draining). Default on_failed resubmits worker-killed requests.
#[test]
fn opf_timeout_or_provider_interruption_of_draining_fallback() {
    for interrupt in [false, true] {
        let extra = if interrupt {
            vec![ev(2, 43.001, od_pool(), 1.0)]
        } else {
            vec![]
        };
        let mut f = fallback_fixture(extra, vec![(2, 120.0)]);
        f.reqs = vec![(42.5, 64, 2000)];
        let (d, p, failures) = run_inspected(
            f,
            OpfParams {
                rebalance_drain_timeout_s: 1.0,
                ..hedge()
            },
        );
        assert_eq!(launch_rows(&d), [(1, 10.0), (2, 30.0)]);
        if interrupt {
            p.lock().unwrap().assert_no_recovery_bookkeeping();
            assert_eq!(transitions(&d).last(), Some(&"drain_interrupted"));
            assert_eq!(
                d.insts[&InstanceId(1)].end,
                Some((43.001 + 120.0, EndKind::ProviderKill))
            );
            assert_eq!(d.instances().filter(|i| i.alive()).count(), 1);
            assert!(recovery_rows(&d, 1).is_empty());
        } else {
            assert_eq!(transitions(&d).last(), Some(&"drain_timeout"));
            assert_eq!(
                d.insts[&InstanceId(1)].end,
                Some((44.0, EndKind::UserTerminate))
            );
            let r = d.requests().iter().next().unwrap();
            assert_eq!(r.attempts, 2);
            assert_eq!(r.status, Status::Completed);
            assert_eq!(failures, [FailKind::WorkerKilled]);
        }
    }
}

/// Test 15.
#[test]
fn opf_configured_od_retries_only_od_and_never_rebalances() {
    let mut f = fixture(
        vec![ev(1, 10.0, od_pool(), 1.0)],
        vec![(1, 5.0)],
        ScriptedLaunch {
            refuses: vec![(Market::OnDemand, 10.0, 40.0)],
            ..Default::default()
        },
    );
    f.fleet = vec![active(Market::OnDemand), standby(Market::Spot)];
    let d = run(
        f,
        OpfParams {
            od_fallback: false,
            ..hedge()
        },
    );
    assert_eq!(launch_rows(&d), [(2, 40.0)]);
    assert_eq!(d.insts[&InstanceId(2)].phys.market, Market::OnDemand);
    assert_eq!(
        recovery_rows(&d, 0),
        [("notice", "retry", 10.0), ("retry", "launched", 40.0)]
    );
    assert!(transitions(&d).is_empty());
    assert!(d.insts[&InstanceId(1)].standby);
}

/// Test 17. A recurring one-minute spot window each hour over 48 hours.
#[test]
fn opf_48h_recurring_windows_return_to_spot() {
    let events = (0..48)
        .map(|k| PoolEvent {
            unavailable_s: Some(60.0),
            ..ev(k + 1, 10.0 + 3600.0 * k as f64, spot_pool(), 1.0)
        })
        .collect();
    let mut f = fixture(events, vec![], ScriptedLaunch::default());
    f.t_end = 48.0 * 3600.0;
    f.availability = Some(Box::new(
        Windowed::new(
            WindowedSpec {
                nominal_lead_s: 0.0,
                window_start: spotlab_core::env::WindowStart::Event,
                fallback: Default::default(),
                spot: Default::default(),
                on_demand: Default::default(),
                respect_cap: true,
                params: None,
                od_in_spot_window: None,
            },
            42,
            (0.0, f.t_end),
        )
        .unwrap(),
    ));
    let d = run(f, hedge());
    assert_eq!(
        transitions(&d).iter().filter(|&&s| s == "drained").count(),
        48
    );
    let share = d.artifacts(false).summary["fleet_mix"]["aggregated"]["realized_spot_share"]
        .as_f64()
        .unwrap();
    assert!(share > 0.95 && share < 1.0, "{share}");
}

/// Tests 13 and 20 (Serving and Prespin). Rearming from Serving consumes its previous
/// probe, and rearming after Prespin likewise follows a consumed probe. A valid pending
/// probe cannot see a different Serving generation for the same fallback: interruption
/// removes that fallback entirely, and its instance ID is never reused. Exercise delivery
/// of an unconsumed probe after interruption here and the stale drain timeout in test 6.
#[test]
fn opf_interruption_of_serving_or_prespin_fallback() {
    for (t, expected, launches) in [
        (29.5, "fallback_interrupted", vec![(1, 10.0), (2, 29.5)]),
        (31.0, "adopted_as_recovery", vec![(1, 10.0), (2, 30.0)]),
    ] {
        let d = run(
            fallback_fixture(vec![ev(2, t, od_pool(), 1.0)], vec![(2, 120.0)]),
            hedge(),
        );
        assert_eq!(transitions(&d).last(), Some(&expected));
        assert_eq!(launch_rows(&d), launches);
        assert_eq!(
            d.insts[&InstanceId(1)].end,
            Some((t + 120.0, EndKind::ProviderKill))
        );
        assert_eq!(d.instances().filter(|i| i.alive()).count(), 1);
        let rows = recovery_rows(&d, 1);
        if t < 30.0 {
            // The first probe (legacy `timer:0`; TagAlloc tags start at 1).
            assert!(pos(&d.trace, "on_notice:1") < pos(&d.trace, "timer:1"));
            assert_eq!(rows, [("notice", "launched", t)]);
        } else {
            assert_eq!(rows, [("notice", "adopted", t)]);
        }
    }
}

/// Test 21. A resident standby is promoting when the fallback's first probe arrives.
#[test]
fn opf_promoting_standby_counts_as_committed_capacity() {
    let mut f = fallback_fixture(vec![ev(2, 45.0, spot_pool(), 1.0)], vec![(2, 120.0)]);
    f.fleet = vec![
        active(Market::Spot),
        active(Market::Spot),
        standby(Market::Spot),
    ];
    f.victim = Some(Box::new(FirstSlots(vec![(1, vec![0, 2]), (2, vec![1])])));
    let d = run(
        f,
        OpfParams {
            rebalance_probe_s: 40.0,
            ..hedge()
        },
    );
    assert_eq!(recovery_rows(&d, 1), [("notice", "promoted", 45.0)]);
    let start = d
        .instance_events()
        .iter()
        .find(|e| e.details["transition"] == "prespin_started")
        .unwrap();
    assert_eq!(start.t, 50.0);
    assert_eq!(
        d.policy
            .as_ref()
            .unwrap()
            .probe_deferrals(Role::Aggregated)
            .deficit,
        0
    );
    assert_eq!(
        d.artifacts(false).summary["fleet_mix"]["aggregated"]["deficit_s"],
        0.0
    );
}

/// Test 22. Kill a serving instance and a standby at the same t; legacy recovery arms its
/// active retry before the standby retry, using each kill's subject.
#[test]
fn opf_legacy_same_time_retry_order_preserves_subjects() {
    let mut f = fixture(
        vec![ev(1, 10.0, spot_pool(), 1.0)],
        vec![],
        ScriptedLaunch {
            refuses: vec![(Market::Spot, 10.0, 20.0), (Market::OnDemand, 10.0, 20.0)],
            ..Default::default()
        },
    );
    f.fleet.push(standby(Market::Spot));
    let d = driver(f, Box::new(OverprovisionFallback::new(true, ReplaceAt::default(), OpfParams::default())))
        .run()
        .unwrap()
        .driver;
    assert_eq!(launch_rows(&d), [(2, 20.0), (3, 20.0)]);
    // Legacy `timer:0` / `timer:1` (TagAlloc tags start at 1): the active retry, then the
    // standby retry.
    assert!(pos(&d.trace, "timer:1") < pos(&d.trace, "launch:2"));
    assert!(pos(&d.trace, "launch:2") < pos(&d.trace, "timer:2"));
    assert_eq!(d.insts[&InstanceId(2)].cause_instance, Some(InstanceId(0)));
    assert_eq!(d.insts[&InstanceId(3)].cause_instance, Some(InstanceId(1)));
    assert!(!d.insts[&InstanceId(2)].standby && d.insts[&InstanceId(3)].standby);
}

/// Tests 23 and 24. At r's readiness the driver's views see o's interruption already,
/// before step-5 delivery. In the delayed case o is billable but still starting.
#[test]
fn opf_same_time_fallback_interruption_wins_over_commit() {
    for (lead, starting) in [(120.0, false), (120.0, true), (0.0, false)] {
        let make = || {
            let mut f = fallback_fixture(vec![ev(2, 43.0, od_pool(), 1.0)], vec![(2, lead)]);
            if starting {
                f.availability = Some(Box::new(ScriptedLaunch {
                    refuses: vec![(Market::Spot, 10.0, 29.0)],
                    delays: vec![(Market::OnDemand, 10.0, 40.0)],
                }));
            }
            f
        };
        let baseline = run(make(), legacy_params());
        let (d, p, _) = run_inspected(make(), hedge());
        p.lock().unwrap().assert_no_recovery_bookkeeping();
        assert_eq!(
            transitions(&d),
            ["fallback_created", "prespin_started", "adopted_as_recovery"]
        );
        assert_eq!(launch_rows(&d)[..2], [(1, 10.0), (2, 30.0)]);
        assert_eq!(launch_rows(&d).len(), 2);
        let phase = if lead > 0.0 { "notice" } else { "kill" };
        assert_eq!(recovery_rows(&d, 1), [(phase, "adopted", 43.0)]);
        assert_eq!(
            d.insts[&InstanceId(1)].end,
            Some((43.0 + lead, EndKind::ProviderKill))
        );
        assert!(d.insts[&InstanceId(1)].draining_since.is_none());
        assert_eq!(bill(&d, 1), bill(&baseline, 1));
        let cb = if lead > 0.0 {
            pos(&d.trace, "on_notice:1")
        } else {
            loss_callback(&d.trace, 1)
        };
        assert!(pos(&d.trace, "on_ready:2") < cb);
    }
}

/// Test 26(ii). Construct invalid parameters directly to bypass the config guard.
#[test]
fn opf_arm_rejects_rounded_delay_and_nan_at_3600() {
    for probe_s in [1e-15, f64::NAN] {
        let f = fixture(
            vec![ev(1, 3600.0, spot_pool(), 1.0)],
            vec![],
            ScriptedLaunch {
                refuses: vec![(Market::Spot, 3600.0, 3620.0)],
                ..Default::default()
            },
        );
        let mut d = driver(
            Fx { t_end: 4000.0, ..f },
            Box::new(OverprovisionFallback::new(
                true,
                ReplaceAt::Notice,
                OpfParams {
                    rebalance_probe_s: probe_s,
                    ..hedge()
                },
            )),
        );
        while let Some(o) = d
            .engine
            .next_event_time()
            .filter(|&t| t <= 3600.0)
            .map(|_| d.engine.step().unwrap())
        {
            d.dispatch_engine(o).unwrap();
        }
        let err = d.external_step(3600.0).unwrap_err();
        assert!(err.starts_with("policy error: OPF Probe("), "{err}");
        assert!(d.ext.values().all(|ev| !matches!(ev, Ext::Timer { .. })));
    }
}

/// Test 26(ii). The replacement becomes ready at 3600; a sub-ULP timeout must
/// fail before reaching the driver's equal-time timer path.
#[test]
fn opf_arm_rejects_rounded_drain_timeout_at_3600() {
    let start = 3567.0;
    let f = fixture(
        vec![ev(1, start, spot_pool(), 1.0)],
        vec![],
        ScriptedLaunch {
            refuses: vec![(Market::Spot, start, start + 19.0)],
            ..Default::default()
        },
    );
    let result = driver(
        Fx { t_end: 4000.0, ..f },
        Box::new(OverprovisionFallback::new(
            true,
            ReplaceAt::Notice,
            OpfParams {
                rebalance_drain_timeout_s: 1e-15,
                ..hedge()
            },
        )),
    )
    .run();
    let err = result.err().expect("rounded drain timeout must fail");
    assert!(err.starts_with("policy error: OPF DrainTimeout("), "{err}");
    assert!(
        err.ends_with("at 3600 must be finite and later than 3600"),
        "{err}"
    );
}

#[test]
fn opf_cooldown_delays_first_probe_only() {
    let mut f = fallback_fixture(vec![], vec![]);
    f.availability = Some(Box::new(ScriptedLaunch {
        refuses: vec![(Market::Spot, 10.0, 50.0)],
        ..Default::default()
    }));
    let d = run(
        f,
        OpfParams {
            rebalance_cooldown_s: 15.0,
            ..hedge()
        },
    );
    // The first probe at 45 is refused. The next is 20 seconds later, without another cooldown.
    assert_eq!(launch_rows(&d), [(1, 10.0), (2, 65.0)]);
    let refused: Vec<_> = d
        .instance_events()
        .iter()
        .filter(|e| e.kind == "launch_unavailable")
        .map(|e| e.t)
        .collect();
    assert_eq!(refused, [10.0, 45.0]);
}

/// Test 26(iii). A refused probe and a budget-deferred probe both advance by 180 seconds.
#[test]
fn opf_probe_refusal_and_deferral_rearm_at_fixed_interval() {
    let start = 3420.0;
    for budget in [false, true] {
        let mut f = fixture(
            vec![ev(1, start, spot_pool(), 1.0)],
            vec![],
            ScriptedLaunch {
                refuses: vec![(Market::Spot, start, if budget { 3500.0 } else { 3610.0 })],
                ..Default::default()
            },
        );
        f.t_end = 4000.0;
        if budget {
            f.fleet.push(active(Market::Spot));
        }
        let d = run(
            f,
            OpfParams {
                rebalance_probe_s: 180.0,
                ..hedge()
            },
        );
        let starts: Vec<_> = d
            .instance_events()
            .iter()
            .filter(|e| e.details["transition"] == "prespin_started")
            .map(|e| e.t)
            .collect();
        assert_eq!(
            starts,
            if budget {
                vec![3600.0, 3780.0]
            } else {
                vec![3780.0]
            }
        );
        assert_eq!(
            d.policy
                .as_ref()
                .unwrap()
                .probe_deferrals(Role::Aggregated)
                .budget,
            u64::from(budget)
        );
    }
}

/// Test 27. A zero-lead kill of o during prespin adopts r before r is ready.
#[test]
fn opf_kill_during_prespin_adopts_without_retry() {
    let (d, p, _) = run_inspected(
        fallback_fixture(vec![ev(2, 31.0, od_pool(), 1.0)], vec![]),
        hedge(),
    );
    p.lock().unwrap().assert_no_recovery_bookkeeping();
    assert_eq!(
        transitions(&d),
        ["fallback_created", "prespin_started", "adopted_as_recovery"]
    );
    assert_eq!(recovery_rows(&d, 1), [("kill", "adopted", 31.0)]);
    assert_eq!(launch_rows(&d), [(1, 10.0), (2, 30.0)]);
}

/// Test 28. o's kill callback sees r's notice and first closes ownership of r.
#[test]
fn opf_simultaneous_fallback_kill_and_prespin_notice() {
    let (d, p, _) = run_inspected(
        fallback_fixture(
            vec![ev(2, 31.0, od_pool(), 1.0), ev(3, 31.0, spot_pool(), 1.0)],
            vec![(3, 120.0)],
        ),
        hedge(),
    );
    p.lock().unwrap().assert_no_recovery_bookkeeping();
    assert_eq!(
        transitions(&d),
        [
            "fallback_created",
            "prespin_started",
            "abandoned",
            "fallback_interrupted"
        ]
    );
    assert_eq!(launch_rows(&d), [(1, 10.0), (2, 30.0), (3, 31.0)]);
    assert_eq!(recovery_rows(&d, 1), [("kill", "launched", 31.0)]);
    assert!(recovery_rows(&d, 2).is_empty());
    // Only the first probe fires (legacy `timer:0`; TagAlloc tags start at 1).
    assert!(!d.trace.iter().any(|s| s == "timer:2"));
    assert_eq!(
        d.insts[&InstanceId(2)].end,
        Some((151.0, EndKind::ProviderKill))
    );
}

/// Review finding (OPF make-before-break onto a hidden-dead standby). The standby 1 dies
/// without notice at 5 (detected at 65, `detect_s = 60`) and still looks ready; the notice on
/// the serving instance 0 at 10 picks it. The driver rejects the promotion, so the noticed
/// replica is not retired: OPF repairs it as with no standby (`replace_at = "notice"`: a
/// replacement launch at 10), and the standby's detected loss replenishes it at 65.
#[test]
fn opf_rejected_promotion_of_hidden_dead_standby_repairs_normally() {
    let mut f = fixture(
        vec![ev(1, 5.0, spot_pool(), 1.0), ev(2, 10.0, spot_pool(), 1.0)],
        vec![(2, 120.0)],
        ScriptedLaunch::default(),
    );
    f.fleet.push(standby(Market::Spot));
    f.victim = Some(Box::new(FirstSlots(vec![(1, vec![1]), (2, vec![0])])));
    f.detect_s = 60.0;
    let (d, p, _) = run_inspected(f, legacy_params());
    assert_eq!(recovery_rows(&d, 0), [("notice", "promoted", 10.0), ("notice", "launched", 10.0)]);
    assert_eq!(launch_rows(&d), [(2, 10.0), (3, 65.0)], "the replacement, then one replenishment");
    assert!(!d.insts[&InstanceId(2)].standby);
    assert!(d.insts[&InstanceId(3)].standby);
    p.lock().unwrap().assert_no_recovery_bookkeeping();
}
