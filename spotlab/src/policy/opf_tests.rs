//! `overprovision_fallback` against the scripted context: promotion, replenishment, on-demand
//! fallback and retry, replica-aware repair at `W >= 2`, packed width-1 replicas, and the
//! spothedge rebalance.

use std::collections::BTreeMap;

use super::api::{
    ExecutionKey, InstanceId, LaunchPurpose, LayoutId, Market, NoteReason, PolicyNote,
    RebalanceTransition, RecoveryOutcome, RecoveryPhase, RecoveryPolicy, ReplicaId, ReplicaState,
    ReplicaTarget, Role, SlotOccupancy, SlotTarget,
};
use super::{build, OverprovisionFallback};
use crate::driver::doubles::{Act, MockCtx};
use crate::policy::{OpfParams, PolicyInputs, PolicyParams, Rebalance, ReplaceAt};

const ROLE: Role = Role::Aggregated;
const SPOT: Market = Market::Spot;
const OD: Market = Market::OnDemand;

fn opf(at: ReplaceAt) -> OverprovisionFallback {
    OverprovisionFallback::new(true, at, OpfParams::default())
}

fn hedge() -> OpfParams {
    OpfParams {
        rebalance: Rebalance::Spothedge,
        rebalance_probe_s: 100.0,
        rebalance_cooldown_s: 0.0,
        rebalance_budget_frac: 0.1,
        rebalance_drain_timeout_s: 600.0,
        od_fallback: true,
    }
}

/// Standby launches: (market, weights_resident, purpose, accepted).
fn standby_launches(m: &MockCtx) -> Vec<(Market, bool, LaunchPurpose, bool)> {
    m.log
        .iter()
        .filter_map(|a| match a {
            Act::LaunchStandby(r, o) => {
                assert!(r.standby);
                Some((r.market, r.weights_resident, r.purpose, !matches!(o, super::api::LaunchOutcome::Unavailable { .. })))
            }
            _ => None,
        })
        .collect()
}

fn launch_targets(m: &MockCtx) -> Vec<(Market, LaunchPurpose)> {
    m.slot_targets()
        .into_iter()
        .filter_map(|t| match t {
            SlotTarget::Launch(r) => Some((r.market, r.purpose)),
            _ => None,
        })
        .collect()
}

fn notes(m: &MockCtx) -> Vec<PolicyNote> {
    m.log
        .iter()
        .filter_map(|a| match a {
            Act::Note(n) => Some(n.clone()),
            _ => None,
        })
        .collect()
}

fn transitions(m: &MockCtx) -> Vec<RebalanceTransition> {
    notes(m)
        .into_iter()
        .filter_map(|n| match n {
            PolicyNote::Rebalance { transition, .. } => Some(transition),
            _ => None,
        })
        .collect()
}

#[test]
fn builds_by_name() {
    let params = PolicyParams { standby_weights_resident: true, opf: hedge(), ..PolicyParams::default() };
    let p = build("overprovision_fallback", &params, &PolicyInputs::default()).unwrap();
    assert_eq!(p.name(), "overprovision_fallback");
}

#[test]
fn lost_member_promotes_a_standby_and_replenishes_it() {
    let mut m = MockCtx::new();
    let fleet = m.add_fleet(ROLE, SPOT, 2);
    let sb = m.add_instance(ROLE, "t1", SPOT, true);
    let mut p = opf(ReplaceAt::Kill);
    let (r, inst) = fleet[0];
    m.kill(&mut p, inst, &["0/a"]);
    assert_eq!(m.resubmitted(), ["0/a"]);
    assert_eq!(m.slot_targets(), [SlotTarget::PromoteStandby(sb)]);
    assert_eq!(standby_launches(&m), [(SPOT, true, LaunchPurpose::Standby, true)]);
    assert!(notes(&m).contains(&PolicyNote::Recovery {
        victim: inst,
        phase: RecoveryPhase::Kill,
        outcome: RecoveryOutcome::Promoted { standby: sb },
    }));
    m.activate(&mut p, r);
    assert_eq!(m.instance_replicas_of(sb), [r]);
    // The promoted standby is an ordinary member now: its own loss launches (the replenished
    // standby is still booting).
    m.kill(&mut p, sb, &[]);
    assert_eq!(launch_targets(&m), [(SPOT, LaunchPurpose::Replacement)]);
}

#[test]
fn standby_promoted_at_the_notice_carries_through_the_loss() {
    let mut m = MockCtx::new();
    let fleet = m.add_fleet(ROLE, SPOT, 1);
    let sb = m.add_instance(ROLE, "t1", SPOT, true);
    let mut p = opf(ReplaceAt::Kill);
    let (r, inst) = fleet[0];
    m.notice(&mut p, inst, 120.0);
    // Make-before-break: the standby is promoted into a new replica at the notice.
    let plans = m.plans();
    assert_eq!(plans.len(), 1);
    assert_eq!(plans[0].replicas[0].target, ReplicaTarget::New);
    assert_eq!(m.slot_targets(), [SlotTarget::PromoteStandby(sb)]);
    assert_eq!(m.replicas[&r].state, ReplicaState::Serving, "the replica serves through the lead");
    assert!(standby_launches(&m).is_empty(), "the victim is still alive");
    // The noticed replica is superseded once the plan is applied.
    m.deliver_outcomes(&mut p);
    let new = new_replicas(&m, &[r]);
    m.activate(&mut p, new[0]);
    assert_eq!(m.instance_replicas_of(sb), new);
    // The noticed replica drains and retires: never repaired, at its drain or its loss.
    m.now = 110.0;
    m.drained(&mut p, r);
    m.now = 120.0;
    m.kill(&mut p, inst, &[]);
    assert_eq!(m.plans().len(), 1);
    assert_eq!(standby_launches(&m).len(), 1, "exactly one replenishment");
    assert!(launch_targets(&m).is_empty());
    p.assert_no_recovery_bookkeeping();
}

/// Replicas the policy created (not among `old`).
fn new_replicas(m: &MockCtx, old: &[ReplicaId]) -> Vec<ReplicaId> {
    m.replicas.keys().copied().filter(|r| !old.contains(r)).collect()
}

#[test]
fn notice_without_standby_waits_for_the_loss_in_kill_mode() {
    let mut m = MockCtx::new();
    let fleet = m.add_fleet(ROLE, SPOT, 1);
    let mut p = opf(ReplaceAt::Kill);
    let (r, inst) = fleet[0];
    m.notice(&mut p, inst, 120.0);
    assert!(m.plans().is_empty());
    assert!(notes(&m).contains(&PolicyNote::Recovery {
        victim: inst,
        phase: RecoveryPhase::Notice,
        outcome: RecoveryOutcome::Open,
    }));
    m.now = 120.0;
    m.kill(&mut p, inst, &[]);
    assert_eq!(launch_targets(&m), [(SPOT, LaunchPurpose::Replacement)]);
    m.activate(&mut p, r);
}

#[test]
fn lost_standby_is_replenished_and_a_refusal_retried() {
    let mut m = MockCtx::new();
    m.add_fleet(ROLE, SPOT, 1);
    let sb = m.add_instance(ROLE, "t1", SPOT, true);
    let mut p = opf(ReplaceAt::Kill);
    m.unavailable.insert(SPOT, 300.0);
    m.notice(&mut p, sb, 100.0);
    assert!(m.log.is_empty(), "a standby notice does nothing");
    m.kill(&mut p, sb, &[]);
    assert_eq!(standby_launches(&m), [(SPOT, true, LaunchPurpose::Standby, false)]);
    assert!(m.plans().is_empty());
    m.fire_timers(&mut p, 300.0);
    assert_eq!(standby_launches(&m)[1], (SPOT, true, LaunchPurpose::Standby, true));
    assert!(m.timers.is_empty());
}

#[test]
fn spot_refusal_falls_back_to_on_demand() {
    let mut m = MockCtx::new();
    let fleet = m.add_fleet(ROLE, SPOT, 2);
    let mut p = opf(ReplaceAt::Kill);
    m.unavailable.insert(SPOT, 500.0);
    let (r, inst) = fleet[0];
    m.kill(&mut p, inst, &[]);
    assert_eq!(m.launch_attempts(), [(SPOT, false), (OD, true)]);
    assert_eq!(launch_targets(&m), [(SPOT, LaunchPurpose::Replacement), (OD, LaunchPurpose::Fallback)]);
    let o = m.launched()[0];
    assert!(notes(&m).contains(&PolicyNote::Recovery {
        victim: inst,
        phase: RecoveryPhase::Kill,
        outcome: RecoveryOutcome::Launched { inst: o, market: OD },
    }));
    assert!(transitions(&m).is_empty(), "no fallback entry without spothedge");
    m.activate(&mut p, r);
    // The fallback keeps its spot lineage: its own loss asks for spot first.
    m.unavailable.clear();
    m.kill(&mut p, o, &[]);
    assert_eq!(m.launch_attempts().last(), Some(&(SPOT, true)));
}

#[test]
fn refusal_in_every_market_is_retried_without_a_standby_check() {
    let mut m = MockCtx::new();
    let fleet = m.add_fleet(ROLE, SPOT, 1);
    let mut p = opf(ReplaceAt::Kill);
    m.unavailable.insert(SPOT, 500.0);
    m.unavailable.insert(OD, 600.0);
    let (r, inst) = fleet[0];
    m.kill(&mut p, inst, &[]);
    assert_eq!(m.launch_attempts(), [(SPOT, false), (OD, false)]);
    assert!(notes(&m).contains(&PolicyNote::Recovery {
        victim: inst,
        phase: RecoveryPhase::Kill,
        outcome: RecoveryOutcome::Retry { at: 500.0 },
    }));
    assert_eq!(m.timers.iter().map(|t| t.0).collect::<Vec<_>>(), [500.0], "earliest until");
    // A standby that appears meanwhile is not used by the retry (legacy).
    m.add_instance(ROLE, "t1", SPOT, true);
    m.fire_timers(&mut p, 500.0);
    assert_eq!(m.launch_attempts(), [(SPOT, false), (OD, false), (SPOT, true)]);
    assert!(!m.slot_targets().iter().any(|t| matches!(t, SlotTarget::PromoteStandby(_))));
    m.activate(&mut p, r);
    assert!(m.timers.is_empty());
}

#[test]
fn od_fallback_off_tries_spot_only() {
    let mut m = MockCtx::new();
    let fleet = m.add_fleet(ROLE, SPOT, 1);
    let params = OpfParams { od_fallback: false, ..OpfParams::default() };
    let mut p = OverprovisionFallback::new(false, ReplaceAt::Kill, params);
    m.unavailable.insert(SPOT, 200.0);
    m.kill(&mut p, fleet[0].1, &[]);
    assert_eq!(m.launch_attempts(), [(SPOT, false)]);
    m.fire_timers(&mut p, 200.0);
    assert_eq!(m.launch_attempts(), [(SPOT, false), (SPOT, true)]);
}

#[test]
fn wide_replica_replaces_only_the_lost_member() {
    for with_standby in [true, false] {
        let mut m = MockCtx::new();
        let ms: Vec<InstanceId> = (0..2).map(|_| m.add_instance(ROLE, "t1", SPOT, false)).collect();
        let r = m.add_replica(LayoutId(0), &ms);
        let sb = with_standby.then(|| m.add_instance(ROLE, "t1", SPOT, true));
        let mut p = opf(ReplaceAt::Kill);
        m.kill(&mut p, ms[0], &["0/a"]);
        let t = m.slot_targets();
        assert_eq!(t.len(), 2);
        assert_eq!(t[1], SlotTarget::Use(ms[1]), "the survivor is kept");
        match sb {
            Some(sb) => {
                assert_eq!(t[0], SlotTarget::PromoteStandby(sb));
                assert!(launch_targets(&m).is_empty());
                assert_eq!(standby_launches(&m).len(), 1);
            }
            None => {
                assert!(matches!(t[0], SlotTarget::Launch(_)));
                assert_eq!(m.launched().len(), 1, "one member, not a whole replica");
            }
        }
        m.activate(&mut p, r);
        assert_eq!(m.replicas[&r].members.len(), 2);
    }
}

#[test]
fn wide_replica_replaced_at_the_notice_keeps_the_survivor() {
    let mut m = MockCtx::new();
    let ms: Vec<InstanceId> = (0..3).map(|_| m.add_instance(ROLE, "t1", SPOT, false)).collect();
    let r = m.add_replica(LayoutId(0), &ms);
    let mut p = opf(ReplaceAt::Notice);
    m.notice(&mut p, ms[1], 120.0);
    let t = m.slot_targets();
    assert_eq!((t[0].clone(), t[2].clone()), (SlotTarget::Use(ms[0]), SlotTarget::Use(ms[2])));
    assert!(matches!(t[1], SlotTarget::Launch(_)));
    let next = m.launched()[0];
    m.now = 120.0;
    m.kill(&mut p, ms[1], &[]);
    assert_eq!(m.slot_targets().split_off(3), [SlotTarget::Use(ms[0]), SlotTarget::KeepReservation(next), SlotTarget::Use(ms[2])]);
    assert_eq!(m.launched().len(), 1);
    m.activate(&mut p, r);
}

#[test]
fn stopped_wide_replica_replaces_its_noticed_member_at_once() {
    let mut m = MockCtx::new();
    let ms: Vec<InstanceId> = (0..2).map(|_| m.add_instance(ROLE, "t1", SPOT, false)).collect();
    let r = m.add_replica(LayoutId(0), &ms);
    let mut p = opf(ReplaceAt::Kill);
    m.notice(&mut p, ms[1], 300.0);
    m.kill(&mut p, ms[0], &[]);
    assert!(m.slot_targets().iter().all(|t| matches!(t, SlotTarget::Launch(_))), "both slots launch");
    assert_eq!(m.launched().len(), 2);
    // The noticed member's own loss later launches nothing more.
    m.now = 300.0;
    m.kill(&mut p, ms[1], &[]);
    assert_eq!(m.launched().len(), 2);
    m.activate(&mut p, r);
}

#[test]
fn packed_w1_standby_promotion_binds_k_replicas_on_one_inst() {
    let mut m = MockCtx::new();
    let inst = m.add_instance(ROLE, "t4", SPOT, false);
    let rs: Vec<_> = (0..3).map(|_| m.add_replica(LayoutId(0), &[inst])).collect();
    let sb = m.add_instance(ROLE, "t4", SPOT, true);
    let mut p = opf(ReplaceAt::Kill);
    m.notice(&mut p, inst, 120.0);
    // One single-replica plan each: k new replicas packed on the promoted standby.
    let plans = m.plans();
    assert_eq!(plans.len(), 3);
    assert!(plans.iter().all(|p| p.replicas.len() == 1 && p.replicas[0].target == ReplicaTarget::New));
    assert_eq!(m.slot_targets(), vec![SlotTarget::PromoteStandby(sb); 3]);
    m.deliver_outcomes(&mut p);
    m.now = 120.0;
    m.kill(&mut p, inst, &[]);
    assert_eq!(m.plans().len(), 3, "the noticed replicas retire");
    assert_eq!(standby_launches(&m).len(), 1, "one replenishment for the k losses");
    assert!(launch_targets(&m).is_empty());
    let new = new_replicas(&m, &rs);
    for r in &new {
        m.activate(&mut p, *r);
    }
    assert_eq!(m.instance_replicas_of(sb), new);
    p.assert_no_recovery_bookkeeping();
}

#[test]
fn packed_w1_loss_launches_once_for_k_replicas() {
    let mut m = MockCtx::new();
    let inst = m.add_instance(ROLE, "t4", SPOT, false);
    let rs: Vec<_> = (0..3).map(|_| m.add_replica(LayoutId(0), &[inst])).collect();
    let mut p = opf(ReplaceAt::Kill);
    m.unavailable.insert(SPOT, 500.0);
    m.kill(&mut p, inst, &["0/a"]);
    assert_eq!(m.launch_attempts(), [(SPOT, false), (OD, true)], "one spot attempt, one fallback");
    let o = m.launched()[0];
    let keeps = m.slot_targets().into_iter().filter(|t| *t == SlotTarget::KeepReservation(o)).count();
    assert_eq!(keeps, 2, "the other replicas keep a reservation on it");
    for r in &rs {
        m.activate(&mut p, *r);
    }
    assert_eq!(m.instance_replicas_of(o), rs);
}

#[test]
fn packed_w1_notice_at_notice_mode_launches_once() {
    let mut m = MockCtx::new();
    let inst = m.add_instance(ROLE, "t4", SPOT, false);
    let rs: Vec<_> = (0..4).map(|_| m.add_replica(LayoutId(0), &[inst])).collect();
    let mut p = opf(ReplaceAt::Notice);
    m.notice(&mut p, inst, 120.0);
    assert_eq!(m.launched().len(), 1);
    let next = m.launched()[0];
    m.now = 120.0;
    m.kill(&mut p, inst, &[]);
    assert_eq!(m.launched().len(), 1);
    for r in &rs {
        assert_eq!(m.replicas[r].slots.len(), 1);
        m.activate(&mut p, *r);
    }
    assert_eq!(m.instance_replicas_of(next), rs);
}

/// A fleet of two with replica 0's spot launch refused: its on-demand fallback serves.
fn fallback_fleet(params: OpfParams) -> (MockCtx, OverprovisionFallback, Vec<(super::api::ReplicaId, InstanceId)>, InstanceId) {
    let mut m = MockCtx::new();
    let fleet = m.add_fleet(ROLE, SPOT, 2);
    let mut p = OverprovisionFallback::new(true, ReplaceAt::Kill, params);
    p.set_role_targets(&BTreeMap::from([(ROLE, 2)]));
    m.unavailable.insert(SPOT, 50.0);
    m.kill(&mut p, fleet[0].1, &[]);
    let o = m.launched()[0];
    assert_eq!(m.insts[&o].market, OD);
    m.activate(&mut p, fleet[0].0);
    m.unavailable.clear();
    (m, p, fleet, o)
}

fn key(m: &MockCtx, r: super::api::ReplicaId) -> ExecutionKey {
    m.key(r)
}

#[test]
fn spothedge_prespins_commits_and_drains_the_fallback() {
    let (mut m, mut p, fleet, o) = fallback_fleet(hedge());
    let r0 = fleet[0].0;
    assert_eq!(transitions(&m), [RebalanceTransition::FallbackCreated]);
    assert_eq!(m.timers.iter().map(|t| t.0).collect::<Vec<_>>(), [100.0]);
    m.fire_timers(&mut p, 100.0);
    let pre = standby_launches(&m);
    assert_eq!(pre, [(SPOT, true, LaunchPurpose::Rebalance, true)]);
    let r = *m.launched().last().unwrap();
    assert_eq!(transitions(&m)[1], RebalanceTransition::PrespinStarted);
    let k0 = key(&m, r0);
    m.standby_ready(&mut p, r);
    assert_eq!(m.plans().last().unwrap().replicas[0].slots, [SlotTarget::PromoteStandby(r)]);
    assert!(m.log.contains(&Act::Drain(k0)));
    assert_eq!(transitions(&m)[2], RebalanceTransition::Committed);
    assert_eq!(m.replicas[&r0].state, ReplicaState::Serving, "o serves until drained");
    m.drained(&mut p, r0);
    assert_eq!(m.plans().last().unwrap().replicas[0].slots, [SlotTarget::KeepReservation(r)]);
    assert!(m.log.contains(&Act::Terminate(o)));
    assert_eq!(transitions(&m)[3], RebalanceTransition::Drained);
    m.activate(&mut p, r0);
    assert_eq!(m.instance_replicas_of(r), [r0]);
    // The drain timeout is fenced.
    let n = m.log.len();
    m.fire_timers(&mut p, 10_000.0);
    assert_eq!(m.log.len(), n);
}

#[test]
fn spothedge_drain_timeout_kills_the_workers_and_terminates() {
    let (mut m, mut p, fleet, o) = fallback_fleet(hedge());
    let r0 = fleet[0].0;
    m.fire_timers(&mut p, 100.0);
    let r = *m.launched().last().unwrap();
    m.standby_ready(&mut p, r);
    let k0 = key(&m, r0);
    let from = m.log.len();
    m.fire_timers(&mut p, 700.0);
    assert!(m.log[from..].contains(&Act::KillWorkers(k0)));
    assert!(m.log[from..].contains(&Act::Terminate(o)));
    assert_eq!(transitions(&m).last(), Some(&RebalanceTransition::DrainTimeout));
    m.apply_worker_kills(&mut p, from);
    assert_eq!(m.plans().last().unwrap().replicas[0].slots, [SlotTarget::KeepReservation(r)]);
    m.activate(&mut p, r0);
    assert_eq!(m.instance_replicas_of(r), [r0]);
}

#[test]
fn spothedge_noticed_prespin_is_abandoned_and_the_probe_rearmed() {
    let (mut m, mut p, _fleet, o) = fallback_fleet(hedge());
    m.fire_timers(&mut p, 100.0);
    let r = *m.launched().last().unwrap();
    m.notice(&mut p, r, 150.0);
    assert!(notes(&m).contains(&PolicyNote::Rebalance {
        od: o,
        spot: Some(r),
        transition: RebalanceTransition::Abandoned,
        reason: NoteReason::Notice,
    }));
    assert_eq!(m.timers.iter().map(|t| t.0).collect::<Vec<_>>(), [200.0], "probe re-armed");
    // r's loss is dismissed: no replenishment, no plan.
    let n = m.log.len();
    m.now = 150.0;
    m.kill(&mut p, r, &[]);
    assert_eq!(m.log.len(), n);
    // The next probe pre-spins again.
    m.fire_timers(&mut p, 200.0);
    assert_eq!(standby_launches(&m).len(), 2);
}

#[test]
fn spothedge_probe_defers_on_deficit_and_budget() {
    let (mut m, mut p, fleet, _o) = fallback_fleet(hedge());
    // A noticed member leaves the role one replica short: deficit.
    m.notice(&mut p, fleet[1].1, 1_000.0);
    m.fire_timers(&mut p, 100.0);
    assert_eq!(p.probe_deferrals(ROLE).deficit, 1);
    assert!(standby_launches(&m).is_empty());
    // Once replaced, a second fallback appears; the budget (max(1, ⌈0.1·2⌉) = 1) lets one
    // rebalance run at a time.
    m.now = 1_000.0;
    m.unavailable.insert(SPOT, 1_050.0);
    m.kill(&mut p, fleet[1].1, &[]);
    m.activate(&mut p, fleet[1].0);
    m.unavailable.clear();
    m.fire_timers(&mut p, 1_200.0);
    assert_eq!(standby_launches(&m).len(), 1, "one pre-spin");
    assert!(p.probe_deferrals(ROLE).budget >= 1);
}

#[test]
fn spothedge_fallback_noticed_during_prespin_adopts_the_prespin() {
    let (mut m, mut p, fleet, o) = fallback_fleet(hedge());
    let r0 = fleet[0].0;
    m.fire_timers(&mut p, 100.0);
    let r = *m.launched().last().unwrap();
    m.notice(&mut p, o, 400.0);
    assert!(transitions(&m).contains(&RebalanceTransition::AdoptedAsRecovery));
    assert!(notes(&m).contains(&PolicyNote::Recovery {
        victim: o,
        phase: RecoveryPhase::Notice,
        outcome: RecoveryOutcome::Adopted { inst: r },
    }));
    // Promoted into o's slot once booted; o's loss launches nothing.
    // Promoted once booted, make-before-break (o is noticed); o's loss launches nothing.
    m.standby_ready(&mut p, r);
    let last = m.plans().last().unwrap().replicas[0].clone();
    assert_eq!((last.target, last.slots), (ReplicaTarget::New, vec![SlotTarget::PromoteStandby(r)]));
    m.deliver_outcomes(&mut p);
    m.now = 400.0;
    m.kill(&mut p, o, &[]);
    assert_eq!(m.launched().len(), 2, "the fallback and the adopted pre-spin only");
    let new = new_replicas(&m, &fleet.iter().map(|f| f.0).collect::<Vec<_>>());
    assert_eq!(new.len(), 1);
    m.activate(&mut p, new[0]);
    assert_eq!(m.instance_replicas_of(r), new);
    assert_ne!(m.replicas[&r0].state, ReplicaState::Serving, "r0 retired");
}

/// `replace_at = "kill"`: a replica that drains during its member's notice lead is not repaired
/// at the drain; the noticed member (still attached, as the driver shows it) is replaced at its
/// loss.
#[test]
fn kill_mode_holds_a_drained_replicas_noticed_member_until_its_loss() {
    let mut m = MockCtx::new();
    let fleet = m.add_fleet(ROLE, SPOT, 1);
    let mut p = opf(ReplaceAt::Kill);
    let (r, inst) = fleet[0];
    m.notice(&mut p, inst, 120.0);
    m.now = 10.0;
    m.drained(&mut p, r);
    assert!(matches!(m.replicas[&r].slots[0], SlotOccupancy::Attached(_)), "{:?}", m.replicas[&r]);
    assert!(launch_targets(&m).is_empty(), "held until the loss: {:?}", m.plans());
    m.now = 120.0;
    m.kill(&mut p, inst, &[]);
    assert_eq!(launch_targets(&m), [(SPOT, LaunchPurpose::Replacement)]);
}

/// A standby that died without notice still looks ready until its loss is detected. OPF picks
/// it at a serving member's notice; the driver rejects the promotion. The noticed replica is
/// not retired: its member is repaired as if no standby were available (here, at its loss).
#[test]
fn rejected_promotion_of_an_undetected_dead_standby_repairs_normally() {
    let mut m = MockCtx::new();
    let fleet = m.add_fleet(ROLE, SPOT, 1);
    let sb = m.add_instance(ROLE, "t1", SPOT, true);
    let mut p = opf(ReplaceAt::Kill);
    let (r, inst) = fleet[0];
    m.hidden_dead.insert(sb);
    m.notice(&mut p, inst, 120.0);
    assert_eq!(m.slot_targets(), [SlotTarget::PromoteStandby(sb)]);
    assert_eq!(m.replicas.len(), 1, "the make-before-break replica was not created");
    m.deliver_outcomes(&mut p);
    assert_eq!(m.plans().len(), 1, "kill mode without a usable standby: nothing until the loss");
    assert!(notes(&m).contains(&PolicyNote::Recovery {
        victim: inst,
        phase: RecoveryPhase::Notice,
        outcome: RecoveryOutcome::Open,
    }));
    // The standby's loss is detected: replenished once, like for like.
    m.now = 30.0;
    m.hidden_dead.remove(&sb);
    m.kill(&mut p, sb, &[]);
    assert_eq!(standby_launches(&m), [(SPOT, true, LaunchPurpose::Standby, true)]);
    // The noticed member's loss repairs its replica.
    m.now = 120.0;
    m.kill(&mut p, inst, &["0/a"]);
    assert_eq!(m.resubmitted(), ["0/a"]);
    assert_eq!(launch_targets(&m), [(SPOT, LaunchPurpose::Replacement)]);
    assert_eq!(m.plans().last().unwrap().replicas[0].target, ReplicaTarget::Existing(key(&m, r)));
    m.activate(&mut p, r);
    assert_eq!(m.replicas[&r].state, ReplicaState::Serving);
    p.assert_no_recovery_bookkeeping();
}

/// Two members of a width-2 replica die together with on-demand fallback off: one spot launch
/// is accepted and one refused, so the replica rebuilds on a partial plan. The recovery retry
/// re-plans its vacant seat (keeping the accepted launch) instead of skipping the replica.
#[test]
fn retry_refills_the_vacant_seat_of_a_partially_rebuilt_replica() {
    let mut m = MockCtx::new();
    let ms: Vec<InstanceId> = (0..2).map(|_| m.add_instance(ROLE, "t1", SPOT, false)).collect();
    let r = m.add_replica(LayoutId(0), &ms);
    let params = OpfParams { od_fallback: false, ..OpfParams::default() };
    let mut p = OverprovisionFallback::new(false, ReplaceAt::Kill, params);
    m.launch_script = [None, Some(200.0)].into();
    m.kill_together(&mut p, &ms, &["0/a"]);
    assert_eq!(m.launch_attempts(), [(SPOT, true), (SPOT, false)]);
    let first = m.launched()[0];
    assert_eq!(m.replicas[&r].state, ReplicaState::Reconfiguring);
    assert_eq!(m.replicas[&r].slots, [SlotOccupancy::PendingLaunch(first), SlotOccupancy::Vacant]);
    assert!(notes(&m).contains(&PolicyNote::Recovery {
        victim: ms[1],
        phase: RecoveryPhase::Kill,
        outcome: RecoveryOutcome::Retry { at: 200.0 },
    }));
    m.fire_timers(&mut p, 200.0);
    assert_eq!(m.launch_attempts(), [(SPOT, true), (SPOT, false), (SPOT, true)], "the vacant seat is retried");
    let last = m.plans().last().unwrap().replicas[0].clone();
    assert_eq!(last.target, ReplicaTarget::Existing(key(&m, r)));
    assert_eq!(last.slots[0], SlotTarget::KeepReservation(first), "the accepted launch is kept");
    assert!(matches!(last.slots[1], SlotTarget::Launch(_)));
    m.activate(&mut p, r);
    assert!(m.timers.is_empty());
    p.assert_no_recovery_bookkeeping();
}
