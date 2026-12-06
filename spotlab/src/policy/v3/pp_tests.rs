//! `pp_shrink_restart` and `pp_spotserve` against the scripted context.

use super::api::{
    ActionError, ActionOutcome, InstanceId, LayoutId, Market, PlanScope, RecoveryPolicy, ReplicaId,
    ReplicaState, ReplicaTarget, Role, RoleEpoch, SlotOccupancy, SlotTarget, StageInfo,
};
use super::shrink::ShrinkRestart;
use super::spotserve::SpotServe;
use super::api::Cutover;
use super::build_v3;
use crate::driver::doubles::{Act, MockCtx};
use crate::policy::{PolicyInputs, PolicyParams, PpRestore, ReplaceAt, ShrinkParams};

const ROLE: Role = Role::Aggregated;
const FULL: LayoutId = LayoutId(0);

fn stages(n: usize) -> Vec<StageInfo> {
    (0..n).map(|_| StageInfo { layers: 2, weight_bytes: 200, ..Default::default() }).collect()
}

/// A role with the given layouts (planned first) and one replica per market in `markets`, each
/// on `width` fresh instances. Planned placement: `width` devices per market.
fn pp_role(layouts: &[(u64, usize)], markets: &[Market]) -> (MockCtx, Vec<(ReplicaId, Vec<InstanceId>)>) {
    let mut m = MockCtx::new();
    m.layouts.insert(ROLE, layouts.iter().map(|&(l, w)| (LayoutId(l), stages(w))).collect());
    let width = layouts[0].1;
    let mut placement: Vec<((String, Market), usize)> = Vec::new();
    let mut reps = Vec::new();
    for &market in markets {
        let insts: Vec<_> = (0..width).map(|_| m.add_instance(ROLE, "t8", market, false)).collect();
        reps.push((m.add_replica(FULL, &insts), insts));
        match placement.iter_mut().find(|p| p.0 .1 == market) {
            Some(p) => p.1 += width,
            None => placement.push((("z1".into(), market), width)),
        }
    }
    m.placement.insert(ROLE, placement);
    (m, reps)
}

fn standbys_launched(m: &MockCtx) -> Vec<InstanceId> {
    m.log
        .iter()
        .filter_map(|a| match a {
            Act::LaunchStandby(r, o) if r.standby => super::repair::accepted(o).ok(),
            _ => None,
        })
        .collect()
}

fn uses(t: &SlotTarget, id: InstanceId) -> bool {
    matches!(t, SlotTarget::Use(i) | SlotTarget::PromoteStandby(i) | SlotTarget::KeepReservation(i) if *i == id)
}

// ---- pp_shrink_restart ----

fn shrink(grace_s: f64, restore: PpRestore, at: ReplaceAt) -> ShrinkRestart {
    ShrinkRestart::new(at, ShrinkParams { grace_s, restore })
}

#[test]
fn shrink_to_survivors_then_restore_at_the_planned_width() {
    for restore in [PpRestore::Drain, PpRestore::Restart] {
        let (mut m, reps) = pp_role(&[(0, 4), (1, 3), (2, 2)], &[Market::Spot]);
        let (r, i) = (reps[0].0, reps[0].1.clone());
        let mut p = shrink(0.0, restore, ReplaceAt::Kill);
        m.kill(&mut p, i[1], &["0/a"]);
        assert_eq!(m.resubmitted(), ["0/a"]);
        // One owned replacement boots meanwhile; the replica restarts at P' = 3 on its survivors.
        let sb = standbys_launched(&m);
        assert_eq!(sb.len(), 1);
        let plans = m.plans();
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].replicas[0].target, ReplicaTarget::Existing(m.key(r)));
        assert_eq!(plans[0].replicas[0].layout, LayoutId(1));
        assert_eq!(plans[0].replicas[0].slots, vec![SlotTarget::Use(i[0]), SlotTarget::Use(i[2]), SlotTarget::Use(i[3])]);
        m.activate(&mut p, r);
        assert_eq!(m.replicas[&r].layout, LayoutId(1));
        // The replacement boots: the narrower engine is restored.
        let from = m.log.len();
        m.standby_ready(&mut p, sb[0]);
        let key = m.key(r);
        match restore {
            PpRestore::Drain => {
                assert_eq!(m.log[from..], [Act::Drain(key)]);
                m.drained(&mut p, r);
            }
            PpRestore::Restart => {
                assert_eq!(m.log[from..], [Act::KillWorkers(key)]);
                m.apply_worker_kills(&mut p, from);
            }
        }
        let plans = m.plans();
        assert_eq!(plans.len(), 2);
        assert_eq!(plans[1].replicas[0].layout, FULL);
        // Survivors return to their planned stages; the standby is promoted into the gap.
        assert_eq!(
            plans[1].replicas[0].slots,
            vec![SlotTarget::Use(i[0]), SlotTarget::PromoteStandby(sb[0]), SlotTarget::Use(i[2]), SlotTarget::Use(i[3])]
        );
        m.activate(&mut p, r);
        assert_eq!((m.replicas[&r].layout, m.replicas[&r].state), (FULL, ReplicaState::Serving));
        assert!(!m.log.iter().any(|a| matches!(a, Act::Terminate(_))), "the used standby is kept");
        // A second restore is not attempted at full width.
        m.fire_timers(&mut p, 1e6);
        assert_eq!(m.plans().len(), 2);
    }
}

#[test]
fn shrink_waits_out_the_grace_period() {
    let (mut m, reps) = pp_role(&[(0, 4), (1, 3)], &[Market::Spot]);
    let (r, i) = (reps[0].0, reps[0].1.clone());
    let mut p = shrink(100.0, PpRestore::Drain, ReplaceAt::Kill);
    m.kill(&mut p, i[1], &[]);
    assert!(m.plans().is_empty(), "waits for the grace period");
    assert_eq!(standbys_launched(&m).len(), 1);
    m.fire_timers(&mut p, 99.0);
    assert!(m.plans().is_empty());
    m.fire_timers(&mut p, 100.0);
    let plans = m.plans();
    assert_eq!(plans.len(), 1);
    assert_eq!((plans[0].replicas[0].layout, plans[0].replicas[0].slots.len()), (LayoutId(1), 3));
    m.activate(&mut p, r);
}

#[test]
fn shrink_skipped_when_replacements_boot_within_the_grace_period() {
    let (mut m, reps) = pp_role(&[(0, 4), (1, 3)], &[Market::Spot]);
    let (r, i) = (reps[0].0, reps[0].1.clone());
    let mut p = shrink(100.0, PpRestore::Drain, ReplaceAt::Kill);
    m.kill(&mut p, i[1], &[]);
    let sb = standbys_launched(&m)[0];
    m.now = 50.0;
    m.standby_ready(&mut p, sb);
    let plans = m.plans();
    assert_eq!(plans.len(), 1, "a full restart, no shrink");
    assert_eq!(plans[0].replicas[0].layout, FULL);
    assert_eq!(plans[0].replicas[0].slots[1], SlotTarget::PromoteStandby(sb));
    // The grace timer fires into a planned replica: nothing more.
    m.fire_timers(&mut p, 200.0);
    assert_eq!(m.plans().len(), 1);
    m.activate(&mut p, r);
    assert_eq!(m.replicas[&r].layout, FULL);
}

#[test]
fn shrink_without_a_fitting_layout_repairs_in_place() {
    // Three survivors, no width-3 layout: a full-size restart with a launched slot.
    let (mut m, reps) = pp_role(&[(0, 4), (1, 2)], &[Market::Spot]);
    let (r, i) = (reps[0].0, reps[0].1.clone());
    let mut p = shrink(0.0, PpRestore::Drain, ReplaceAt::Kill);
    m.kill(&mut p, i[2], &[]);
    assert!(standbys_launched(&m).is_empty());
    let plans = m.plans();
    assert_eq!(plans.len(), 1);
    assert_eq!(plans[0].replicas[0].layout, FULL);
    assert!(matches!(plans[0].replicas[0].slots[2], SlotTarget::Launch(_)));
    assert_eq!(plans[0].replicas[0].slots[0], SlotTarget::Use(i[0]));
    m.activate(&mut p, r);
}

/// One script under several names (width-1 fleet with a standby): the actions must match.
fn w1_script(name: &str, at: ReplaceAt) -> Vec<Act> {
    let params = PolicyParams { replace_at: Some(at), ..PolicyParams::default() };
    let mut p = build_v3(name, &params, &PolicyInputs::default()).unwrap();
    assert_eq!(p.name(), name);
    let mut m = MockCtx::new();
    m.layouts.insert(ROLE, vec![(FULL, stages(1))]);
    let fleet = m.add_fleet(ROLE, Market::Spot, 3);
    let packed = m.add_instance(ROLE, "t4", Market::Spot, false);
    let rs: Vec<_> = (0..2).map(|_| m.add_replica(FULL, &[packed])).collect();
    let sb = m.add_instance(ROLE, "t1", Market::Spot, true);
    m.notice(&mut *p, fleet[0].1, 120.0);
    m.notice(&mut *p, packed, 120.0);
    m.now = 120.0;
    m.kill(&mut *p, fleet[0].1, &["0/a"]);
    m.kill(&mut *p, packed, &["0/p"]);
    m.unavailable.insert(Market::Spot, 500.0);
    m.now = 200.0;
    m.kill(&mut *p, fleet[1].1, &["0/b"]);
    m.kill(&mut *p, sb, &[]);
    m.fire_timers(&mut *p, 600.0);
    for r in [fleet[0].0, fleet[1].0, rs[0], rs[1]] {
        m.activate(&mut *p, r);
    }
    m.log
}

#[test]
fn width_one_falls_back_to_in_place_replace() {
    for at in [ReplaceAt::Kill, ReplaceAt::Notice] {
        let drain = w1_script("drain", at);
        assert!(drain.iter().any(|a| matches!(a, Act::Reconfigure(..))));
        assert_eq!(drain, w1_script("pp_shrink_restart", at), "{at:?}");
        assert_eq!(drain, w1_script("pp_spotserve", at), "{at:?}");
    }
}

// ---- pp_spotserve ----

#[test]
fn spotserve_replans_the_role_after_a_member_loss() {
    let (mut m, reps) = pp_role(&[(0, 4), (1, 2)], &[Market::Spot, Market::Spot]);
    let lost = reps[1].1[1];
    let mut p = SpotServe::new(ReplaceAt::Kill);
    m.kill(&mut p, lost, &["0/a"]);
    assert_eq!(m.resubmitted(), ["0/a"]);
    // The group's deficit is launched as an owned standby.
    let sb = standbys_launched(&m);
    assert_eq!(sb.len(), 1);
    // Seven devices: 3 x PP2 (6 devices) beats 1 x PP4 (4 devices).
    let plans = m.plans();
    assert_eq!(plans.len(), 1);
    let plan = plans[0];
    assert_eq!(plan.cutover, Cutover::AtBatchBoundary);
    assert!(matches!(&plan.scope, PlanScope::RoleWide { expected, .. } if *expected == RoleEpoch(0)));
    assert_eq!(plan.replicas.len(), 3);
    assert!(plan.replicas.iter().all(|r| r.layout == LayoutId(1) && r.slots.len() == 2));
    let targets = m.slot_targets();
    assert!(!targets.iter().any(|t| uses(t, lost) || uses(t, sb[0])));
    // The intact replica keeps its identity, the stopped one is reused, the third is new.
    let ids: Vec<_> = plan.replicas.iter().map(|r| r.target).collect();
    assert!(ids.contains(&ReplicaTarget::Existing(m.key(reps[0].0))));
    assert!(ids.contains(&ReplicaTarget::Existing(m.key(reps[1].0))));
    assert!(ids.contains(&ReplicaTarget::New));
    assert!(m.txn.contains_key(&ROLE));
}

#[test]
fn spot_refusal_does_not_starve_on_demand() {
    let (mut m, reps) = pp_role(&[(0, 4), (1, 2)], &[Market::Spot, Market::OnDemand]);
    let (spot, od) = (reps[0].1.clone(), reps[1].1.clone());
    let mut p = SpotServe::new(ReplaceAt::Kill);
    // The on-demand member's notice only marks it going (replace at the loss).
    m.notice(&mut p, od[1], 300.0);
    assert!(m.log.is_empty());
    // Spot is refused; the on-demand group (tried after it) still launches its deficit.
    m.unavailable.insert(Market::Spot, 300.0);
    m.kill(&mut p, spot[1], &[]);
    assert_eq!(m.launch_attempts(), [(Market::Spot, false), (Market::OnDemand, true)]);
    // Spot retries at its own `until`, not before.
    m.fire_timers(&mut p, 299.0);
    assert_eq!(m.launch_attempts().len(), 2);
    m.fire_timers(&mut p, 300.0);
    assert_eq!(m.launch_attempts(), [(Market::Spot, false), (Market::OnDemand, true), (Market::Spot, true)]);
    // The on-demand loss itself launches nothing more: its deficit is already covered.
    m.kill(&mut p, od[1], &[]);
    assert_eq!(m.launch_attempts().len(), 3);
}

#[test]
fn spotserve_never_uses_a_noticed_donor() {
    let (mut m, reps) = pp_role(&[(0, 4), (1, 2)], &[Market::Spot, Market::Spot]);
    let noticed = reps[0].1[2];
    let mut p = SpotServe::new(ReplaceAt::Kill);
    m.notice(&mut p, noticed, 500.0);
    m.kill(&mut p, reps[1].1[1], &[]);
    assert!(m.plans().is_empty(), "a serving replica with a noticed member drains first");
    assert_eq!(standbys_launched(&m).len(), 2, "the noticed device does not count as live");
    m.drained(&mut p, reps[0].0);
    let plans = m.plans();
    assert_eq!(plans.len(), 1);
    assert_eq!(plans[0].replicas.len(), 3);
    assert!(!m.slot_targets().iter().any(|t| uses(t, noticed)), "noticed device used");
}

#[test]
fn ledger_counts_one_instance_once() {
    let (mut m, reps) = pp_role(&[(0, 4), (1, 2)], &[Market::Spot, Market::Spot]);
    let inst = reps[1].1[0];
    let mut p = SpotServe::new(ReplaceAt::Notice);
    m.notice(&mut p, inst, 120.0);
    assert_eq!(standbys_launched(&m).len(), 1);
    // Repeated notices and the loss of the same instance are one device going.
    let key = m.key(reps[1].0);
    for _ in 0..3 {
        p.on_member_notice(&mut m, Some(key), inst, 120.0);
    }
    m.now = 120.0;
    m.kill(&mut p, inst, &[]);
    assert_eq!(standbys_launched(&m).len(), 1);
}

#[test]
fn stale_role_epoch_rejection_replans() {
    let (mut m, reps) = pp_role(&[(0, 4), (1, 2)], &[Market::Spot, Market::Spot]);
    let (r1, lost) = (reps[1].0, reps[1].1[1]);
    let before = m.replicas.clone();
    let mut p = SpotServe::new(ReplaceAt::Kill);
    m.kill(&mut p, lost, &[]);
    assert_eq!(m.plans().len(), 1);
    let (id, _) = m.outcomes[0].clone();
    // The driver rejects the plan (a concurrent change moved the epoch): undo it.
    m.replicas = before;
    let v = m.replicas.get_mut(&r1).unwrap();
    v.key.generation += 1;
    v.state = ReplicaState::Reconfiguring;
    v.workers.clear();
    for s in v.slots.iter_mut() {
        if matches!(s, SlotOccupancy::Attached(mm) if mm.instance == lost) {
            *s = SlotOccupancy::Vacant;
        }
    }
    m.txn.clear();
    m.epochs.insert(ROLE, RoleEpoch(5));
    m.outcomes = vec![(id, ActionOutcome::Rejected(ActionError::StaleRoleEpoch))];
    m.deliver_outcomes(&mut p);
    let plans = m.plans();
    assert_eq!(plans.len(), 2, "planned again");
    assert!(matches!(&plans[1].scope, PlanScope::RoleWide { expected, .. } if *expected == RoleEpoch(5)));
    // Other outcomes are not replanned.
    let (id2, _) = m.outcomes[0].clone();
    m.outcomes = vec![(id2, ActionOutcome::Rejected(ActionError::Conflict))];
    m.txn.clear();
    m.deliver_outcomes(&mut p);
    assert_eq!(m.plans().len(), 2);
}
