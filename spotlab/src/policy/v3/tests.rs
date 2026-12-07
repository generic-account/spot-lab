//! `drain`, `replay` and the shared in-place repair against the scripted context, plus
//! `TagAlloc`.

use std::collections::BTreeSet;

use super::api::{
    FailKind, FailedInfo, InstanceId, LayoutId, Market, RecoveryPolicy, ReplicaState, ReplicaTarget,
    RequestId, Role, SlotTarget,
};
use super::{build_v3, Drain, Replay};
use crate::driver::doubles::{Act, MockCtx};
use crate::policy::tags::TagAlloc;
use crate::policy::{PolicyInputs, PolicyParams, ReplaceAt};

const ROLE: Role = Role::Aggregated;

fn launches(m: &MockCtx) -> usize {
    m.slot_targets().iter().filter(|s| matches!(s, SlotTarget::Launch(_))).count()
}

#[test]
fn tag_alloc_hands_out_unique_tags() {
    let mut m = MockCtx::new();
    let mut a: TagAlloc<&str> = TagAlloc::new();
    let mut b: TagAlloc<&str> = TagAlloc::with_base(1 << 32);
    let mut seen = BTreeSet::new();
    for i in 0..100 {
        let tag = if i % 2 == 0 { a.alloc("x") } else { a.arm(&mut m, 1.0, "y") };
        assert!(seen.insert(tag), "tag {tag} handed out twice");
        assert!(seen.insert(b.alloc("z")), "allocators with disjoint bases collided");
    }
    assert_eq!(m.timers.len(), 50, "arm sets one timer, alloc none");
    // A tag is taken once; a cancelled tag is ignored when its timer fires.
    let t = a.alloc("once");
    assert_eq!(a.take(t), Some("once"));
    assert_eq!(a.take(t), None);
    let keep = a.alloc("keep");
    let gone = a.alloc("gone");
    a.cancel_where(|p| *p == "gone");
    assert_eq!((a.take(gone), a.take(keep)), (None, Some("keep")));
    // A released tag is never reused.
    assert!(seen.insert(a.alloc("new")) && !seen.contains(&t));
    assert!(!a.is_empty() && TagAlloc::<u8>::new().is_empty());
}

#[test]
fn drain_resubmits_and_replaces_a_lost_member() {
    let mut m = MockCtx::new();
    let fleet = m.add_fleet(ROLE, Market::Spot, 2);
    let mut p = Drain::new(ReplaceAt::Kill);
    m.notice(&mut p, fleet[0].1, 120.0);
    assert!(m.log.is_empty(), "drain waits for the loss");
    m.kill(&mut p, fleet[0].1, &["0/a", "0/b"]);
    assert_eq!(m.resubmitted(), ["0/a", "0/b"]);
    let plans = m.plans();
    assert_eq!(plans.len(), 1);
    let key = m.key(fleet[0].0);
    assert_eq!((key.generation, plans[0].replicas[0].target), (1, ReplicaTarget::Existing(key)));
    assert!(matches!(&plans[0].replicas[0].slots[..], [SlotTarget::Launch(r)] if r.market == Market::Spot && !r.standby));
    assert_eq!(m.launched().len(), 1);
    // The repaired replica serves again on the same replica id.
    m.activate(&mut p, fleet[0].0);
    assert_eq!(m.replicas[&fleet[0].0].state, ReplicaState::Serving);
    assert_eq!(m.replicas.len(), 2);
}

/// One script, run under both names: the actions must be identical.
fn w1_script(name: &str, at: ReplaceAt) -> Vec<Act> {
    let params = PolicyParams { replace_at: Some(at), ..PolicyParams::default() };
    let mut p = build_v3(name, &params, &PolicyInputs::default()).unwrap();
    assert_eq!(p.name(), name);
    let mut m = MockCtx::new();
    let fleet = m.add_fleet(ROLE, Market::Spot, 3);
    let sb = m.add_instance(ROLE, "t1", Market::Spot, true);
    m.notice(&mut *p, fleet[0].1, 120.0);
    m.now = 120.0;
    m.kill(&mut *p, fleet[0].1, &["0/a"]);
    m.unavailable.insert(Market::Spot, 500.0);
    m.now = 200.0;
    m.kill(&mut *p, fleet[1].1, &["0/b"]);
    m.kill(&mut *p, sb, &[]);
    m.fire_timers(&mut *p, 600.0);
    m.activate(&mut *p, fleet[0].0);
    m.activate(&mut *p, fleet[1].0);
    m.log
}

#[test]
fn drain_and_vllm_restart_are_the_same_policy_at_width_one() {
    for at in [ReplaceAt::Kill, ReplaceAt::Notice] {
        let drain = w1_script("drain", at);
        assert_eq!(drain, w1_script("vllm_restart", at));
        assert!(drain.iter().any(|a| matches!(a, Act::LaunchStandby(_, _))), "the standby is replaced");
    }
}

#[test]
fn packed_instance_gets_one_replacement_for_its_k_replicas() {
    let mut m = MockCtx::new();
    let inst = m.add_instance(ROLE, "t4", Market::Spot, false);
    let rs: Vec<_> = (0..4).map(|_| m.add_replica(LayoutId(0), &[inst])).collect();
    let mut p = Drain::new(ReplaceAt::Kill);
    m.kill(&mut p, inst, &["0/a"]);
    assert_eq!(m.plans().len(), 4, "one plan per replica");
    assert_eq!(m.launched().len(), 1, "one launch for the k losses");
    let next = m.launched()[0];
    let targets = m.slot_targets();
    assert!(matches!(targets[0], SlotTarget::Launch(_)));
    assert!(targets[1..].iter().all(|t| *t == SlotTarget::KeepReservation(next)));
    for r in &rs {
        m.activate(&mut p, *r);
    }
    assert_eq!(m.instance_replicas_of(next), rs);
    // The next loss of the new instance launches again (the old sharing key is forgotten).
    m.kill(&mut p, next, &[]);
    assert_eq!(m.launched().len(), 2);
}

#[test]
fn packed_instance_noticed_launches_once_at_the_notice() {
    let mut m = MockCtx::new();
    let inst = m.add_instance(ROLE, "t4", Market::Spot, false);
    let rs: Vec<_> = (0..3).map(|_| m.add_replica(LayoutId(0), &[inst])).collect();
    let mut p = Drain::new(ReplaceAt::Notice);
    m.notice(&mut p, inst, 120.0);
    assert_eq!((m.plans().len(), m.launched().len()), (3, 1), "one launch for the k notices");
    let next = m.launched()[0];
    m.now = 120.0;
    m.kill(&mut p, inst, &[]);
    assert_eq!(m.launched().len(), 1, "nothing more at the loss");
    // At the loss every replica keeps its reservation on the shared replacement.
    let after: Vec<_> = m.slot_targets().split_off(3);
    assert_eq!(after, vec![SlotTarget::KeepReservation(next); 3]);
    for r in rs {
        m.activate(&mut p, r);
    }
}

#[test]
fn refused_replacement_is_retried_once_per_instance() {
    let mut m = MockCtx::new();
    let inst = m.add_instance(ROLE, "t4", Market::Spot, false);
    let rs: Vec<_> = (0..3).map(|_| m.add_replica(LayoutId(0), &[inst])).collect();
    let mut p = Drain::new(ReplaceAt::Kill);
    m.unavailable.insert(Market::Spot, 300.0);
    m.kill(&mut p, inst, &[]);
    assert_eq!(m.launch_attempts(), [(Market::Spot, false)], "the other replicas do not ask again");
    assert!(m.launched().is_empty());
    m.fire_timers(&mut p, 299.0);
    assert!(m.launched().is_empty());
    m.fire_timers(&mut p, 300.0);
    assert_eq!(m.launch_attempts(), [(Market::Spot, false), (Market::Spot, true)]);
    for r in rs {
        m.activate(&mut p, r);
    }
    assert!(m.timers.is_empty());
}

#[test]
fn refusal_without_a_time_retries_after_the_default_delay() {
    let mut m = MockCtx::new();
    let fleet = m.add_fleet(ROLE, Market::Spot, 1);
    let mut p = Drain::new(ReplaceAt::Kill);
    m.unavailable.insert(Market::Spot, f64::INFINITY);
    m.kill(&mut p, fleet[0].1, &[]);
    // The applied plan leaves the slot vacant; the driver retries the launch itself.
    assert!(m.timers.is_empty());
    assert_eq!(m.driver_retries.iter().map(|t| t.0).collect::<Vec<_>>(), [60.0]);
    m.unavailable.clear();
    m.fire_timers(&mut p, 60.0);
    assert_eq!(m.launched().len(), 1);
}

#[test]
fn wide_replica_keeps_survivors_and_replaces_the_lost_member() {
    let mut m = MockCtx::new();
    let ms: Vec<InstanceId> = (0..3).map(|_| m.add_instance(ROLE, "t1", Market::Spot, false)).collect();
    let r = m.add_replica(LayoutId(0), &ms);
    let mut p = Drain::named("vllm_restart", ReplaceAt::Kill);
    m.kill(&mut p, ms[1], &["0/a"]);
    let t = m.slot_targets();
    assert_eq!((t[0].clone(), t[2].clone()), (SlotTarget::Use(ms[0]), SlotTarget::Use(ms[2])));
    assert!(matches!(t[1], SlotTarget::Launch(_)));
    // A second member lost while the first replacement boots: its reservation is kept.
    let first = m.launched()[0];
    m.kill(&mut p, ms[2], &[]);
    let t = m.slot_targets().split_off(3);
    assert_eq!((t[0].clone(), t[1].clone()), (SlotTarget::Use(ms[0]), SlotTarget::KeepReservation(first)));
    assert!(matches!(t[2], SlotTarget::Launch(_)));
    m.activate(&mut p, r);
    assert_eq!(m.launched().len(), 2);
}

#[test]
fn wide_replica_preboots_at_the_notice_and_cuts_over_at_the_loss() {
    let mut m = MockCtx::new();
    let ms: Vec<InstanceId> = (0..2).map(|_| m.add_instance(ROLE, "t1", Market::Spot, false)).collect();
    let r = m.add_replica(LayoutId(0), &ms);
    let mut p = Drain::new(ReplaceAt::Notice);
    m.notice(&mut p, ms[0], 120.0);
    assert_eq!(m.replicas[&r].state, ReplicaState::Serving, "the replica serves through the lead");
    let next = m.launched()[0];
    m.now = 120.0;
    m.kill(&mut p, ms[0], &[]);
    assert_eq!(m.slot_targets().split_off(2), [SlotTarget::KeepReservation(next), SlotTarget::Use(ms[1])]);
    assert_eq!(m.launched().len(), 1);
}

#[test]
fn replay_kills_workers_at_the_notice_and_replaces_at_the_loss() {
    let mut m = MockCtx::new();
    let fleet = m.add_fleet(ROLE, Market::Spot, 2);
    let mut p = Replay::new(ReplaceAt::Kill);
    let (r, inst) = fleet[0];
    let key = m.key(r);
    m.notice(&mut p, inst, 120.0);
    assert_eq!(m.log, [Act::KillWorkers(key)]);
    m.apply_worker_kills(&mut p, 0);
    assert_eq!(launches(&m), 0, "the instance idles until the provider takes it");
    m.now = 120.0;
    m.kill(&mut p, inst, &[]);
    assert_eq!((launches(&m), m.launched().len()), (1, 1));
    m.activate(&mut p, r);
}

#[test]
fn replay_at_notice_launches_before_killing_the_workers() {
    let mut m = MockCtx::new();
    let fleet = m.add_fleet(ROLE, Market::Spot, 1);
    let mut p = Replay::new(ReplaceAt::Notice);
    let (r, inst) = fleet[0];
    m.notice(&mut p, inst, 120.0);
    assert!(matches!(m.log[..], [Act::Reconfigure(_, Ok(_)), Act::KillWorkers(_)]));
    let next = m.launched()[0];
    m.apply_worker_kills(&mut p, 0);
    m.now = 120.0;
    m.kill(&mut p, inst, &[]);
    assert_eq!(m.launched(), [next], "one replacement in all");
    m.activate(&mut p, r);
    assert_eq!(m.instance_replicas_of(next), [r]);
}

#[test]
fn lost_standby_is_replaced_like_for_like() {
    for at in [ReplaceAt::Kill, ReplaceAt::Notice] {
        let mut m = MockCtx::new();
        m.add_fleet(ROLE, Market::Spot, 1);
        let sb = m.add_instance(ROLE, "t1", Market::Spot, true);
        let mut p = Drain::new(at);
        m.notice(&mut p, sb, 120.0);
        m.kill(&mut p, sb, &[]);
        let standbys: Vec<_> = m
            .log
            .iter()
            .filter_map(|a| match a {
                Act::LaunchStandby(r, _) => Some((r.standby, r.weights_resident, r.market)),
                _ => None,
            })
            .collect();
        assert_eq!(standbys, [(true, true, Market::Spot)], "{at:?}");
        assert!(m.plans().is_empty());
    }
}

#[test]
fn request_only_failures_are_resubmitted() {
    let mut m = MockCtx::new();
    m.now = 7.0;
    let mut p = Drain::new(ReplaceAt::Kill);
    let failed = [FailedInfo { id: RequestId("0/a".into()), instance: None, reason: FailKind::NoWorker, t: 6.0 }];
    p.on_request_failed(&mut m, &failed);
    assert_eq!(m.log, [Act::Resubmit(vec![RequestId("0/a".into())], 7.0)]);
}

/// Under `ReplaceAt::Kill` a noticed replica that finishes draining early waits for the loss
/// to launch its replacement, even when its stopped view no longer shows the old placement
/// (the real driver's view of a planned-fleet replica).
#[test]
fn drained_replica_waits_for_the_kill_under_replace_at_kill() {
    for vacates in [false, true] {
        let mut m = MockCtx::new();
        m.stopped_view_vacates = vacates;
        let fleet = m.add_fleet(ROLE, Market::Spot, 2);
        let (r, inst) = fleet[0];
        let mut p = build_v3("vllm_restart", &PolicyParams::default(), &PolicyInputs::default()).unwrap();
        m.notice(&mut *p, inst, 220.0);
        m.now = 102.0;
        m.drained(&mut *p, r);
        assert!(m.plans().is_empty(), "vacates={vacates}: nothing at the drain");
        m.now = 220.0;
        m.kill(&mut *p, inst, &[]);
        assert_eq!(launches(&m), 1, "vacates={vacates}: launched at the kill");
        m.activate(&mut *p, r);
    }
}
