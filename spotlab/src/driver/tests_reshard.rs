//! SpotServe-style role-wide re-shard (`driver/reshard.rs`, policy `spotserve`): the round-3
//! regressions (`Review r3 (N1)`..`(N7)`), the review-fix items, and the convergence spec's
//! pinning tests (§1 "SpotServe findings" #1-#3, §3.3 B5). Ported from `pp_tests::spotserve`
//! to the replica-keyed traits: scenarios and asserted invariants are unchanged; the policy log
//! is the harness's [`Call`] record (`on_replica_lost` replaces `on_pp_failure`).

use super::*;
use crate::driver::PpReshardSpec;
use crate::policy::spotserve::SpotServe;
use spotlab_core::{LaunchDecision, LaunchKey, LayoutId, StageInfo, ReplicaState, UnavailReason};

type KillScript = BTreeMap<EventId, (Vec<InstanceId>, f64)>;

/// Scripted victims and notice leads per pool event.
struct KillEvents(Arc<KillScript>);

impl spotlab_core::VictimModel for KillEvents {
    fn select(&mut self, ev: &PoolEvent, exposed: &[InstanceSlot], _: u64) -> Vec<InstanceId> {
        let victims = &self.0[&ev.id].0;
        for id in victims {
            assert!(exposed.iter().any(|s| s.instance == *id), "event {} victim {id} not exposed", ev.id.0);
        }
        victims.clone()
    }
    fn crn_keys(&self) -> &'static str {
        "fixture"
    }
}

impl NoticeModel for KillEvents {
    fn notice(&self, ev: &PoolEvent, _: &InstanceSlot, _: u64) -> Notice {
        Notice { lead_s: self.0[&ev.id].1, action: spotlab_core::DeadlineAction::Terminate, early_signal_s: None }
    }
}

/// One PP role of `width` members, fixed 3 s stage loads.
fn fixtures(width: usize) -> Fx {
    Fx {
        fleet: vec![active(Market::Spot); width],
        pp: Some(PpRoleSpec {
            layout: LayoutId(12),
            gpus_per_member: 1,
            stages: vec![WeightLoad::Fixed { s: 3.0 }; width],
            restart_s: 1.0,
            reload: PpReload::RemoteAll,
            local_bytes_per_s: None,
            deserialize_bytes_per_s: 100.0,
            retain_checkpoints: false,
            shrinks: Vec::new(),
            reshard: None,
        }),
        t_end: 40.0,
        ..Fx::default()
    }
}

/// Stage timing (P = 2 base; callers override `stages`/`depth`).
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

fn run(fx: Fx, physical: &[(u64, Time, &[u64], f64)], spotserve: bool) -> (Driver, Calls) {
    let physical: Vec<_> = physical.iter().map(|&(id, t, v, lead)| (id, t, spot_pool(), v, lead)).collect();
    run_p(fx, &physical, spotserve)
}

/// [`run`] with each event's pool.
fn run_p(fx: Fx, physical: &[(u64, Time, PoolKey, &[u64], f64)], spotserve: bool) -> (Driver, Calls) {
    run_pr(fx, physical, spotserve, ReplaceAt::Kill)
}

/// [`run_p`] with the policy's `replace_at`. Without `spotserve`, the drain baseline.
fn run_pr(mut fx: Fx, physical: &[(u64, Time, PoolKey, &[u64], f64)], spotserve: bool, at: ReplaceAt) -> (Driver, Calls) {
    let script = Arc::new(
        physical
            .iter()
            .map(|&(id, _, _, victims, lead)| (EventId(id), (victims.iter().copied().map(InstanceId).collect(), lead)))
            .collect(),
    );
    fx.events = physical.iter().map(|&(id, t, ref pool, _, _)| ev(id, t, pool.clone(), 1.0)).collect();
    fx.victim = Some(Box::new(KillEvents(Arc::clone(&script))));
    fx.notice = Some(Arc::new(KillEvents(script)));
    let (policy, _, calls) = if spotserve { recorded(SpotServe::new(at), false) } else { recorded(drain(), false) };
    (driver(fx, policy).run().unwrap().driver, calls)
}

/// Times of every `on_replica_lost`.
fn lost_times(calls: &Calls) -> Vec<Time> {
    calls.lock().unwrap().iter().filter_map(|c| if let Call::Lost { t, .. } = c { Some(*t) } else { None }).collect()
}

/// Times of every `on_replica_lost` caused by a retirement (an aborted transaction's).
fn retirement_times(calls: &Calls) -> Vec<Time> {
    calls
        .lock()
        .unwrap()
        .iter()
        .filter_map(|c| match c {
            Call::Lost { t, lost } if matches!(lost.cause, LossCause::Retirement(_)) => Some(*t),
            _ => None,
        })
        .collect()
}

/// Number of `on_request_failed` calls (request-only failures, §3.2).
fn failed_calls(calls: &Calls) -> usize {
    calls.lock().unwrap().iter().filter(|c| matches!(c, Call::Failed { .. })).count()
}

/// The index of the first trace line starting with `pat` at or after `from`.
#[allow(dead_code)]
fn tr_after(d: &Driver, from: usize, pat: &str) -> Option<usize> {
    d.trace.iter().skip(from).position(|s| s.starts_with(pat)).map(|k| k + from)
}

fn info(width: usize) -> Vec<StageInfo> {
    vec![StageInfo { layers: 12 / width as u32, weight_bytes: 12_000 / width as u64, ..Default::default() }; width]
}

/// Two staged PP4 replicas (instances 0-3 and 4-7) with the prevalidated P' = 3 layout
/// (id 312).
fn fx2x4() -> Fx {
    let mut fx = fixtures(4);
    fx.pp_timing = Some(inference_lab::simulation::PpTiming { stages: 4, depth: 4, ..staged() });
    fx.fleet = vec![active(Market::Spot); 8];
    fx.net = Some((1e9, 1e9, 1e9));
    fx.t_end = 60.0;
    fx.nic_handoff = true;
    let pp = fx.pp.as_mut().unwrap();
    pp.shrinks = vec![crate::driver::PpShrinkSpec {
        layout: LayoutId(312),
        stages: vec![WeightLoad::Fixed { s: 3.0 }; 3],
    }];
    pp.reshard = Some(PpReshardSpec {
        init_s: 1.0,
        stages: [(LayoutId(12), info(4)), (LayoutId(312), info(3))].into_iter().collect(),
        member_capacity_bytes: None,
        kv_capacity: BTreeMap::new(),
        flow_protocol: None,
        flow_cap_bytes_per_s: None,
    });
    fx
}

fn events(d: &Driver) -> Vec<(Time, &'static str, u64, usize, Vec<u64>)> {
    d.rt.events.iter()
        .map(|e| (e.time, e.transition, e.key.replica.0 as u64, e.width, e.members.iter().map(|m| m.0).collect()))
        .collect()
}

fn ss(d: &Driver) -> serde_json::Value {
    d.artifacts(false).summary["replicas"]["aggregated"]["spotserve"].clone()
}

/// Kill -> re-shard -> publish, with KV migration, replay and restore. 2 x PP4, member 1
/// of replica 0 lost at 5 (detection 0): 7 devices left, so the role re-shards to
/// 2 x PP3 (6 devices, more than the 4 that still serve). Replica 1's decoding contexts
/// migrate (KV layer slices as `rec` flows, same-node slices kept); replica 0's requests
/// replay. The standby launched at 5 boots at 10 and the role restores 2 x PP4.
#[test]
fn kill_reshards_migrates_kv_replays_the_broken_replica_and_restores() {
    let mut fx = fx2x4();
    fx.reqs = vec![(0.0, 64, 40), (0.0, 64, 40), (0.0, 64, 40), (0.0, 64, 40)];
    let (d, log) = run(fx, &[(1, 5.0, &[1], 0.0)], true);
    let ev = events(&d);
    let joined: Vec<_> = ev.iter().filter(|e| e.1 == "joined").map(|e| (e.0, e.2, e.3)).collect();
    // Planned 2 x P4 at 0; then both replicas at P3; then both back at P4.
    assert_eq!(joined.len(), 6, "{ev:?}");
    assert_eq!(joined[..2], [(0.0, 0, 4), (0.0, 1, 4)], "{ev:?}");
    let (t3, t4) = (joined[2].0, joined[4].0);
    assert!(joined[2..4].iter().all(|j| j.2 == 3 && j.0 == t3), "{ev:?}");
    assert!(joined[4..].iter().all(|j| j.2 == 4 && j.0 == t4), "{ev:?}");
    assert!(t3 > 5.0 && t4 > 10.0 && t4 > t3, "{ev:?}");
    // The P3 replicas use 6 distinct surviving devices.
    let p3: BTreeSet<u64> = ev.iter().filter(|e| e.1 == "joined" && e.3 == 3).flat_map(|e| e.4.clone()).collect();
    assert_eq!(p3.len(), 6, "{ev:?}");
    assert!(!p3.contains(&1));
    let s = ss(&d);
    assert_eq!(s["reconfigurations"], json!(2), "{s}");
    assert_eq!(s["aborted"], json!(0), "{s}");
    assert_eq!(s["cutover"], json!("serialized"));
    assert_eq!(s["init_s"], json!(1.0));
    // KV: every exported byte either crossed the wire as a `rec` flow or stayed in place.
    let rec: Vec<_> = d.flows.iter().filter(|f| f.id.starts_with("rec:ss:")).collect();
    assert!(rec.iter().all(|f| f.class == "rec" && f.end.is_some()), "{rec:?}");
    let rec: u64 = rec.iter().map(|f| f.bytes).sum();
    let n = |k: &str| s[k].as_u64().unwrap();
    let (wire, kept, exported) = (n("kv_wire_planned_bytes"), n("kv_retained_planned_bytes"), n("kv_exported_bytes"));
    assert!(exported > 0 && wire > 0, "{s}");
    // No abort: every planned wire byte moved and landed.
    assert_eq!(rec, wire, "{s}");
    assert_eq!(n("kv_wire_completed_bytes"), wire, "{s}");
    assert_eq!(n("kv_landed_bytes"), exported, "{s}");
    assert_eq!(wire + kept, exported, "{s}");
    assert_eq!(s["replayed_contexts"], json!(0), "{s}");
    assert!(n("kv_migrated_requests") >= 2, "{s}");
    assert!(n("weight_retained_bytes") > 0, "{s}");
    assert!(s["degraded_s"].as_f64().unwrap() > 0.0, "{s}");
    // Replay: replica 0's requests (broken at 5) restart; replica 1's migrated ones don't.
    let attempts: Vec<u32> = d.requests().iter().map(|r| r.attempts).collect();
    assert_eq!(attempts.iter().filter(|&&a| a == 1).count(), 2, "{attempts:?} {ev:?}");
    assert_eq!(failed_calls(&log), 0);
    // One replacement, nothing idle left billed.
    assert_eq!(d.insts.len(), 9);
    assert!(d.insts.values().filter(|i| i.alive()).all(|i| !i.standby));
    assert_eq!(d.rt.replicas.iter().filter(|r| r.state == ReplicaState::Serving).count(), 2);
    assert_no_dup_or_loss(&d);
}

/// The weight byte identity: per transaction, each target stage's bytes are retained,
/// copied from a peer or read from the checkpoint (2 x P3 then 2 x P4 = 48 000 bytes).
#[test]
fn every_target_weight_byte_has_one_source() {
    let (d, _) = run(fx2x4(), &[(1, 5.0, &[1], 0.0)], true);
    let s = ss(&d);
    let w = |k: &str| s[k].as_u64().unwrap();
    assert_eq!(w("weight_retained_bytes") + w("weight_peer_planned_bytes") + w("weight_checkpoint_planned_bytes"), 48_000, "{s}");
    assert!(w("weight_retained_bytes") >= 12_000, "{s}");
}

/// A target lost during the transaction aborts it: every exported context replays, and
/// the role plans again. No request is lost or duplicated.
#[test]
fn loss_during_the_transaction_aborts_and_replays() {
    let mut fx = fx2x4();
    fx.reqs = vec![(0.0, 64, 40), (0.0, 64, 40), (0.0, 64, 40), (0.0, 64, 40)];
    let (d, _) = run(fx, &[(1, 5.0, &[1], 0.0), (2, 6.0, &[5], 0.0)], true);
    let s = ss(&d);
    assert!(s["aborted"].as_u64().unwrap() >= 1, "{s} {:?}", events(&d));
    assert_no_dup_or_loss(&d);
}

/// Detection (pp_detect_s = 3, zero-lead kill at 5): the dead member stays inert until
/// 8, and the re-shard plans at detection, not at the kill; its standby launches then.
#[test]
fn reshard_waits_for_detection() {
    let mut fx = fx2x4();
    fx.detect_s = 3.0;
    fx.reqs = vec![(0.0, 64, 40), (0.0, 64, 40), (0.0, 64, 40), (0.0, 64, 40)];
    let (d, log) = run(fx, &[(1, 5.0, &[1], 0.0)], true);
    let ev = events(&d);
    let planned: Vec<_> = ev.iter().filter(|e| e.1 == "planned" && e.0 > 0.0).map(|e| (e.0, e.3)).collect();
    // Applied at 8; the cutover (`planned`) follows once the frozen worker quiesces.
    assert!(planned[..2].iter().all(|&(t, w)| w == 3 && (8.0..9.0).contains(&t)), "{ev:?}");
    assert_eq!(lost_times(&log).first().copied(), Some(8.0));
    assert_eq!(d.insts[&InstanceId(8)].launched_s, 8.0);
    assert_eq!(ss(&d)["reconfigurations"], json!(2), "{ev:?}");
    assert_no_dup_or_loss(&d);
}

fn four_reqs() -> Vec<(f64, u32, u32)> {
    vec![(0.0, 64, 40), (0.0, 64, 40), (0.0, 64, 40), (0.0, 64, 40)]
}

/// Time of the last `joined` at width `w`.
fn last_join(d: &Driver, w: usize) -> Time {
    events(d).iter().filter(|e| e.1 == "joined" && e.3 == w).map(|e| e.0).fold(f64::NAN, f64::max)
}

/// Review fix (item 1): replenishment is per (zone, market) group. A spot PP4 and an
/// on-demand PP4 replica; an on-demand member dies. The replacement launches on demand
/// (it used to launch in the first replica's market, spot), and the role restores the
/// planned layout and placement: one PP4 replica per market.
#[test]
fn groups_replenish_in_their_own_market_and_restore_the_planned_placement() {
    let mut fx = fx2x4();
    fx.fleet = [vec![active(Market::Spot); 4], vec![active(Market::OnDemand); 4]].concat();
    fx.reqs = four_reqs();
    let (d, _) = run_p(fx, &[(1, 5.0, od_pool(), &[5], 0.0)], true);
    let launched: Vec<_> = d.insts.values().filter(|i| i.launched_s > 0.0).collect();
    assert!(!launched.is_empty());
    assert!(launched.iter().all(|i| i.phys.market == Market::OnDemand), "{:?}",
        launched.iter().map(|i| (i.phys.id.0, i.phys.market)).collect::<Vec<_>>());
    let serving: Vec<_> = d.rt.replicas.iter().filter(|r| r.state == ReplicaState::Serving).collect();
    assert_eq!(serving.len(), 2, "{:?}", events(&d));
    let mut markets: Vec<Market> = serving.iter().map(|r| {
        assert_eq!(r.members.len(), 4);
        let m: BTreeSet<_> = r.members.iter().map(|m| d.insts[&m.instance].phys.market).collect();
        assert_eq!(m.len(), 1, "a replica mixes markets: {m:?}");
        *m.iter().next().unwrap()
    }).collect();
    markets.sort();
    assert_eq!(markets, [Market::Spot, Market::OnDemand].into_iter().collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>());
    assert!(d.insts.values().filter(|i| i.alive()).all(|i| !i.standby));
    assert_no_dup_or_loss(&d);
}

/// Review fix (item 2): an owned standby already attached to the restore transaction
/// (an execution target) that dies with zero lead is an execution loss: its replacement
/// waits for detection (pp_detect_s = 3), not the kill.
#[test]
fn attached_standby_loss_waits_for_detection() {
    let mk = || {
        let mut fx = fx2x4();
        fx.detect_s = 3.0;
        fx.reqs = four_reqs();
        fx
    };
    let (a, _) = run(mk(), &[(1, 5.0, &[1], 0.0)], true);
    let standby = &a.insts[&InstanceId(8)];
    let (ready, t4) = (standby.ready_s.unwrap(), last_join(&a, 4));
    assert!(t4 > ready, "{:?}", events(&a));
    let tk = (ready + t4) / 2.0;
    let (b, _) = run(mk(), &[(1, 5.0, &[1], 0.0), (2, tk, &[8], 0.0)], true);
    let after: Vec<Time> = b.insts.values().map(|i| i.launched_s).filter(|&t| t >= tk).collect();
    assert!(!after.is_empty(), "no replacement: {:?}", events(&b));
    assert!(after.iter().all(|&t| t >= tk + 3.0 - 1e-9), "launched before detection: {after:?} (kill {tk})");
    assert_no_dup_or_loss(&b);
    // Review r3 (N4): no phantom: the lost standby is replaced and the role restores.
    let mut fx = mk();
    fx.t_end = 120.0;
    let (c, _) = run(fx, &[(1, 5.0, &[1], 0.0), (2, tk, &[8], 0.0)], true);
    assert!(c.insts.values().any(|i| i.launched_s >= tk + 3.0 - 1e-9), "{:?}", events(&c));
    assert_eq!(c.rt.replicas.iter().filter(|r| r.state == ReplicaState::Serving && r.members.len() == 4).count(), 2, "{:?}", events(&c));
}

/// Review fix (item 3): the fence covers frozen sources that are not targets. A notice on
/// the survivor the 2 x PP3 plan leaves out (a frozen source while the role quiesces)
/// aborts the transaction. Its later kill (an idle device) is replaced at once, and the
/// role still restores 2 x PP4.
#[test]
fn notice_on_an_excluded_frozen_source_aborts() {
    let (a, _) = run(Fx { reqs: four_reqs(), ..fx2x4() }, &[(1, 5.0, &[1], 0.0)], true);
    assert_eq!(ss(&a)["aborted"], json!(0));
    let ev = events(&a);
    let p3: BTreeSet<u64> = ev.iter().filter(|e| e.1 == "joined" && e.3 == 3).flat_map(|e| e.4.clone()).collect();
    let left: Vec<u64> = (0..8).filter(|x| *x != 1 && !p3.contains(x)).collect();
    assert_eq!(left.len(), 1, "{p3:?}");
    // The cutover (`planned` at width 3) ends the quiesce.
    let cut = ev.iter().find(|e| e.1 == "planned" && e.3 == 3).unwrap().0;
    assert!(cut > 5.0, "{ev:?}");
    let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
    fx.t_end = 120.0;
    let (b, _) = run(fx, &[(1, 5.0, &[1], 0.0), (2, (5.0 + cut) / 2.0, &[left[0]], 30.0)], true);
    assert!(ss(&b)["aborted"].as_u64().unwrap() >= 1, "{} {:?}", ss(&b), events(&b));
    assert_eq!(b.rt.replicas.iter().filter(|r| r.state == ReplicaState::Serving && r.members.len() == 4).count(), 2, "{:?}", events(&b));
    assert_no_dup_or_loss(&b);
}

/// Review fix (item 4): a target whose contexts exceed its layout's KV capacity drops the
/// replica's staging (its contexts replay instead of migrating).
#[test]
fn staging_respects_the_target_kv_capacity() {
    let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
    let spec = fx.pp.as_mut().unwrap().reshard.as_mut().unwrap();
    spec.kv_capacity = [(LayoutId(12), 1), (LayoutId(312), 1)].into_iter().collect();
    let (d, _) = run(fx, &[(1, 5.0, &[1], 0.0)], true);
    let s = ss(&d);
    assert!(s["staging_dropped_replicas"].as_u64().unwrap() >= 1, "{s}");
    assert_eq!(s["kv_migrated_requests"], json!(0), "{s}");
    assert_eq!(s["kv_wire_planned_bytes"], json!(0), "{s}");
    assert_no_dup_or_loss(&d);
}

/// Review fix (item 6): re-shard KV legs take the PP fabric path with the hand-off
/// protocol's sub-cap. Over `ip` (sub-cap 1e7 B/s) they run far slower than over `rdma`
/// (the 1e9 B/s NIC total); on the generic node route both ran at the NIC total.
#[test]
fn reshard_legs_take_the_protocol_sub_cap() {
    let mk = |proto| {
        let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
        fx.net = Some((1e9, 1e7, 1e9));
        fx.handoff_proto = Some(proto);
        fx.t_end = 200.0;
        run(fx, &[(1, 5.0, &[1], 0.0)], true).0
    };
    let rate = |d: &Driver| {
        let rec: Vec<_> = d.flows.iter().filter(|f| f.id.starts_with("rec:ss:") && f.end.is_some() && f.bytes > 0).collect();
        assert!(!rec.is_empty());
        rec.iter().map(|f| f.bytes as f64 / (f.end.unwrap() - f.start)).fold(0.0, f64::max)
    };
    let (fast, slow) = (rate(&mk("rdma")), rate(&mk("ip")));
    assert!(slow <= 1e7 * (1.0 + 1e-6), "{slow}");
    assert!(fast > 10.0 * slow, "{fast} vs {slow}");
}

/// Review fix (item 7): the degraded time is measured against the warm fleet (2 full
/// replicas): it ends at the restore (it used to count every `planned` transition, so it
/// never ended). Moved and landed bytes never exceed the planned and exported ones.
#[test]
fn degraded_time_ends_at_the_restore() {
    let (d, _) = run(Fx { reqs: four_reqs(), ..fx2x4() }, &[(1, 5.0, &[1], 0.0)], true);
    let s = ss(&d);
    let t4 = last_join(&d, 4);
    assert_eq!(s["planned_replicas"], json!(2), "{s}");
    assert!((s["degraded_s"].as_f64().unwrap() - (t4 - 5.0)).abs() < 1e-9, "{s} restore {t4}");
    let idle = s["idle_billed_instance_s"].as_f64().unwrap();
    assert!(idle >= 0.0 && idle < 9.0 * 60.0, "{s}");
}

/// Abort accounting (item 7): after an abort, the moved bytes are the completed legs only.
#[test]
fn aborted_transfers_report_moved_at_most_planned() {
    let (d, _) = run(Fx { reqs: four_reqs(), ..fx2x4() }, &[(1, 5.0, &[1], 0.0), (2, 6.0, &[5], 0.0)], true);
    let s = ss(&d);
    let n = |k: &str| s[k].as_u64().unwrap();
    assert!(n("aborted") >= 1, "{s}");
    assert!(n("kv_wire_completed_bytes") <= n("kv_wire_planned_bytes"), "{s}");
    assert!(n("weight_peer_completed_bytes") <= n("weight_peer_planned_bytes"), "{s}");
    assert!(n("weight_checkpoint_completed_bytes") <= n("weight_checkpoint_planned_bytes"), "{s}");
    assert!(n("kv_landed_bytes") <= n("kv_exported_bytes"), "{s}");
}

/// Review gap (item 9): a second loss during staging with a nonzero detection delay. The
/// first loss is detected at 8; the second (a target, zero lead at 8.5) aborts the
/// transaction, and its replacement waits for its own detection at 11.5.
#[test]
fn second_loss_during_staging_with_detection_delay() {
    let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
    fx.detect_s = 3.0;
    let (d, log) = run(fx, &[(1, 5.0, &[1], 0.0), (2, 8.5, &[5], 0.0)], true);
    let failures: Vec<Time> = lost_times(&log);
    assert!(failures.contains(&8.0) && failures.contains(&11.5), "{failures:?}");
    let launched: Vec<Time> = d.insts.values().map(|i| i.launched_s).filter(|&t| t > 0.0).collect();
    assert!(launched.iter().all(|&t| t == 8.0 || t >= 11.5), "{launched:?}");
    assert_no_dup_or_loss(&d);
}

/// Review gap (item 9): async V2 (queue depth P + 1) with several entries in flight at the
/// freeze: they retire before export, and every request completes once.
#[test]
fn async_v2_with_several_entries_in_flight_at_freeze() {
    let mut fx = fx2x4();
    fx.pp_runner = Some(inference_lab::config::PpRunner::AsyncV2);
    fx.pp_timing = Some(inference_lab::simulation::PpTiming { stages: 4, depth: 5, ..staged() });
    fx.reqs = (0..12).map(|i| (0.1 * f64::from(i), 64, 40)).collect();
    let (d, _) = run(fx, &[(1, 5.0, &[1], 0.0)], true);
    let s = ss(&d);
    assert_eq!(s["reconfigurations"], json!(2), "{s} {:?}", events(&d));
    assert!(s["kv_migrated_requests"].as_u64().unwrap() >= 2, "{s}");
    assert_no_dup_or_loss(&d);
}

/// Review r3 (N1): a same-width repair (2 x PP4 plus a booted spare; member 1 lost, so
/// replica 0 is rebuilt on the spare while replica 1 keeps serving outside the
/// transaction). A replica 1 member dies with zero lead (pp_detect_s = 3) while the
/// repair's targets initialize: the role epoch moves, the publication holds, and
/// activation is not due while the fence is broken, so time advances to the detection,
/// which aborts the transaction. (This used to livelock at the end of init.)
#[test]
fn held_publication_yields_to_detection() {
    let mk = || {
        let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
        fx.detect_s = 3.0;
        fx.fleet.push(FleetEntry { role: Role::Aggregated, market: Market::Spot, standby: true, weights_resident: false });
        fx
    };
    let (a, _) = run(mk(), &[(1, 5.0, &[1], 0.0)], true);
    let ev = events(&a);
    let repair = ev.iter().find(|e| e.1 == "joined" && e.0 > 5.0).unwrap_or_else(|| panic!("{ev:?}"));
    assert_eq!(repair.3, 4, "{ev:?}");
    // Replica 1 was not part of the transaction (no re-join).
    assert!(!ev.iter().any(|e| e.1 == "joined" && e.0 > 5.0 && e.2 == 1), "{ev:?}");
    let tk = repair.0 - 0.5; // inside the 1 s coordinated init
    let (b, log) = run(mk(), &[(1, 5.0, &[1], 0.0), (2, tk, &[5], 0.0)], true);
    let s = ss(&b);
    assert!(s["aborted"].as_u64().unwrap() >= 1, "{s} {:?}", events(&b));
    let retired: Vec<Time> = retirement_times(&log);
    assert!(retired.iter().any(|&t| (t - (tk + 3.0)).abs() < 1e-9), "{retired:?} kill {tk}");
    assert!(!events(&b).iter().any(|e| e.1 == "joined" && e.0 > tk && e.0 < tk + 3.0), "{:?}", events(&b));
    assert_no_dup_or_loss(&b);
}

/// Node and instance of the donor of `f` (`node:<n>` source).
fn donor_of(d: &Driver, f: &FlowRec) -> Option<u64> {
    let n: usize = f.src.strip_prefix("node:")?.parse().ok()?;
    d.insts.values().find(|i| i.node == Some(n)).map(|i| i.id().0)
}

/// Review r3 (N2): a donor lost mid-leg with zero lead stops its legs at the kill (partial
/// bytes recorded) and stays fenced: nothing publishes before its detection, which aborts.
/// (The leg used to complete from the dead node and the transaction published.)
#[test]
fn dead_donor_leg_stops_and_holds_until_detection() {
    let mk = || {
        let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
        fx.detect_s = 3.0;
        fx.net = Some((1e9, 1e6, 1e9));
        fx.handoff_proto = Some("ip");
        fx.t_end = 120.0;
        fx
    };
    let (a, _) = run(mk(), &[(1, 5.0, &[1], 0.0)], true);
    let ev = events(&a);
    let p3: BTreeSet<u64> = ev.iter().filter(|e| e.1 == "joined" && e.3 == 3).flat_map(|e| e.4.clone()).collect();
    // A KV leg whose donor is an old member the plan leaves out.
    let leg = a.flows.iter()
        .find(|f| f.id.starts_with("rec:ss:") && donor_of(&a, f).is_some_and(|x| x != 1 && !p3.contains(&x)))
        .expect("a leg from the excluded member");
    let (donor, fid) = (donor_of(&a, leg).unwrap(), leg.id.clone());
    let tk = (leg.start + leg.end.unwrap()) / 2.0;
    let (b, _) = run(mk(), &[(1, 5.0, &[1], 0.0), (2, tk, &[donor], 0.0)], true);
    let f = b.flows.iter().find(|f| f.id == fid).unwrap();
    assert!(f.cancelled && f.end == Some(tk), "{f:?}");
    let moved = f.moved.unwrap();
    assert!(moved > 0 && moved < f.bytes, "{f:?}");
    let s = ss(&b);
    assert!(s["aborted"].as_u64().unwrap() >= 1, "{s}");
    assert!(s["cancelled_partial_bytes"].as_u64().unwrap() >= moved, "{s}");
    assert!(!events(&b).iter().any(|e| e.1 == "joined" && e.0 > tk && e.0 < tk + 3.0), "{:?}", events(&b));
    assert_no_dup_or_loss(&b);
}

/// Review r3 (N3): a noticed device is never a weight donor. One PP4 replica,
/// `replace_at = notice`: member 1 (the only holder of layers 3-5) is noticed at 5 (lead
/// 30) and member 2 dies at 6, stopping the replica. The re-shard once the replacements
/// boot (while 1 is still alive) reads 1's layers from the checkpoint (no leg from its
/// node) instead of aborting and replanning on the noticed donor.
#[test]
fn noticed_device_is_not_a_donor() {
    let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
    fx.fleet = vec![active(Market::Spot); 4];
    // Member 2 dies at 6 (zero lead): the replica stops while 1 is still alive, noticed.
    let (d, _) = run_pr(fx, &[(1, 5.0, spot_pool(), &[1], 30.0), (2, 6.0, spot_pool(), &[2], 0.0)], true, ReplaceAt::Notice);
    let s = ss(&d);
    assert!(s["reconfigurations"].as_u64().unwrap() >= 1, "{s} {:?}", events(&d));
    assert_eq!(s["aborted"], json!(0), "{s}");
    let node1 = d.insts[&InstanceId(1)].node.unwrap();
    assert!(!d.flows.iter().any(|f| f.id.starts_with("wl:ss:") && f.src == format!("node:{node1}")
        && f.start < 35.0), "a leg from the noticed member");
    assert_no_dup_or_loss(&d);
}

/// Review r3 (N4): deficits come from the controller's ledger. Member 1 dies with zero
/// lead at 5 (detected at 8); member 6 is noticed at 6 (`replace_at = notice`). At 6 only
/// 6's replacement launches; 1's waits for its detection at 8. (Physical state used to
/// count 1 as gone at the notice.)
#[test]
fn deficits_wait_for_the_kill_notification() {
    let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
    fx.detect_s = 3.0;
    let (d, calls) = run_pr(fx, &[(1, 5.0, spot_pool(), &[1], 0.0), (2, 6.0, spot_pool(), &[6], 30.0)], true, ReplaceAt::Notice);
    let at = |t: f64| d.insts.values().filter(|i| i.launched_s == t).count();
    assert_eq!(at(6.0), 1, "{:?} {:?}", d.insts.values().map(|i| i.launched_s).collect::<Vec<_>>(), calls.lock().unwrap());
    assert_eq!(at(8.0), 1, "{:?}", d.insts.values().map(|i| i.launched_s).collect::<Vec<_>>());
    assert_no_dup_or_loss(&d);
}

/// Review r3 (N4): no phantom standby. The restore's standby (8) dies with zero lead after
/// the restore froze the role (it was selected as a target) but before the cutover. It is
/// replaced at its kill notification (detection) and the role restores 2 x PP4. (It used
/// to stay counted as live forever: no execution failure ever named it.)
#[test]
fn standby_lost_between_freeze_and_cutover_is_replaced() {
    let mk = || {
        let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
        fx.detect_s = 3.0;
        fx.t_end = 120.0;
        fx
    };
    let (a, _) = run(mk(), &[(1, 5.0, &[1], 0.0)], true);
    let ready = a.insts[&InstanceId(8)].ready_s.unwrap();
    let ev = events(&a);
    let cut = ev.iter().find(|e| e.1 == "planned" && e.3 == 4 && e.0 >= ready).unwrap_or_else(|| panic!("{ev:?}")).0;
    assert!(cut > ready, "{ev:?} ready {ready}");
    let tk = (ready + cut) / 2.0;
    let (b, _) = run(mk(), &[(1, 5.0, &[1], 0.0), (2, tk, &[8], 0.0)], true);
    assert!(b.insts.values().any(|i| (i.launched_s - (tk + 3.0)).abs() < 1e-9), "{:?}",
        b.insts.values().map(|i| i.launched_s).collect::<Vec<_>>());
    assert_eq!(b.rt.replicas.iter().filter(|r| r.state == ReplicaState::Serving && r.members.len() == 4).count(), 2, "{:?}", events(&b));
    assert_no_dup_or_loss(&b);
}

/// Review r3 (N5): a known cause aborts at once, not behind an unrelated undetected loss.
/// Loss of 1 at 5 is detected at 8 (pp_detect_s = 3) and the role re-shards; at 8.1 the
/// idle booting standby dies with zero lead (detected at 11.1), and at 8.2 a frozen source
/// (member 0) is noticed: the transaction aborts at 8.2.
#[test]
fn known_notice_aborts_despite_an_unrelated_undetected_loss() {
    let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
    fx.detect_s = 3.0;
    let (d, log) = run(fx, &[(1, 5.0, &[1], 0.0), (2, 8.1, &[8], 0.0), (3, 8.2, &[0], 30.0)], true);
    assert!(ss(&d)["aborted"].as_u64().unwrap() >= 1, "{}", ss(&d));
    let first = retirement_times(&log).into_iter().filter(|&t| t > 8.0).fold(f64::INFINITY, f64::min);
    assert_eq!(first, 8.2, "{:?}", events(&d));
    assert_no_dup_or_loss(&d);
}

/// Refuses spot launches before `0`.
struct RefuseSpot(f64);
impl spotlab_core::Availability for RefuseSpot {
    fn on_event(&mut self, _: &PoolEvent) -> spotlab_core::WindowOutcome { spotlab_core::WindowOutcome::NotApplicable }
    fn can_launch(&mut self, t: Time, key: &LaunchKey, _: u32) -> LaunchDecision {
        if key.pool.market == Market::Spot && t < self.0 {
            LaunchDecision::Unavailable { until: self.0, reason: UnavailReason::Cap, window_event: None }
        } else {
            LaunchDecision::Now
        }
    }
}

/// Review r3 (N6): a spot refusal does not starve the on-demand group. Both groups lose a
/// member at 5; spot launches are refused until 100. The on-demand replacement launches
/// at 5, the spot one at 100.
#[test]
fn spot_refusal_does_not_block_on_demand() {
    let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
    fx.fleet = [vec![active(Market::Spot); 4], vec![active(Market::OnDemand); 4]].concat();
    fx.availability = Some(Box::new(RefuseSpot(100.0)));
    fx.t_end = 150.0;
    let (d, _) = run_p(fx, &[(1, 5.0, spot_pool(), &[1], 0.0), (2, 5.0, od_pool(), &[5], 0.0)], true);
    let launched: Vec<(Time, Market)> = d.insts.values().filter(|i| i.launched_s > 0.0)
        .map(|i| (i.launched_s, i.phys.market)).collect();
    assert!(launched.contains(&(5.0, Market::OnDemand)), "{launched:?}");
    assert!(launched.iter().any(|&(t, m)| m == Market::Spot && t >= 100.0), "{launched:?}");
    assert_no_dup_or_loss(&d);
}

/// Review r3 (N7): re-shard legs route over the protocol resolved with their cap, not the
/// NICs' hand-off protocol. The NICs name `rdma` (1e9 B/s), the spec `ip` (sub-cap 1e7).
#[test]
fn reshard_legs_use_the_resolved_protocol() {
    let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
    fx.net = Some((1e9, 1e7, 1e9));
    fx.t_end = 200.0;
    fx.pp.as_mut().unwrap().reshard.as_mut().unwrap().flow_protocol = Some("ip".into());
    let (d, _) = run(fx, &[(1, 5.0, &[1], 0.0)], true);
    let rec: Vec<_> = d.flows.iter().filter(|f| f.id.starts_with("rec:ss:") && f.end.is_some() && f.bytes > 0).collect();
    assert!(!rec.is_empty());
    let rate = rec.iter().map(|f| f.bytes as f64 / (f.end.unwrap() - f.start)).fold(0.0, f64::max);
    assert!(rate <= 1e7 * (1.0 + 1e-6), "{rate}");
}

/// Without the policy there is no `spotserve` block.
#[test]
fn summary_block_only_with_the_policy() {
    let mut a = fx2x4();
    a.pp.as_mut().unwrap().reshard = None;
    let (d, _) = run(a, &[(1, 5.0, &[1], 0.0)], false);
    assert!(d.artifacts(false).summary["replicas"]["aggregated"].get("spotserve").is_none());
}

// ---- convergence spec pinning tests (§1 "SpotServe findings" #1-#3)

/// Spec #1: a staged transaction whose fence breaks by a hidden loss (zero-lead kill of a
/// serving member outside the transaction, `detect_s = 3`, during the targets' init) enters
/// `HeldForDetection`: it neither publishes nor stays due (the run terminates: no same-`t`
/// livelock), and the cause's detection re-judges it and aborts it. (Scenario of
/// `held_publication_yields_to_detection`.)
#[test]
fn reshard_held_publish_no_livelock() {
    let mk = || {
        let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
        fx.detect_s = 3.0;
        fx.fleet.push(FleetEntry { role: Role::Aggregated, market: Market::Spot, standby: true, weights_resident: false });
        fx
    };
    let (a, _) = run(mk(), &[(1, 5.0, &[1], 0.0)], true);
    let repair = events(&a).into_iter().find(|e| e.1 == "joined" && e.0 > 5.0).unwrap();
    let tk = repair.0 - 0.5;
    let (b, log) = run(mk(), &[(1, 5.0, &[1], 0.0), (2, tk, &[5], 0.0)], true);
    let held = b
        .trace
        .iter()
        .position(|s| s.starts_with("reshard:") && s.contains(":held:"))
        .unwrap_or_else(|| panic!("{:#?}", b.trace));
    let broken = (held..b.trace.len())
        .find(|&k| b.trace[k].starts_with("reshard:") && b.trace[k].ends_with(":broken"))
        .unwrap_or_else(|| panic!("{:#?}", b.trace));
    // Held -> (detection) -> broken -> abort, with no publication or re-arm in between.
    assert!(
        !b.trace[held..broken].iter().any(|s| s.ends_with(":publish") || s.ends_with(":rearm")),
        "{:#?}",
        &b.trace[held..=broken]
    );
    assert!(b.trace[broken..].iter().any(|s| s.starts_with("reshard:") && s.ends_with(":abort")));
    assert!(retirement_times(&log).iter().any(|&t| (t - (tk + 3.0)).abs() < 1e-9), "kill {tk}");
    assert_no_dup_or_loss(&b);
}

/// Spec #2: a donor killed (zero lead, hidden) mid-leg: the kill cancels its outbound leg (no
/// `flow_done` for it ever), it stays fenced, and the transaction does not publish before
/// `t_d`; it aborts at `t_d`.
#[test]
fn reshard_dead_donor_cancels_outbound_leg_no_publish() {
    let mk = || {
        let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
        fx.detect_s = 3.0;
        fx.net = Some((1e9, 1e6, 1e9));
        fx.handoff_proto = Some("ip");
        fx.t_end = 120.0;
        fx
    };
    let (a, _) = run(mk(), &[(1, 5.0, &[1], 0.0)], true);
    let p3: BTreeSet<u64> =
        events(&a).iter().filter(|e| e.1 == "joined" && e.3 == 3).flat_map(|e| e.4.clone()).collect();
    let leg = a
        .flows
        .iter()
        .find(|f| f.id.starts_with("rec:ss:") && donor_of(&a, f).is_some_and(|x| x != 1 && !p3.contains(&x)))
        .expect("a leg from the excluded member");
    let (donor, fid) = (donor_of(&a, leg).unwrap(), leg.id.clone());
    let tk = (leg.start + leg.end.unwrap()) / 2.0;
    let (b, _) = run(mk(), &[(1, 5.0, &[1], 0.0), (2, tk, &[donor], 0.0)], true);
    let cancel = b
        .trace
        .iter()
        .position(|s| *s == format!("flow_cancel:{fid}"))
        .unwrap_or_else(|| panic!("outbound leg not cancelled: {:#?}", b.trace));
    assert!(!b.trace.iter().any(|s| *s == format!("flow_done:{fid}")), "dead donor finished its leg");
    let end = (cancel..b.trace.len())
        .find(|&k| b.trace[k].starts_with("reshard:") && b.trace[k].ends_with(":abort"))
        .unwrap_or_else(|| panic!("{:#?}", &b.trace[cancel..]));
    assert!(
        !b.trace[cancel..end].iter().any(|s| s.starts_with("reshard:") && s.ends_with(":publish")),
        "published before t_d: {:#?}",
        &b.trace[cancel..=end]
    );
    assert!(!events(&b).iter().any(|e| e.1 == "joined" && e.0 > tk && e.0 < tk + 3.0));
    assert_no_dup_or_loss(&b);
}

/// Spec #3: a noticed device is never a donor (the donor filter is `alive && not noticed`, as
/// the fence): no weight or KV leg reads from it once noticed, and the transaction does not
/// abort/replan on it.
#[test]
fn reshard_never_picks_noticed_donor() {
    let mut fx = Fx { reqs: four_reqs(), ..fx2x4() };
    fx.fleet = vec![active(Market::Spot); 4];
    let (d, _) =
        run_pr(fx, &[(1, 5.0, spot_pool(), &[1], 30.0), (2, 6.0, spot_pool(), &[2], 0.0)], true, ReplaceAt::Notice);
    let s = ss(&d);
    assert!(s["reconfigurations"].as_u64().unwrap() >= 1, "{s}");
    assert_eq!(s["aborted"], json!(0), "{s}");
    let node1 = format!("node:{}", d.insts[&InstanceId(1)].node.unwrap());
    assert!(
        !d.flows
            .iter()
            .any(|f| (f.id.starts_with("wl:ss:") || f.id.starts_with("rec:ss:")) && f.src == node1 && f.start >= 5.0),
        "a re-shard leg from the noticed member"
    );
    assert_no_dup_or_loss(&d);
}


/// Spec §3.1 pinning test: a mixed-lead loss on a PP replica at one `t`. Member 1 is noticed at
/// 3 (lead 2, deadline 5); member 0 dies with zero lead at 5 (`detect_s = 3`). Both die at 5:
/// one cause, immediate because one victim had a positive lead: exactly one `ReplicaLost` for
/// the replica, at 5, `lead_zero = false`, naming both victims.
#[test]
fn tie_mixed_lead_loss_on_pp_replica() {
    // A long request keeps the noticed replica's drain open until the deadline.
    let mut fx = Fx { reqs: vec![(0.0, 64, 2000)], t_end: 200.0, ..fixtures(2) };
    fx.detect_s = 3.0;
    let script: Arc<KillScript> = Arc::new(
        [(EventId(1), (vec![InstanceId(1)], 2.0)), (EventId(2), (vec![InstanceId(0)], 0.0))].into_iter().collect(),
    );
    fx.events = vec![ev(1, 3.0, spot_pool(), 1.0), ev(2, 5.0, spot_pool(), 1.0)];
    fx.victim = Some(Box::new(KillEvents(Arc::clone(&script))));
    fx.notice = Some(Arc::new(KillEvents(script)));
    let (policy, _, calls) = recorded(Script::new("noop"), false);
    driver(fx, policy).run().unwrap();
    let lost: Vec<(Time, ReplicaLost)> = calls
        .lock()
        .unwrap()
        .iter()
        .filter_map(|c| match c {
            Call::Lost { t, lost } if lost.failed_execution.is_some() => Some((*t, lost.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(lost.len(), 1, "{:#?}", calls.lock().unwrap());
    let (t, l) = &lost[0];
    assert_eq!(*t, 5.0, "{l:?}");
    assert!(!l.lead_zero, "{l:?}");
    assert_eq!(l.detect_at, 5.0, "{l:?}");
    assert_eq!(loss_subject(l), "0,1", "{l:?}");
}

/// A retired replica is terminal for role-wide plans too: a plan naming it is invalid (it
/// would be staged back to `reconfiguring`), and a plan enumerating only the live replicas is
/// complete (the retired one is not counted).
#[test]
fn rolewide_plans_exclude_retired_replicas() {
    use spotlab_core::{ActionError, Cutover, Plan, PlanScope, ReplicaPlan, ReplicaTarget, SlotTarget};
    let mut fx = fx2x4();
    fx.t_end = 10.0;
    let (mut d, _) = run(fx, &[], true);
    assert!(d.rt.replicas.iter().all(|r| r.state == ReplicaState::Serving));
    d.rt.replicas[1].state = ReplicaState::Retired;
    let expected = d.rt.role_epochs[&Role::Aggregated];
    let rp = |d: &Driver, r: usize, ids: std::ops::Range<u64>| ReplicaPlan {
        target: ReplicaTarget::Existing(d.rt.replicas[r].key()),
        layout: LayoutId(12),
        slots: ids.map(|i| SlotTarget::Use(InstanceId(i))).collect(),
    };
    let plan = |replicas| Plan {
        role: Role::Aggregated,
        scope: PlanScope::RoleWide { expected, retire: Vec::new() },
        cutover: Cutover::AtBatchBoundary,
        replicas,
    };
    let named = plan(vec![rp(&d, 0, 0..4), rp(&d, 1, 4..8)]);
    assert_eq!(d.validate_rolewide(&named).err(), Some(ActionError::InvalidPlan));
    let live = plan(vec![rp(&d, 0, 4..8)]);
    let r = d.validate_rolewide(&live);
    assert!(r.is_ok(), "{:?}", r.err());
}

/// SpotServe: replacement standbys reserved for the restore transaction are counted by the
/// replica being rebuilt (`replicas_starting`), not also as hostable standbys. Replica 1's four
/// members die at 5; four standbys launch and the role restores 2 x PP4 through them. No row
/// counts more replicas than the role plans (2) plus what its unassigned standbys could host.
#[test]
fn reshard_standbys_are_not_counted_twice() {
    let mut fx = fx2x4();
    fx.reqs = four_reqs();
    fx.t_end = 120.0;
    let script = Arc::new([(EventId(1), (vec![InstanceId(4), InstanceId(5), InstanceId(6), InstanceId(7)], 0.0))].into_iter().collect());
    fx.events = vec![ev(1, 5.0, spot_pool(), 1.0)];
    fx.victim = Some(Box::new(KillEvents(Arc::clone(&script))));
    fx.notice = Some(Arc::new(KillEvents(script)));
    let (policy, _, _) = recorded(SpotServe::new(ReplaceAt::Kill), false);
    let mut d = driver(fx, policy);
    d.set_outputs_level(super::observe::Level::Full);
    let d = d.run().unwrap().driver;
    let restored = d.rt.replicas.iter().filter(|r| r.state == ReplicaState::Serving && r.members.len() == 4).count();
    assert_eq!(restored, 2, "{:?}", events(&d));
    assert!(d.insts.values().any(|i| i.launched_s > 0.0 && i.ready_s.is_some()));
    let rows: Vec<_> = d.obs.role_rows.iter().map(|r| (r.t_lo, r.gauge[0].replicas_serving, r.gauge[0].replicas_starting, r.gauge[0].replicas_standby)).collect();
    assert!(rows.iter().any(|r| r.2 > 0), "{rows:?}");
    for r in &rows {
        assert!(r.1 + r.2 + r.3 <= 2, "{r:?}\n{rows:?}");
    }
}
