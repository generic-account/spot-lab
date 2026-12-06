//! TEMPORARY SHIM (WP7, convergence.md §2(g)): [`RuntimeReadout`] over today's driver state,
//! until the driver lead's `impl RuntimeReadout for Driver` lands (WP4/WP5). Then delete this
//! file and make [`Driver::readout`] return `self`.
//!
//! Known approximations, all confined to this file:
//! - Replica history exists for PP roles only (`pp.events`); width-1 legacy roles have no
//!   `replica_events` rows, so their `summary.replicas` integrals are zero.
//! - `ReplicaLost.failures` is lifted from `PpFailure.failed` (request ids): `attempt` is the
//!   request's attempt count at write time, `reason` is `worker_killed`, `failed_at` the
//!   occurrence time, `instance` the request's last instance.
//! - The legacy detection counters are global: they go to the first legacy role.

use std::cell::OnceCell;
use std::collections::BTreeMap;

use spotlab_core::legacy::{PpFailure, PpFailureCause};
use spotlab_core::{
    ExecutionKey, FailKind, InstanceId, LossCause, LostRequest, ReplicaLost, RetirementKind, Role,
    Time,
};
use inference_lab::simulation::WorkerId;

use super::super::readout::{
    MemberRow, PipeEnd, ReloadMode, ReplicaEventRec, RoleDetectStats, RoleReplicaSummary,
    RuntimeReadout,
};
use super::super::Driver;

pub(crate) struct LegacyReadout<'a> {
    d: &'a Driver,
    events: OnceCell<Vec<ReplicaEventRec>>,
}

impl Driver {
    /// The runtime as the output writers read it (convergence.md §2(g)).
    pub(crate) fn readout(&self) -> LegacyReadout<'_> {
        LegacyReadout { d: self, events: OnceCell::new() }
    }
}

impl LegacyReadout<'_> {
    fn lift(&self, f: &PpFailure) -> ReplicaLost {
        let cause = match &f.cause {
            PpFailureCause::PhysicalLoss { victims, head_lost } => {
                LossCause::PhysicalLoss { victims: victims.clone(), head_lost: *head_lost }
            }
            PpFailureCause::Retirement(k) => LossCause::Retirement(*k),
            // Request-local failures never invalidate an execution; kept total for safety.
            PpFailureCause::RequestFailure(_) => LossCause::Retirement(RetirementKind::PolicyKillWorkers),
        };
        let failures = f
            .failed
            .iter()
            .map(|id| {
                let idx = self.d.buf.idx(&id.0);
                let r = idx.map(|i| &self.d.buf.reqs[i]);
                LostRequest {
                    req_idx: idx.unwrap_or(usize::MAX),
                    id: id.clone(),
                    attempt: r.map_or(0, |r| r.attempts),
                    instance: r.and_then(|r| r.instance),
                    reason: FailKind::WorkerKilled,
                    failed_at: f.occurred_at,
                }
            })
            .collect();
        ReplicaLost {
            role: f.role,
            failed_execution: f.failed_execution,
            expected_repair: f.expected_repair,
            cause,
            failures,
            lead_zero: false,
            occurred_at: f.occurred_at,
            detect_at: f.detect_at,
        }
    }

    fn is_pp(&self, role: Role) -> bool {
        self.d.role_spec(role).is_some_and(|s| s.pp.is_some())
    }
}

impl RuntimeReadout for LegacyReadout<'_> {
    fn roles(&self) -> Vec<Role> {
        let mut v: Vec<Role> = self.d.p.roles.iter().map(|r| r.role).collect();
        v.sort();
        v.dedup();
        v
    }

    fn replica_events(&self) -> &[ReplicaEventRec] {
        self.events.get_or_init(|| {
            self.d
                .pp
                .events
                .iter()
                .map(|e| ReplicaEventRec {
                    time: e.time,
                    key: e.key,
                    role: e.role,
                    transition: e.transition,
                    state: e.state,
                    width: e.width,
                    layout: e.layout,
                    worker: e.worker.map(|w| w.0),
                    members: e.members.clone(),
                    failure: e.failure.as_ref().map(|f| self.lift(f)),
                })
                .collect()
        })
    }

    fn role_replica_summary(&self, role: Role, end: Time) -> RoleReplicaSummary {
        let d = self.d;
        let mut s = match d.role_spec(role).and_then(|r| r.pp.as_ref()) {
            Some(spec) => RoleReplicaSummary {
                planned_width: spec.stages.len(),
                detect_s: spec.detect_s,
                init_s: spec.restart_s,
                reload: spec.reload,
                spotserve: spec.reshard.as_ref().map(|r| d.ss_summary(role, r.init_s, spec.stages.len())),
                ..Default::default()
            },
            None => RoleReplicaSummary {
                planned_width: 1,
                detect_s: d.p.detect_s,
                init_s: d.p.lifecycle.init_s,
                reload: ReloadMode::RemoteAll,
                ..Default::default()
            },
        };
        super::integrate_replica_events(self.replica_events(), role, d.p.t_warm, end.min(d.p.t_end), &mut s);
        s
    }

    fn detect_stats(&self) -> BTreeMap<Role, RoleDetectStats> {
        let mut out = BTreeMap::new();
        let mut legacy_counted = false;
        for role in self.roles() {
            let spec = self.d.role_spec(role).and_then(|r| r.pp.as_ref());
            let mut st = RoleDetectStats { detect_s: spec.map_or(self.d.p.detect_s, |s| s.detect_s), ..Default::default() };
            if spec.is_none() && !legacy_counted {
                legacy_counted = true;
                st.deferred_kills = self.d.detect.deferred_kills;
                st.routed_to_dead = self.d.detect.routed_to_dead;
                st.failed_at_detect = self.d.detect.failed_at_detect;
            }
            out.insert(role, st);
        }
        out
    }

    fn replica_members(&self) -> Vec<MemberRow> {
        let d = self.d;
        let mut rows = Vec::new();
        for (w, snap) in &d.pp.history {
            let Some(role) = snap.members.first().and_then(|m| d.insts.get(&m.instance)).map(|i| i.role) else { continue };
            for (slot, m) in snap.members.iter().enumerate() {
                rows.push(MemberRow { key: snap.key, role, slot: slot as u16, instance: m.instance, worker: Some(w.0) });
            }
        }
        for (w, id) in &d.worker_replica {
            let r = &d.replicas[id.0];
            let Some(m) = r.view.members.first() else { continue };
            let Some(inst) = d.insts.get(&m.instance) else { continue };
            if self.is_pp(inst.role) {
                continue;
            }
            rows.push(MemberRow { key: r.key(), role: inst.role, slot: 0, instance: m.instance, worker: Some(w.0) });
        }
        rows.sort_by_key(|r| (r.key, r.slot));
        rows
    }

    fn worker_execution(&self, worker: u32) -> Option<ExecutionKey> {
        let w = WorkerId(worker);
        if let Some(s) = self.d.pp.history.get(&w) {
            return Some(s.key);
        }
        self.d.worker_replica.get(&w).map(|id| self.d.replicas[id.0].key())
    }

    fn worker_instance(&self, worker: u32, end: PipeEnd) -> Option<InstanceId> {
        let w = WorkerId(worker);
        if let Some(s) = self.d.pp.history.get(&w) {
            let m = match end {
                PipeEnd::First => s.members.first(),
                PipeEnd::Last => s.members.last(),
            };
            return m.map(|m| m.instance);
        }
        let id = self.d.worker_replica.get(&w)?;
        self.d.replicas[id.0].view.members.first().map(|m| m.instance)
    }
}
