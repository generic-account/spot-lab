//! Interim policy surface (driver plan, "Interim policy surface"): maps the unified runtime's
//! events and the legacy instance-keyed `Ctx` actions onto today's `RecoveryPolicy`.
//!
//! Roles configured with a PP layout are *replica-keyed*: they get `on_pp_failure`,
//! `on_replica_ready`, `on_replica_drained`, `on_pp_action` and plan actions. Every other role
//! is *instance-keyed*: `on_kill` / `on_failed` / `on_ready` / `on_drained` per instance, and
//! `launch` / `promote_standby` / `drain` / `kill_workers` translate to runtime operations
//! (binding packed width-1 replicas onto an instance's GPU slices). This file is deleted in one
//! piece when the driver switches to the replica-keyed `RecoveryPolicy` (WP6).

use spotlab_core::{
    ExecutionKey, FailedInfo, InstanceId, LifecycleState, PpFailure, PpFailureCause, PpPhysicalLossKind,
    ReplicaMember, ReplicaState, RequestId, Role,
};

use super::buffer::Status;
use super::ctx::LaunchAction;
use super::loss::{DetectedLoss, HeldReport, LostAttempt};
use super::Driver;

impl Driver {
    /// Whether `role` hears replica-keyed callbacks (a configured PP layout).
    pub(crate) fn replica_api(&self, role: Role) -> bool {
        self.role_spec(role).is_some_and(|s| s.pp.is_some())
    }

    /// Whether a booted, unassigned standby's readiness reaches `on_ready` (replica-keyed
    /// roles assign standbys to typed slots; instance-keyed roles promote when they need one).
    pub(super) fn hears_standby_ready(&self, id: InstanceId) -> bool {
        self.replica_api(self.insts[&id].role)
    }

    /// An execution activated: `on_replica_ready`, or `on_ready` once every replica on the
    /// instance serves.
    pub(super) fn dispatch_replica_ready(&mut self, key: ExecutionKey, ids: &[InstanceId]) -> Result<(), String> {
        let role = self.rt.replicas[key.replica.0].role;
        if self.replica_api(role) {
            return self.dispatch(None, |p, c| p.on_replica_ready(c, key));
        }
        let id = ids[0];
        let all = self.insts[&id]
            .gpu_slices
            .iter()
            .flatten()
            .all(|k| self.rt.replicas[k.replica.0].key() != *k || self.rt.replicas[k.replica.0].state == ReplicaState::Serving);
        if all && self.insts[&id].alive() {
            self.tr(|| format!("on_ready:{}", id.0));
            self.dispatch(Some(id), |p, c| p.on_ready(c, id))?;
        }
        Ok(())
    }

    /// A drained execution retired: `on_replica_drained(successor)`, or (tracked drains) the
    /// instance's `on_drained` once nothing serves on it.
    pub(super) fn dispatch_replica_drained(
        &mut self,
        successor: ExecutionKey,
        members: &[ReplicaMember],
    ) -> Result<(), String> {
        let role = self.rt.replicas[successor.replica.0].role;
        if self.replica_api(role) {
            let subject = members
                .iter()
                .map(|m| m.instance)
                .filter(|id| self.insts[id].noticed.is_some())
                .min_by(|a, b| self.insts[a].noticed.unwrap().1.total_cmp(&self.insts[b].noticed.unwrap().1));
            return self.dispatch(subject, |policy, ctx| policy.on_replica_drained(ctx, successor));
        }
        for m in members {
            let i = &self.insts[&m.instance];
            // availability.md §3.5.4 detection point (a): only a graceful retirement.
            if self.wants_drained && i.alive() && i.draining_since.is_some() && self.rt_execs_on(m.instance).is_empty() {
                self.queue_drained(m.instance);
            }
        }
        Ok(())
    }

    /// `Ctx::launch`: the instance, and for an active instance of an instance-keyed role its
    /// packed width-1 replicas.
    pub(super) fn legacy_launch(&mut self, l: LaunchAction, subject: Option<InstanceId>) -> Result<(), String> {
        let (id, active, role) = (l.id, !l.standby, l.role);
        self.apply_launch(l, subject)?;
        if active && !self.replica_api(role) {
            self.rt_bind_packed(id, None);
        }
        Ok(())
    }

    /// `Ctx::promote_standby`: binds the instance-keyed role's packed replicas onto the standby
    /// (a resident standby only waits out the promotion latency, with no init).
    pub(super) fn legacy_promote(&mut self, id: InstanceId, subject: Option<InstanceId>) -> Result<(), String> {
        let now = self.now;
        if self.wants_drained && self.insts[&id].draining_since.is_some() {
            return Err(format!(
                "policy error: promote_standby({id}): instance is draining \
                 (a tracked drain is terminal except for terminate)"
            ));
        }
        let (ok, resident) = {
            let i = &self.insts[&id];
            (i.alive() && i.standby && i.state == LifecycleState::Standby, i.phys.weights_resident)
        };
        if !ok {
            return Err(format!("promote_standby({id}): not a ready standby"));
        }
        let (cause_inst, cause_ev) = self.cause_of(subject);
        {
            let i = self.insts.get_mut(&id).unwrap();
            i.standby = false;
            i.promote_applied_s = Some(now);
            i.promote_cause_instance = cause_inst;
            i.promote_cause_event_id = cause_ev;
        }
        self.event(
            "promote",
            Some(id),
            cause_ev,
            serde_json::json!({ "weights_resident": resident, "cause_instance": cause_inst.map(|c| c.0) }),
        );
        self.tr(|| format!("promote:{}", id.0));
        self.rt_bind_packed(id, resident.then_some(0.0));
        Ok(())
    }

    /// `Ctx::drain`: serving executions stop taking work; a starting one retires; with tracked
    /// drains a non-serving instance is fenced (availability.md §3.5.4).
    pub(super) fn legacy_drain(&mut self, id: InstanceId) -> Result<(), String> {
        let now = self.now;
        let tracked = self.wants_drained;
        {
            let i = self.insts.get_mut(&id).unwrap();
            if !i.alive() {
                return Ok(());
            }
            if i.draining_since.is_none() {
                i.draining_since = Some(now);
            }
            if tracked && i.state != LifecycleState::Serving {
                i.gen += 1;
            }
        }
        if tracked && self.insts[&id].load.is_some() && self.rt_execs_on(id).is_empty() {
            self.cancel_load(id)?;
        }
        let execs = self.rt_execs_on(id);
        for &key in &execs {
            self.rt_drain_replica(key)?;
        }
        let ev = self.insts[&id].cause_event_id;
        self.event("drain", Some(id), ev, serde_json::json!({}));
        // Detection point (b): a drain of an instance with no replica left.
        if self.rt_execs_on(id).is_empty() && self.wants_drained {
            self.queue_drained(id);
        }
        Ok(())
    }

    /// `Ctx::kill_workers`.
    pub(super) fn legacy_kill_workers(&mut self, id: InstanceId) -> Result<(), String> {
        if self.wants_drained && self.insts[&id].draining_since.is_some() {
            return Err(format!("policy error: kill_workers({}): instance is draining or drained", id.0));
        }
        if !self.insts[&id].alive() {
            return Ok(());
        }
        self.rt_kill_workers(id)
    }

    /// Phase 5a: the detected causes reach the policy. Instance-keyed roles hear `on_kill` per
    /// provider-killed victim (by id) with the cause's failures, then `on_failed`; replica-keyed
    /// roles hear `on_kill` per victim, then one `on_pp_failure` per affected execution (their
    /// held attempts replay first), then request-only failures. With `instance_keyed_only`
    /// (right after a policy action), only instance-keyed roles' causes are dispatched.
    pub(super) fn dispatch_detected(&mut self, instance_keyed_only: bool) -> Result<(), String> {
        let all = std::mem::take(&mut self.settle.detected);
        let (detected, keep): (Vec<DetectedLoss>, Vec<DetectedLoss>) =
            all.into_iter().partition(|d| !instance_keyed_only || !self.replica_api(d.role));
        self.settle.detected = keep;
        let request_failures =
            if instance_keyed_only { Vec::new() } else { std::mem::take(&mut self.settle.request_failures) };
        let failures_of = |d: &DetectedLoss| -> Vec<LostAttempt> {
            let mut v: Vec<LostAttempt> = Vec::new();
            for f in d.executions.iter().flat_map(|e| &e.failures).chain(&d.unattributed) {
                if !v.iter().any(|x| x.req_idx == f.req_idx && x.attempt == f.attempt) {
                    v.push(f.clone());
                }
            }
            v
        };
        let info = |d: &Driver, f: &LostAttempt| FailedInfo {
            id: f.id.clone(),
            instance: d.buf.reqs[f.req_idx].instance,
            reason: f.reason,
            t: f.failed_at,
        };
        // on_kill (+ on_failed) per provider-killed victim, by instance id.
        let mut kills: Vec<(InstanceId, usize)> = Vec::new();
        for (n, d) in detected.iter().enumerate() {
            for v in d.victims.iter().filter(|v| v.kind == PpPhysicalLossKind::ProviderKill) {
                kills.push((v.instance, n));
            }
        }
        kills.sort();
        for (inst, n) in kills {
            let d = &detected[n];
            let failures = failures_of(d);
            let mut ids: Vec<RequestId> = failures.iter().map(|f| f.id.clone()).collect();
            let instance_keyed = !self.replica_api(d.role);
            if !instance_keyed {
                ids.sort();
                ids.dedup();
            }
            let lz = self.settle.lead_zero.get(&inst).copied().unwrap_or(false);
            self.tr(|| format!("on_kill:{}", inst.0));
            self.dispatch(Some(inst), |p, c| p.on_kill(c, inst, &ids, lz))?;
            if instance_keyed && !failures.is_empty() {
                let f: Vec<FailedInfo> = failures.iter().map(|f| info(self, f)).collect();
                self.tr(|| format!("on_failed:{}", f.len()));
                self.dispatch(Some(inst), |p, c| p.on_failed(c, &f))?;
            }
        }
        // Instance-keyed causes with no provider-killed victim: a terminate or a retirement.
        for d in &detected {
            if self.replica_api(d.role) || d.victims.iter().any(|v| v.kind == PpPhysicalLossKind::ProviderKill) {
                continue;
            }
            let failures = failures_of(d);
            if !failures.is_empty() {
                let subject = d.victims.first().map(|v| v.instance);
                let f: Vec<FailedInfo> = failures.iter().map(|f| info(self, f)).collect();
                self.tr(|| format!("on_failed:{}", f.len()));
                self.dispatch(subject, |p, c| p.on_failed(c, &f))?;
            }
        }
        // Replica-keyed: one on_pp_failure per affected execution, then held reports.
        for d in detected {
            if !self.replica_api(d.role) {
                self.deliver_held_reports(d.reports)?;
                continue;
            }
            let subject = d.victims.first().map(|v| v.instance);
            let cause = d.loss_cause(false);
            for e in &d.executions {
                for f in &e.failures {
                    let r = &self.buf.reqs[f.req_idx];
                    if r.attempts == f.attempt && r.status == Status::HeldFailed {
                        self.buf.schedule(f.req_idx, self.now);
                    }
                }
                let Some(cause) = cause.clone() else { continue };
                let mut failed: Vec<RequestId> = e.failures.iter().map(|f| f.id.clone()).collect();
                failed.sort();
                failed.dedup();
                let repair = Some(e.successor_key).filter(|&k| {
                    self.rt_current(k) && self.rt.replicas[k.replica.0].state == ReplicaState::Orphaned
                });
                let failure = PpFailure {
                    role: d.role,
                    failed_execution: Some(e.failed_key),
                    expected_repair: repair,
                    cause,
                    failed,
                    occurred_at: d.occurred_at,
                    detect_at: d.detect_at,
                };
                self.dispatch(subject, |p, c| p.on_pp_failure(c, &failure))?;
            }
            self.deliver_held_reports(d.reports)?;
        }
        for (role, key, f) in request_failures {
            let r = &self.buf.reqs[f.req_idx];
            if r.attempts == f.attempt && r.status == Status::HeldFailed {
                self.buf.schedule(f.req_idx, self.now);
            }
            let failure = PpFailure {
                role,
                failed_execution: key,
                expected_repair: None,
                cause: PpFailureCause::RequestFailure(f.reason),
                failed: vec![f.id.clone()],
                occurred_at: f.failed_at,
                detect_at: f.failed_at,
            };
            self.dispatch(None, |p, c| p.on_pp_failure(c, &failure))?;
        }
        Ok(())
    }

    /// Review B5: action outcomes and migration reports held for a hidden cause, in issue order.
    fn deliver_held_reports(&mut self, reports: Vec<HeldReport>) -> Result<(), String> {
        for r in reports {
            match r {
                HeldReport::Action(id, outcome) => self.dispatch(None, |p, c| p.on_pp_action(c, id, &outcome))?,
                HeldReport::Migration(m) => self.mig_reports.push_back(m),
            }
        }
        Ok(())
    }
}
