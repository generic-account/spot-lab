//! Phase 5 policy callbacks (convergence spec §3.1): the runtime's events reach the
//! replica-keyed [`spotlab_core::RecoveryPolicy`], one trait for every width.

use spotlab_core::{ExecutionKey, FailedInfo, InstanceId, ReplicaMember, Time};

use super::loss::{HeldReport, LostAttempt};
use super::Driver;

impl Driver {
    /// An execution activated.
    pub(super) fn dispatch_replica_ready(&mut self, key: ExecutionKey) -> Result<(), String> {
        self.tr(|| format!("on_replica_ready:{}", key.replica.0));
        self.dispatch(None, |p, c| p.on_replica_ready(c, Some(key), None))
    }

    /// An unassigned standby finished booting.
    pub(super) fn dispatch_standby_ready(&mut self, id: InstanceId) -> Result<(), String> {
        self.tr(|| format!("on_ready:{}", id.0));
        self.dispatch(Some(id), |p, c| p.on_replica_ready(c, None, Some(id)))
    }

    /// A drained execution retired gracefully: `on_replica_drained(successor)` (always).
    pub(super) fn dispatch_replica_drained(
        &mut self,
        successor: ExecutionKey,
        members: &[ReplicaMember],
    ) -> Result<(), String> {
        let subject = members
            .iter()
            .map(|m| m.instance)
            .filter(|id| self.insts[id].noticed.is_some())
            .min_by(|a, b| self.insts[a].noticed.unwrap().1.total_cmp(&self.insts[b].noticed.unwrap().1));
        self.tr(|| format!("on_replica_drained:{}", successor.replica.0));
        self.dispatch(subject, |policy, ctx| policy.on_replica_drained(ctx, successor))
    }

    /// Positive-lead notices (Phase 5b): one `on_member_notice` per execution with a member
    /// slot on the instance, in `ReplicaId` order (`None` for an unassigned standby).
    pub(super) fn dispatch_notice(&mut self, id: InstanceId, deadline: Time) -> Result<(), String> {
        // The policy's view (spec §3.3): a hidden-dead execution shows its pre-kill key.
        let role = self.insts[&id].role;
        let reals: Vec<_> = (0..self.rt.replicas.len())
            .filter(|&i| self.rt.replicas[i].role == role)
            .filter_map(|i| self.rt_replica_view(spotlab_core::ReplicaId(i)))
            .collect();
        let keys: Vec<ExecutionKey> = super::view::ControllerView::new(&self.loss)
            .instance_replicas(id, reals)
            .into_iter()
            .map(|v| v.key)
            .collect();
        self.tr(|| format!("on_notice:{}", id.0));
        if keys.is_empty() {
            return self.dispatch(Some(id), |p, c| p.on_member_notice(c, None, id, deadline));
        }
        for key in keys {
            self.dispatch(Some(id), |p, c| p.on_member_notice(c, Some(key), id, deadline))?;
        }
        Ok(())
    }

    /// Request failures with no replica loss.
    pub(super) fn dispatch_request_failed(&mut self, failed: Vec<FailedInfo>) -> Result<(), String> {
        if failed.is_empty() {
            return Ok(());
        }
        self.tr(|| format!("on_failed:{}", failed.len()));
        self.dispatch(None, |p, c| p.on_request_failed(c, &failed))
    }

    /// Phase 5a: every detected cause reaches the policy (one `on_replica_lost` per affected
    /// execution, `ReplicaId` order; its held reports right after), then the request-only
    /// failures.
    pub(super) fn dispatch_detected(&mut self) -> Result<(), String> {
        let detected = std::mem::take(&mut self.settle.detected);
        let request_failures = std::mem::take(&mut self.settle.request_failures);
        for (d, losts) in detected {
            let subject = d.victims.first().map(|v| v.instance);
            for lost in losts {
                if let Some(key) = lost.failed_execution {
                    self.tr(|| format!("on_replica_lost:{}", key.replica.0));
                } else if let Some(key) = lost.expected_repair {
                    self.tr(|| format!("on_replica_lost:seat:{}", key.replica.0));
                } else {
                    self.tr(|| "on_replica_lost:standby".to_string());
                }
                self.dispatch(subject, |p, c| p.on_replica_lost(c, &lost))?;
            }
            self.deliver_held_reports(d.reports)?;
        }
        let infos: Vec<FailedInfo> = request_failures
            .into_iter()
            .map(|(_, _, f)| self.failed_info(&f))
            .collect();
        self.dispatch_request_failed(infos)
    }

    fn failed_info(&self, f: &LostAttempt) -> FailedInfo {
        FailedInfo {
            id: f.id.clone(),
            instance: self.buf.reqs[f.req_idx].instance,
            reason: f.reason,
            t: f.failed_at,
        }
    }

    /// Review B5: action outcomes and migration reports held for a hidden cause, in issue order.
    fn deliver_held_reports(&mut self, reports: Vec<HeldReport>) -> Result<(), String> {
        for r in reports {
            match r {
                HeldReport::Action(id, outcome) => self.dispatch(None, |p, c| p.on_action(c, id, &outcome))?,
                HeldReport::Migration(m) => self.mig_reports.push_back(m),
            }
        }
        Ok(())
    }
}
