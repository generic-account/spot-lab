//! Loss and detection bookkeeping (arch §8.9), in one place until `loss.rs`
//! (`LossPipeline`) replaces it.
//!
//! An invalidated execution opens a [`Loss`]; its kill reports are collected under it while
//! the physical phases run, then [`Driver::loss_finish`] settles it: the runtime re-reserves
//! survivors, and a replica-keyed role gets one [`Detection`] (now, or `detect_s` later for an
//! all-zero-lead provider kill) whose dispatch replays its held attempts and calls
//! `on_pp_failure`. A zero-lead provider kill with `detect_s > 0` also defers the instance's
//! `on_kill` to a [`KillNotice`] at its detection: the instance ends now (billing, slot), its
//! workers die in place and stay routable (`Engine::kill_worker_deferred`); at detection the
//! router notices (`Engine::finish_removal`), and what was routed to the dead workers fails.
//! Failures held for a detection cannot be resubmitted early.

use std::collections::{BTreeMap, BTreeSet};

use inference_lab::simulation::{PoolId, WorkerId};
use serde_json::json;
use spotlab_core::{
    ExecutionKey, FailKind, FailedInfo, InstanceId, PpFailure, PpFailureCause, PpPhysicalLoss, PpPhysicalLossKind,
    PpRetirement, ReplicaState, Role, Time,
};

use super::buffer::{RecoveryMark, Status};
use super::{Driver, KillRec, OrdF64};

/// `(buffer index, attempt)` of a request attempt.
pub(super) type Attempt = (usize, u32);

/// An invalidated execution whose physical phases are still being collected.
pub(super) struct Loss {
    pub failed: ExecutionKey,
    pub successor: ExecutionKey,
    pub role: Role,
    pub worker: Option<WorkerId>,
    pub members: Vec<Option<InstanceId>>,
    pub retirement: Option<PpRetirement>,
    pub victims: BTreeSet<PpPhysicalLoss>,
    pub attempts: Vec<Attempt>,
    pub was_serving: bool,
    /// The worker killed in place by a zero-lead provider kill, still routable until its
    /// detection.
    pub dead: Option<WorkerId>,
}

/// A replica-keyed loss waiting for its detection time.
pub(super) struct Detection {
    pub failure: PpFailure,
    attempts: Vec<Attempt>,
    /// The dead, still-routable worker the router notices at this detection.
    dead: Option<WorkerId>,
}

/// An instance's `on_kill` deferred to its detection.
pub(super) struct KillNotice {
    kill_t: Time,
    /// Failures at the kill, held for detection.
    failures: Vec<FailedInfo>,
    /// Instance-keyed workers killed in place (replica-keyed ones belong to their detection).
    dead: Vec<(PoolId, WorkerId)>,
}

/// Loss and detection state of a run.
#[derive(Default)]
pub(crate) struct LossState {
    pub(super) losses: BTreeMap<ExecutionKey, Loss>,
    holds: BTreeSet<Attempt>,
    next_detection: u64,
    pub(super) detections: BTreeMap<(OrdF64, Option<ExecutionKey>, u64), Detection>,
    pub(super) kill_notices: BTreeMap<(OrdF64, InstanceId), KillNotice>,
    /// SPOTLAB: PP recovery (b), review r3 N5. When a loss's role epoch advance becomes
    /// visible to the controller (its detection); advances not listed are visible at once.
    pub(super) epoch_visible: BTreeMap<(Role, u64), Time>,
    /// The failed execution whose dead worker is being removed at its detection, and the
    /// attempts routed to that worker while it was dead.
    detecting: Option<(ExecutionKey, Vec<Attempt>)>,
    /// `summary.detection` counters.
    pub(crate) deferred_kills: u64,
    pub(crate) routed_to_dead: u64,
    pub(crate) failed_at_detect: u64,
}

impl Driver {
    pub(super) fn role_detect_s(&self, role: Role) -> f64 {
        self.role_spec(role).map_or(0.0, |s| s.detect_s)
    }

    /// Whether a zero-lead provider kill of `id` waits for its detection.
    pub(super) fn defers_kill(&self, id: InstanceId) -> bool {
        self.zero_lead(id) && self.role_detect_s(self.insts[&id].role) > 0.0
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn loss_open(
        &mut self,
        failed: ExecutionKey,
        successor: ExecutionKey,
        role: Role,
        worker: Option<WorkerId>,
        members: Vec<Option<InstanceId>>,
        retirement: Option<PpRetirement>,
        was_serving: bool,
    ) {
        self.loss.losses.insert(
            failed,
            Loss {
                failed,
                successor,
                role,
                worker,
                members,
                retirement,
                victims: BTreeSet::new(),
                attempts: Vec::new(),
                was_serving,
                dead: None,
            },
        );
    }

    /// The earliest pending detection or deferred kill notice.
    pub(super) fn loss_next_due(&self) -> Option<Time> {
        let detection = self.loss.detections.first_key_value().map(|(k, _)| k.0 .0);
        let notice = self.loss.kill_notices.first_key_value().map(|(k, _)| k.0 .0);
        match (detection, notice) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    pub(super) fn loss_detection_due(&self, t: Time) -> bool {
        self.loss.detections.first_key_value().is_some_and(|(key, _)| key.0 .0 <= t)
    }

    /// The latest pending detection (arch §8.9): the run reaches it so the policy learns of the
    /// loss (and what was routed to a dead worker resolves); `max_tail` still caps the run.
    pub(super) fn loss_last_due(&self) -> Time {
        self.loss
            .detections
            .keys()
            .map(|k| k.0 .0)
            .chain(self.loss.kill_notices.keys().map(|k| k.0 .0))
            .fold(f64::NEG_INFINITY, f64::max)
    }

    pub(super) fn loss_pending(&self) -> bool {
        !self.loss.detections.is_empty() || !self.loss.kill_notices.is_empty()
    }

    /// Defers `id`'s `on_kill` to its detection: `failures` are held, `dead` instance-keyed
    /// workers are removed then.
    pub(super) fn loss_defer_kill(&mut self, id: InstanceId, failures: Vec<FailedInfo>, dead: Vec<(PoolId, WorkerId)>) {
        // A replica-keyed role's failures are held by their execution's detection.
        let hold = !self.replica_api(self.insts[&id].role);
        for f in failures.iter().filter(|_| hold) {
            if let Some(i) = self.buf.idx(&f.id.0) {
                let attempt = (i, self.buf.reqs[i].attempts);
                self.loss.holds.insert(attempt);
            }
        }
        self.loss.deferred_kills += 1;
        let at = self.now + self.role_detect_s(self.insts[&id].role);
        self.loss.kill_notices.insert((OrdF64(at), id), KillNotice { kill_t: self.now, failures, dead });
        self.tr(|| format!("defer_kill:{}", id.0));
    }

    /// Phase 1: the deferred kill notices due at `t`, by instance id: the router notices the
    /// dead workers, what was routed to them fails, and the kill reaches the policy with every
    /// still-held failure.
    pub(super) fn loss_kill_notices_due(&mut self, t: Time) -> Result<Vec<KillRec>, String> {
        let mut due = Vec::new();
        while self.loss.kill_notices.first_key_value().is_some_and(|(k, _)| k.0 .0 <= t) {
            let ((_, id), n) = self.loss.kill_notices.pop_first().unwrap();
            due.push((id, n));
        }
        due.sort_by_key(|(id, _)| *id);
        let mut out = Vec::new();
        for (id, n) in due {
            let mut steps = 0;
            let mut routed = 0;
            for &(pool, w) in &n.dead {
                if self.engine.worker_dead(w) {
                    routed += self.engine.finish_removal(pool, w)?;
                    steps += 1;
                }
            }
            let window = self.drain_kill_reports(steps)?;
            let failed_at_kill = n.failures.len();
            let mut failures = Vec::with_capacity(failed_at_kill + window.len());
            let held = !self.replica_api(self.insts[&id].role);
            for f in n.failures {
                let Some(i) = self.buf.idx(&f.id.0) else { continue };
                if held {
                    self.loss.holds.remove(&(i, self.buf.reqs[i].attempts));
                }
                // Timed out or dropped while held: final, not the policy's.
                if !held || self.buf.reqs[i].status == Status::HeldFailed {
                    failures.push(f);
                }
            }
            self.loss.routed_to_dead += routed;
            self.loss.failed_at_detect += window.len() as u64;
            let ev = self.insts[&id].cause_event_id;
            let detect_s = self.role_detect_s(self.insts[&id].role);
            self.event(
                "detect",
                Some(id),
                ev,
                json!({
                    "kill_s": n.kill_t,
                    "detect_s": detect_s,
                    "failed_at_kill": failed_at_kill,
                    "routed_to_dead": routed,
                    "failed_at_detect": window.len(),
                }),
            );
            self.tr(|| format!("detect:{}", id.0));
            failures.extend(window);
            out.push(KillRec { inst: id, failures, lead_zero: true });
        }
        Ok(out)
    }

    /// Whether failure `(i, attempt)` of a replica-keyed role is still the request's live one.
    pub(super) fn loss_accept_failure(&self, i: usize, attempt: u32) -> bool {
        let r = &self.buf.reqs[i];
        r.status == Status::InEngine && r.attempts == attempt && !self.loss.holds.contains(&(i, attempt))
    }

    /// Whether request `i`'s current attempt is held for a detection.
    pub(super) fn loss_has_hold(&self, i: usize) -> bool {
        self.loss.holds.contains(&(i, self.buf.reqs[i].attempts))
    }

    /// Holds a replica-keyed role's failed attempt under its execution's loss (or as a
    /// request-only failure detected now).
    pub(super) fn loss_hold_failure(&mut self, role: Role, worker: Option<WorkerId>, i: usize, reason: FailKind, at: Time) {
        let request = &mut self.buf.reqs[i];
        let attempt = (i, request.attempts);
        self.loss.holds.insert(attempt);
        let key = worker.and_then(|w| self.rt.worker_to_exec.get(&w)).map(|s| s.key);
        if let Some(loss) = key.and_then(|k| self.loss.losses.get_mut(&k)) {
            loss.attempts.push(attempt);
        } else if let Some((_, routed)) = self.loss.detecting.as_mut().filter(|(k, _)| Some(*k) == key) {
            // Routed to a dead worker (arch §8.9): fails with its detected loss.
            request.recovery.push(RecoveryMark { t: at, kind: "failed", instance: request.instance });
            routed.push(attempt);
        } else {
            request.recovery.push(RecoveryMark { t: at, kind: "failed", instance: request.instance });
            let id = request.id.clone();
            self.loss_queue_detection(
                PpFailure {
                    role,
                    failed_execution: key,
                    expected_repair: None,
                    cause: PpFailureCause::RequestFailure(reason),
                    failed: vec![id],
                    occurred_at: at,
                    detect_at: at,
                },
                vec![attempt],
                None,
            );
        }
    }

    /// arch §8.9: the router notices the dead worker of `key`'s detected loss. What was routed
    /// to it while dead fails now; returns those attempts.
    fn loss_finish_removal(&mut self, key: ExecutionKey, role: Role, worker: WorkerId) -> Result<Vec<Attempt>, String> {
        if !self.engine.worker_dead(worker) {
            return Ok(Vec::new());
        }
        let pool = self.role_spec(role).unwrap().il_pool;
        self.loss.detecting = Some((key, Vec::new()));
        let routed = self.engine.finish_removal(pool, worker)?;
        self.loss.routed_to_dead += routed;
        let infos = self.drain_kill_reports(1)?;
        let (_, attempts) = self.loss.detecting.take().unwrap();
        if !infos.is_empty() {
            return Err("instance-keyed request failure during replica worker removal".into());
        }
        self.loss.failed_at_detect += attempts.len() as u64;
        Ok(attempts)
    }

    /// Settles every collected loss: the runtime releases the failed executions, and each
    /// replica-keyed loss queues its detection.
    pub(super) fn loss_finish(&mut self) {
        for (_, loss) in std::mem::take(&mut self.loss.losses) {
            self.rt_settle_loss(loss.failed, loss.successor, loss.was_serving);
            for (slot, subject) in loss.members.iter().enumerate() {
                if let Some(subject) = subject {
                    self.rt_launch_subject(loss.failed, slot, *subject);
                }
            }
            if loss.was_serving {
                self.rt.role_epochs.get_mut(&loss.role).unwrap().0 += 1;
            }
            let members: Vec<InstanceId> = loss.members.into_iter().flatten().collect();
            let physical_victim = loss.victims.first().map(|v| v.instance);
            let cause = if physical_victim.is_some() {
                PpFailureCause::PhysicalLoss { victims: loss.victims.into_iter().collect(), head_lost: false }
            } else if let Some(reason) = loss.retirement {
                PpFailureCause::Retirement(reason)
            } else {
                self.rt_event(loss.failed, "drained", loss.worker, members, None);
                continue;
            };
            // arch §8.9: only zero-lead provider kills wait for detection.
            let detect_s = match &cause {
                PpFailureCause::PhysicalLoss { victims, .. }
                    if victims.iter().all(|v| v.kind == PpPhysicalLossKind::ProviderKill && self.zero_lead(v.instance)) =>
                {
                    self.role_detect_s(loss.role)
                }
                _ => 0.0,
            };
            let mut attempts = loss.attempts;
            attempts.sort_unstable();
            attempts.dedup();
            for &(i, _) in &attempts {
                let request = &mut self.buf.reqs[i];
                request.recovery.push(RecoveryMark {
                    t: self.now,
                    kind: "failed",
                    instance: physical_victim.or(request.instance),
                });
            }
            let mut failed: Vec<_> = attempts.iter().map(|&(i, _)| self.buf.reqs[i].id.clone()).collect();
            failed.sort();
            failed.dedup();
            let failure = PpFailure {
                role: loss.role,
                failed_execution: Some(loss.failed),
                expected_repair: Some(loss.successor),
                cause,
                failed,
                occurred_at: self.now,
                detect_at: self.now + detect_s,
            };
            if loss.was_serving && detect_s > 0.0 {
                let e = self.rt.role_epochs[&loss.role].0;
                self.loss.epoch_visible.insert((loss.role, e), failure.detect_at);
            }
            self.rt_event(loss.failed, "invalidated", loss.worker, members, Some(failure.clone()));
            // Instance-keyed roles hear of the loss through `on_kill` / `on_failed`.
            if self.replica_api(loss.role) {
                self.loss_queue_detection(failure, attempts, loss.dead);
            }
        }
        self.rt_retry_vacancies();
        self.pp_txn_check_abort();
    }

    fn loss_queue_detection(&mut self, failure: PpFailure, attempts: Vec<Attempt>, dead: Option<WorkerId>) {
        let seq = self.loss.next_detection;
        self.loss.next_detection += 1;
        self.loss
            .detections
            .insert((OrdF64(failure.detect_at), failure.failed_execution, seq), Detection { failure, attempts, dead });
    }

    /// Dispatches due replica-keyed detections (`on_pp_failure`), releasing their holds.
    pub(super) fn loss_dispatch(&mut self) -> Result<(), String> {
        self.pp_dispatch_actions()?;
        while self.loss_detection_due(self.now) {
            let (_, Detection { mut failure, mut attempts, dead }) = self.loss.detections.pop_first().unwrap();
            if let (Some(worker), Some(key)) = (dead, failure.failed_execution) {
                let routed = self.loss_finish_removal(key, failure.role, worker)?;
                failure.failed.extend(routed.iter().map(|&(i, _)| self.buf.reqs[i].id.clone()));
                failure.failed.sort();
                failure.failed.dedup();
                attempts.extend(routed);
            }
            for (i, attempt) in attempts {
                let r = &self.buf.reqs[i];
                if self.loss.holds.remove(&(i, attempt)) && r.attempts == attempt && r.status == Status::HeldFailed {
                    self.buf.schedule(i, self.now);
                }
            }
            if let Some(key) = failure.expected_repair {
                if !self.rt_current(key) || self.rt.replicas[key.replica.0].state != ReplicaState::Orphaned {
                    failure.expected_repair = None;
                }
            }
            let subject = match &failure.cause {
                PpFailureCause::PhysicalLoss { victims, .. } => victims.first().map(|v| v.instance),
                _ => None,
            };
            self.dispatch(subject, |policy, ctx| policy.on_pp_failure(ctx, &failure))?;
        }
        Ok(())
    }

    /// `summary.detection` (arch §8.9), only when some role has `detect_s > 0`.
    pub(crate) fn detection_summary(&self) -> Option<serde_json::Value> {
        let d = self.p.roles.iter().map(|r| r.detect_s).fold(0.0, f64::max);
        (d > 0.0).then(|| {
            json!({
                "detect_s": d,
                "deferred_kills": self.loss.deferred_kills,
                "routed_to_dead": self.loss.routed_to_dead,
                "failed_at_detect": self.loss.failed_at_detect,
            })
        })
    }
}

