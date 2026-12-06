//! Failure detection delay for legacy (non-PP) roles (arch §8.9).
//!
//! With `[policy].detect_s = d > 0`, a zero-lead provider kill of a legacy instance ends the
//! instance (billing, slot) and fails the work its replicas hold at the kill, but the replicas
//! stay routable and inert until `kill + d` (`Engine::kill_worker_deferred`): the router has not
//! noticed. At detection (`Ext::Detect`, §8.2 step 1b) the engine fails what was routed to them
//! (`Engine::finish_removal`), and the policy hears `on_kill` / `on_failed` with both sets
//! (§8.2 step 5). Failures held for detection cannot be resubmitted early. With `d = 0` nothing
//! here runs.

use std::collections::{BTreeMap, BTreeSet};

use inference_lab::simulation::{PoolId, WorkerId};
use serde_json::json;
use spotlab_core::{FailedInfo, InstanceId, Time};

use super::buffer::Status;
use super::instances::EndKind;
use super::{Driver, Ext, KillRec, C_DETECT};

/// A deferred zero-lead kill awaiting detection.
#[derive(Debug)]
pub(super) struct Deferred {
    kill_t: Time,
    pool: PoolId,
    /// Ranks killed dead (still routable); one per replica.
    workers: Vec<WorkerId>,
    /// Failures at the kill, held for detection.
    failures: Vec<FailedInfo>,
}

/// Driver state of the detection delay.
#[derive(Debug, Default)]
pub(crate) struct DetectState {
    pending: BTreeMap<InstanceId, Deferred>,
    /// Buffer indices of failures held until their detection (`Ctx::resubmit` skips them).
    pub(super) holds: BTreeSet<usize>,
    /// `summary.detection` counters.
    pub(crate) deferred_kills: u64,
    pub(crate) routed_to_dead: u64,
    pub(crate) failed_at_detect: u64,
}

impl Driver {
    /// Whether a zero-lead provider kill of `id` is deferred to its detection.
    pub(super) fn defers_kill(&self, id: InstanceId) -> bool {
        self.p.detect_s > 0.0 && !self.is_pp_instance(id)
    }

    /// Kills `id`'s IL workers at a zero-lead kill: active replicas die in place (still
    /// routable), others leave at once. Returns the number of reports to step.
    pub(super) fn kill_il_workers_deferred(&mut self, id: InstanceId) -> Result<usize, String> {
        self.cancel_load(id)?;
        let i = &self.insts[&id];
        let pool = i.pool_id;
        let workers = i.workers().to_vec();
        let mut n = 0;
        let mut dead = Vec::new();
        for w in workers {
            if self.engine.worker_state(w).is_none() || self.engine.worker_dead(w) {
                continue;
            }
            self.engine.kill_worker_deferred(pool, w)?;
            n += 1;
            if self.engine.worker_dead(w) {
                self.obs.on_killed(w.0, self.now);
                dead.push(w);
            } else {
                self.replicas[self.worker_replica[&w].0].orphan();
            }
        }
        self.detect.pending.insert(
            id,
            Deferred {
                kill_t: self.now,
                pool,
                workers: dead,
                failures: Vec::new(),
            },
        );
        Ok(n)
    }

    /// §8.2 step 2b with `detect_s > 0`: ends `id` now and schedules its detection.
    pub(super) fn defer_kill(&mut self, id: InstanceId) -> Result<(), String> {
        let failures = self.end_instance_as(id, EndKind::ProviderKill, true)?;
        for f in &failures {
            if let Some(i) = self.buf.idx(&f.id.0) {
                self.detect.holds.insert(i);
            }
        }
        self.detect
            .pending
            .get_mut(&id)
            .expect("deferred kill recorded")
            .failures = failures;
        self.detect.deferred_kills += 1;
        let at = self.now + self.p.detect_s;
        self.ext_push(at, C_DETECT, id.0, Ext::Detect(id));
        self.tr(|| format!("defer_kill:{}", id.0));
        Ok(())
    }

    /// §8.2 step 1b: the detections due at `t`, by instance id.
    pub(super) fn detections_due(&mut self, t: Time) -> Vec<InstanceId> {
        let keys: Vec<_> = self
            .ext
            .keys()
            .take_while(|k| k.0 .0 <= t)
            .filter(|k| k.1 == C_DETECT)
            .copied()
            .collect();
        let mut ids: Vec<InstanceId> = keys
            .into_iter()
            .map(|k| match self.ext.remove(&k) {
                Some(Ext::Detect(id)) => id,
                _ => unreachable!("detect key"),
            })
            .collect();
        ids.sort();
        ids
    }

    /// The router notices `id`'s dead replicas: they leave their pool, what was routed to them
    /// fails, and the kill reaches the policy with every still-held failure.
    pub(super) fn detect(&mut self, id: InstanceId) -> Result<KillRec, String> {
        let d = self
            .detect
            .pending
            .remove(&id)
            .ok_or_else(|| format!("detection of {id} without a deferred kill"))?;
        let mut n = 0;
        let mut routed = 0;
        for &w in &d.workers {
            if self.engine.worker_dead(w) {
                routed += self.engine.finish_removal(d.pool, w)?;
                n += 1;
            }
        }
        let window = self.drain_kill_reports(n)?;
        for w in &d.workers {
            if let Some(r) = self.worker_replica.get(w) {
                self.replicas[r.0].orphan();
            }
        }
        if let Some(i) = self.insts.get_mut(&id) {
            i.workers.clear();
            i.joining.clear();
        }
        let failed_at_kill = d.failures.len();
        let mut failures = Vec::with_capacity(failed_at_kill + window.len());
        for f in d.failures {
            let Some(i) = self.buf.idx(&f.id.0) else { continue };
            self.detect.holds.remove(&i);
            // Timed out or dropped while held: final, not the policy's.
            if self.buf.reqs[i].status == Status::HeldFailed {
                failures.push(f);
            }
        }
        self.detect.routed_to_dead += routed;
        self.detect.failed_at_detect += window.len() as u64;
        let ev = self.insts[&id].cause_event_id;
        self.event(
            "detect",
            Some(id),
            ev,
            json!({
                "kill_s": d.kill_t,
                "detect_s": self.p.detect_s,
                "failed_at_kill": failed_at_kill,
                "routed_to_dead": routed,
                "failed_at_detect": window.len(),
            }),
        );
        self.tr(|| format!("detect:{}", id.0));
        failures.extend(window);
        Ok(KillRec {
            inst: id,
            failures,
            lead_zero: true,
        })
    }

    /// `summary.detection` (arch §8.9), only with `detect_s > 0`.
    pub(crate) fn detection_summary(&self) -> Option<serde_json::Value> {
        (self.p.detect_s > 0.0).then(|| {
            json!({
                "detect_s": self.p.detect_s,
                "deferred_kills": self.detect.deferred_kills,
                "routed_to_dead": self.detect.routed_to_dead,
                "failed_at_detect": self.detect.failed_at_detect,
            })
        })
    }

    /// Whether request `i` is a failure held for its detection.
    pub(super) fn detect_has_hold(&self, i: usize) -> bool {
        self.detect.holds.contains(&i)
    }
}
