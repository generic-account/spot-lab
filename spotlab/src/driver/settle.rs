//! The driver side of the loss pipeline (spec §1 item 6, §3.1-§3.2): physical settlements and
//! retirements open a loss on each execution they end; [`Driver::rt_settle_losses`] groups the
//! open losses into causes for [`LossPipeline`] (one cause per same-time victim set, packed
//! width-1 instances included); [`Driver::rt_detect_due`] finishes the causes due now (dead
//! deferred workers leave the router, what was routed to them fails); the policy hears them
//! through `callbacks.rs`.

use std::collections::{BTreeMap, BTreeSet};

use inference_lab::simulation::WorkerId;
use serde_json::json;
use spotlab_core::{
    ExecutionKey, InstanceId, LifecycleState, LossCause, LostRequest, PhysicalLoss, PhysicalLossKind, RetirementKind, ReplicaId, ReplicaLost, ReplicaState,
    Role, SlotOccupancy, Time,
};

use super::buffer::{RecoveryMark, Status};
use super::loss::{
    detect_delay, AffectedExecution, CauseId, DetectedLoss, HiddenInstSnapshot, HiddenReplicaSnapshot, HiddenSeat, LostAttempt,
    PendingDetection,
};
use super::instances::MemberKey;
use super::Driver;

/// An execution ended while its physical phases (kill reports) are still being collected.
pub(crate) struct OpenLoss {
    pub successor: ExecutionKey,
    pub role: Role,
    pub worker: Option<WorkerId>,
    pub members: Vec<Option<InstanceId>>,
    pub retirement: Option<RetirementKind>,
    pub victims: BTreeSet<InstanceId>,
    /// Kill-time failures in the order the engine reported them.
    pub kill_failures: Vec<LostAttempt>,
    pub was_serving: bool,
    /// Killed in place (`Engine::kill_worker_deferred`), still routable until detection.
    pub dead: Option<WorkerId>,
    /// The controller's pre-loss view of the replica (masked while the cause is hidden).
    pub prev_state: ReplicaState,
    pub prev_slots: Vec<SlotOccupancy>,
}

/// A physical end in the current settlement.
pub(crate) struct Victim {
    pub loss: PhysicalLoss,
    /// Killed by its provider with no notice lead.
    pub lead_zero: bool,
    /// Its workers die in place until detection (`lead_zero` and the role's `detect_s > 0`).
    pub deferred: bool,
    pub prev_state: LifecycleState,
    pub prev_noticed: Option<(Time, Time)>,
    pub prev_standby: bool,
    pub prev_draining_since: Option<Time>,
    /// Stopped replicas with a member slot reserved on this instance (no execution of theirs
    /// dies with it): their loss still names them as the repair target.
    pub seated: Vec<ReplicaId>,
    /// Seats of current executions reserved on this instance but not installed there (a staged
    /// replacement, a stopped replica's reservation): the end vacates them; a hidden cause
    /// masks them until its detection.
    pub vacated: Vec<MemberKey>,
}

/// Settlement and detection state around [`LossPipeline`] (driver side).
#[derive(Default)]
pub(crate) struct Settlement {
    pub open: BTreeMap<ExecutionKey, OpenLoss>,
    pub victims: BTreeMap<InstanceId, Victim>,
    /// Whether each provider-killed instance had zero lead (`on_kill`'s flag at detection).
    pub lead_zero: BTreeMap<InstanceId, bool>,
    /// Members of each failed execution still pending detection (mixed-lead adoption).
    pub failed_members: BTreeMap<ExecutionKey, Vec<InstanceId>>,
    /// While dead workers leave the router at a detection: those workers and the failures
    /// routed to them.
    pub detecting: Option<(BTreeSet<WorkerId>, Vec<LostAttempt>)>,
    /// Detected causes waiting for dispatch (Phase 5a).
    pub detected: Vec<(DetectedLoss, Vec<ReplicaLost>)>,
    /// Request-only failures of replica-keyed roles (dispatched as `on_pp_failure`).
    pub request_failures: Vec<(Role, Option<ExecutionKey>, LostAttempt)>,
    /// Each failed execution's "invalidated" event row and head (slot-0) member, until its
    /// detection fills the row's `ReplicaLost`.
    pub invalidated_rows: BTreeMap<ExecutionKey, (usize, Option<InstanceId>)>,
    /// Stopped replicas seated on the victims of a cause with no failed execution.
    pub seated: BTreeMap<CauseId, Vec<ReplicaId>>,
}

impl Driver {
    pub(super) fn role_detect_s(&self, role: Role) -> f64 {
        self.role_spec(role).map_or(0.0, |s| s.detect_s)
    }

    /// Whether a zero-lead provider kill of `id` waits for its detection.
    pub(super) fn defers_kill(&self, id: InstanceId) -> bool {
        self.zero_lead(id) && self.role_detect_s(self.insts[&id].role) > 0.0
    }

    /// Records `id` as a victim of the current settlement, before its end changes its state.
    pub(super) fn rt_note_victim(&mut self, id: InstanceId, kind: PhysicalLossKind, deferred: bool) {
        let i = &self.insts[&id];
        let lead_zero = kind == PhysicalLossKind::ProviderKill && self.zero_lead(id);
        let event = (kind == PhysicalLossKind::ProviderKill).then_some(i.cause_event_id).flatten();
        let victim = Victim {
            loss: PhysicalLoss { instance: id, event, kind },
            lead_zero,
            deferred,
            prev_state: i.state,
            // A zero-lead kill's own notice (deadline = notice time) was never visible.
            prev_noticed: if lead_zero { None } else { i.noticed },
            prev_standby: i.standby,
            prev_draining_since: i.draining_since,
            // Every non-Serving current replica with a seat on the victim, whatever the
            // seat's state (reserved, attached, loading, loaded or installed).
            seated: {
                let installed = self.rt.member_to_execs.get(&id);
                self.rt
                    .replicas
                    .iter()
                    .filter(|r| r.state != ReplicaState::Serving)
                    .filter(|r| {
                        r.slots.iter().any(|s| s.occupant == Some(id))
                            || (r.state == ReplicaState::Orphaned && r.members.iter().any(|m| m.instance == id))
                            || installed.is_some_and(|e| e.contains(&r.key()))
                            || self.rt.reserved(id).iter().any(|m| m.execution == r.key())
                    })
                    .map(|r| r.key().replica)
                    .collect()
            },
            vacated: {
                let installed = self.rt.member_to_execs.get(&id);
                self.rt
                    .reserved(id)
                    .iter()
                    .filter(|m| self.rt_current(m.execution) && !installed.is_some_and(|e| e.contains(&m.execution)))
                    .copied()
                    .collect()
            },
        };
        if kind == PhysicalLossKind::ProviderKill {
            self.settle.lead_zero.insert(id, lead_zero);
        }
        self.settle.victims.insert(id, victim);
    }

    /// Opens the loss of execution `failed` (its kill reports are collected under it).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn loss_open(
        &mut self,
        failed: ExecutionKey,
        successor: ExecutionKey,
        role: Role,
        worker: Option<WorkerId>,
        members: Vec<Option<InstanceId>>,
        retirement: Option<RetirementKind>,
        was_serving: bool,
        prev_state: ReplicaState,
        prev_slots: Vec<SlotOccupancy>,
    ) {
        self.settle.open.insert(
            failed,
            OpenLoss {
                successor,
                role,
                worker,
                members,
                retirement,
                victims: BTreeSet::new(),
                kill_failures: Vec::new(),
                was_serving,
                dead: None,
                prev_state,
                prev_slots,
            },
        );
    }

    /// Whether request `i`'s current attempt is held by an undetected cause.
    pub(super) fn loss_has_hold(&self, i: usize) -> bool {
        self.loss.holds_by_req.contains_key(&(i, self.buf.reqs[i].attempts))
    }

    /// Whether failure `(i, attempt)` is still the request's live attempt.
    pub(super) fn loss_accept_failure(&self, i: usize, attempt: u32) -> bool {
        let r = &self.buf.reqs[i];
        r.status == Status::InEngine && r.attempts == attempt && !self.loss.holds_by_req.contains_key(&(i, attempt))
    }

    /// Files a failed attempt: under its execution's open loss (a kill), under the detection
    /// being finished (routed to a dead worker), or as a request-only failure. Returns it back
    /// in the last case.
    pub(super) fn loss_file_failure(&mut self, lost: LostAttempt) -> Option<LostAttempt> {
        let key = lost.worker.and_then(|w| self.rt.worker_to_exec.get(&w)).map(|a| a.key);
        if let Some(open) = key.and_then(|k| self.settle.open.get_mut(&k)) {
            open.kill_failures.push(lost);
            return None;
        }
        let mark = |d: &mut Driver, l: &LostAttempt| {
            let r = &mut d.buf.reqs[l.req_idx];
            let instance = r.instance;
            r.recovery.push(RecoveryMark { t: l.failed_at, kind: "failed", instance });
        };
        if let Some((workers, routed)) = self.settle.detecting.as_mut() {
            if lost.worker.is_some_and(|w| workers.contains(&w)) {
                routed.push(lost.clone());
                mark(self, &lost);
                return None;
            }
        }
        mark(self, &lost);
        Some(lost)
    }

    /// Settles every open loss and physical victim of this settlement: the runtime releases the
    /// failed executions, and the losses become causes in the pipeline (immediate, or hidden
    /// until `detect_s` later when every victim of the cause was a deferred zero-lead kill).
    pub(super) fn rt_settle_losses(&mut self) {
        let open = std::mem::take(&mut self.settle.open);
        let victims = std::mem::take(&mut self.settle.victims);
        if open.is_empty() && victims.is_empty() {
            self.rt_txn_check_abort();
            return;
        }
        // Group victims and losses: losses sharing a victim form one cause; each retirement is
        // its own cause; a victim without a loss (an idle or standby instance) is its own.
        let mut groups: Vec<(BTreeSet<InstanceId>, Vec<ExecutionKey>)> = Vec::new();
        for (&key, l) in &open {
            if l.victims.is_empty() {
                groups.push((BTreeSet::new(), vec![key]));
                continue;
            }
            let hits: Vec<usize> = (0..groups.len()).filter(|&g| !groups[g].0.is_disjoint(&l.victims)).collect();
            let mut g = (l.victims.clone(), vec![key]);
            for &h in hits.iter().rev() {
                let (v, k) = groups.remove(h);
                g.0.extend(v);
                g.1.extend(k);
            }
            groups.push(g);
        }
        for &id in victims.keys() {
            if !groups.iter().any(|g| g.0.contains(&id)) {
                groups.push((BTreeSet::from([id]), Vec::new()));
            }
        }
        groups.sort_by_key(|g| (g.0.first().copied(), g.1.first().copied()));
        let mut open = open;
        for (vids, keys) in groups {
            let mut losses: Vec<(ExecutionKey, OpenLoss)> =
                keys.into_iter().map(|k| (k, open.remove(&k).unwrap())).collect();
            losses.sort_by_key(|(k, _)| k.replica);
            let role = losses.first().map_or_else(|| self.insts[vids.first().unwrap()].role, |(_, l)| l.role);
            let vs: Vec<&Victim> = vids.iter().filter_map(|id| victims.get(id)).collect();
            let retirement = losses.iter().find_map(|(_, l)| l.retirement);
            if vs.is_empty() && retirement.is_none() {
                // A graceful drain: no cause.
                for (key, l) in losses {
                    self.rt_release_failed(key, &l);
                    let members = l.members.iter().flatten().copied().collect();
                    self.rt_event(key, "drained", l.worker, members);
                }
                continue;
            }
            let delay = if vs.is_empty() {
                0.0
            } else {
                detect_delay(self.role_detect_s(role), vs.iter().map(|v| v.deferred))
            };
            let cause = self.loss.new_cause();
            // Stopped replicas seated on a victim (other than the executions this cause ends):
            // each is told of the loss as its repair target, whether or not the cause also ends
            // a serving execution (a packed neighbour that drained before its instance's kill).
            // A serving replica whose staged seat it vacated is one too if it has stopped by the
            // detection (the dispatch keeps only orphaned replicas).
            let mut seated: Vec<ReplicaId> = vs
                .iter()
                .flat_map(|v| v.seated.iter().copied().chain(v.vacated.iter().map(|m| m.execution.replica)))
                .filter(|r| !losses.iter().any(|(k, _)| k.replica == *r))
                .collect();
            seated.sort();
            seated.dedup();
            if !seated.is_empty() {
                self.settle.seated.insert(cause, seated);
            }
            let now = self.now;
            let detect_at = now + delay;
            let hidden = detect_at > now;
            let victim_ids: Vec<InstanceId> = vs.iter().map(|v| v.loss.instance).collect();
            let mut affected = Vec::new();
            for (key, l) in losses {
                let epoch = self.rt.role_epochs[&l.role];
                self.rt_release_failed(key, &l);
                let members: Vec<InstanceId> = l.members.iter().flatten().copied().collect();
                if hidden {
                    self.loss.mask_replica(HiddenReplicaSnapshot {
                        cause,
                        key,
                        prev_state: l.prev_state,
                        prev_worker: l.worker,
                        prev_slots: l.prev_slots.clone(),
                        prev_draining_since: None,
                        prev_role_epoch: epoch,
                        detect_at,
                    });
                    if l.was_serving {
                        self.loss.mask_epoch(l.role, cause, epoch);
                    }
                }
                if l.was_serving {
                    self.rt.role_epochs.get_mut(&l.role).unwrap().0 += 1;
                }
                let instance = victim_ids.first().copied();
                for f in &l.kill_failures {
                    let r = &mut self.buf.reqs[f.req_idx];
                    let at = instance.or(r.instance);
                    r.recovery.push(RecoveryMark { t: now, kind: "failed", instance: at });
                }
                self.settle.failed_members.insert(key, members.clone());
                let row = self.rt_event(key, "invalidated", l.worker, members);
                self.settle.invalidated_rows.insert(key, (row, l.members.first().copied().flatten()));
                affected.push(AffectedExecution {
                    failed_key: key,
                    successor_key: l.successor,
                    dead_worker: l.dead,
                    kill_failures: l.kill_failures,
                });
            }
            if !hidden {
                // Mixed lead at different times (spec §3.1): an immediate cause adopts an
                // execution an earlier, still-hidden cause already ended on one of its victims.
                let earlier: Vec<ExecutionKey> = self
                    .settle
                    .failed_members
                    .iter()
                    .filter(|(k, m)| {
                        !affected.iter().any(|a: &AffectedExecution| a.failed_key == **k)
                            && m.iter().any(|id| victim_ids.contains(id))
                    })
                    .map(|(k, _)| *k)
                    .collect();
                for k in earlier {
                    if let Some(a) = self.loss.adopt_execution(k, cause) {
                        affected.push(a);
                    }
                }
            }
            for v in &vs {
                if v.deferred && !hidden {
                    // A deferred kill in an immediate (mixed-lead) cause: its slot frees now.
                    self.free_victim_slot(v.loss.instance);
                }
                if hidden {
                    for m in &v.vacated {
                        self.loss.mask_seat(HiddenSeat {
                            cause,
                            key: m.execution,
                            slot: m.slot,
                            instance: v.loss.instance,
                            detect_at,
                        });
                    }
                    self.loss.mask_instance(HiddenInstSnapshot {
                        cause,
                        id: v.loss.instance,
                        prev_state: v.prev_state,
                        prev_noticed: v.prev_noticed,
                        prev_standby: v.prev_standby,
                        prev_draining_since: v.prev_draining_since,
                        detect_at,
                    });
                }
            }
            if hidden {
                self.tr(|| format!("defer_kill:{}", victim_ids.iter().map(|i| i.0.to_string()).collect::<Vec<_>>().join(",")));
            }
            self.loss.enqueue(PendingDetection {
                cause,
                role,
                detect_at,
                occurred_at: now,
                victims: vs.iter().map(|v| v.loss.clone()).collect(),
                retirement: if vs.is_empty() { retirement } else { None },
                affected,
                lead_zero: !vs.is_empty() && vs.iter().all(|v| v.lead_zero),
            });
        }
        self.rt_txn_check_abort();
    }

    /// Frees an ended instance's CRN slot (deferred kills hold it until their cause is visible).
    fn free_victim_slot(&mut self, id: InstanceId) {
        let i = &self.insts[&id];
        let (pool, ns, slot) = (i.pool().clone(), i.key_ns(), i.phys.slot.slot);
        self.slots.free(&pool, ns, slot);
    }

    /// The runtime half of settling one failed execution: release its installations and
    /// re-reserve survivors for the successor.
    fn rt_release_failed(&mut self, key: ExecutionKey, l: &OpenLoss) {
        self.rt_settle_loss(key, l.successor, l.was_serving);
    }

    /// The earliest pending detection, or now while detected causes or request failures wait
    /// for dispatch.
    pub(super) fn loss_next_due(&self) -> Option<Time> {
        if !self.settle.detected.is_empty() || !self.settle.request_failures.is_empty() {
            return Some(self.now);
        }
        self.loss.next_detect_at()
    }

    pub(super) fn loss_detection_due(&self, t: Time) -> bool {
        self.loss.next_detect_at().is_some_and(|d| d <= t)
            || !self.settle.detected.is_empty()
            || !self.settle.request_failures.is_empty()
    }

    /// The latest pending detection (arch §8.9): the run reaches it; `max_tail` still caps.
    pub(super) fn loss_last_due(&self) -> Time {
        self.loss.last_detect_at().unwrap_or(f64::NEG_INFINITY)
    }

    /// Phases 1 / 5a: finishes every cause due at `t` (those of `role_filter`, if given). Dead
    /// deferred workers leave the router now; what was routed to them fails into the cause.
    pub(super) fn rt_detect_due(&mut self, t: Time) -> Result<(), String> {
        loop {
            let next = self.loss.pending.iter().find(|((at, _), _)| at.0 <= t);
            let Some((&k, _)) = next else { break };
            let det = self.loss.pending.remove(&k).unwrap();
            self.rt_finish_detection(det)?;
        }
        Ok(())
    }

    fn rt_finish_detection(&mut self, det: PendingDetection) -> Result<(), String> {
        let pool = self.role_spec(det.role).unwrap().il_pool;
        let dead: Vec<WorkerId> =
            det.affected.iter().filter_map(|a| a.dead_worker).filter(|&w| self.engine.worker_dead(w)).collect();
        self.settle.detecting = Some((dead.iter().copied().collect(), Vec::new()));
        let mut routed = 0;
        for &w in &dead {
            routed += self.engine.finish_removal(pool, w)?;
        }
        let infos = self.drain_kill_reports(dead.len());
        let (_, window) = self.settle.detecting.take().unwrap();
        let infos = infos?;
        if !infos.is_empty() {
            return Err("request failure outside the detection window during worker removal".into());
        }
        let hidden = det.hidden();
        let cause = det.cause;
        let (kill_t, detect_s) = (det.occurred_at, det.detect_at - det.occurred_at);
        let victims: Vec<InstanceId> = det.victims.iter().map(|v| v.instance).collect();
        for a in &det.affected {
            self.settle.failed_members.remove(&a.failed_key);
        }
        let buf = &self.buf;
        let detected = self.loss.finish_detection(det, window, routed, |i, att| {
            buf.reqs[i].status == Status::HeldFailed && buf.reqs[i].attempts == att
        });
        if hidden {
            for &id in &victims {
                // Spec §3.3 / §7 choice 3: a deferred kill's CRN slot frees at `t_d`.
                self.free_victim_slot(id);
                let ev = self.insts[&id].cause_event_id;
                let at_detect: usize = detected.executions.iter().map(|e| e.failures.len() - e.at_kill).sum();
                self.event(
                    "detect",
                    Some(id),
                    ev,
                    json!({
                        "kill_s": kill_t,
                        "detect_s": detect_s,
                        "failed_at_kill": detected.failed_at_kill(),
                        "routed_to_dead": routed,
                        "failed_at_detect": at_detect + detected.unattributed.len(),
                    }),
                );
                self.tr(|| format!("detect:{}", id.0));
            }
        }
        let lost = self.rt_replica_lost(&detected);
        self.settle.detected.push((detected, lost));
        // Re-arms (or aborts) a re-shard held on this cause (spec §3.1 Phase 1).
        self.rt_on_cause_detected(cause)
    }

    /// The `ReplicaLost` of each affected execution of a detected cause (one with
    /// `failed_execution: None` for a standby-only loss); each also fills its execution's
    /// "invalidated" row (outputs.v3 `replica_events.failure`).
    fn rt_replica_lost(&mut self, d: &DetectedLoss) -> Vec<ReplicaLost> {
        let lost_requests = |d: &Driver, fs: &[LostAttempt]| -> Vec<LostRequest> {
            fs.iter()
                .map(|f| LostRequest {
                    req_idx: f.req_idx,
                    id: f.id.clone(),
                    attempt: f.attempt,
                    instance: d.buf.reqs[f.req_idx].instance,
                    reason: f.reason,
                    failed_at: f.failed_at,
                })
                .collect()
        };
        let cause_of = |head_lost: bool| match (d.victims.is_empty(), d.retirement) {
            (false, _) => Some(LossCause::PhysicalLoss { victims: d.victims.clone(), head_lost }),
            (true, Some(kind)) => Some(LossCause::Retirement(kind)),
            (true, None) => None,
        };
        let mut out = Vec::new();
        // A lost seat of a stopped replica: one report per such replica (ReplicaId order) with
        // it as the repair target, after the failed executions' reports.
        let seated: Vec<ExecutionKey> = match self.settle.seated.remove(&d.cause) {
            Some(ids) => ids
                .into_iter()
                .map(|r| self.rt.replicas[r.0].key())
                .filter(|&k| self.rt.replicas[k.replica.0].state == ReplicaState::Orphaned)
                .collect(),
            None => Vec::new(),
        };
        if d.executions.is_empty() {
            let Some(cause) = cause_of(false) else { return out };
            // Else a standby loss.
            let targets: Vec<Option<ExecutionKey>> = seated.into_iter().map(Some).collect();
            let targets = if targets.is_empty() { vec![None] } else { targets };
            for (n, repair) in targets.into_iter().enumerate() {
                out.push(ReplicaLost {
                    role: d.role,
                    failed_execution: None,
                    expected_repair: repair,
                    cause: cause.clone(),
                    failures: if n == 0 { lost_requests(self, &d.unattributed) } else { Vec::new() },
                    lead_zero: d.lead_zero,
                    occurred_at: d.occurred_at,
                    detect_at: d.detect_at,
                });
            }
            return out;
        }
        for (n, e) in d.executions.iter().enumerate() {
            let row = self.settle.invalidated_rows.remove(&e.failed_key);
            let head_lost = row.and_then(|r| r.1).is_some_and(|h| d.victims.iter().any(|v| v.instance == h));
            let Some(cause) = cause_of(head_lost) else { continue };
            let repair = Some(e.successor_key).filter(|&k| {
                self.rt_current(k) && self.rt.replicas[k.replica.0].state == ReplicaState::Orphaned
            });
            let mut failures = lost_requests(self, &e.failures);
            if n == 0 {
                failures.extend(lost_requests(self, &d.unattributed));
            }
            let lost = ReplicaLost {
                role: d.role,
                failed_execution: Some(e.failed_key),
                expected_repair: repair,
                cause,
                failures,
                lead_zero: d.lead_zero,
                occurred_at: d.occurred_at,
                detect_at: d.detect_at,
            };
            if let Some((row, _)) = row {
                self.rt.events[row].failure = Some(lost.clone());
            }
            out.push(lost);
        }
        if let Some(cause) = cause_of(false) {
            for key in seated {
                out.push(ReplicaLost {
                    role: d.role,
                    failed_execution: None,
                    expected_repair: Some(key),
                    cause: cause.clone(),
                    failures: Vec::new(),
                    lead_zero: d.lead_zero,
                    occurred_at: d.occurred_at,
                    detect_at: d.detect_at,
                });
            }
        }
        out
    }

    /// Phase 5a: pending action outcomes, then every cause due now, reach the policy.
    pub(super) fn loss_dispatch(&mut self) -> Result<(), String> {
        self.dispatch_actions()?;
        self.rt_detect_due(self.now)?;
        self.dispatch_detected()
    }
}
