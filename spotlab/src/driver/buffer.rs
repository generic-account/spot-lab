//! Request buffer (arch §8.3, §5.5): logical requests, pending (gated) submissions, failed
//! requests held for the policy, and the T_abandon / T_gap timeouts (arch §7.2).
//!
//! The buffer owns failed requests: a request the engine hands back sits here, `HeldFailed`,
//! until the policy resubmits or drops it, or it times out.

use std::collections::BTreeMap;
use rustc_hash::FxHashMap;

use inference_lab::request::Request;
use spotlab_core::{InstanceId, Release, RequestId, Time, UnitId};

use super::OrdF64;

/// Life of a logical request in the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// Waiting for submission (due time reached and gate open).
    Pending,
    /// Inside IL.
    InEngine,
    /// Handed back by IL; owned by the buffer until the policy decides.
    HeldFailed,
    Completed,
    TimedOut,
    Dropped,
    Rejected,
}

impl Status {
    pub fn is_final(self) -> bool {
        matches!(
            self,
            Status::Completed | Status::TimedOut | Status::Dropped | Status::Rejected
        )
    }
}

/// What will be submitted next.
#[derive(Debug)]
pub enum Payload {
    /// Not yet converted (hashes are materialized lazily, schemas §1.4).
    Release(Release),
    /// A request IL handed back (progress kept).
    Il(Request),
    /// Inside IL or final.
    None,
}

/// A recovery-relevant event in a request's life (requests.jsonl `recovery`).
#[derive(Clone, Debug)]
pub struct RecoveryMark {
    pub t: Time,
    pub kind: &'static str,
    pub instance: Option<InstanceId>,
}

/// A logical request (arch §8.1 `LogicalRequest`).
#[derive(Debug)]
pub struct LReq {
    pub id: RequestId,
    pub unit: UnitId,
    pub thread: Option<String>,
    pub model: Option<String>,
    pub streaming: bool,
    /// Release time (= recorded arrival for open-loop replay).
    pub release_t: Time,
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub counted: bool,
    pub status: Status,
    pub payload: Payload,
    pub attempts: u32,
    pub decode_fallback: bool,
    pub instance: Option<InstanceId>,
    /// Confirmed first-token time (from a completion or a failure report).
    pub first_token_t: Option<Time>,
    pub completion_t: Option<Time>,
    pub timed_out_t: Option<Time>,
    /// Time the request reached its final status.
    pub final_t: Option<Time>,
    /// Output tokens committed to the client (IL patch 11 `StepOutcome.committed`), all attempts.
    pub committed: u32,
    /// Commit time of the first and of the latest committed token.
    pub first_commit_t: Option<Time>,
    pub last_commit_t: Option<Time>,
    /// Largest gap between consecutive commits (across kills and resubmissions), s.
    pub max_gap: f64,
    /// Gaps longer than the stall threshold `g` ([`super::DriverParams::stall_g_s`]).
    pub stall_count: u32,
    /// Current T_gap deadline (key in [`Buffer::gap`]).
    pub gap_deadline: Option<Time>,
    /// Pending T_abandon deadline (key in [`Buffer::abandon`]); dropped when the request is
    /// final, so a resolved request schedules no wake-up.
    pub abandon_deadline: Option<Time>,
    /// `cancel_request` was deferred to a pass boundary; cleared by `StepOutcome.cancelled`.
    pub cancel_pending: bool,
    /// Delivered output tokens: completions plus `FailedRequest.request.num_output_tokens`.
    pub delivered: u32,
    pub cached_per_attempt: Vec<u32>,
    pub recovery: Vec<RecoveryMark>,
    pub due: Time,
    pub seq: u64,
    /// IL patch 8: begin → freeze of each migration that froze, s.
    pub migration_queue_s: Vec<f64>,
    /// IL patch 8: first commit after a migration's delivery (or its post-freeze abort) − last
    /// commit before its freeze, s.
    pub migration_pause_s: Vec<f64>,
    /// Last commit before a freeze whose pause is still open.
    pub pause_from: Option<Time>,
    /// Evicted (`Ctx::evict`) with no output committed yet.
    pub evicted_prefill: bool,
    /// Bytes of each delivered migration.
    pub migration_bytes: Vec<u64>,
    /// Run outputs v1 (requests.v3 timing split and serving location). Written by the driver,
    /// never read by the simulation (schemas §6.7.2 "Request timing fields").
    pub obs: ReqObs,
}

/// Observer-only per-request fields (requests.v3). Nothing in the simulation reads them.
///
/// Compact (48 bytes; one per logical request): times are stored as the f32 offsets from
/// release that requests.v3 writes (`(t − release) as f32`, so the written values are
/// unchanged), `None` as NaN / `u32::MAX`.
#[derive(Clone, Debug)]
pub struct ReqObs {
    /// First engine submission (absolute; `lost_s` needs it in f64).
    first_submit_t: f64,
    /// Latest − first submission.
    lost_s: f32,
    /// Start of the first prefill pass of any attempt (write-once), and of the current attempt
    /// (write-once per attempt, cleared at each submission).
    first_sched_s: f32,
    sched_s: f32,
    /// IL `RequestTiming` (completions only).
    prefill_done_s: f32,
    handoff_done_s: f32,
    /// Leader of the replica holding the current attempt.
    worker: u32,
    /// P/D: leader of the prefill replica of the latest attempt that reached prefill.
    prefill_worker: u32,
    decode_cached: u32,
    num_preemptions: u32,
}

impl Default for ReqObs {
    fn default() -> Self {
        ReqObs {
            first_submit_t: f64::NAN,
            lost_s: f32::NAN,
            first_sched_s: f32::NAN,
            sched_s: f32::NAN,
            prefill_done_s: f32::NAN,
            handoff_done_s: f32::NAN,
            worker: u32::MAX,
            prefill_worker: u32::MAX,
            decode_cached: u32::MAX,
            num_preemptions: u32::MAX,
        }
    }
}

fn of(x: f32) -> Option<f32> {
    (!x.is_nan()).then_some(x)
}

fn ou(x: u32) -> Option<u32> {
    (x != u32::MAX).then_some(x)
}

fn to_u(x: Option<u32>) -> u32 {
    x.map_or(u32::MAX, |v| v.min(u32::MAX - 1))
}

impl ReqObs {
    pub fn first_submit_t(&self) -> Option<Time> {
        (!self.first_submit_t.is_nan()).then_some(self.first_submit_t)
    }
    pub fn lost_s(&self) -> Option<f32> {
        of(self.lost_s)
    }
    pub fn first_sched_s(&self) -> Option<f32> {
        of(self.first_sched_s)
    }
    pub fn sched_s(&self) -> Option<f32> {
        of(self.sched_s)
    }
    pub fn prefill_done_s(&self) -> Option<f32> {
        of(self.prefill_done_s)
    }
    pub fn handoff_done_s(&self) -> Option<f32> {
        of(self.handoff_done_s)
    }
    pub fn worker(&self) -> Option<u32> {
        ou(self.worker)
    }
    pub fn prefill_worker(&self) -> Option<u32> {
        ou(self.prefill_worker)
    }
    pub fn decode_cached(&self) -> Option<u32> {
        ou(self.decode_cached)
    }
    pub fn num_preemptions(&self) -> Option<u32> {
        ou(self.num_preemptions)
    }
    pub fn set_worker(&mut self, w: Option<u32>) {
        self.worker = to_u(w);
    }
    /// An engine submission at `t`: a new attempt (no scheduling, no replica yet).
    pub fn on_submit(&mut self, t: Time) {
        if self.first_submit_t.is_nan() {
            self.first_submit_t = t;
        }
        self.lost_s = (t - self.first_submit_t) as f32;
        self.sched_s = f32::NAN;
        self.worker = u32::MAX;
    }
    /// A prefill pass of the current attempt started at `t` on `leader`; `true` if it is the
    /// attempt's first (an admission).
    pub fn on_sched(&mut self, t: Time, release: Time, leader: u32, pd: bool) -> bool {
        let rel = (t - release) as f32;
        if self.first_sched_s.is_nan() {
            self.first_sched_s = rel;
        }
        if pd {
            self.prefill_worker = leader;
        }
        if self.sched_s.is_nan() {
            self.sched_s = rel;
            true
        } else {
            false
        }
    }
    /// IL `RequestTiming` of the completion.
    pub fn on_completion(&mut self, release: Time, prefill_done: Time, handoff_done: Time,
                         decode_cached: Option<u32>, preemptions: u32) {
        self.prefill_done_s = (prefill_done - release) as f32;
        self.handoff_done_s = (handoff_done - release) as f32;
        self.decode_cached = to_u(decode_cached);
        self.num_preemptions = to_u(Some(preemptions));
    }
}

/// The buffer.
#[derive(Default)]
pub struct Buffer {
    pub reqs: Vec<LReq>,
    /// Id -> slot in `reqs`. Lookups only, never iterated, so hash order cannot reach outputs.
    pub index: FxHashMap<RequestId, usize>,
    /// Pending submissions by `(due, seq)`.
    pub pending: BTreeMap<(OrdF64, u64), usize>,
    /// T_abandon checks by `(deadline, idx)`.
    pub abandon: BTreeMap<(OrdF64, usize), ()>,
    /// T_gap checks by `(last commit + T_gap, idx)`; one entry per request at most.
    pub gap: BTreeMap<(OrdF64, usize), ()>,
    /// Requests by unit (closed loop: a session's turns), in release order.
    pub by_unit: BTreeMap<UnitId, Vec<usize>>,
    seq: u64,
}

impl Buffer {
    pub fn get(&self, id: &RequestId) -> Option<&LReq> {
        self.index.get(id).map(|&i| &self.reqs[i])
    }

    pub fn idx(&self, id: &str) -> Option<usize> {
        // `RequestId: Borrow<str>`: no allocation per lookup.
        self.index.get(id).copied()
    }

    /// Adds a new release as `Pending` at `due`.
    pub fn add_release(&mut self, r: Release, due: Time, t_abandon: f64) -> Result<usize, String> {
        if self.index.contains_key(&r.id) {
            return Err(format!("duplicate request id {}", r.id));
        }
        let i = self.reqs.len();
        self.seq += 1;
        let mut lr = LReq {
            id: r.id.clone(),
            unit: r.unit.clone(),
            thread: r.thread.clone(),
            model: r.model.clone(),
            streaming: r.streaming,
            release_t: r.t,
            input_tokens: r.input_tokens,
            output_tokens: r.output_tokens,
            counted: r.counted,
            status: Status::Pending,
            payload: Payload::Release(r),
            attempts: 0,
            decode_fallback: false,
            instance: None,
            first_token_t: None,
            completion_t: None,
            timed_out_t: None,
            final_t: None,
            committed: 0,
            first_commit_t: None,
            last_commit_t: None,
            max_gap: 0.0,
            stall_count: 0,
            gap_deadline: None,
            abandon_deadline: None,
            cancel_pending: false,
            delivered: 0,
            cached_per_attempt: Vec::new(),
            recovery: Vec::new(),
            due,
            seq: self.seq,
            migration_queue_s: Vec::new(),
            migration_pause_s: Vec::new(),
            pause_from: None,
            evicted_prefill: false,
            migration_bytes: Vec::new(),
            obs: ReqObs::default(),
        };
        self.index.insert(lr.id.clone(), i);
        self.by_unit.entry(lr.unit.clone()).or_default().push(i);
        self.pending.insert((OrdF64(due), self.seq), i);
        if t_abandon.is_finite() {
            let dl = lr.release_t + t_abandon;
            self.abandon.insert((OrdF64(dl), i), ());
            lr.abandon_deadline = Some(dl);
        }
        self.reqs.push(lr);
        Ok(i)
    }

    /// Queues a held request for submission at `due`.
    pub fn schedule(&mut self, i: usize, due: Time) {
        self.seq += 1;
        let r = &mut self.reqs[i];
        r.status = Status::Pending;
        r.due = due;
        r.seq = self.seq;
        self.pending.insert((OrdF64(due), self.seq), i);
    }

    /// Removes a pending entry (timeouts, drops).
    pub fn unschedule(&mut self, i: usize) {
        let r = &self.reqs[i];
        self.pending.remove(&(OrdF64(r.due), r.seq));
    }

    pub fn next_due(&self) -> Option<Time> {
        self.pending.keys().next().map(|k| k.0 .0)
    }

    /// Earliest T_abandon or T_gap deadline.
    pub fn next_timeout(&self) -> Option<Time> {
        let a = self.abandon.keys().next().map(|k| k.0 .0);
        let g = self.gap.keys().next().map(|k| k.0 .0);
        match (a, g) {
            (Some(a), Some(g)) => Some(spotlab_core::min_time(a, g)),
            (x, None) | (None, x) => x,
        }
    }

    /// Whether the request has its first token at or before `t` (a committed token, or a
    /// completion / failure report).
    pub fn has_first_token(&self, i: usize, t: Time) -> bool {
        let r = &self.reqs[i];
        r.first_token_t.is_some_and(|f| f <= t) || r.first_commit_t.is_some_and(|f| f <= t)
    }

    /// Records a commit of `tokens` at `t` (IL patch 11): gap statistics against the previous
    /// commit (stall threshold `g`), and the T_gap deadline moved to `t + t_gap`.
    pub fn commit(&mut self, i: usize, tokens: u32, t: Time, g: f64, t_gap: f64) {
        let r = &mut self.reqs[i];
        match r.last_commit_t {
            Some(last) => {
                let gap = t - last;
                r.max_gap = r.max_gap.max(gap);
                if gap > g {
                    r.stall_count += 1;
                }
            }
            None => r.first_commit_t = Some(t),
        }
        r.last_commit_t = Some(t);
        r.committed += tokens;
        if let Some(from) = r.pause_from.take() {
            r.migration_pause_s.push(t - from);
        }
        if t_gap.is_finite() {
            self.set_gap_deadline(i, Some(t + t_gap));
        }
    }

    /// Drops request `i`'s T_abandon check (it is final: the check would be a no-op, and a far
    /// deadline would otherwise keep the clock running after the work has drained).
    pub fn clear_abandon(&mut self, i: usize) {
        if let Some(dl) = self.reqs[i].abandon_deadline.take() {
            self.abandon.remove(&(OrdF64(dl), i));
        }
    }

    /// Moves (or with `None` clears) request `i`'s T_gap deadline.
    pub fn set_gap_deadline(&mut self, i: usize, dl: Option<Time>) {
        if let Some(old) = self.reqs[i].gap_deadline.take() {
            self.gap.remove(&(OrdF64(old), i));
        }
        if let Some(d) = dl {
            self.gap.insert((OrdF64(d), i), ());
            self.reqs[i].gap_deadline = Some(d);
        }
    }
}
