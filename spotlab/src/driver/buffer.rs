//! Request buffer (arch §8.3, §5.5): logical requests, pending (gated) submissions, failed
//! requests held for the policy, and the T_abandon timeout.
//!
//! The buffer owns failed requests: a request the engine hands back sits here, `HeldFailed`,
//! until the policy resubmits or drops it, or it times out.

use std::collections::BTreeMap;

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
    pub instance: Option<InstanceId>,
    /// Confirmed first-token time (from a completion or a failure report).
    pub first_token_t: Option<Time>,
    /// Pass-end time of the pass that produces the first token, from `IterationInfo` (rolled
    /// back by a failure report). Used only for the T_abandon check, never for delivered tokens.
    pub tentative_first: Option<Time>,
    pub completion_t: Option<Time>,
    pub timed_out_t: Option<Time>,
    /// Delivered output tokens: completions plus `FailedRequest.request.num_output_tokens`.
    pub delivered: u32,
    pub cached_per_attempt: Vec<u32>,
    pub recovery: Vec<RecoveryMark>,
    pub due: Time,
    pub seq: u64,
}

/// The buffer.
#[derive(Default)]
pub struct Buffer {
    pub reqs: Vec<LReq>,
    pub index: BTreeMap<RequestId, usize>,
    /// Pending submissions by `(due, seq)`.
    pub pending: BTreeMap<(OrdF64, u64), usize>,
    /// T_abandon checks by `(deadline, idx)`.
    pub abandon: BTreeMap<(OrdF64, usize), ()>,
    seq: u64,
}

impl Buffer {
    pub fn get(&self, id: &RequestId) -> Option<&LReq> {
        self.index.get(id).map(|&i| &self.reqs[i])
    }

    pub fn idx(&self, id: &str) -> Option<usize> {
        // RequestId is a newtype over String; avoid an allocation per lookup where possible.
        self.index.get(&RequestId(id.to_owned())).copied()
    }

    /// Adds a new release as `Pending` at `due`.
    pub fn add_release(&mut self, r: Release, due: Time, t_abandon: f64) -> Result<usize, String> {
        if self.index.contains_key(&r.id) {
            return Err(format!("duplicate request id {}", r.id));
        }
        let i = self.reqs.len();
        self.seq += 1;
        let lr = LReq {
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
            instance: None,
            first_token_t: None,
            tentative_first: None,
            completion_t: None,
            timed_out_t: None,
            delivered: 0,
            cached_per_attempt: Vec::new(),
            recovery: Vec::new(),
            due,
            seq: self.seq,
        };
        self.index.insert(lr.id.clone(), i);
        self.pending.insert((OrdF64(due), self.seq), i);
        if t_abandon.is_finite() {
            self.abandon.insert((OrdF64(lr.release_t + t_abandon), i), ());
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

    pub fn next_abandon(&self) -> Option<Time> {
        self.abandon.keys().next().map(|k| k.0 .0)
    }

    /// Whether the request has its first token at or before `t`.
    pub fn has_first_token(&self, i: usize, t: Time) -> bool {
        let r = &self.reqs[i];
        r.first_token_t.is_some_and(|f| f <= t) || r.tentative_first.is_some_and(|f| f <= t)
    }
}
