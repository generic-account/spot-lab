//! Recorders and run artifacts (schemas §6): `summary.json`, `instances.jsonl`,
//! `instance_events.jsonl`, optional `requests.jsonl.zst`; `manifest.json` and `timing.json`
//! are written by the caller (`spotlab-run`).
//!
//! Delivered tokens come from completions plus `FailedRequest.request.num_output_tokens`, never
//! from `IterationInfo` (arch §8.1).

use std::collections::BTreeMap;
use std::io::Write;
use std::ops::Range;
use std::path::Path;

use serde_json::{json, Value};
use sha2::Digest;
use spotlab_core::workload::sources::{SessionRecord, SessionStatus};
use spotlab_core::{Bill, InstanceId, LaunchPurpose, LifecycleState, Market, PathClass, PoolKey, Role, Time};

use super::buffer::{LReq, Status};
use super::config::SloConfig;
use super::instances::{EndKind, Inst};
use super::{Driver, InstanceEvent};

/// Log2-spaced histogram, 8 sub-buckets per octave over [1e-4 s, 1e4 s), plus under/overflow
/// (schemas §6.3). Bucket i covers [1e-4·2^(i/8), 1e-4·2^((i+1)/8)); the last bucket is cut at
/// 1e4. Mergeable across runs by adding counts.
#[derive(Clone, Debug, PartialEq)]
pub struct LogHist {
    pub counts: Vec<u64>,
    pub under: u64,
    pub over: u64,
}

pub const HIST_LO: f64 = 1e-4;
pub const HIST_HI: f64 = 1e4;
pub const HIST_SUB: f64 = 8.0;

impl Default for LogHist {
    fn default() -> Self {
        LogHist {
            counts: vec![0; Self::n_buckets()],
            under: 0,
            over: 0,
        }
    }
}

impl LogHist {
    /// ceil(8 · log2(1e8)) = 213.
    pub fn n_buckets() -> usize {
        (HIST_SUB * (HIST_HI / HIST_LO).log2()).ceil() as usize
    }

    pub fn add(&mut self, x: f64) {
        if !x.is_finite() || x >= HIST_HI {
            self.over += 1;
        } else if x < HIST_LO {
            self.under += 1;
        } else {
            let i = (HIST_SUB * (x / HIST_LO).log2()).floor() as usize;
            let n = self.counts.len();
            self.counts[i.min(n - 1)] += 1;
        }
    }

    pub fn to_json(&self) -> Value {
        json!({ "counts": self.counts, "under": self.under, "over": self.over })
    }
}

/// Per-request derived metrics (arch §7.2), from committed-token times (IL patch 11).
pub(crate) struct Metrics {
    pub ttft: Option<f64>,
    pub tpot: Option<f64>,
    pub e2e: Option<f64>,
    /// Largest gap between consecutive committed tokens (`None` before the first token).
    pub max_gap: Option<f64>,
}

pub(crate) fn metrics(r: &LReq) -> Metrics {
    let first = r.first_commit_t.or(r.first_token_t);
    let ttft = first.map(|f| f - r.release_t);
    let e2e = r.completion_t.map(|c| c - r.release_t);
    // Mean time per output token after the first: (last commit − first commit) / (n − 1).
    let tpot = match (r.first_commit_t, r.last_commit_t, r.completion_t) {
        (Some(f), Some(l), Some(_)) if r.committed > 1 => Some((l - f) / f64::from(r.committed - 1)),
        _ => None,
    };
    let max_gap = r.first_commit_t.map(|_| r.max_gap);
    Metrics {
        ttft,
        tpot,
        e2e,
        max_gap,
    }
}

/// Run outputs v1 `slo_fail_{L}` bitmask of a request (schemas §6.7.2), in f64: 8 alone when
/// not completed, else 1 = TTFT over `a + b·input` (or no first token), 2 = TPOT over the
/// bound, 4 = max gap over g. 0 iff [`slo_ok`].
pub(crate) fn slo_mask(r: &LReq, m: &Metrics, l: &SloConfig) -> u8 {
    if r.status != Status::Completed {
        return 8;
    }
    let ttft_max = l.ttft.a_s + l.ttft.b_s_per_input_token * f64::from(r.input_tokens);
    let mut k = 0;
    if !m.ttft.is_some_and(|t| t <= ttft_max) {
        k |= 1;
    }
    if !m.tpot.is_none_or(|t| t <= l.tpot_max_s) {
        k |= 2;
    }
    if !m.max_gap.is_none_or(|g| g <= l.max_gap_g_s) {
        k |= 4;
    }
    k
}

/// `summary.slo_fail` category of a request bitmask (`SLO_FAIL_CATEGORIES` order).
pub(crate) const SLO_CATS: [&str; 9] =
    ["met", "ttft", "tpot", "gap", "ttft+tpot", "ttft+gap", "tpot+gap", "all3", "not_completed"];

pub(crate) fn slo_cat(mask: u8) -> usize {
    if mask & 8 != 0 {
        return 8;
    }
    match mask & 7 {
        0 => 0,
        1 => 1,
        2 => 2,
        4 => 3,
        3 => 4,
        5 => 5,
        6 => 6,
        _ => 7,
    }
}

/// `summary.session_slo_fail` categories (bits 1 turn_failed, 2 unreleased, 4 late).
pub(crate) const SESSION_CATS: [&str; 8] = [
    "met",
    "turn_failed",
    "unreleased",
    "late",
    "turn_failed+unreleased",
    "turn_failed+late",
    "unreleased+late",
    "all3",
];

pub(crate) fn session_cat(mask: u8) -> usize {
    match mask & 7 {
        0 => 0,
        1 => 1,
        2 => 2,
        4 => 3,
        3 => 4,
        5 => 5,
        6 => 6,
        _ => 7,
    }
}

/// Whether a completed request satisfies L = (TTFT_max, TPOT_max, g).
fn slo_ok(r: &LReq, m: &Metrics, l: &SloConfig) -> bool {
    if r.status != Status::Completed {
        return false;
    }
    let ttft_max = l.ttft.a_s + l.ttft.b_s_per_input_token * f64::from(r.input_tokens);
    m.ttft.is_some_and(|t| t <= ttft_max)
        && m.tpot.is_none_or(|t| t <= l.tpot_max_s)
        && m.max_gap.is_none_or(|g| g <= l.max_gap_g_s)
}

pub(crate) fn status_str(r: &LReq) -> &'static str {
    match r.status {
        Status::Completed => "completed",
        Status::TimedOut => "timed_out",
        Status::Dropped => "dropped",
        Status::Rejected => "rejected",
        Status::Pending | Status::InEngine | Status::HeldFailed => "censored",
    }
}

/// IL patch 8 (docs/design/migration.md §6): how a request got past the notices that touched it:
/// `migrated` (a delivered migration), `evicted_prefill` (evicted before its first token),
/// `recomputed_at_notice` (failed or evicted before its instance's deadline: killed workers,
/// evicted decode), `recomputed_at_kill` (failed at the kill), `in_place` (on a noticed instance
/// and none of the above); `None` when no notice touched it.
pub(crate) fn recovery_path(r: &LReq, insts: &BTreeMap<spotlab_core::InstanceId, Inst>) -> Option<&'static str> {
    let has = |k: &str| r.recovery.iter().any(|m| m.kind == k);
    if has("migrated") {
        return Some("migrated");
    }
    if has("evicted") {
        return Some(if r.evicted_prefill {
            "evicted_prefill"
        } else {
            "recomputed_at_notice"
        });
    }
    if let Some(f) = r.recovery.iter().find(|m| m.kind == "failed") {
        let deadline = f
            .instance
            .and_then(|i| insts.get(&i))
            .and_then(|i| i.noticed.map(|n| n.1));
        return Some(match deadline {
            Some(d) if f.t < d => "recomputed_at_notice",
            _ => "recomputed_at_kill",
        });
    }
    has("noticed").then_some("in_place")
}

pub(crate) fn opt(x: Option<f64>) -> Value {
    x.map_or(Value::Null, |v| json!(v))
}

/// SPOTLAB: patch 7. summary.json `flows_by_class`: per class, NIC-seconds (bytes over NIC
/// edges ÷ edge capacity), `starved_s` (time some backlogged flow of the class got no
/// bandwidth), mean slowdown (actual ÷ alone-on-path; null without completions), completions
/// and deadline outcomes.
fn flows_by_class_json(
    stats: &[(inference_lab::kv_cache::FlowClass, inference_lab::kv_cache::ClassStats)],
) -> Value {
    stats
        .iter()
        .map(|(c, s)| {
            (
                c.name().to_string(),
                json!({ "nic_seconds": s.nic_seconds, "starved_s": s.starved_s,
                        "mean_slowdown": opt(s.mean_slowdown()), "completed": s.completed,
                        "with_deadline": s.with_deadline, "deadline_met": s.deadline_met }),
            )
        })
        .collect::<serde_json::Map<_, _>>()
        .into()
}

fn bill_json(b: &Bill) -> Value {
    json!({ "serving": b.serving, "idle": b.idle, "standby": b.standby, "startup": b.startup,
            "noticed": b.noticed, "refunded": b.refunded, "transfer": b.transfer, "total": b.total })
}

/// Everything a run writes besides manifest/timing.
pub struct Artifacts {
    pub summary: Value,
    pub instances: Vec<Value>,
    pub instance_events: Vec<Value>,
    pub requests: Vec<Value>,
    pub sessions: Vec<Value>,
    pub flows: Vec<Value>,
}

/// One counted-or-not unit (arch §7.1).
pub(crate) struct Unit {
    pub start: Time,
    pub counted: bool,
    pub completed: bool,
    pub turns: u64,
    /// SLO-satisfying per L.
    pub ok: Vec<bool>,
    /// SLO-satisfying turns per L.
    pub ok_turns: Vec<u64>,
    /// Run outputs v1 `slo_fail_{L}` bitmask per L (sessions.v2; open loop: the request's).
    pub mask: Vec<u8>,
    pub session: Option<SessionRecord>,
}

impl Driver {
    /// Same-zone charges `(time, usd)` in billing addition order: weight loads by start time,
    /// then migrations by delivery time, then partial migrations by abort time. Each group
    /// follows record order.
    pub(super) fn transfer_charges(&self, window: Range<Time>) -> impl Iterator<Item = (Time, f64)> + '_ {
        let path: PathClass = PathClass::SameZone;
        let loads = self.flows.iter().filter_map(|f| {
            let bytes = match (f.cancelled, f.end) {
                (true, _) => f.moved.unwrap_or(0),
                (false, Some(_)) => f.bytes,
                (false, None) => return None,
            };
            Some((f.start, bytes))
        });
        let migrations = self.mig_stats.delivered.iter().chain(&self.mig_stats.aborted_moved);
        loads.chain(migrations.copied()).filter_map(move |(t, bytes)| {
            if !window.contains(&t) {
                return None;
            }
            self.provider.transfer.cost_usd(bytes, path).map(|cost| (t, cost))
        })
    }

    pub(crate) fn bill(&self, i: &Inst, w: (Time, Time)) -> Bill {
        self.provider
            .billing
            .bill(&i.phys, w, self.provider.pricing.as_ref())
    }

    /// Builds all artifacts from the finished run.
    /// Units: one per request (open loop), or one per started session (closed loop). A session
    /// is SLO-satisfying iff every turn is released and completes by t_end + T_sess_max
    /// satisfying L; unreleased turns of abandoned sessions are failures.
    pub(crate) fn units(&self, req_ok: &[Vec<bool>], masks: &[Vec<u8>]) -> Vec<Unit> {
        let n_l = self.p.slos.len();
        let Some(records) = self.session_records() else {
            return self
                .buf
                .reqs
                .iter()
                .zip(req_ok)
                .zip(masks)
                .map(|((r, ok), mask)| Unit {
                    start: r.release_t,
                    counted: r.counted,
                    completed: r.status == Status::Completed,
                    turns: 1,
                    ok: ok.clone(),
                    ok_turns: ok.iter().map(|&o| u64::from(o)).collect(),
                    mask: mask.clone(),
                    session: None,
                })
                .collect();
        };
        let deadline = self.p.t_end + self.p.t_sess_max;
        let mut by_unit: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (i, r) in self.buf.reqs.iter().enumerate() {
            by_unit.entry(r.unit.0.as_str()).or_default().push(i);
        }
        records
            .into_iter()
            .map(|rec| {
                let idx = by_unit.get(rec.unit.0.as_str()).cloned().unwrap_or_default();
                let mut ok_turns = vec![0u64; n_l];
                let mut mask = vec![0u8; n_l];
                for &i in &idx {
                    let r = &self.buf.reqs[i];
                    let in_time = r.completion_t.is_some_and(|c| c <= deadline);
                    // A rejection is a failed turn (bit 1), not a late one.
                    let late = r.status != Status::Rejected
                        && r.completion_t.is_some_and(|c| c > deadline);
                    for k in 0..n_l {
                        if in_time && req_ok[i][k] {
                            ok_turns[k] += 1;
                        }
                        if masks[i][k] != 0 {
                            mask[k] |= 1;
                        }
                        if late {
                            mask[k] |= 4;
                        }
                    }
                }
                let all_released = rec.unreleased.is_empty() && rec.released == rec.n_turns;
                if !all_released {
                    mask.iter_mut().for_each(|m| *m |= 2);
                }
                let ok = (0..n_l)
                    .map(|k| all_released && ok_turns[k] == u64::from(rec.n_turns))
                    .collect();
                Unit {
                    start: rec.start,
                    counted: rec.counted,
                    completed: rec.status == SessionStatus::Completed,
                    turns: u64::from(rec.n_turns),
                    ok,
                    ok_turns,
                    mask,
                    session: Some(rec),
                }
            })
            .collect()
    }

    pub fn artifacts(&self, with_requests: bool) -> Artifacts {
        self.artifacts_with(with_requests, false)
    }

    /// All artifacts; `with_sessions` builds sessions.jsonl rows (closed loop).
    pub fn artifacts_with(&self, with_requests: bool, with_sessions: bool) -> Artifacts {
        let p = &self.p;
        let window = (p.t_warm, p.t_end);
        // ---- instances and bill
        let mut bill = Bill::default();
        let mut instances = Vec::new();
        let day = 86400.0;
        let n_days = ((p.t_end - p.t_warm) / day).ceil().max(1.0) as usize;
        let mut per_pool: BTreeMap<String, (f64, u64, u64)> = BTreeMap::new();
        for pk in &p.pool_universe {
            per_pool.insert(pk.to_string(), (0.0, 0, 0));
        }
        for i in self.insts.values() {
            let b = self.bill(i, window);
            bill.add(&b);
            let pk = i.pool().to_string();
            let e = per_pool.entry(pk.clone()).or_insert((0.0, 0, 0));
            if let Some(run) = i.phys.timeline.running_at {
                let end = i.end.map_or(p.t_end, |x| x.0);
                let lo = run.max(p.t_warm);
                let hi = end.min(p.t_end);
                if hi > lo {
                    e.0 += (hi - lo) / day;
                }
            }
            if let Some((t, EndKind::ProviderKill)) = i.end {
                if p.t_warm <= t && t < p.t_end {
                    e.1 += 1;
                }
            }
            let (end_kind, initiator) = match i.end {
                Some((_, EndKind::ProviderKill)) => ("provider_kill", Some("provider")),
                Some((_, EndKind::UserTerminate)) => ("user_terminate", Some("user")),
                None => ("censored", None),
            };
            let age = match i.end {
                Some((_, EndKind::ProviderKill)) => i.phys.timeline.age_at_end(),
                _ => None,
            };
            let mut row = json!({
                "id": i.id().0, "pool": pk, "zone": i.pool().zone, "role": i.role.to_string(),
                "key_ns": i.key_ns().to_string(), "slot": i.phys.slot.slot,
                "market": i.phys.market.to_string(), "standby": i.launched_standby,
                "weights_resident": i.phys.weights_resident, "launched_s": i.launched_s,
                "pending_start_s": opt(i.pending_start_s),
                "pending_end_s": opt(i.pending_start_s.and(i.running_s)),
                "running_s": opt(i.running_s), "ready_s": opt(i.ready_s),
                "promoted_s": opt(i.promoted_s), "noticed_s": opt(i.noticed.map(|n| n.0)),
                "deadline_s": opt(i.noticed.map(|n| n.1)), "ended_s": opt(i.end.map(|e| e.0)),
                "end_kind": end_kind, "initiator": initiator, "age_at_kill_s": opt(age),
                "cause_event_id": i.cause_event_id.map(|e| e.0),
                "cause_instance": i.cause_instance.map(|c| c.0),
                "promote_cause_event_id": i.promote_cause_event_id.map(|e| e.0),
                "promote_cause_instance": i.promote_cause_instance.map(|c| c.0),
                "bill": bill_json(&b), "il_workers": i.il_workers,
            });
            if self.record_kill_cause {
                if let Some(cause) = i.phys.timeline.kill_cause {
                    row["kill_cause"] = json!(cause);
                }
            }
            // availability.md §5: only with `[outputs] fleet_mix` (legacy rows unchanged).
            if p.avail_out.fleet_mix {
                row["purpose"] = json!(i.purpose.as_str());
            }
            instances.push(row);
        }
        for (pool, ts) in &self.pool_event_times {
            let n = ts.iter().filter(|&&t| p.t_warm <= t && t < p.t_end).count() as u64;
            per_pool.entry(pool.to_string()).or_insert((0.0, 0, 0)).2 += n;
        }
        // ---- requests
        let mut hist: [LogHist; 4] = Default::default(); // ttft, tpot, max_gap, e2e
        let names: Vec<&str> = p.slos.iter().map(|l| l.name.as_str()).collect();
        let (mut offered, mut completed_tokens, mut delivered_counted) = (0u64, 0u64, 0u64);
        let mut requests = Vec::new();
        // Per request: SLO flags (completion by `turn_deadline` for session turns).
        let mut req_ok: Vec<Vec<bool>> = Vec::with_capacity(self.buf.reqs.len());
        // Run outputs v1 (schemas §6.7.4): bitmasks and the hist_by groups.
        let mut req_mask: Vec<Vec<u8>> = Vec::with_capacity(self.buf.reqs.len());
        let mut slo_fail = vec![[0u64; 9]; p.slos.len()];
        let mut by_input: Vec<Group> = (0..INPUT_EDGES.len()).map(|_| Group::new(p.slos.len())).collect();
        let mut by_path: Vec<Group> = (0..RECOVERY_GROUPS.len()).map(|_| Group::new(p.slos.len())).collect();
        for r in &self.buf.reqs {
            let m = metrics(r);
            let ok: Vec<bool> = p.slos.iter().map(|l| slo_ok(r, &m, l)).collect();
            let mask: Vec<u8> = p.slos.iter().map(|l| slo_mask(r, &m, l)).collect();
            if r.counted {
                for (k, &x) in mask.iter().enumerate() {
                    slo_fail[k][slo_cat(x)] += 1;
                }
                let gi = input_group(r.input_tokens);
                let path = recovery_path(r, &self.insts);
                let gp = RECOVERY_GROUPS.iter().position(|g| Some(*g) == path.or(Some("none"))).unwrap();
                for g in [&mut by_input[gi], &mut by_path[gp]] {
                    g.add(r, &m, &mask);
                }
            }
            req_mask.push(mask);
            if r.counted {
                offered += u64::from(r.input_tokens) + u64::from(r.output_tokens);
                delivered_counted += u64::from(r.delivered);
                if r.status == Status::Completed {
                    completed_tokens += u64::from(r.input_tokens) + u64::from(r.delivered);
                    if let Some(x) = m.ttft {
                        hist[0].add(x);
                    }
                    if let Some(x) = m.tpot {
                        hist[1].add(x);
                    }
                    if let Some(x) = m.max_gap {
                        hist[2].add(x);
                    }
                    if let Some(x) = m.e2e {
                        hist[3].add(x);
                    }
                }
            }
            if with_requests {
                let slo_by: serde_json::Map<String, Value> = names
                    .iter()
                    .zip(&ok)
                    .map(|(n, o)| (n.to_string(), json!(o)))
                    .collect();
                let recovery: Vec<Value> = r
                    .recovery
                    .iter()
                    .map(|x| json!({ "t_s": x.t, "kind": x.kind, "instance": x.instance.map(|i| i.0) }))
                    .collect();
                requests.push(json!({
                    "id": r.id.0, "unit": r.unit.0, "thread": r.thread, "model": r.model,
                    "streaming": r.streaming, "rec_arrival_s": r.release_t, "release_s": r.release_t,
                    "attempts": r.attempts, "ttft_s": opt(m.ttft), "tpot_s": opt(m.tpot),
                    "max_gap_s": opt(m.max_gap),
                    "stall_count": if p.stall_g_s.is_finite() { json!(r.stall_count) } else { Value::Null },
                    "e2e_s": opt(m.e2e),
                    "status": status_str(r), "output_tokens_delivered": r.delivered,
                    "input_tokens": r.input_tokens, "cached_tokens_per_attempt": r.cached_per_attempt,
                    "recovery": recovery, "counted": r.counted, "slo_ok_by_L": slo_by,
                    "recovery_path": recovery_path(r, &self.insts),
                    "migration_queue_s": if r.migration_queue_s.is_empty() { Value::Null }
                        else { json!(r.migration_queue_s.iter().sum::<f64>()) },
                    "migration_pause_s": if r.migration_pause_s.is_empty() { Value::Null }
                        else { json!(r.migration_pause_s.iter().sum::<f64>()) },
                }));
            }
            req_ok.push(ok);
        }
        // ---- units (arch §7.1): requests (open loop) or sessions (closed loop)
        let units = self.units(&req_ok, &req_mask);
        let mut session_fail = vec![[0u64; 8]; p.slos.len()];
        let n_l = names.len();
        let mut n_slo = vec![0u64; n_l];
        let mut n_slo_turns = vec![0u64; n_l];
        let (mut n_counted, mut turns_counted, mut completed_units) = (0u64, 0u64, 0u64);
        let mut sessions = Vec::new();
        for u in &units {
            if with_sessions {
                if let Some(rec) = &u.session {
                    let slo_by: serde_json::Map<String, Value> = names
                        .iter()
                        .zip(&u.ok)
                        .map(|(n, o)| (n.to_string(), json!(o)))
                        .collect();
                    let status = match rec.status {
                        SessionStatus::Completed => "completed",
                        SessionStatus::Abandoned => "abandoned",
                        SessionStatus::Active => "censored",
                    };
                    sessions.push(json!({
                        "id": rec.unit.0, "start_s": rec.start, "turns_total": rec.n_turns,
                        "turns_released": rec.released, "turns_completed": rec.completed,
                        "status": status,
                        "makespan_s": opt(rec.last_outcome_t.filter(|_| rec.status != SessionStatus::Active).map(|t| t - rec.start)),
                        "rec_makespan_s": rec.rec_makespan_s, "counted": rec.counted,
                        "slo_ok_by_L": slo_by,
                    }));
                }
            }
            if !u.counted {
                continue;
            }
            if u.session.is_some() {
                for (k, &x) in u.mask.iter().enumerate() {
                    session_fail[k][session_cat(x)] += 1;
                }
            }
            n_counted += 1;
            turns_counted += u.turns;
            if u.completed {
                completed_units += 1;
            }
            for k in 0..n_l {
                n_slo_turns[k] += u.ok_turns[k];
                if u.ok[k] {
                    n_slo[k] += 1;
                }
            }
        }
        for (_, c) in self.transfer_charges(p.t_warm..p.t_end) {
            bill.transfer += c;
            bill.total += c;
        }
        let transfer_cost = bill.transfer;
        let backlog = self.backlog();
        let cost = bill.total;
        let ratio = |num: f64, den: u64| if den > 0 { json!(num / den as f64) } else { Value::Null };
        let slo: serde_json::Map<String, Value> = names
            .iter()
            .enumerate()
            .map(|(k, n)| {
                let q = if n_counted > 0 { n_slo[k] as f64 / n_counted as f64 } else { 0.0 };
                (n.to_string(), json!({ "n_slo": n_slo[k], "n_slo_turns": n_slo_turns[k], "q": q }))
            })
            .collect();
        let last_partial = (p.t_end - p.t_warm) % day != 0.0;
        // `summary.daily` and `summary.subwindows` share one code path (availability.md §5).
        let day_items: Vec<(Time, Time)> = (0..n_days)
            .map(|k| {
                let w0 = p.t_warm + k as f64 * day;
                (w0, (w0 + day).min(p.t_end))
            })
            .collect();
        let days = self.periods(&day_items, &units, Some(day));
        let daily: Vec<Value> = (0..n_days)
            .map(|d| {
                let by: serde_json::Map<String, Value> = names
                    .iter()
                    .enumerate()
                    .map(|(k, n)| (n.to_string(), json!(days.slo[d][k])))
                    .collect();
                json!({ "day": d, "partial": d + 1 == n_days && last_partial,
                        "cost": days.bills[d].total, "n_counted": days.counted[d], "n_slo": by })
            })
            .collect();
        let per_pool: serde_json::Map<String, Value> = per_pool
            .into_iter()
            .map(|(k, (exp, losses, evs))| {
                (k, json!({ "exposure_instance_days": exp, "provider_losses": losses, "pool_events": evs }))
            })
            .collect();
        // IL patch 8 (docs/design/migration.md §6).
        let ms = &self.mig_stats;
        let mut paths: BTreeMap<&str, u64> = BTreeMap::new();
        for r in self.buf.reqs.iter().filter(|r| r.counted) {
            if let Some(k) = recovery_path(r, &self.insts) {
                *paths.entry(k).or_default() += 1;
            }
        }
        let aborted_total: u64 = ms.aborted.values().sum();
        let migrations = json!({
            "attempted": ms.attempted, "succeeded": ms.succeeded, "aborted": aborted_total,
            "aborted_by_reason": ms.aborted, "bytes_migrated": ms.bytes_migrated,
            "bytes_aborted": ms.bytes_aborted,
            "bytes_moved_aborted": ms.aborted_moved.iter().map(|x| x.1).sum::<u64>(),
            "evictions": ms.evictions,
            "dst_preemptions_while_shells_held": self.engine.migration_dst_preemptions(),
            "recovery_paths": paths,
        });
        let mut summary = json!({
            "schema": "summary.v1", "window": [p.t_warm, p.t_end],
            "bill": bill_json(&bill),
            "transfer_cost": transfer_cost,
            "n_counted": n_counted, "turns_counted": turns_counted, "offered_tokens": offered,
            "completed_tokens": completed_tokens,
            // Optional (non-breaking) keys for the planner: counted units completed, delivered
            // output tokens of counted requests, and the arch §10.1 instability inputs.
            "completed_units": completed_units, "delivered_tokens": delivered_counted,
            "backlog": backlog,
            "slo": slo,
            "secondary": { "usd_per_completed_unit": ratio(cost, completed_units),
                           "usd_per_delivered_token": ratio(cost, delivered_counted) },
            "daily": daily,
            "per_pool": per_pool,
            "hist": { "ttft": hist[0].to_json(), "tpot": hist[1].to_json(),
                      "max_gap": hist[2].to_json(), "e2e": hist[3].to_json() },
            "event": Value::Null,
            "migrations": migrations,
            // SPOTLAB: patch 7. Optional: per flow class over the whole run (all flows, IL's
            // hand-offs and offload transfers included).
            "flows_by_class": flows_by_class_json(&self.engine.flow_class_stats()),
        });
        // Run outputs v1 additions (every level; schemas §6.7.4). `router` is optional and
        // unfrozen: not written.
        let cats_json = |c: &[u64; 9]| -> Value {
            SLO_CATS.iter().zip(c).map(|(k, v)| (k.to_string(), json!(v))).collect::<serde_json::Map<_, _>>().into()
        };
        let per_l = |f: &dyn Fn(usize) -> Value| -> Value {
            names.iter().enumerate().map(|(k, n)| (n.to_string(), f(k))).collect::<serde_json::Map<_, _>>().into()
        };
        let s = summary.as_object_mut().unwrap();
        if !self.pp_roles().is_empty() {
            s.insert("pp".into(), self.pp_summary());
        }
        // arch §8.9: only with a detection delay.
        if let Some(d) = self.detection_summary() {
            s.insert("detection".into(), d);
        }
        s.insert("slo_fail".into(), per_l(&|k| cats_json(&slo_fail[k])));
        let group_json = |g: &Group| -> Value {
            json!({ "n_counted": g.n_counted, "n_completed": g.n_completed,
                    "slo_fail": per_l(&|k| cats_json(&g.cats[k])),
                    "ttft": sparse(&g.hist[0]), "tpot": sparse(&g.hist[1]),
                    "max_gap": sparse(&g.hist[2]), "e2e": sparse(&g.hist[3]) })
        };
        let in_groups: serde_json::Map<String, Value> = by_input
            .iter()
            .enumerate()
            .map(|(k, g)| (input_label(k), group_json(g)))
            .collect();
        let path_groups: serde_json::Map<String, Value> = by_path
            .iter()
            .zip(RECOVERY_GROUPS)
            .map(|(g, n)| (n.to_string(), group_json(g)))
            .collect();
        let edges: Vec<Value> = INPUT_EDGES
            .iter()
            .map(|&e| json!(e))
            .chain(std::iter::once(Value::Null))
            .collect();
        s.insert(
            "hist_by".into(),
            json!({ "input_tokens": { "edges": edges, "groups": in_groups },
                    "recovery_path": { "groups": path_groups } }),
        );
        if matches!(self.workload, super::Workload::Sessions(_)) {
            let v = per_l(&|k| {
                SESSION_CATS
                    .iter()
                    .zip(&session_fail[k])
                    .map(|(c, v)| (c.to_string(), json!(v)))
                    .collect::<serde_json::Map<_, _>>()
                    .into()
            });
            s.insert("session_slo_fail".into(), v);
        }
        s.insert("occupancy".into(), self.occupancy_json());
        s.insert("router".into(), self.router_json());
        // availability.md §5 (outputs.v1, additive): absent at legacy defaults.
        // One boundary sequence for attribution, bills, fleet_mix and the serialized t0_s / t1_s.
        let sub = p.avail_out.subwindow_s.map(|dw| {
            let b = subwindow_bounds(p.t_warm, p.t_end, dw);
            let items: Vec<(Time, Time)> = b.windows(2).map(|w| (w[0], w[1])).collect();
            let per = self.periods(&items, &units, None);
            (dw, items, per)
        });
        if p.avail_out.details {
            s.insert("availability".into(), self.availability_json());
        }
        if p.avail_out.fleet_mix {
            let wins: &[(Time, Time)] = sub.as_ref().map_or(&[], |(_, items, _)| items);
            s.insert("fleet_mix".into(), self.fleet_mix_json(wins));
        }
        if let Some((h, n)) = &self.digest {
            let sha: String = h.clone().finalize().iter().map(|b| format!("{b:02x}")).collect();
            s.insert(
                "event_stream".into(),
                json!({ "version": super::EVENT_STREAM_VERSION, "cutoff_s": p.t_end,
                        "n_events": n, "sha256": sha }),
            );
        }
        if let Some((dw, wins, per)) = &sub {
            let mut sum = 0.0;
            let items: Vec<Value> = wins
                .iter()
                .enumerate()
                .map(|(k, &(w0, w1))| {
                    let b = &per.bills[k];
                    sum += b.total;
                    let by: serde_json::Map<String, Value> = names
                        .iter()
                        .enumerate()
                        .map(|(l, nm)| (nm.to_string(), json!(per.slo[k][l])))
                        .collect();
                    json!({ "k": k, "t0_s": w0, "t1_s": w1, "cost": b.total,
                            "bill": bill_json(b), "n_counted": per.counted[k], "n_slo": by })
                })
                .collect();
            s.insert(
                "subwindows".into(),
                json!({ "subwindow_s": dw, "items": items, "residual_cost": cost - sum }),
            );
        }
        let instance_events = filter_instance_events(&self.events, &self.insts)
            .map(event_json)
            .collect();
        let flows = self
            .flows
            .iter()
            .map(|f| {
                json!({ "id": f.id, "class": f.class, "src": f.src, "dst": f.dst,
                        "instance": f.instance.0, "worker": f.worker, "bytes": f.bytes,
                        "bytes_moved": f.moved.or(f.end.map(|_| f.bytes)),
                        "start_s": f.start, "end_s": opt(f.end), "cancelled": f.cancelled,
                        // SPOTLAB: patch 7 (null until completed / without a deadline).
                        "deadline_t": opt(f.deadline_t),
                        "deadline_met": f.stat.and_then(|s| s.deadline_met),
                        "slack_at_completion": f.stat.and_then(|s| s.slack_at_completion),
                        "slowdown": f.stat.map(|s| s.slowdown) })
            })
            .chain(self.handoff_flows().iter().enumerate().map(|(k, h)| {
                // IL patch 15: one line per P/D hand-off flow; `instance` is the source.
                let inst = |i: Option<InstanceId>| i.map_or(Value::Null, |i| json!(i.0));
                let name = |i: Option<InstanceId>| {
                    i.map_or("instance:?".to_string(), |i| format!("instance:{}", i.0))
                };
                json!({ "id": format!("ho:{}:{k}", h.request), "class": "handoff",
                        "src": name(h.src), "dst": name(h.dst), "instance": inst(h.src),
                        "worker": h.dst_worker, "src_worker": h.src_worker,
                        "dst_instance": inst(h.dst), "request": h.request, "bytes": h.bytes,
                        "start_s": h.start, "end_s": opt(h.end),
                        "cancelled": h.outcome.is_some_and(|o| o != "delivered"),
                        "outcome": h.outcome, "via_nics": h.via_nics,
                        // SPOTLAB: patch 7.
                        "deadline_t": opt(h.deadline_t), "deadline_met": h.deadline_met,
                        "slack_at_completion": h.slack_at_completion, "slowdown": h.slowdown })
            }))
            .collect();
        Artifacts {
            summary,
            instances,
            instance_events,
            requests,
            sessions,
            flows,
        }
    }

    /// Per period `wins[k] = [w0, w1)`: instance bills over the period (every category, refunds
    /// included), weight-load transfer charged at flow start, migration bytes at delivery or
    /// abort, and counted / SLO units by start. Summation order per period: instances by id, then
    /// flows, then migrations (the legacy daily order).
    ///
    fn pp_summary(&self) -> Value {
        use spotlab_core::ReplicaState;
        #[derive(Default)]
        struct Totals {
            orphaned: f64,
            reconfiguring: f64,
            serving: BTreeMap<usize, f64>,
        }
        let mut totals: BTreeMap<_, Totals> = self.pp_roles().into_iter().map(|r| (r, Totals::default())).collect();
        let mut last = BTreeMap::new();
        let mut add = |event: &super::runtime::ReplicaEvent, end: f64| {
            let dt = (end.min(self.p.t_end) - event.time.max(self.p.t_warm)).max(0.0);
            let role = totals.get_mut(&event.role).unwrap();
            match event.state {
                ReplicaState::Orphaned => role.orphaned += dt,
                ReplicaState::Reconfiguring => role.reconfiguring += dt,
                ReplicaState::Serving => *role.serving.entry(event.width).or_default() += dt,
            }
        };
        for event in self.pp_replica_events() {
            if let Some(previous) = last.insert(event.key.replica, event) {
                add(previous, event.time);
            }
        }
        for event in last.into_values() {
            add(event, self.p.t_end);
        }
        Value::Object(totals.into_iter().map(|(role, totals)| {
            let spec = self.role_spec(role).unwrap().pp.as_ref().unwrap();
            let mut entry = json!({
                "orphaned_replica_s": totals.orphaned,
                "reconfiguring_replica_s": totals.reconfiguring,
                "serving_replica_s_by_p": totals.serving,
                "reload": spec.reload,
                "detect_s": self.role_spec(role).unwrap().detect_s,
                "restart_s": spec.restart_s,
                "local_reload_bytes_per_s": spec.local_bytes_per_s,
            });
            // SPOTLAB: PP recovery (b). Only `pp_spotserve` runs carry the re-shard block.
            if let Some(r) = &spec.reshard {
                entry["spotserve"] = self.ss_summary(role, r.init_s, spec.stages.len());
            }
            (role.to_string(), entry)
        }).collect())
    }

    /// Attribution of a time t: with `legacy_day = Some(Δ)` (`summary.daily`), the pre-R3
    /// quotient arithmetic exactly (units `⌊(t − t_warm)/Δ⌋`, charges `(t − t_warm)/Δ as usize`,
    /// clamped), so daily outputs are bit-identical to pre-R3 for every input. With `None`
    /// (`summary.subwindows`, [`subwindow_bounds`]; availability.md §5): the last period whose
    /// start is ≤ t (clamped), i.e. the same doubles as the bills and the serialized bounds.
    pub(crate) fn periods(&self, wins: &[(Time, Time)], units: &[Unit], legacy_day: Option<f64>) -> Periods {
        let p = &self.p;
        let n = wins.len();
        let n_l = p.slos.len();
        let mut out = Periods {
            bills: vec![Bill::default(); n],
            counted: vec![0; n],
            slo: vec![vec![0; n_l]; n],
        };
        if n == 0 {
            return out;
        }
        for i in self.insts.values() {
            for (b, &w) in out.bills.iter_mut().zip(wins) {
                b.add(&self.bill(i, w));
            }
        }
        let period = |t: Time| wins.partition_point(|w| w.0 <= t).saturating_sub(1).min(n - 1);
        for (t, c) in self.transfer_charges(p.t_warm..p.t_end) {
            let k = match legacy_day {
                Some(day) => (((t - p.t_warm) / day) as usize).min(n - 1),
                None => period(t),
            };
            out.bills[k].transfer += c;
            out.bills[k].total += c;
        }
        for u in units.iter().filter(|u| u.counted) {
            let k = match legacy_day {
                Some(day) => (((u.start - p.t_warm) / day).floor().max(0.0) as usize).min(n - 1),
                None => period(u.start),
            };
            out.counted[k] += 1;
            for l in 0..n_l {
                if u.ok[l] {
                    out.slo[k][l] += 1;
                }
            }
        }
        out
    }

    /// `summary.availability` (availability.md §5): per pool (every `summary.per_pool` pool),
    /// counters in the scopes `_window` = [t_warm, t_end) and `_run` = [0, sim_end] by event or
    /// refusal time; `coverage_s` from the model's merged-union `CoverageTotals`.
    fn availability_json(&self) -> Value {
        let p = &self.p;
        let sim_end = self.obs.sim_end.unwrap_or(self.now);
        // Every `summary.per_pool` pool: the universe, every instantiated pool, and every pool with
        // events or refusals.
        let mut pools: BTreeMap<String, PoolKey> = BTreeMap::new();
        let inst_pools: Vec<PoolKey> = self.insts.values().map(|i| i.pool().clone()).collect();
        for pk in p
            .pool_universe
            .iter()
            .chain(&inst_pools)
            .chain(self.pool_event_times.keys())
            .chain(self.window_outcomes.keys())
            .chain(self.window_refusals.keys())
        {
            pools.insert(pk.to_string(), pk.clone());
        }
        let win = |t: Time| p.t_warm <= t && t < p.t_end;
        let run = |t: Time| (0.0..=sim_end).contains(&t);
        let per_pool: serde_json::Map<String, Value> = pools
            .into_iter()
            .map(|(name, pk)| {
                let outs = self.window_outcomes.get(&pk).map_or(&[][..], |v| v.as_slice());
                let refs = self.window_refusals.get(&pk).map_or(&[][..], |v| v.as_slice());
                let count = |sc: &dyn Fn(Time) -> bool, w: Option<u8>| -> u64 {
                    outs.iter().filter(|(t, o)| sc(*t) && w.is_none_or(|w| w == *o)).count() as u64
                };
                let cov = self.avail.coverage(&pk, sim_end);
                let mut m = serde_json::Map::new();
                for (sfx, sc) in [("window", &win as &dyn Fn(Time) -> bool), ("run", &run)] {
                    m.insert(format!("events_{sfx}"), json!(count(sc, None)));
                    m.insert(format!("opened_{sfx}"), json!(count(sc, Some(super::W_OPENED))));
                    m.insert(format!("suppressed_{sfx}"), json!(count(sc, Some(super::W_SUPPRESSED))));
                    m.insert(format!("not_triggered_{sfx}"), json!(count(sc, Some(super::W_NOT_TRIGGERED))));
                    m.insert(format!("not_applicable_{sfx}"), json!(count(sc, Some(super::W_NOT_APPLICABLE))));
                    m.insert(format!("refusals_{sfx}"), json!(refs.iter().filter(|t| sc(**t)).count()));
                }
                m.insert("coverage_s_window".into(), json!(cov.map_or(0.0, |c| c.coverage_s_window)));
                m.insert("coverage_s_run".into(), json!(cov.map_or(0.0, |c| c.coverage_s_run)));
                (name, Value::Object(m))
            })
            .collect();
        json!({ "per_pool": per_pool })
    }

    /// `summary.fleet_mix` (availability.md §3.5.3 instrumentation, §5): per role, over
    /// [t_warm, t_end) and each of `wins`.
    fn fleet_mix_json(&self, wins: &[(Time, Time)]) -> Value {
        let p = &self.p;
        let mut roles: Vec<Role> = p.roles.iter().map(|r| r.role).collect();
        roles.dedup();
        let mut out = serde_json::Map::new();
        for role in roles {
            let segs: Vec<FleetSeg> = self
                .insts
                .values()
                .filter(|i| i.role == role)
                .flat_map(|i| self.fleet_segments(i))
                .collect();
            let n = f64::from(self.n_target.get(&role).copied().unwrap_or(0));
            let measure = |lo: Time, hi: Time| -> Value {
                let len = |f: &dyn Fn(&FleetSeg) -> bool| -> f64 {
                    // Fold from +0.0: an empty f64 `sum()` is -0.0.
                    segs.iter().filter(|s| f(s)).fold(0.0, |acc, s| acc + (s.b.min(hi) - s.a.max(lo)).max(0.0))
                };
                let den = len(&|s| s.serving);
                let num = len(&|s| s.serving && s.spot);
                let cover: Vec<(f64, f64)> = segs.iter().filter(|s| s.deficit).map(|s| (s.a, s.b)).collect();
                json!({
                    "realized_spot_share": if den > 0.0 { json!(num / den) } else { Value::Null },
                    "od_fallback_instance_s": len(&|s| s.fallback),
                    "deficit_s": integrate_deficit(n, &cover, lo, hi),
                })
            };
            let mut m = measure(p.t_warm, p.t_end);
            let counts = self.rebalance_counts.get(&role);
            let c = |k: &str| counts.and_then(|c| c.get(k)).copied().unwrap_or(0);
            let pd = self.policy.as_ref().map(|x| x.probe_deferrals(role)).unwrap_or_default();
            m["rebalance"] = json!({
                "prespin_started": c("prespin_started"), "committed": c("committed"),
                "committed_od_terminated": c("committed_od_terminated"), "abandoned": c("abandoned"),
                "drained": c("drained"), "drain_timeouts": c("drain_timeouts"),
                "drain_interrupted": c("drain_interrupted"),
                "adopted_as_recovery": c("adopted_as_recovery"),
                "probe_deferred_deficit": pd.deficit, "probe_deferred_budget": pd.budget,
            });
            m["subwindows"] = wins
                .iter()
                .enumerate()
                .map(|(k, &(lo, hi))| {
                    let mut x = measure(lo, hi);
                    x["k"] = json!(k);
                    x
                })
                .collect();
            out.insert(role.to_string(), m);
        }
        Value::Object(out)
    }

    /// Piecewise-constant `fleet_mix` indicators of one instance on `[a, b)` segments.
    fn fleet_segments(&self, i: &Inst) -> Vec<FleetSeg> {
        let end = i.end.map_or(f64::INFINITY, |e| e.0);
        let owned = self.owned.get(&i.id()).map_or(&[][..], |v| v.as_slice());
        let mut cuts: Vec<Time> = vec![i.launched_s, end];
        cuts.extend(i.phys.timeline.transitions.iter().map(|x| x.0));
        cuts.extend(i.noticed.map(|n| n.0));
        cuts.extend(i.draining_since);
        cuts.extend(i.promote_applied_s);
        for &(a, b) in owned {
            cuts.push(a);
            cuts.extend(b);
        }
        cuts.retain(|t| !t.is_nan() && *t >= i.launched_s && *t <= end);
        cuts.sort_by(f64::total_cmp);
        cuts.dedup();
        let tr = &i.phys.timeline.transitions;
        let mut segs = Vec::new();
        for w in cuts.windows(2) {
            let (a, b) = (w[0], w[1]);
            if b <= a {
                continue;
            }
            let state = tr.iter().rev().find(|x| x.0 <= a).map_or(LifecycleState::Pending, |x| x.1);
            let active = !i.launched_standby || i.promote_applied_s.is_some_and(|t| a >= t);
            let committed = i.noticed.is_none_or(|n| a < n.0) && i.draining_since.is_none_or(|d| a < d);
            let is_owned = owned.iter().any(|&(x, y)| a >= x && y.is_none_or(|y| a < y));
            let starting = matches!(
                state,
                LifecycleState::Pending
                    | LifecycleState::Booting
                    | LifecycleState::LoadingWeights
                    | LifecycleState::Initializing
                    | LifecycleState::Serving
            );
            segs.push(FleetSeg {
                a,
                b,
                deficit: active && committed && !is_owned && (starting || state == LifecycleState::Standby),
                serving: active && committed && state == LifecycleState::Serving,
                spot: i.phys.market == Market::Spot,
                fallback: i.purpose == LaunchPurpose::Fallback,
            });
        }
        segs
    }

    /// Requests (turns) counted, released before `t` and not resolved by `t`.
    fn queued_at(&self, t: Time) -> u64 {
        self.buf
            .reqs
            .iter()
            .filter(|r| r.counted && r.release_t < t && r.final_t.is_none_or(|f| f > t))
            .count() as u64
    }

    /// arch §10.1 instability inputs: `queued_at_t_end` (counted requests released before t_end
    /// and unresolved at t_end), `window_arrivals` (counted requests released in the window) and
    /// `growing_last_quarter` (more queued at t_end than at the start of the window's last
    /// quarter). Unstable iff queued > 10% of arrivals and growing (decided by the planner).
    fn backlog(&self) -> Value {
        let p = &self.p;
        let window_arrivals = self
            .buf
            .reqs
            .iter()
            .filter(|r| r.counted && p.t_warm <= r.release_t && r.release_t < p.t_end)
            .count();
        let q_end = self.queued_at(p.t_end);
        let q_3 = self.queued_at(p.t_end - 0.25 * (p.t_end - p.t_warm));
        json!({ "queued_at_t_end": q_end, "window_arrivals": window_arrivals,
                "queued_at_last_quarter_start": q_3, "growing_last_quarter": q_end > q_3 })
    }
}

/// `hist_by.input_tokens` lower edges (the last group is `[262144, ∞)`).
pub(crate) const INPUT_EDGES: [u64; 7] = [0, 1024, 4096, 16384, 65536, 131072, 262144];
/// `hist_by.recovery_path` groups (`none` = no notice touched the request).
pub(crate) const RECOVERY_GROUPS: [&str; 6] = [
    "none",
    "in_place",
    "migrated",
    "recomputed_at_notice",
    "recomputed_at_kill",
    "evicted_prefill",
];

fn input_group(n: u32) -> usize {
    INPUT_EDGES.iter().rposition(|&e| u64::from(n) >= e).unwrap_or(0)
}

fn input_label(k: usize) -> String {
    match INPUT_EDGES.get(k + 1) {
        Some(hi) => format!("{}-{hi}", INPUT_EDGES[k]),
        None => format!("{}-inf", INPUT_EDGES[k]),
    }
}

/// One `hist_by` group G (schemas §6.7.4).
struct Group {
    n_counted: u64,
    n_completed: u64,
    cats: Vec<[u64; 9]>,
    hist: [LogHist; 4],
}

impl Group {
    fn new(n_l: usize) -> Self {
        Group {
            n_counted: 0,
            n_completed: 0,
            cats: vec![[0; 9]; n_l],
            hist: Default::default(),
        }
    }

    /// A counted request (same histogram rules as `summary.hist`).
    fn add(&mut self, r: &LReq, m: &Metrics, mask: &[u8]) {
        self.n_counted += 1;
        for (k, &x) in mask.iter().enumerate() {
            self.cats[k][slo_cat(x)] += 1;
        }
        if r.status == Status::Completed {
            self.n_completed += 1;
            for (h, x) in self.hist.iter_mut().zip([m.ttft, m.tpot, m.max_gap, m.e2e]) {
                if let Some(x) = x {
                    h.add(x);
                }
            }
        }
    }
}

/// Sparse form `{i, c, under, over}` of a [`LogHist`].
fn sparse(h: &LogHist) -> Value {
    let (i, c): (Vec<usize>, Vec<u64>) = h
        .counts
        .iter()
        .enumerate()
        .filter(|(_, &c)| c > 0)
        .map(|(i, &c)| (i, c))
        .unzip();
    json!({ "i": i, "c": c, "under": h.under, "over": h.over })
}

impl Driver {
    /// `summary.occupancy`, keyed by active role (schemas §6.7.4).
    fn occupancy_json(&self) -> Value {
        use super::observe::{role_idx, COUNT_EDGES, KV_EDGES, ROLE_NAMES};
        let count_edges: Vec<Value> = COUNT_EDGES
            .iter()
            .map(|&e| json!(e))
            .chain(std::iter::once(Value::Null))
            .collect();
        let mut out = serde_json::Map::new();
        for k in self.active_roles() {
            let o = &self.obs.occ[k];
            out.insert(
                ROLE_NAMES[k].to_string(),
                json!({
                    "batch_size": { "edges": count_edges, "busy_s": o.batch_busy_s },
                    "running": { "edges": count_edges, "replica_s": o.running_s },
                    "waiting": { "edges": count_edges, "replica_s": o.waiting_s },
                    "kv_util": { "edges": KV_EDGES, "replica_s": o.kv_s },
                }),
            );
        }
        let _ = role_idx;
        out.into()
    }

    /// `summary.router`: IL `RouterStats` per pool (read-only), keyed by role. Pools are in IL
    /// order (aggregated; or prefill then decode), which is the canonical role order.
    fn router_json(&self) -> Value {
        use super::observe::ROLE_NAMES;
        let pools = self.engine.pool_router_stats();
        let roles = self.active_roles();
        let mut out = serde_json::Map::new();
        for (j, s) in pools.iter().enumerate() {
            let key = match roles.get(j) {
                Some(&k) if pools.len() == roles.len() => ROLE_NAMES[k].to_string(),
                _ => format!("pool{j}"),
            };
            out.insert(
                key,
                json!({ "per_worker": s.per_worker, "prefix_routed": s.prefix_routed,
                        "prefix_available": s.prefix_available, "prefix_forgone": s.prefix_forgone }),
            );
        }
        out.into()
    }

    /// Indices (into [`super::observe::ROLE_NAMES`]) of the candidate's roles, in canonical order.
    pub(crate) fn active_roles(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self.p.roles.iter().map(|r| super::observe::role_idx(r.role)).collect();
        v.sort();
        v.dedup();
        v
    }
}

/// instance_events.jsonl filter `used_pools.v2` (schemas §6.7.5): a `pool_event` row is kept
/// only if its pool is the pool of some instance or of some `launch_unavailable` row, or its
/// event is some instance's `cause_event_id` / `promote_cause_event_id`.
pub(crate) fn filter_instance_events<'a>(
    events: &'a [InstanceEvent],
    insts: &BTreeMap<InstanceId, Inst>,
) -> impl Iterator<Item = &'a InstanceEvent> {
    let mut pools: std::collections::BTreeSet<String> =
        insts.values().map(|i| i.pool().to_string()).collect();
    for e in events.iter().filter(|e| e.kind == "launch_unavailable") {
        if let Some(p) = e.details.get("pool").and_then(Value::as_str) {
            pools.insert(p.to_string());
        }
    }
    let refs: std::collections::BTreeSet<u64> = insts
        .values()
        .flat_map(|i| [i.cause_event_id, i.promote_cause_event_id])
        .flatten()
        .map(|e| e.0)
        .collect();
    events.iter().filter(move |e| {
        e.kind != "pool_event"
            || e.details.get("pool").and_then(Value::as_str).is_some_and(|p| pools.contains(p))
            || e.event_id.is_some_and(|id| refs.contains(&id.0))
    })
}

fn event_json(e: &InstanceEvent) -> Value {
    json!({ "t_s": e.t, "kind": e.kind, "instance": e.instance.map(|i| i.0),
            "event_id": e.event_id.map(|i| i.0), "details": e.details })
}

fn write_jsonl(path: &Path, rows: &[Value]) -> Result<(), String> {
    let f = std::fs::File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = std::io::BufWriter::new(f);
    for r in rows {
        writeln!(w, "{r}").map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_jsonl_zst(path: &Path, rows: &[Value]) -> Result<(), String> {
    let f = std::fs::File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut enc = zstd::stream::Encoder::new(f, 3).map_err(|e| e.to_string())?;
    for r in rows {
        writeln!(enc, "{r}").map_err(|e| e.to_string())?;
    }
    enc.finish().map_err(|e| e.to_string())?;
    Ok(())
}

/// Pretty JSON with a trailing newline.
pub fn write_json(path: &Path, v: &Value) -> Result<(), String> {
    std::fs::write(path, serde_json::to_string_pretty(v).unwrap() + "\n")
        .map_err(|e| format!("write {}: {e}", path.display()))
}

/// Writes summary.json, instances.jsonl, instance_events.jsonl and (if requested)
/// requests.jsonl.zst / sessions.jsonl.zst / flows.jsonl.zst.
pub fn write_artifacts(
    dir: &Path,
    a: &Artifacts,
    with_requests: bool,
    with_sessions: bool,
    with_flows: bool,
) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    write_json(&dir.join("summary.json"), &a.summary)?;
    write_jsonl(&dir.join("instances.jsonl"), &a.instances)?;
    write_jsonl(&dir.join("instance_events.jsonl"), &a.instance_events)?;
    if with_requests {
        write_jsonl_zst(&dir.join("requests.jsonl.zst"), &a.requests)?;
    }
    if with_sessions {
        write_jsonl_zst(&dir.join("sessions.jsonl.zst"), &a.sessions)?;
    }
    if with_flows {
        write_jsonl_zst(&dir.join("flows.jsonl.zst"), &a.flows)?;
    }
    Ok(())
}

/// The sub-window boundaries of [t_warm, t_end) (availability.md §5): b_k = t_warm + kΔ for
/// every k with b_k < t_end, then t_end, keeping only boundaries strictly greater than the
/// previous one (a Δ below the spacing of doubles near t_warm rounds several b_k together);
/// empty when t_end ≤ t_warm. No zero-width item, and the item count is exact in floating point
/// (`tools/common/outputs_schema.subwindow_bounds`).
pub(crate) fn subwindow_bounds(t_warm: Time, t_end: Time, delta: f64) -> Vec<Time> {
    let at = |k: usize| t_warm + k as f64 * delta;
    let mut n = ((t_end - t_warm) / delta).ceil().max(0.0) as usize;
    while n > 0 && at(n - 1) >= t_end {
        n -= 1;
    }
    while at(n) < t_end {
        n += 1;
    }
    if n == 0 {
        return Vec::new();
    }
    let mut b: Vec<Time> = (0..n).map(at).chain(std::iter::once(t_end)).collect();
    b.dedup(); // non-decreasing, so this keeps the strictly increasing boundaries
    b
}

/// Per-period costs and units ([`Driver::periods`]).
pub(crate) struct Periods {
    pub bills: Vec<Bill>,
    pub counted: Vec<u64>,
    pub slo: Vec<Vec<u64>>,
}

/// One `[a, b)` segment of an instance's `fleet_mix` indicators (the instance is alive on it).
struct FleetSeg {
    a: Time,
    b: Time,
    /// Counts toward D(R)'s committed capacity (availability.md §3.5.3).
    deficit: bool,
    /// In the realized-spot-share denominator: active, `Serving`, no notice, not draining.
    serving: bool,
    spot: bool,
    /// Launched as an on-demand fallback (`od_fallback_instance_s`).
    fallback: bool,
}

/// ∫_{lo}^{hi} max(0, n − #{segments covering t}) dt.
pub(crate) fn integrate_deficit(n: f64, segs: &[(f64, f64)], lo: Time, hi: Time) -> f64 {
    if hi <= lo {
        return 0.0;
    }
    let mut ev: Vec<(f64, i64)> = Vec::new();
    for &(a, b) in segs {
        let (a, b) = (a.max(lo), b.min(hi));
        if b > a {
            ev.push((a, 1));
            ev.push((b, -1));
        }
    }
    ev.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
    let (mut t, mut c, mut acc) = (lo, 0i64, 0.0);
    for (x, d) in ev {
        if x > t {
            acc += (n - c as f64).max(0.0) * (x - t);
            t = x;
        }
        c += d;
    }
    if hi > t {
        acc += (n - c as f64).max(0.0) * (hi - t);
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hist_buckets() {
        let mut h = LogHist::default();
        assert_eq!(h.counts.len(), 213);
        h.add(5e-5);
        h.add(1e-4);
        h.add(2e-4);
        h.add(9999.0);
        h.add(1e4);
        h.add(f64::INFINITY);
        assert_eq!(h.under, 1);
        assert_eq!(h.over, 2);
        assert_eq!(h.counts[0], 1);
        assert_eq!(h.counts[8], 1); // one octave up
        assert_eq!(h.counts[212], 1);
    }
}
