//! Recorders and run artifacts (schemas §6): `summary.json`, `instances.jsonl`,
//! `instance_events.jsonl`, optional `requests.jsonl.zst`; `manifest.json` and `timing.json`
//! are written by the caller (`spotlab-run`).
//!
//! Delivered tokens come from completions plus `FailedRequest.request.num_output_tokens`, never
//! from `IterationInfo` (arch §8.1).

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use serde_json::{json, Value};
use spotlab_core::{Bill, Time};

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

/// Per-request derived metrics.
struct Metrics {
    ttft: Option<f64>,
    tpot: Option<f64>,
    e2e: Option<f64>,
}

fn metrics(r: &LReq) -> Metrics {
    let ttft = r.first_token_t.map(|f| f - r.release_t);
    let e2e = r.completion_t.map(|c| c - r.release_t);
    let tpot = match (r.first_token_t, r.completion_t) {
        (Some(f), Some(c)) if r.delivered > 1 => Some((c - f) / f64::from(r.delivered - 1)),
        _ => None,
    };
    Metrics { ttft, tpot, e2e }
}

/// Whether a completed request satisfies L. `max_gap_g_s` needs IL patch 11 (per-token
/// commits); until then it is not checked (INTEGRATION TODO).
fn slo_ok(r: &LReq, m: &Metrics, l: &SloConfig) -> bool {
    if r.status != Status::Completed {
        return false;
    }
    let ttft_max = l.ttft.a_s + l.ttft.b_s_per_input_token * f64::from(r.input_tokens);
    m.ttft.is_some_and(|t| t <= ttft_max) && m.tpot.is_none_or(|t| t <= l.tpot_max_s)
}

fn status_str(r: &LReq) -> &'static str {
    match r.status {
        Status::Completed => "completed",
        Status::TimedOut => "timed_out",
        Status::Dropped => "dropped",
        Status::Rejected => "rejected",
        Status::Pending | Status::InEngine | Status::HeldFailed => "censored",
    }
}

fn opt(x: Option<f64>) -> Value {
    x.map_or(Value::Null, |v| json!(v))
}

fn bill_json(b: &Bill) -> Value {
    json!({ "serving": b.serving, "idle": b.idle, "standby": b.standby, "startup": b.startup,
            "noticed": b.noticed, "refunded": b.refunded, "total": b.total })
}

/// Everything a run writes besides manifest/timing.
pub struct Artifacts {
    pub summary: Value,
    pub instances: Vec<Value>,
    pub instance_events: Vec<Value>,
    pub requests: Vec<Value>,
}

impl Driver {
    fn bill(&self, i: &Inst, w: (Time, Time)) -> Bill {
        self.provider
            .billing
            .bill(&i.phys, w, self.provider.pricing.as_ref())
    }

    /// Builds all artifacts from the finished run.
    pub fn artifacts(&self, with_requests: bool) -> Artifacts {
        let p = &self.p;
        let window = (p.t_warm, p.t_end);
        // ---- instances and bill
        let mut bill = Bill::default();
        let mut instances = Vec::new();
        let day = 86400.0;
        let n_days = ((p.t_end - p.t_warm) / day).ceil().max(1.0) as usize;
        let mut daily_cost = vec![0.0; n_days];
        let mut per_pool: BTreeMap<String, (f64, u64, u64)> = BTreeMap::new();
        for pk in &p.pool_universe {
            per_pool.insert(pk.to_string(), (0.0, 0, 0));
        }
        for i in self.insts.values() {
            let b = self.bill(i, window);
            bill.add(&b);
            for (d, c) in daily_cost.iter_mut().enumerate() {
                let w0 = p.t_warm + d as f64 * day;
                let w1 = (w0 + day).min(p.t_end);
                *c += self.bill(i, (w0, w1)).total;
            }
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
            instances.push(json!({
                "id": i.id().0, "pool": pk, "zone": i.pool().zone, "role": i.role.to_string(),
                "key_ns": i.key_ns().to_string(), "slot": i.phys.slot.slot,
                "market": i.phys.market.to_string(), "standby": i.launched_standby,
                "weights_resident": i.phys.weights_resident, "launched_s": i.launched_s,
                "running_s": opt(i.running_s), "ready_s": opt(i.ready_s),
                "promoted_s": opt(i.promoted_s), "noticed_s": opt(i.noticed.map(|n| n.0)),
                "deadline_s": opt(i.noticed.map(|n| n.1)), "ended_s": opt(i.end.map(|e| e.0)),
                "end_kind": end_kind, "initiator": initiator, "age_at_kill_s": opt(age),
                "cause_event_id": i.cause_event_id.map(|e| e.0),
                "cause_instance": i.cause_instance.map(|c| c.0),
                "bill": bill_json(&b), "il_workers": i.il_workers,
            }));
        }
        for (pool, ts) in &self.pool_event_times {
            let n = ts.iter().filter(|&&t| p.t_warm <= t && t < p.t_end).count() as u64;
            per_pool.entry(pool.to_string()).or_insert((0.0, 0, 0)).2 += n;
        }
        // ---- requests (open-loop: unit = request)
        let mut hist: [LogHist; 4] = Default::default(); // ttft, tpot, max_gap, e2e
        let names: Vec<&str> = p.slos.iter().map(|l| l.name.as_str()).collect();
        let mut n_slo = vec![0u64; names.len()];
        let mut daily_counted = vec![0u64; n_days];
        let mut daily_slo = vec![vec![0u64; names.len()]; n_days];
        let (mut n_counted, mut offered, mut completed_tokens) = (0u64, 0u64, 0u64);
        let (mut completed_units, mut delivered_counted) = (0u64, 0u64);
        let mut requests = Vec::new();
        for r in &self.buf.reqs {
            let m = metrics(r);
            let ok: Vec<bool> = p.slos.iter().map(|l| slo_ok(r, &m, l)).collect();
            if r.counted {
                n_counted += 1;
                offered += u64::from(r.input_tokens) + u64::from(r.output_tokens);
                let d = (((r.release_t - p.t_warm) / day).floor().max(0.0) as usize).min(n_days - 1);
                daily_counted[d] += 1;
                for (k, &o) in ok.iter().enumerate() {
                    if o {
                        n_slo[k] += 1;
                        daily_slo[d][k] += 1;
                    }
                }
                delivered_counted += u64::from(r.delivered);
                if r.status == Status::Completed {
                    completed_units += 1;
                    completed_tokens += u64::from(r.input_tokens) + u64::from(r.delivered);
                    if let Some(x) = m.ttft {
                        hist[0].add(x);
                    }
                    if let Some(x) = m.tpot {
                        hist[1].add(x);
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
                    "max_gap_s": Value::Null, "stall_count": Value::Null, "e2e_s": opt(m.e2e),
                    "status": status_str(r), "output_tokens_delivered": r.delivered,
                    "input_tokens": r.input_tokens, "cached_tokens_per_attempt": r.cached_per_attempt,
                    "recovery": recovery, "counted": r.counted, "slo_ok_by_L": slo_by,
                }));
            }
        }
        let cost = bill.total;
        let ratio = |num: f64, den: u64| if den > 0 { json!(num / den as f64) } else { Value::Null };
        let slo: serde_json::Map<String, Value> = names
            .iter()
            .zip(&n_slo)
            .map(|(n, &k)| {
                let q = if n_counted > 0 { k as f64 / n_counted as f64 } else { 0.0 };
                (n.to_string(), json!({ "n_slo": k, "n_slo_turns": k, "q": q }))
            })
            .collect();
        let last_partial = (p.t_end - p.t_warm) % day != 0.0;
        let daily: Vec<Value> = (0..n_days)
            .map(|d| {
                let by: serde_json::Map<String, Value> = names
                    .iter()
                    .enumerate()
                    .map(|(k, n)| (n.to_string(), json!(daily_slo[d][k])))
                    .collect();
                json!({ "day": d, "partial": d + 1 == n_days && last_partial,
                        "cost": daily_cost[d], "n_counted": daily_counted[d], "n_slo": by })
            })
            .collect();
        let per_pool: serde_json::Map<String, Value> = per_pool
            .into_iter()
            .map(|(k, (exp, losses, evs))| {
                (k, json!({ "exposure_instance_days": exp, "provider_losses": losses, "pool_events": evs }))
            })
            .collect();
        let summary = json!({
            "schema": "summary.v1", "window": [p.t_warm, p.t_end],
            "bill": bill_json(&bill),
            // INTEGRATION TODO (IL patch 4): transfer is billed per flow; no driver flows yet.
            "transfer_cost": 0.0,
            "n_counted": n_counted, "turns_counted": n_counted, "offered_tokens": offered,
            "completed_tokens": completed_tokens,
            "slo": slo,
            "secondary": { "usd_per_completed_unit": ratio(cost, completed_units),
                           "usd_per_delivered_token": ratio(cost, delivered_counted) },
            "daily": daily,
            "per_pool": per_pool,
            "hist": { "ttft": hist[0].to_json(), "tpot": hist[1].to_json(),
                      "max_gap": hist[2].to_json(), "e2e": hist[3].to_json() },
            "event": Value::Null,
        });
        let instance_events = self.events.iter().map(event_json).collect();
        Artifacts {
            summary,
            instances,
            instance_events,
            requests,
        }
    }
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

/// Writes summary.json, instances.jsonl, instance_events.jsonl and (if built) requests.jsonl.zst.
pub fn write_artifacts(dir: &Path, a: &Artifacts, with_requests: bool) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    write_json(&dir.join("summary.json"), &a.summary)?;
    write_jsonl(&dir.join("instances.jsonl"), &a.instances)?;
    write_jsonl(&dir.join("instance_events.jsonl"), &a.instance_events)?;
    if with_requests {
        write_jsonl_zst(&dir.join("requests.jsonl.zst"), &a.requests)?;
    }
    Ok(())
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
