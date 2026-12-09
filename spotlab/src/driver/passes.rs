//! Per-pass tables (`spotlab-run --passes`, schemas §6.7.9), streamed to Parquet while the run
//! goes: every engine pass the driver absorbs is one `passes.parquet` row, its entries are
//! `pass_entries.parquet` rows and its stages are `pass_stages.parquet` rows (one at P = 1). Rows are buffered and written in batches of [`FLUSH`] rows (one row
//! group each, outputs.rs writer properties), so memory stays bounded however long the run.
//! Write-only: recording never changes the simulation.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use inference_lab::simulation::{IterationInfo, PassEntryEnd, PassStageTimes};
use parquet::arrow::ArrowWriter;
use serde_json::{json, Value};

use super::outputs::{sat16, split_id, Table};

/// Rows per written batch (= the outputs row-group size).
const FLUSH: usize = 65_536;

/// One streamed Parquet file.
struct Sink {
    name: &'static str,
    schema: &'static str,
    path: PathBuf,
    w: Option<ArrowWriter<File>>,
    rows: u64,
}

impl Sink {
    fn new(dir: &Path, name: &'static str, schema: &'static str) -> Self {
        Sink { name, schema, path: dir.join(name), w: None, rows: 0 }
    }

    /// Appends `t`; the first call (empty or not) creates the file with `t`'s schema.
    fn put(&mut self, t: Table) -> Result<(), String> {
        let n = t.rows();
        if n == 0 && self.w.is_some() {
            return Ok(());
        }
        let err = |e: &dyn std::fmt::Display| format!("{}: {e}", self.path.display());
        let (schema, batch, props) = t.into_batch().map_err(|e| err(&e))?;
        if self.w.is_none() {
            let f = File::create(&self.path).map_err(|e| err(&e))?;
            self.w = Some(ArrowWriter::try_new(f, schema, Some(props)).map_err(|e| err(&e))?);
        }
        let w = self.w.as_mut().expect("writer");
        w.write(&batch).map_err(|e| format!("{}: {e}", self.path.display()))?;
        self.rows += n as u64;
        Ok(())
    }

    /// Closes the file; returns its `outputs.json` `files` entry.
    fn close(self) -> Result<(String, Value), String> {
        let w = self.w.ok_or_else(|| format!("{}: never written", self.path.display()))?;
        w.close().map_err(|e| format!("{}: {e}", self.path.display()))?;
        let bytes = std::fs::metadata(&self.path).map_err(|e| e.to_string())?.len();
        Ok((self.name.to_string(), json!({ "rows": self.rows, "bytes": bytes, "schema": self.schema })))
    }
}

#[derive(Default)]
struct PassRows {
    pass: Vec<u64>,
    pool: Vec<u8>,
    worker: Vec<u32>,
    replica_id: Vec<u64>,
    start: Vec<f64>,
    end: Vec<f64>,
    entries: Vec<u16>,
    rows: Vec<u32>,
    seq: Vec<u64>,
    step: Vec<Option<u64>>,
}

#[derive(Default)]
struct EntryRows {
    pass: Vec<u64>,
    copy: Vec<u32>,
    req_id: Vec<String>,
    prefill: Vec<bool>,
    context_tokens: Vec<u32>,
    num_tokens: Vec<u32>,
    num_output: Vec<u16>,
    outcome: Vec<&'static str>,
}

#[derive(Default)]
struct StageRows {
    pass: Vec<u64>,
    stage: Vec<u16>,
    stages: Vec<u16>,
    tau: Vec<f64>,
    c_start: Vec<f64>,
    c_end: Vec<f64>,
    h_start: Vec<Option<f64>>,
    h_end: Vec<Option<f64>>,
    wire_bytes: Vec<Option<u64>>,
}

/// The three streamed per-pass tables of one run.
pub(crate) struct PassSink {
    next: u64,
    /// Next submission sequence per worker, for passes the engine reports without stage times.
    seqs: BTreeMap<u32, u64>,
    passes: (Sink, PassRows),
    entries: (Sink, EntryRows),
    stages: (Sink, StageRows),
}

impl PassSink {
    pub(crate) fn new(dir: &Path) -> Result<Self, String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        Ok(PassSink {
            next: 0,
            seqs: BTreeMap::new(),
            passes: (Sink::new(dir, "passes.parquet", "passes.v2"), PassRows::default()),
            entries: (Sink::new(dir, "pass_entries.parquet", "pass_entries.v1"), EntryRows::default()),
            stages: (Sink::new(dir, "pass_stages.parquet", "pass_stages.v1"), StageRows::default()),
        })
    }

    /// Records one retired pass of logical replica `replica_id`.
    pub(crate) fn record(&mut self, it: &IterationInfo, replica_id: u64) -> Result<(), String> {
        let pass = self.next;
        self.next += 1;
        // A pass without stage times (an engine that does not report them at P = 1) is its one
        // stage: the whole pass, no hop.
        let one;
        let t = match &it.stages {
            Some(t) => {
                self.seqs.insert(it.worker_id.0, t.seq + 1);
                &**t
            }
            None => {
                let seq = self.seqs.entry(it.worker_id.0).or_default();
                one = PassStageTimes {
                    seq: *seq,
                    step: None,
                    taus: vec![it.end_time - it.start_time],
                    compute: vec![(it.start_time, it.end_time)],
                    hops: Vec::new(),
                    wire_bytes: 0,
                };
                *seq += 1;
                &one
            }
        };
        let p = &mut self.passes.1;
        p.pass.push(pass);
        p.pool.push(it.pool.min(usize::from(u8::MAX)) as u8);
        p.worker.push(it.worker_id.0);
        p.replica_id.push(replica_id);
        // `start_s` is the submission (schemas §6.7.9); under single-stage async scheduling a
        // pass is submitted while the previous one computes, so it precedes compute_start_s.
        p.start.push(it.submitted_time);
        p.end.push(it.end_time);
        p.entries.push(sat16((it.progress.len() + it.dropped.len()) as u64));
        let rows: u64 = it.progress.iter().chain(it.dropped.iter().map(|d| &d.0)).map(|e| u64::from(e.num_tokens)).sum();
        p.rows.push(rows.min(u64::from(u32::MAX)) as u32);
        p.seq.push(t.seq);
        p.step.push(t.step);
        let e = &mut self.entries.1;
        let end = |k: PassEntryEnd| match k {
            PassEntryEnd::Stale => "stale",
            PassEntryEnd::Cancelled => "cancelled",
            PassEntryEnd::Wasted => "wasted",
            PassEntryEnd::Killed => "killed",
        };
        let flagged = it.progress.iter().map(|x| (x, "live")).chain(it.dropped.iter().map(|(x, k)| (x, end(*k))));
        for (x, outcome) in flagged {
            let (copy, req) = split_id(&x.request_id)?;
            e.pass.push(pass);
            e.copy.push(copy);
            e.req_id.push(req.to_string());
            e.prefill.push(x.was_prefill);
            e.context_tokens.push(x.context_tokens);
            e.num_tokens.push(x.num_tokens);
            e.num_output.push(sat16(u64::from(x.num_output)));
            e.outcome.push(outcome);
        }
        {
            let s = &mut self.stages.1;
            let width = sat16(t.taus.len() as u64);
            for (k, (&tau, &(c0, c1))) in t.taus.iter().zip(&t.compute).enumerate() {
                let hop = t.hops.get(k);
                s.pass.push(pass);
                s.stage.push(sat16(k as u64));
                s.stages.push(width);
                s.tau.push(tau);
                s.c_start.push(c0);
                s.c_end.push(c1);
                s.h_start.push(hop.map(|h| h.0));
                s.h_end.push(hop.map(|h| h.1));
                s.wire_bytes.push(hop.map(|_| t.wire_bytes));
            }
        }
        self.flush(false)
    }

    /// Writes every buffer holding at least [`FLUSH`] rows (all of them when `all`).
    fn flush(&mut self, all: bool) -> Result<(), String> {
        if all || self.passes.1.pass.len() >= FLUSH {
            let r = std::mem::take(&mut self.passes.1);
            let mut t = Table::default();
            t.u64("pass", r.pass);
            t.u8("pool", r.pool);
            t.u32("worker", r.worker);
            t.u64("replica_id", r.replica_id);
            t.f64("start_s", r.start);
            t.f64("end_s", r.end);
            t.u16("entries", r.entries);
            t.u32("rows", r.rows);
            t.u64("seq", r.seq);
            t.u64n("step", r.step);
            self.passes.0.put(t)?;
        }
        if all || self.entries.1.pass.len() >= FLUSH {
            let r = std::mem::take(&mut self.entries.1);
            let mut t = Table::default();
            t.u64("pass", r.pass);
            t.u32("copy", r.copy);
            t.dict("req_id", r.req_id.iter().map(String::as_str).collect());
            t.boolean("prefill", r.prefill);
            t.u32("context_tokens", r.context_tokens);
            t.u32("num_tokens", r.num_tokens);
            t.u16("num_output", r.num_output);
            t.dict("outcome", r.outcome);
            self.entries.0.put(t)?;
        }
        if all || self.stages.1.pass.len() >= FLUSH {
            let r = std::mem::take(&mut self.stages.1);
            let mut t = Table::default();
            t.u64("pass", r.pass);
            t.u16("stage", r.stage);
            t.u16("stages", r.stages);
            t.f64("tau_s", r.tau);
            t.f64("compute_start_s", r.c_start);
            t.f64("compute_end_s", r.c_end);
            t.f64n("hop_start_s", r.h_start);
            t.f64n("hop_end_s", r.h_end);
            t.u64n("wire_bytes", r.wire_bytes);
            self.stages.0.put(t)?;
        }
        Ok(())
    }

    /// Flushes and closes the three files; returns their `outputs.json` `files` entries.
    pub(crate) fn close(mut self) -> Result<Vec<(String, Value)>, String> {
        self.flush(true)?;
        [self.passes.0, self.entries.0, self.stages.0].into_iter().map(Sink::close).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_lab::simulation::WorkerId;

    /// Review finding 7a: a 2-stage pass killed during stage 0 (`cut_pass_at_kill`: the compute
    /// and hop logs cut at the kill) lists only its started stage, still declaring width 2,
    /// with no outbound hop. The validator accepts this prefix for a pass whose entries are all
    /// `killed` (schemas §6.7.9).
    #[test]
    fn killed_pass_lists_only_its_started_stages() {
        let dir = std::env::temp_dir().join(format!("spotlab-passes-killed-{}", std::process::id()));
        let mut sink = PassSink::new(&dir).unwrap();
        let it = IterationInfo {
            pool: 0,
            worker: 0,
            worker_id: WorkerId(3),
            start_time: 1.0,
            submitted_time: 1.0,
            end_time: 1.2,
            iteration_time: 0.2,
            batch_size: 0,
            bandwidth_util: 0.0,
            flops_util: 0.0,
            progress: Vec::new(),
            dropped: Vec::new(),
            stages: Some(Box::new(PassStageTimes {
                seq: 0,
                step: None,
                taus: vec![0.5, 0.5],
                compute: vec![(1.0, 1.2)],
                hops: Vec::new(),
                wire_bytes: 64,
            })),
        };
        sink.record(&it, 0).unwrap();
        let s = &sink.stages.1;
        assert_eq!((s.stage.clone(), s.stages.clone()), (vec![0], vec![2]));
        assert_eq!((s.h_start[0], s.h_end[0], s.wire_bytes[0]), (None, None, None));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
