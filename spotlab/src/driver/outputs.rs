//! Run outputs v1 writers (schemas §6.7; source of truth `tools/common/outputs_schema.py`):
//! the Parquet tables of the output level and `outputs.json`, written after the run from the
//! [`super::observe::Observer`] and the driver's own records.
//!
//! Parquet: zstd level 3, row groups of at most 65,536 rows, statistics on (page level, the
//! default), dictionary encoding for `dict` columns only, `DELTA_BINARY_PACKED` for integer
//! columns, `BYTE_STREAM_SPLIT` for float columns, no wall-clock metadata (byte-deterministic).

use std::path::Path;
use std::sync::Arc;

use arrow_array::{
    ArrayRef, BooleanArray, Float32Array, Float64Array, ListArray, RecordBatch, StringArray,
    StructArray, UInt16Array, UInt32Array, UInt64Array, UInt8Array,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field, Fields, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::file::properties::WriterProperties;
use parquet::schema::types::ColumnPath;
use serde_json::{json, Value};
use spotlab_core::{Bill, InstanceId, LossCause, ReplicaState, Role, Time};

use super::buffer::{LReq, Status};
use super::observe::{bin_slice, Level, ROLE_NAMES};
use super::record::{metrics, recovery_path, slo_mask, status_str};
use super::readout::{ReplicaEventRec, RoleDetectStats, RoleReplicaSummary, RuntimeReadout};
use super::{Driver, Workload};

pub const OUTPUTS_SCHEMA: &str = "outputs.v3";
pub const INSTANCE_EVENTS_FILTER: &str = "used_pools.v2";
pub const COST_ATTRIBUTION: &str = "final_bill_split.v1";

// ---------------------------------------------------------------------------------------------
// table builder

/// Columns of one table, in schema order.
#[derive(Default)]
pub(super) struct Table {
    fields: Vec<Field>,
    arrays: Vec<ArrayRef>,
    dict: Vec<String>,
}

pub(super) fn sat16(x: u64) -> u16 {
    x.min(u64::from(u16::MAX)) as u16
}

fn sat32(x: u64) -> u32 {
    x.min(u64::from(u32::MAX)) as u32
}

impl Table {
    pub(super) fn col(&mut self, name: &str, nullable: bool, a: ArrayRef) {
        debug_assert!(nullable || a.null_count() == 0, "{name}: nulls in a non-nullable column");
        self.fields.push(Field::new(name, a.data_type().clone(), nullable));
        self.arrays.push(a);
    }
    pub(super) fn u8(&mut self, n: &str, v: Vec<u8>) {
        self.col(n, false, Arc::new(UInt8Array::from(v)));
    }
    pub(super) fn u16(&mut self, n: &str, v: Vec<u16>) {
        self.col(n, false, Arc::new(UInt16Array::from(v)));
    }
    pub(super) fn u16n(&mut self, n: &str, v: Vec<Option<u16>>) {
        self.col(n, true, Arc::new(UInt16Array::from(v)));
    }
    pub(super) fn u32(&mut self, n: &str, v: Vec<u32>) {
        self.col(n, false, Arc::new(UInt32Array::from(v)));
    }
    pub(super) fn u32n(&mut self, n: &str, v: Vec<Option<u32>>) {
        self.col(n, true, Arc::new(UInt32Array::from(v)));
    }
    pub(super) fn u64(&mut self, n: &str, v: Vec<u64>) {
        self.col(n, false, Arc::new(UInt64Array::from(v)));
    }
    pub(super) fn u64n(&mut self, n: &str, v: Vec<Option<u64>>) {
        self.col(n, true, Arc::new(UInt64Array::from(v)));
    }
    pub(super) fn f32(&mut self, n: &str, v: Vec<f32>) {
        self.col(n, false, Arc::new(Float32Array::from(v)));
    }
    pub(super) fn f32n(&mut self, n: &str, v: Vec<Option<f32>>) {
        self.col(n, true, Arc::new(Float32Array::from(v)));
    }
    pub(super) fn f64(&mut self, n: &str, v: Vec<f64>) {
        self.col(n, false, Arc::new(Float64Array::from(v)));
    }
    pub(super) fn f64n(&mut self, n: &str, v: Vec<Option<f64>>) {
        self.col(n, true, Arc::new(Float64Array::from(v)));
    }
    pub(super) fn boolean(&mut self, n: &str, v: Vec<bool>) {
        self.col(n, false, Arc::new(BooleanArray::from(v)));
    }
    pub(super) fn booln(&mut self, n: &str, v: Vec<Option<bool>>) {
        self.col(n, true, Arc::new(BooleanArray::from(v)));
    }
    pub(super) fn string(&mut self, n: &str, v: Vec<&str>) {
        self.col(n, false, Arc::new(StringArray::from(v)));
    }
    pub(super) fn stringn(&mut self, n: &str, v: Vec<Option<&str>>) {
        self.col(n, true, Arc::new(StringArray::from(v)));
    }
    /// A `dict` column: UTF-8, dictionary-encoded in the file.
    pub(super) fn dict(&mut self, n: &str, v: Vec<&str>) {
        self.dict.push(n.to_string());
        self.string(n, v);
    }
    pub(super) fn dictn(&mut self, n: &str, v: Vec<Option<&str>>) {
        self.dict.push(n.to_string());
        self.stringn(n, v);
    }
    /// `list<u32>` with a non-null `item` child.
    pub(super) fn list_u32(&mut self, n: &str, v: Vec<&[u32]>) {
        let offsets = OffsetBuffer::<i32>::from_lengths(v.iter().map(|x| x.len()));
        let values = UInt32Array::from(v.iter().flat_map(|x| x.iter().copied()).collect::<Vec<u32>>());
        let item = Arc::new(Field::new("item", DataType::UInt32, false));
        let a = ListArray::try_new(item, offsets, Arc::new(values), None).expect("list<u32>");
        self.col(n, false, Arc::new(a));
    }

    pub(super) fn list_u64(&mut self, name: &str, child_nullable: bool, lists: Vec<Vec<Option<u64>>>) {
        let offsets = OffsetBuffer::<i32>::from_lengths(lists.iter().map(Vec::len));
        let values = UInt64Array::from(lists.into_iter().flatten().collect::<Vec<_>>());
        let item = Arc::new(Field::new("item", DataType::UInt64, child_nullable));
        let array = ListArray::try_new(item, offsets, Arc::new(values), None).expect("list<u64>");
        self.col(name, false, Arc::new(array));
    }

    pub(super) fn rows(&self) -> usize {
        self.arrays.first().map_or(0, |a| a.len())
    }

    /// The writer properties of the module doc, and the table as one batch.
    pub(super) fn into_batch(self) -> Result<(Arc<Schema>, RecordBatch, WriterProperties), String> {
        let mut props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(ZstdLevel::try_new(3).map_err(|e| e.to_string())?))
            .set_max_row_group_row_count(Some(65_536))
            .set_dictionary_enabled(false);
        for f in &self.fields {
            let col = ColumnPath::from(f.name().as_str());
            props = match f.data_type() {
                DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => {
                    props.set_column_encoding(col, Encoding::DELTA_BINARY_PACKED)
                }
                DataType::Float32 | DataType::Float64 => {
                    props.set_column_encoding(col, Encoding::BYTE_STREAM_SPLIT)
                }
                DataType::Utf8 if self.dict.contains(f.name()) => {
                    props.set_column_dictionary_enabled(col, true)
                }
                _ => props,
            };
        }
        let schema = Arc::new(Schema::new(self.fields));
        let batch = RecordBatch::try_new(schema.clone(), self.arrays).map_err(|e| e.to_string())?;
        Ok((schema, batch, props.build()))
    }

    /// Writes the table; returns (rows, bytes).
    fn write(self, path: &Path) -> Result<(u64, u64), String> {
        let rows = self.rows() as u64;
        let (schema, batch, props) = self.into_batch().map_err(|e| format!("{}: {e}", path.display()))?;
        let f = std::fs::File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut w = ArrowWriter::try_new(f, schema, Some(props))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        w.write(&batch).map_err(|e| format!("{}: {e}", path.display()))?;
        w.close().map_err(|e| format!("{}: {e}", path.display()))?;
        let bytes = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
        Ok((rows, bytes))
    }
}

/// `(copy, req_id)` of a runtime request id; `copy` > u32::MAX is a writer error.
pub(super) fn split_id(id: &str) -> Result<(u32, &str), String> {
    let (c, r) = Driver::split_req(id);
    let c = c.ok_or_else(|| format!("request id {id:?} is not \"<copy>/<req_id>\""))?;
    let c = u32::try_from(c).map_err(|_| format!("request id {id:?}: copy > u32::MAX"))?;
    Ok((c, r))
}

fn opt32(x: Option<f64>) -> Option<f32> {
    x.map(|v| v as f32)
}

// ---------------------------------------------------------------------------------------------
// tables

impl Driver {
    fn sim_end(&self) -> f64 {
        self.obs.sim_end.unwrap_or(self.now)
    }

    /// Leader of the replica holding request `r`'s final attempt (schemas §6.7.2 `worker`).
    fn req_worker(&self, r: &LReq) -> Option<u32> {
        match r.status {
            Status::Rejected => None,
            Status::InEngine => self
                .engine
                .request_worker(&r.id.0)
                .map(|w| self.obs.leader_of(w.0))
                .or(r.obs.worker()),
            _ => r.obs.worker(),
        }
    }

    fn requests_table(&self) -> Result<Table, String> {
        let p = &self.p;
        let sessions = matches!(self.workload, Workload::Sessions(_));
        let sim_end = self.sim_end();
        let mut order: Vec<(u32, &str, usize)> = Vec::with_capacity(self.buf.reqs.len());
        for (i, r) in self.buf.reqs.iter().enumerate() {
            let (c, id) = split_id(&r.id.0)?;
            order.push((c, id, i));
        }
        order.sort_by(|a, b| (a.0, a.1.as_bytes()).cmp(&(b.0, b.1.as_bytes())));
        let reqs: Vec<&LReq> = order.iter().map(|o| &self.buf.reqs[o.2]).collect();
        let ms: Vec<_> = reqs.iter().map(|r| metrics(r)).collect();
        let rejected = |r: &LReq| r.status == Status::Rejected;
        let done = |r: &LReq| r.status == Status::Completed;
        let rel = |r: &LReq, t: Option<f64>| t.map(|t| (t - r.release_t) as f32);
        let mut t = Table::default();
        t.u32("copy", order.iter().map(|o| o.0).collect());
        t.string("req_id", order.iter().map(|o| o.1).collect());
        t.dictn(
            "unit",
            reqs.iter()
                .map(|r| sessions.then(|| Driver::split_req(&r.unit.0).1))
                .collect(),
        );
        t.dictn("thread", reqs.iter().map(|r| r.thread.as_deref()).collect());
        t.dictn("model", reqs.iter().map(|r| r.model.as_deref()).collect());
        t.boolean("streaming", reqs.iter().map(|r| r.streaming).collect());
        t.dictn("class", reqs.iter().map(|_| None).collect());
        t.f64("release_s", reqs.iter().map(|r| r.release_t).collect());
        t.boolean("counted", reqs.iter().map(|r| r.counted).collect());
        t.dict("status", reqs.iter().map(|r| status_str(r)).collect());
        t.f32n(
            "final_s",
            reqs.iter()
                .map(|r| (!done(r)).then(|| (r.final_t.unwrap_or(sim_end) - r.release_t) as f32))
                .collect(),
        );
        t.u16("attempts", reqs.iter().map(|r| sat16(u64::from(r.attempts))).collect());
        t.u32("input_tokens", reqs.iter().map(|r| r.input_tokens).collect());
        t.u32("output_tokens", reqs.iter().map(|r| r.output_tokens).collect());
        t.u32("delivered_tokens", reqs.iter().map(|r| r.delivered).collect());
        // A rejection pushes a 0 for the refused attempt (completion path): not an attempt.
        t.list_u32(
            "cached_tokens",
            reqs.iter()
                .map(|r| {
                    let c = &r.cached_per_attempt[..];
                    if rejected(r) && !c.is_empty() {
                        &c[..c.len() - 1]
                    } else {
                        c
                    }
                })
                .collect(),
        );
        t.u32n(
            "decode_cached_tokens",
            reqs.iter().map(|r| r.obs.decode_cached().filter(|_| done(r))).collect(),
        );
        t.f32n(
            "ttft_s",
            reqs.iter().zip(&ms).map(|(r, m)| opt32(m.ttft.filter(|_| !rejected(r)))).collect(),
        );
        t.f32n("tpot_s", ms.iter().map(|m| opt32(m.tpot)).collect());
        t.f32n(
            "max_gap_s",
            reqs.iter().zip(&ms).map(|(r, m)| opt32(m.max_gap.filter(|_| !rejected(r)))).collect(),
        );
        t.f32n("e2e_s", reqs.iter().zip(&ms).map(|(r, m)| opt32(m.e2e.filter(|_| done(r)))).collect());
        t.u16n(
            "stall_count",
            reqs.iter()
                .map(|r| p.stall_g_s.is_finite().then(|| sat16(u64::from(r.stall_count))))
                .collect(),
        );
        t.u16n(
            "num_preemptions",
            reqs.iter()
                .map(|r| r.obs.num_preemptions().filter(|_| done(r)).map(|n| sat16(u64::from(n))))
                .collect(),
        );
        t.f32n("buffer_s", reqs.iter().map(|r| rel(r, r.obs.first_submit_t())).collect());
        t.f32n("lost_s", reqs.iter().map(|r| r.obs.lost_s()).collect());
        // A rejected request never reached a replica (schemas §6.7.2 null rules).
        t.f32n(
            "first_sched_s",
            reqs.iter().map(|r| r.obs.first_sched_s().filter(|_| !rejected(r))).collect(),
        );
        t.f32n(
            "sched_s",
            reqs.iter().map(|r| r.obs.sched_s().filter(|_| !rejected(r))).collect(),
        );
        t.f32n(
            "prefill_done_s",
            reqs.iter().map(|r| r.obs.prefill_done_s().filter(|_| done(r))).collect(),
        );
        t.f32n(
            "handoff_done_s",
            reqs.iter().map(|r| r.obs.handoff_done_s().filter(|_| done(r))).collect(),
        );
        let workers: Vec<Option<u32>> = reqs.iter().map(|r| self.req_worker(r)).collect();
        let inst = |w: Option<u32>| w.and_then(|w| self.obs.inst_of_leader(w)).map(|i| i.0);
        t.u64n("instance", workers.iter().map(|&w| inst(w)).collect());
        t.u32n("worker", workers.clone());
        let pw: Vec<Option<u32>> = reqs
            .iter()
            .map(|r| r.obs.prefill_worker().filter(|_| self.obs.pd && !rejected(r)))
            .collect();
        t.u64n("prefill_instance", pw.iter().map(|&w| inst(w)).collect());
        t.u32n("prefill_worker", pw);
        // recovery: list<struct<t_s f64, kind string, instance u64?>> (non-null items).
        {
            let marks: Vec<&super::buffer::RecoveryMark> = reqs.iter().flat_map(|r| r.recovery.iter()).collect();
            let fields = Fields::from(vec![
                Field::new("t_s", DataType::Float64, false),
                Field::new("kind", DataType::Utf8, false),
                Field::new("instance", DataType::UInt64, true),
            ]);
            let children: Vec<ArrayRef> = vec![
                Arc::new(Float64Array::from(marks.iter().map(|m| m.t).collect::<Vec<_>>())),
                Arc::new(StringArray::from(marks.iter().map(|m| m.kind).collect::<Vec<_>>())),
                Arc::new(UInt64Array::from(marks.iter().map(|m| m.instance.map(|i| i.0)).collect::<Vec<_>>())),
            ];
            let st = StructArray::try_new(fields.clone(), children, None).map_err(|e| e.to_string())?;
            let offsets = OffsetBuffer::<i32>::from_lengths(reqs.iter().map(|r| r.recovery.len()));
            let item = Arc::new(Field::new("item", DataType::Struct(fields), false));
            let a = ListArray::try_new(item, offsets, Arc::new(st), None).map_err(|e| e.to_string())?;
            t.col("recovery", false, Arc::new(a));
        }
        t.dictn("recovery_path", reqs.iter().map(|r| recovery_path(r, &self.insts)).collect());
        let sum_or_null = |v: &[f64]| (!v.is_empty()).then(|| v.iter().sum::<f64>() as f32);
        t.f32n("migration_queue_s", reqs.iter().map(|r| sum_or_null(&r.migration_queue_s)).collect());
        t.f32n("migration_pause_s", reqs.iter().map(|r| sum_or_null(&r.migration_pause_s)).collect());
        t.u64n(
            "migration_bytes",
            reqs.iter()
                .map(|r| (!r.migration_bytes.is_empty()).then(|| r.migration_bytes.iter().sum()))
                .collect(),
        );
        for l in &p.slos {
            let v = reqs.iter().zip(&ms).map(|(r, m)| slo_mask(r, m, l)).collect();
            t.u8(&format!("slo_fail_{}", l.name), v);
        }
        Ok(t)
    }

    fn sessions_table(&self) -> Result<Table, String> {
        let (req_ok, masks) = self.req_ok_masks();
        let units = self.units(&req_ok, &masks);
        let mut rows: Vec<(u32, &str, &super::record::Unit)> = Vec::new();
        for u in &units {
            let Some(rec) = &u.session else { continue };
            let c = u32::try_from(rec.draw).map_err(|_| format!("session {}: draw > u32::MAX", rec.unit.0))?;
            rows.push((c, Driver::split_req(&rec.unit.0).1, u));
        }
        rows.sort_by(|a, b| (a.0, a.1.as_bytes()).cmp(&(b.0, b.1.as_bytes())));
        let recs: Vec<_> = rows.iter().map(|r| r.2.session.as_ref().unwrap()).collect();
        use spotlab_core::workload::sources::SessionStatus;
        let mut t = Table::default();
        t.u32("copy", rows.iter().map(|r| r.0).collect());
        t.string("unit", rows.iter().map(|r| r.1).collect());
        t.f64("start_s", recs.iter().map(|s| s.start).collect());
        t.u16("turns_total", recs.iter().map(|s| sat16(u64::from(s.n_turns))).collect());
        t.u16("turns_released", recs.iter().map(|s| sat16(u64::from(s.released))).collect());
        t.u16("turns_completed", recs.iter().map(|s| sat16(u64::from(s.completed))).collect());
        t.dict(
            "status",
            recs.iter()
                .map(|s| match s.status {
                    SessionStatus::Completed => "completed",
                    SessionStatus::Abandoned => "abandoned",
                    SessionStatus::Active => "censored",
                })
                .collect(),
        );
        t.f32n(
            "makespan_s",
            recs.iter()
                .map(|s| {
                    s.last_outcome_t
                        .filter(|_| s.status != SessionStatus::Active)
                        .map(|t| (t - s.start) as f32)
                })
                .collect(),
        );
        t.f32n("rec_makespan_s", recs.iter().map(|s| Some(s.rec_makespan_s as f32)).collect());
        t.boolean("counted", recs.iter().map(|s| s.counted).collect());
        for (k, l) in self.p.slos.iter().enumerate() {
            t.u8(&format!("slo_fail_{}", l.name), rows.iter().map(|r| r.2.mask[k]).collect());
        }
        Ok(t)
    }

    /// Per request (release order): SLO flags and `slo_fail` bitmasks per L.
    fn req_ok_masks(&self) -> (Vec<Vec<bool>>, Vec<Vec<u8>>) {
        let mut oks = Vec::with_capacity(self.buf.reqs.len());
        let mut masks = Vec::with_capacity(self.buf.reqs.len());
        for r in &self.buf.reqs {
            let m = metrics(r);
            let mask: Vec<u8> = self.p.slos.iter().map(|l| slo_mask(r, &m, l)).collect();
            oks.push(mask.iter().map(|&x| x == 0).collect());
            masks.push(mask);
        }
        (oks, masks)
    }

    fn flows_table(&self) -> Result<Table, String> {
        struct F<'a> {
            id: String,
            class: &'static str,
            src: String,
            dst: String,
            instance: Option<u64>,
            worker: Option<u32>,
            src_worker: Option<u32>,
            dst_instance: Option<u64>,
            req: Option<(u32, &'a str)>,
            bytes: u64,
            bytes_moved: Option<u64>,
            start: f64,
            end: Option<f64>,
            cancelled: bool,
            outcome: Option<&'static str>,
            via_nics: Option<bool>,
            deadline_t: Option<f64>,
            deadline_met: Option<bool>,
            slack: Option<f64>,
            slowdown: Option<f64>,
        }
        let mut v: Vec<F> = Vec::new();
        for f in &self.flows {
            v.push(F {
                id: f.id.clone(),
                class: f.class,
                src: f.src.clone(),
                dst: f.dst.clone(),
                instance: Some(f.instance.0),
                worker: f.worker.map(|w| self.obs.leader_of(w)),
                src_worker: None,
                dst_instance: None,
                req: None,
                bytes: f.bytes,
                bytes_moved: f.moved.or(f.end.map(|_| f.bytes)),
                start: f.start,
                end: f.end,
                cancelled: f.cancelled,
                outcome: None,
                via_nics: None,
                deadline_t: f.deadline_t,
                deadline_met: f.stat.and_then(|s| s.deadline_met),
                slack: f.stat.and_then(|s| s.slack_at_completion),
                slowdown: f.stat.map(|s| s.slowdown),
            });
        }
        let hos = self.handoff_flows();
        for (k, h) in hos.iter().enumerate() {
            let (src_l, dst_l) = (self.obs.leader_of(h.src_worker), self.obs.leader_of(h.dst_worker));
            let (si, di) = (self.obs.inst_of_leader(src_l), self.obs.inst_of_leader(dst_l));
            let name = |i: Option<InstanceId>| i.map_or("instance:?".to_string(), |i| format!("instance:{}", i.0));
            let delivered = h.outcome == Some("delivered");
            v.push(F {
                id: format!("ho:{}:{k}", h.request),
                class: "handoff",
                src: name(si),
                dst: name(di),
                instance: si.map(|i| i.0),
                worker: Some(dst_l),
                src_worker: Some(src_l),
                dst_instance: di.map(|i| i.0),
                req: Some(split_id(&h.request)?),
                bytes: h.bytes,
                bytes_moved: delivered.then_some(h.bytes),
                start: h.start,
                end: h.end,
                cancelled: h.outcome.is_some_and(|o| o != "delivered"),
                outcome: h.outcome,
                via_nics: Some(h.via_nics),
                deadline_t: h.deadline_t,
                deadline_met: h.deadline_met,
                slack: h.slack_at_completion,
                slowdown: h.slowdown,
            });
        }
        v.sort_by(|a, b| a.start.total_cmp(&b.start).then_with(|| a.id.as_bytes().cmp(b.id.as_bytes())));
        let mut t = Table::default();
        t.string("id", v.iter().map(|f| f.id.as_str()).collect());
        t.dict("class", v.iter().map(|f| f.class).collect());
        t.dict("src", v.iter().map(|f| f.src.as_str()).collect());
        t.dict("dst", v.iter().map(|f| f.dst.as_str()).collect());
        t.u64n("instance", v.iter().map(|f| f.instance).collect());
        t.u32n("worker", v.iter().map(|f| f.worker).collect());
        t.u32n("src_worker", v.iter().map(|f| f.src_worker).collect());
        t.u64n("dst_instance", v.iter().map(|f| f.dst_instance).collect());
        t.u32n("copy", v.iter().map(|f| f.req.map(|r| r.0)).collect());
        t.stringn("req_id", v.iter().map(|f| f.req.map(|r| r.1)).collect());
        t.u64("bytes", v.iter().map(|f| f.bytes).collect());
        t.u64n("bytes_moved", v.iter().map(|f| f.bytes_moved).collect());
        t.f64("start_s", v.iter().map(|f| f.start).collect());
        t.f64n("end_s", v.iter().map(|f| f.end).collect());
        t.boolean("cancelled", v.iter().map(|f| f.cancelled).collect());
        t.dictn("outcome", v.iter().map(|f| f.outcome).collect());
        t.booln("via_nics", v.iter().map(|f| f.via_nics).collect());
        t.f64n("deadline_t", v.iter().map(|f| f.deadline_t).collect());
        t.booln("deadline_met", v.iter().map(|f| f.deadline_met).collect());
        t.f32n("slack_at_completion", v.iter().map(|f| opt32(f.slack)).collect());
        t.f32n("slowdown", v.iter().map(|f| opt32(f.slowdown)).collect());
        Ok(t)
    }

    fn ts_fleet_table(&self, masks: &[Vec<u8>]) -> Table {
        let o = &self.obs;
        let p = &self.p;
        let iv: Vec<(f64, f64)> = o.fleet_rows.iter().map(|r| (r.t_lo, r.t_hi)).collect();
        let n = iv.len();
        let bin = |t: f64| bin_slice(&iv, t);
        let count = |v: &mut Vec<u64>, t: f64, x: u64| {
            if let Some(k) = bin(t) {
                v[k] += x;
            }
        };
        let z = || vec![0u64; n];
        let (mut arrivals, mut completions, mut failed, mut timeouts, mut drops, mut rejected) =
            (z(), z(), z(), z(), z(), z());
        let mut released_counted = z();
        let mut released_slo: Vec<Vec<u64>> = p.slos.iter().map(|_| z()).collect();
        for (r, mask) in self.buf.reqs.iter().zip(masks) {
            count(&mut arrivals, r.release_t, 1);
            if r.counted {
                count(&mut released_counted, r.release_t, 1);
                for (k, &m) in mask.iter().enumerate() {
                    if m == 0 {
                        count(&mut released_slo[k], r.release_t, 1);
                    }
                }
            }
            if let Some(t) = r.final_t {
                match r.status {
                    Status::Completed => count(&mut completions, t, 1),
                    Status::TimedOut => count(&mut timeouts, t, 1),
                    Status::Dropped => count(&mut drops, t, 1),
                    Status::Rejected => count(&mut rejected, t, 1),
                    _ => {}
                }
            }
            for m in r.recovery.iter().filter(|m| m.kind == "failed") {
                count(&mut failed, m.t, 1);
            }
        }
        let (mut notices, mut kills, mut launches) = (z(), z(), z());
        for e in &self.events {
            match e.kind {
                "notice" => count(&mut notices, e.t, 1),
                "kill" => count(&mut kills, e.t, 1),
                "launch" | "launch_scheduled" => count(&mut launches, e.t, 1),
                _ => {}
            }
        }
        let (mut begun, mut delivered, mut aborted) = (z(), z(), z());
        for a in &o.actions {
            match a.kind {
                "mig_begin" => count(&mut begun, a.t, 1),
                "mig_delivered" => count(&mut delivered, a.t, 1),
                "mig_aborted" => count(&mut aborted, a.t, 1),
                _ => {}
            }
        }
        let (mut bytes_wl, mut bytes_rec) = (z(), z());
        for f in self.flows.iter().filter(|f| !f.cancelled) {
            if let Some(e) = f.end {
                count(&mut bytes_wl, e, f.bytes);
            }
        }
        for &(t, b) in &self.mig_stats.delivered {
            count(&mut bytes_rec, t, b);
        }
        // Include warm-up charges, but exclude `t_end` even when the last bin includes its end.
        let mut transfer = vec![0.0f64; n];
        for (t, c) in self.transfer_charges(f64::NEG_INFINITY..p.t_end) {
            if let Some(k) = bin(t) {
                transfer[k] += c;
            }
        }
        let in_window: Vec<bool> = iv.iter().map(|&(a, b)| p.t_warm <= a && b <= p.t_end).collect();
        let nic = |c: usize| -> Vec<f32> {
            let mut prev = 0.0;
            o.fleet_rows
                .iter()
                .map(|r| {
                    let d = r.nic_cum[c] - prev;
                    prev = r.nic_cum[c];
                    d as f32
                })
                .collect()
        };
        let u32v = |v: Vec<u64>| v.into_iter().map(sat32).collect::<Vec<u32>>();
        let mut t = Table::default();
        t.f64("t_lo", iv.iter().map(|x| x.0).collect());
        t.f64("t_hi", iv.iter().map(|x| x.1).collect());
        t.f32("dt_s", iv.iter().map(|x| (x.1 - x.0) as f32).collect());
        t.boolean("in_window", in_window);
        t.u32("arrivals", u32v(arrivals));
        t.u32("completions", u32v(completions));
        t.u32("failed", u32v(failed));
        t.u32("timeouts", u32v(timeouts));
        t.u32("drops", u32v(drops));
        t.u32("rejected", u32v(rejected));
        t.u64("committed_tokens", o.fleet_rows.iter().map(|r| r.committed).collect());
        t.u32("released_counted", u32v(released_counted));
        for (l, v) in p.slos.iter().zip(released_slo) {
            t.u32(&format!("released_slo_{}", l.name), u32v(v));
        }
        t.u32("buffered", o.fleet_rows.iter().map(|r| sat32(r.buffered)).collect());
        t.u32("pending_resubmit", o.fleet_rows.iter().map(|r| sat32(r.pending_resubmit)).collect());
        // FlowClass::ALL order: handoff, rec, wl, offload.
        t.f32("nic_s_handoff", nic(0));
        t.f32("nic_s_rec", nic(1));
        t.f32("nic_s_wl", nic(2));
        t.f32("nic_s_offload", nic(3));
        t.u64("bytes_wl", bytes_wl);
        t.u64("bytes_rec", bytes_rec);
        t.f64("transfer_usd", transfer);
        t.u32("notices", u32v(notices));
        t.u32("kills", u32v(kills));
        t.u32("launches", u32v(launches));
        t.u32("mig_begun", u32v(begun));
        t.u32("mig_delivered", u32v(delivered));
        t.u32("mig_aborted", u32v(aborted));
        t
    }

    /// `final_bill_split.v1` (schemas §6.7.3): per role interval and role, the gross usage of
    /// every instance, plus each instance's settlement `bill(i, W) − Σ in-window gross` (top-up,
    /// refund, pricing-piece residue) in the in-window interval holding its end (or the last
    /// in-window interval when it ends at or after `t_end` or not at all). Returns
    /// `[row][role] = [serving, idle, standby, startup, noticed, refunded]`.
    pub(crate) fn role_costs(&self) -> Vec<[[f64; 6]; 3]> {
        let p = &self.p;
        let rows = &self.obs.role_rows;
        let iv: Vec<(f64, f64)> = rows.iter().map(|r| (r.t_lo, r.t_hi)).collect();
        let in_w = |&(a, b): &(f64, f64)| p.t_warm <= a && b <= p.t_end;
        let first_in = iv.iter().position(in_w);
        let last_in = iv.iter().rposition(in_w);
        let mut out = vec![[[0.0f64; 6]; 3]; iv.len()];
        let sim_end = self.sim_end();
        let cats = |b: &Bill| [b.serving, b.idle, b.standby, b.startup, b.noticed, b.refunded];
        let billing = &self.provider.billing;
        let pricing = self.provider.pricing.as_ref();
        for i in self.insts.values() {
            let Some(run) = i.phys.timeline.running_at else { continue };
            let k = super::observe::role_idx(i.role);
            let life_end = i.end.map_or(sim_end, |e| e.0);
            let mut sum_in = [0.0f64; 6];
            let start = iv.partition_point(|&(_, hi)| hi <= run);
            for (j, &(lo, hi)) in iv.iter().enumerate().skip(start) {
                if lo >= life_end && !(lo == life_end && j + 1 == iv.len() && hi == lo) {
                    break;
                }
                let g = cats(&billing.gross(&i.phys, (lo, hi), pricing));
                for c in 0..6 {
                    out[j][k][c] += g[c];
                    if in_w(&(lo, hi)) {
                        sum_in[c] += g[c];
                    }
                }
            }
            let b = cats(&self.bill(i, (p.t_warm, p.t_end)));
            let end = i.end.map(|e| e.0);
            let target = match end {
                Some(e) if e >= p.t_warm && e < p.t_end => bin_slice(&iv, e).filter(|&j| in_w(&iv[j])),
                Some(e) if e < p.t_warm => first_in,
                _ => last_in,
            };
            if let Some(j) = target {
                for c in 0..6 {
                    out[j][k][c] += b[c] - sum_in[c];
                }
            }
        }
        out
    }

    fn ts_role_table(&self) -> Table {
        let o = &self.obs;
        let roles = self.active_roles();
        let costs = self.role_costs();
        let rows: Vec<(usize, usize)> = (0..o.role_rows.len())
            .flat_map(|j| roles.iter().map(move |&k| (j, k)))
            .collect();
        let rr = |f: &dyn Fn(&super::observe::RoleRow, usize) -> u64| -> Vec<u16> {
            rows.iter().map(|&(j, k)| sat16(f(&o.role_rows[j], k))).collect()
        };
        let mut t = Table::default();
        t.f64("t_lo", rows.iter().map(|&(j, _)| o.role_rows[j].t_lo).collect());
        t.f64("t_hi", rows.iter().map(|&(j, _)| o.role_rows[j].t_hi).collect());
        t.dict("role", rows.iter().map(|&(_, k)| ROLE_NAMES[k]).collect());
        t.u16("inst_pending", rr(&|r, k| r.gauge[k].inst_pending));
        t.u16("inst_booting", rr(&|r, k| r.gauge[k].inst_booting));
        t.u16("inst_standby", rr(&|r, k| r.gauge[k].inst_standby));
        t.u16("inst_serving", rr(&|r, k| r.gauge[k].inst_serving));
        t.u16("inst_workers_killed", rr(&|r, k| r.gauge[k].inst_workers_killed));
        t.u16("inst_noticed", rr(&|r, k| r.gauge[k].inst_noticed));
        t.u16("replicas_serving", rr(&|r, k| r.gauge[k].replicas_serving));
        t.u16("replicas_starting", rr(&|r, k| r.gauge[k].replicas_starting));
        t.u16("replicas_standby", rr(&|r, k| r.gauge[k].replicas_standby));
        let g = |f: &dyn Fn(&super::observe::RoleGauge) -> u64| -> Vec<u32> {
            rows.iter().map(|&(j, k)| sat32(f(&o.role_rows[j].gauge[k]))).collect()
        };
        t.u32("running", g(&|x| x.running));
        t.u32("waiting", g(&|x| x.waiting));
        t.u32("inbound", g(&|x| x.inbound));
        t.f32n("kv_util_mean", rows.iter().map(|&(j, k)| opt32(o.role_rows[j].gauge[k].kv_util_mean)).collect());
        t.f32n("kv_util_max", rows.iter().map(|&(j, k)| opt32(o.role_rows[j].gauge[k].kv_util_max)).collect());
        t.u64("prefill_tokens", rows.iter().map(|&(j, k)| o.role_rows[j].acc[k].prefill).collect());
        t.u64("output_tokens", rows.iter().map(|&(j, k)| o.role_rows[j].acc[k].output).collect());
        t.f64("busy_s", rows.iter().map(|&(j, k)| o.role_rows[j].acc[k].busy).collect());
        let names = [
            "cost_serving_usd",
            "cost_idle_usd",
            "cost_standby_usd",
            "cost_startup_usd",
            "cost_noticed_usd",
            "cost_refunded_usd",
        ];
        for (c, n) in names.iter().enumerate() {
            t.f64(n, rows.iter().map(|&(j, k)| costs[j][k][c]).collect());
        }
        t.f64(
            "cost_total_usd",
            rows.iter()
                .map(|&(j, k)| {
                    let c = &costs[j][k];
                    c[0] + c[1] + c[2] + c[3] + c[4] - c[5]
                })
                .collect(),
        );
        t
    }

    fn ts_replica_table(&self) -> Table {
        let o = &self.obs;
        let rows: Vec<(f64, f64, &super::observe::RepRow)> = o
            .rep_rows
            .iter()
            .flat_map(|iv| iv.rows.iter().map(move |r| (iv.t_lo, iv.t_hi, r)))
            .collect();
        let mut t = Table::default();
        t.f64("t_lo", rows.iter().map(|r| r.0).collect());
        t.f64("t_hi", rows.iter().map(|r| r.1).collect());
        t.u32("worker", rows.iter().map(|r| r.2.worker).collect());
        t.u64("replica_id", rows.iter().map(|r| r.2.replica_id).collect());
        t.u16("member_slot", rows.iter().map(|r| r.2.slot).collect());
        t.u64("instance", rows.iter().map(|r| r.2.instance.0).collect());
        t.dict("role", rows.iter().map(|r| ROLE_NAMES[r.2.role]).collect());
        t.dict("state", rows.iter().map(|r| r.2.state).collect());
        t.u32n("running", rows.iter().map(|r| r.2.gauge.map(|g| sat32(g.0))).collect());
        t.u32n("waiting", rows.iter().map(|r| r.2.gauge.map(|g| sat32(g.1))).collect());
        t.u32n("inbound", rows.iter().map(|r| r.2.gauge.map(|g| sat32(g.2))).collect());
        t.f32n("kv_util", rows.iter().map(|r| r.2.gauge.map(|g| g.3 as f32)).collect());
        t.u32("iters", rows.iter().map(|r| sat32(r.2.acc.iters)).collect());
        // Pro-rata busy time, clamped to the interval length against float residue.
        t.f32("busy_s", rows.iter().map(|r| r.2.acc.busy.min(r.1 - r.0) as f32).collect());
        t.f32n(
            "batch_mean",
            rows.iter()
                .map(|r| (r.2.acc.iters > 0).then(|| (r.2.acc.batch_sum as f64 / r.2.acc.iters as f64) as f32))
                .collect(),
        );
        t.u32n(
            "batch_max",
            rows.iter().map(|r| (r.2.acc.iters > 0).then(|| sat32(r.2.acc.batch_max))).collect(),
        );
        t.u32("prefill_tokens", rows.iter().map(|r| sat32(r.2.acc.prefill)).collect());
        t.u32("output_tokens", rows.iter().map(|r| sat32(r.2.acc.output)).collect());
        t.u32("verify_tokens", rows.iter().map(|r| sat32(r.2.acc.verify)).collect());
        t.u32("preemptions", rows.iter().map(|r| sat32(r.2.acc.preempt)).collect());
        t.u32("admissions", rows.iter().map(|r| sat32(r.2.acc.admissions)).collect());
        t
    }

    fn actions_table(&self) -> Result<Table, String> {
        let a = &self.obs.actions;
        let reqs: Vec<Option<(u32, &str)>> =
            a.iter().map(|x| x.req.as_deref().map(split_id).transpose()).collect::<Result<_, _>>()?;
        let mut t = Table::default();
        t.f64("t_s", a.iter().map(|x| x.t).collect());
        t.dict("kind", a.iter().map(|x| x.kind).collect());
        t.u64n("instance", a.iter().map(|x| x.instance.map(|i| i.0)).collect());
        t.u64n("dst_instance", a.iter().map(|x| x.dst_instance.map(|i| i.0)).collect());
        t.u32n("worker", a.iter().map(|x| x.worker).collect());
        t.u32n("copy", reqs.iter().map(|r| r.map(|r| r.0)).collect());
        t.stringn("req_id", reqs.iter().map(|r| r.map(|r| r.1)).collect());
        t.u64n("mig_id", a.iter().map(|x| x.mig_id).collect());
        t.u64n("event_id", a.iter().map(|x| x.event_id.map(|e| e.0)).collect());
        t.u64n("bytes", a.iter().map(|x| x.bytes).collect());
        t.u32n("n", a.iter().map(|x| x.n.map(sat32)).collect());
        t.dictn("reason", a.iter().map(|x| x.reason).collect());
        t.dictn("policy", a.iter().map(|x| x.policy).collect());
        t.dictn("action", a.iter().map(|x| x.action).collect());
        Ok(t)
    }

    /// Writes the level's tables and `outputs.json` (last) into `dir` (schemas §6.7.1).
    /// `spotlab` is the producing build's sha (`SPOTLAB_GIT_SHA`).
    pub fn write_outputs(&self, dir: &Path, spotlab: &str) -> Result<(), String> {
        let level = self.obs.level;
        let sessions = matches!(self.workload, Workload::Sessions(_));
        let (_, masks) = self.req_ok_masks();
        let mut files = serde_json::Map::new();
        let mut put = |name: &str, schema: &str, t: Table| -> Result<(), String> {
            let (rows, bytes) = t.write(&dir.join(name))?;
            files.insert(name.into(), json!({ "rows": rows, "bytes": bytes, "schema": schema }));
            Ok(())
        };
        put("actions.parquet", "actions.v1", self.actions_table()?)?;
        put("ts_fleet.parquet", "ts_fleet.v1", self.ts_fleet_table(&masks))?;
        put("ts_role.parquet", "ts_role.v1", self.ts_role_table())?;
        if level >= Level::Standard {
            put("ts_replica.parquet", "ts_replica.v2", self.ts_replica_table())?;
            put("requests.parquet", "requests.v3", self.requests_table()?)?;
            if sessions {
                put("sessions.parquet", "sessions.v2", self.sessions_table()?)?;
            }
        }
        if level == Level::Full {
            put("flows.parquet", "flows.v2", self.flows_table()?)?;
        }
        put("replica_events.parquet", "replica_events.v1", replica_events_table(self.readout())?)?;
        // Per-pass tables (schemas §6.7.9): streamed during the run, closed at its end.
        for (name, entry) in &self.pass_files {
            files.insert(name.clone(), entry.clone());
        }
        let (f, r, rep) = level.dt();
        let roles: Vec<&str> = self.active_roles().iter().map(|&k| ROLE_NAMES[k]).collect();
        let slo_names: Vec<&str> = self.p.slos.iter().map(|l| l.name.as_str()).collect();
        let mut o = json!({
            "schema": OUTPUTS_SCHEMA, "level": level.as_str(),
            "workload_form": if sessions { "session" } else { "request" },
            "roles": roles, "slo_names": slo_names,
            "dt_s": { "fleet": f, "role": r, "replica": rep },
            "files": files,
            "instance_events_filter": INSTANCE_EVENTS_FILTER,
            "cost_attribution": COST_ATTRIBUTION,
            "spotlab": spotlab, "backfilled_from": Value::Null,
        });
        if !self.pass_files.is_empty() {
            o["passes"] = json!(true);
        }
        // Observer anomalies (schemas §6.7.1): present only when some count is nonzero.
        if self.obs.unknown_replica > 0 {
            o["anomalies"] = json!({ "unknown_replica": self.obs.unknown_replica });
        }
        super::record::write_json(&dir.join("outputs.json"), &o)
    }
}

// ---------------------------------------------------------------------------------------------
// replica history (outputs.v3, convergence.md §2(g)): written only through `RuntimeReadout`

pub(crate) fn state_str(s: ReplicaState) -> &'static str {
    match s {
        ReplicaState::Serving => "serving",
        ReplicaState::Orphaned => "orphaned",
        ReplicaState::Reconfiguring => "reconfiguring",
        ReplicaState::Retired => "retired",
    }
}

/// `replica_events.parquet` (`replica_events.v1`): every transition of every role, in emission
/// order (`seq`).
pub(super) fn replica_events_table(r: &dyn RuntimeReadout) -> Result<Table, String> {
    let events = r.replica_events();
    let mut t = Table::default();
    t.f64("t_s", events.iter().map(|e| e.time).collect());
    t.u64("seq", (0..events.len() as u64).collect());
    t.dict("role", events.iter().map(|e| e.role.as_str()).collect());
    t.u64("replica_id", events.iter().map(|e| e.key.replica.0 as u64).collect());
    t.u64("generation", events.iter().map(|e| e.key.generation).collect());
    t.u64("layout_id", events.iter().map(|e| e.layout.0).collect());
    t.dict("transition", events.iter().map(|e| e.transition).collect());
    t.dict("state", events.iter().map(|e| state_str(e.state)).collect());
    t.u32("p", events.iter().map(|e| sat32(e.width as u64)).collect());
    t.u32n("worker", events.iter().map(|e| e.worker).collect());
    t.list_u64("member_ids", false, events.iter().map(|e| e.members.iter().map(|m| Some(m.0)).collect()).collect());
    let mut instances = Vec::with_capacity(events.len());
    let mut pool_events = Vec::with_capacity(events.len());
    let mut failures = Vec::with_capacity(events.len());
    for e in events {
        match e.failure.as_ref().map(|f| &f.cause) {
            Some(LossCause::PhysicalLoss { victims, .. }) => {
                instances.push(victims.iter().map(|v| Some(v.instance.0)).collect());
                pool_events.push(victims.iter().map(|v| v.event.map(|id| id.0)).collect());
            }
            _ => {
                instances.push(Vec::new());
                pool_events.push(Vec::new());
            }
        }
        failures.push(e.failure.as_ref().map(serde_json::to_string).transpose().map_err(|e| e.to_string())?);
    }
    t.list_u64("causal_instance_ids", false, instances);
    t.list_u64("causal_event_ids", true, pool_events);
    t.stringn("failure_json", failures.iter().map(|f| f.as_deref()).collect());
    Ok(t)
}

/// Adds `role`'s replica-seconds over `[lo, hi]` to `s`, integrating `events` (each replica in the
/// state of its latest event until its next one, the last until `hi`): `orphaned_replica_s`,
/// `reconfiguring_replica_s`, `serving_replica_s_by_p` (by the width served) and
/// `degraded_replica_s` (those two plus serving below `s.planned_width`). Serving includes
/// ordinary drain until removal.
pub(crate) fn integrate_replica_events(events: &[ReplicaEventRec], role: Role, lo: Time, hi: Time, s: &mut RoleReplicaSummary) {
    let mut add = |e: &ReplicaEventRec, end: Time| {
        let dt = (end.min(hi) - e.time.max(lo)).max(0.0);
        match e.state {
            ReplicaState::Orphaned => s.orphaned_replica_s += dt,
            ReplicaState::Reconfiguring => s.reconfiguring_replica_s += dt,
            ReplicaState::Serving => *s.serving_replica_s_by_p.entry(e.width).or_default() += dt,
            // Retired by its policy (a make-before-break swap): gone, not degraded.
            ReplicaState::Retired => {}
        }
    };
    let mut last = std::collections::BTreeMap::new();
    for e in events.iter().filter(|e| e.role == role) {
        if let Some(prev) = last.insert(e.key.replica, e) {
            add(prev, e.time);
        }
    }
    for e in last.into_values() {
        add(e, hi);
    }
    let below: f64 = s.serving_replica_s_by_p.range(..s.planned_width).map(|(_, v)| v).sum();
    s.degraded_replica_s = s.orphaned_replica_s + s.reconfiguring_replica_s + below;
}

/// `summary.replicas`: `role -> RoleReplicaSummary` for every configured role.
pub(crate) fn replicas_summary(r: &dyn RuntimeReadout, end: Time) -> Value {
    Value::Object(
        r.roles()
            .into_iter()
            .map(|role| (role.as_str().to_string(), serde_json::to_value(r.role_replica_summary(role, end)).expect("summary")))
            .collect(),
    )
}

/// `summary.detection`: present exactly when some role has `detect_s > 0`; the counters summed
/// over roles plus `by_role` over every role.
pub(crate) fn detection_summary(stats: &std::collections::BTreeMap<Role, RoleDetectStats>) -> Option<Value> {
    if !stats.values().any(|s| s.detect_s > 0.0) {
        return None;
    }
    let sum = |f: fn(&RoleDetectStats) -> u64| stats.values().map(f).sum::<u64>();
    let by_role: serde_json::Map<String, Value> = stats
        .iter()
        .map(|(role, s)| (role.as_str().to_string(), serde_json::to_value(s).expect("stats")))
        .collect();
    Some(json!({
        "deferred_kills": sum(|s| s.deferred_kills),
        "routed_to_dead": sum(|s| s.routed_to_dead),
        "failed_at_detect": sum(|s| s.failed_at_detect),
        "by_role": by_role,
    }))
}

#[cfg(test)]
mod readout_tests {
    //! The outputs.v3 writers against a fixture [`RuntimeReadout`] (convergence.md §2(g)).
    use std::collections::BTreeMap;

    use arrow_array::Array;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use spotlab_core::{
        EventId, ExecutionKey, LayoutId, PhysicalLoss, PhysicalLossKind, ReplicaId, ReplicaLost,
    };

    use super::*;
    use crate::driver::readout::{MemberRow, PipeEnd, ReloadMode};

    #[derive(Default)]
    struct Fx {
        events: Vec<ReplicaEventRec>,
        stats: BTreeMap<Role, RoleDetectStats>,
        planned: BTreeMap<Role, usize>,
    }

    impl RuntimeReadout for Fx {
        fn roles(&self) -> Vec<Role> {
            self.planned.keys().copied().collect()
        }
        fn replica_events(&self) -> &[ReplicaEventRec] {
            &self.events
        }
        fn role_replica_summary(&self, role: Role, end: Time) -> RoleReplicaSummary {
            let mut s = RoleReplicaSummary { planned_width: self.planned[&role], reload: ReloadMode::LocalSurvivors, ..Default::default() };
            integrate_replica_events(&self.events, role, 0.0, end, &mut s);
            s
        }
        fn detect_stats(&self) -> BTreeMap<Role, RoleDetectStats> {
            self.stats.clone()
        }
        fn replica_members(&self) -> Vec<MemberRow> {
            Vec::new()
        }
        fn worker_execution(&self, _: u32) -> Option<ExecutionKey> {
            None
        }
        fn worker_instance(&self, _: u32, _: PipeEnd) -> Option<InstanceId> {
            None
        }
    }

    fn key(r: usize, g: u64) -> ExecutionKey {
        ExecutionKey { replica: ReplicaId(r), generation: g }
    }

    fn ev(t: f64, k: ExecutionKey, role: Role, tr: &'static str, st: ReplicaState, w: usize, worker: Option<u32>, m: &[u64]) -> ReplicaEventRec {
        ReplicaEventRec {
            time: t,
            key: k,
            role,
            transition: tr,
            state: st,
            width: w,
            layout: LayoutId(w as u64),
            worker,
            members: m.iter().map(|&i| InstanceId(i)).collect(),
            failure: None,
        }
    }

    /// A width-1 decode replica and a width-2 prefill replica that loses member 11 at t = 50 and
    /// restarts shrunk to width 1 at t = 70.
    fn fixture() -> Fx {
        use ReplicaState::*;
        let (a, b) = (Role::Prefill, Role::Decode);
        let mut lost = ev(50.0, key(0, 0), a, "invalidated", Orphaned, 2, Some(3), &[10, 11]);
        lost.failure = Some(ReplicaLost {
            role: a,
            failed_execution: Some(key(0, 0)),
            expected_repair: Some(key(0, 1)),
            cause: LossCause::PhysicalLoss {
                victims: vec![PhysicalLoss { instance: InstanceId(11), event: Some(EventId(7)), kind: PhysicalLossKind::ProviderKill }],
                head_lost: false,
            },
            failures: Vec::new(),
            lead_zero: true,
            occurred_at: 50.0,
            detect_at: 50.0,
        });
        let events = vec![
            ev(0.0, key(0, 0), a, "planned", Reconfiguring, 2, None, &[10, 11]),
            ev(0.0, key(1, 0), b, "planned", Reconfiguring, 1, None, &[20]),
            ev(10.0, key(0, 0), a, "attached", Reconfiguring, 2, Some(3), &[10, 11]),
            ev(10.0, key(1, 0), b, "attached", Reconfiguring, 1, Some(4), &[20]),
            ev(20.0, key(0, 0), a, "joined", Serving, 2, Some(3), &[10, 11]),
            ev(20.0, key(1, 0), b, "joined", Serving, 1, Some(4), &[20]),
            lost,
            ev(60.0, key(0, 1), a, "attached", Reconfiguring, 1, Some(5), &[10]),
            ev(70.0, key(0, 1), a, "joined", Serving, 1, Some(5), &[10]),
        ];
        Fx { events, planned: [(a, 2), (b, 1)].into(), ..Default::default() }
    }

    #[test]
    fn replica_events_table_every_role_and_width() {
        let fx = fixture();
        let dir = std::env::temp_dir().join(format!("spotlab-v3-events-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("replica_events.parquet");
        let (rows, _) = replica_events_table(&fx).unwrap().write(&path).unwrap();
        assert_eq!(rows, 9);
        let batch = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(&path).unwrap())
            .unwrap()
            .build()
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        let names: Vec<_> = batch.schema().fields().iter().map(|f| f.name().clone()).collect();
        assert_eq!(names, [
            "t_s", "seq", "role", "replica_id", "generation", "layout_id", "transition", "state", "p",
            "worker", "member_ids", "causal_instance_ids", "causal_event_ids", "failure_json",
        ]);
        let p = batch.column_by_name("p").unwrap().as_any().downcast_ref::<UInt32Array>().unwrap();
        assert_eq!(p.values().to_vec(), [2, 1, 2, 1, 2, 1, 2, 1, 1]);
        let fj = batch.column_by_name("failure_json").unwrap().as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(fj.null_count(), 8);
        let f: Value = serde_json::from_str(fj.value(6)).unwrap();
        assert_eq!(f["failed_execution"], json!({ "replica": 0, "generation": 0 }));
        assert!(f["failures"].is_array() && f["lead_zero"] == json!(true), "{f}");
        let victims = batch.column_by_name("causal_instance_ids").unwrap().as_any().downcast_ref::<ListArray>().unwrap();
        assert_eq!(victims.value(6).as_any().downcast_ref::<UInt64Array>().unwrap().values().to_vec(), [11]);
        assert_eq!(victims.value(0).len(), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn replica_summary_integrates_events_with_degraded_time() {
        let fx = fixture();
        let s = replicas_summary(&fx, 100.0);
        let pre = &s["prefill"];
        assert_eq!(pre["planned_width"], json!(2));
        // reconfiguring [0, 20) + [60, 70); orphaned [50, 60); serving P=2 [20, 50), P=1 [70, 100).
        assert_eq!(pre["reconfiguring_replica_s"], json!(30.0));
        assert_eq!(pre["orphaned_replica_s"], json!(10.0));
        assert_eq!(pre["serving_replica_s_by_p"], json!({ "1": 30.0, "2": 30.0 }));
        assert_eq!(pre["degraded_replica_s"], json!(70.0));
        assert_eq!(pre["reload"], json!("local_survivors"));
        assert!(pre.get("spotserve").is_none());
        let dec = &s["decode"];
        assert_eq!(dec["serving_replica_s_by_p"], json!({ "1": 80.0 }));
        assert_eq!(dec["degraded_replica_s"], json!(20.0));
        // Clipped to the window.
        let mut clipped = RoleReplicaSummary { planned_width: 1, ..Default::default() };
        integrate_replica_events(&fx.events, Role::Decode, 30.0, 40.0, &mut clipped);
        assert_eq!(clipped.serving_replica_s_by_p, [(1, 10.0)].into());
        assert_eq!(clipped.degraded_replica_s, 0.0);
    }

    #[test]
    fn detection_summary_present_iff_some_role_delays() {
        let mut stats: BTreeMap<Role, RoleDetectStats> =
            [(Role::Prefill, RoleDetectStats::default()), (Role::Decode, RoleDetectStats::default())].into();
        assert_eq!(detection_summary(&stats), None);
        let p = stats.get_mut(&Role::Prefill).unwrap();
        p.detect_s = 5.0;
        p.deferred_kills = 2;
        p.failed_at_detect = 3;
        stats.get_mut(&Role::Decode).unwrap().routed_to_dead = 4;
        let d = detection_summary(&stats).unwrap();
        assert_eq!(d["deferred_kills"], json!(2));
        assert_eq!(d["routed_to_dead"], json!(4));
        assert_eq!(d["failed_at_detect"], json!(3));
        assert_eq!(d["by_role"]["decode"], json!({ "detect_s": 0.0, "deferred_kills": 0, "routed_to_dead": 4, "failed_at_detect": 0 }));
        assert_eq!(d["by_role"]["prefill"]["detect_s"], json!(5.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::{tests::{run_drained_before_warm, run_partial_migration}, FlowRec};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use spotlab_core::provider::BYTES_PER_GB;

    /// Codex review of the drained-run fix, finding 2: a run that drains before t_warm still
    /// has in-window intervals (the series cover [0, sim_end] with sim_end >= t_end), so the
    /// role cost columns sum to the bill (the idle window [10, 100) is billed and settled), and
    /// a request rejected at t = 0 is counted in the fleet arrivals.
    #[test]
    fn a_run_drained_before_t_warm_keeps_its_costs_and_arrivals() {
        let d = run_drained_before_warm();
        let reqs = d.requests();
        assert_eq!(reqs.len(), 2);
        assert!(reqs.iter().all(|r| r.final_t.is_some_and(|t| t < 10.0)), "drained before t_warm");
        assert!(reqs.iter().any(|r| r.status == crate::driver::buffer::Status::Rejected && r.final_t == Some(0.0)));
        let sim_end = d.obs.sim_end.unwrap();
        assert_eq!(sim_end, 100.0);
        // The frozen rest is cut only at t_warm and t_end.
        let iv: Vec<(f64, f64)> = d.obs.role_rows.iter().map(|r| (r.t_lo, r.t_hi)).collect();
        assert!(iv.len() <= 3, "{iv:?}");
        assert_eq!(iv.last(), Some(&(10.0, 100.0)), "{iv:?}");
        // Review finding 3 (recovery reference): the ts_role replica-seconds over the window
        // include the frozen rest, as the summary occupancy does.
        let replica_s: f64 = d
            .obs
            .role_rows
            .iter()
            .map(|r| r.gauge[0].replicas_serving as f64 * (r.t_hi.min(100.0) - r.t_lo.max(10.0)).max(0.0))
            .sum();
        assert_eq!(replica_s, 90.0);
        let costs = d.role_costs();
        // In-window rows carry the bill (gross plus settlement); earlier rows only gross.
        let ts: f64 = costs
            .iter()
            .zip(&iv)
            .filter(|(_, &(lo, hi))| 10.0 <= lo && hi <= 100.0)
            .flat_map(|(r, _)| r.iter())
            .map(|c| c[..5].iter().sum::<f64>() - c[5])
            .sum();
        let bill = d.artifacts(false).summary["bill"]["total"].as_f64().unwrap();
        assert!(bill > 0.0 && (ts - bill).abs() < 1e-9 * bill, "ts_role costs {ts} vs bill {bill}");
        let path = std::env::temp_dir().join(format!("spotlab-drained-{}.parquet", std::process::id()));
        let (_, masks) = d.req_ok_masks();
        d.ts_fleet_table(&masks).write(&path).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let batch = ParquetRecordBatchReaderBuilder::try_new(file).unwrap().build().unwrap().next().unwrap().unwrap();
        std::fs::remove_file(path).unwrap();
        let col = |name| batch.column_by_name(name).unwrap().as_any().downcast_ref::<UInt32Array>().unwrap().values().iter().map(|&x| u64::from(x)).sum::<u64>();
        assert_eq!(col("arrivals"), 2);
        assert_eq!(col("rejected"), 1);
        assert_eq!(col("completions"), 1);
    }

    #[test]
    fn transfer_charges_agree_across_billing_views() {
        let mut d = run_partial_migration(1e8, 0.5, Level::Full);
        let edge = 5.25;
        d.p.avail_out.subwindow_s = Some(edge);
        let [(abort_t, migrated_bytes)] = d.mig_stats.aborted_moved.as_slice() else {
            panic!("expected one partial migration");
        };
        assert!(*migrated_bytes > 0 && *abort_t > edge);
        assert!(d.obs.actions.iter().any(|a| a.kind == "mig_frozen" && a.t < edge));

        // A recorded weight load starts in the first subwindow and is cancelled in the second.
        let loaded_bytes = 500_000_000;
        d.flows.push(FlowRec {
            id: "wl:test".into(),
            class: "wl",
            instance: InstanceId(0),
            src: "store".into(),
            dst: "instance:0".into(),
            worker: Some(0),
            bytes: 1_000_000_000,
            start: 4.5,
            end: Some(5.5),
            cancelled: true,
            deadline_t: None,
            stat: None,
            moved: Some(loaded_bytes),
        });
        let cost = |bytes: u64| bytes as f64 / BYTES_PER_GB * 0.02;
        let (load, migration) = (cost(loaded_bytes), cost(*migrated_bytes));
        let s = d.artifacts(false).summary;
        assert_eq!(s["bill"]["transfer"].as_f64(), Some(load + migration));
        assert_eq!(s["daily"][0]["cost"], s["bill"]["total"]);
        let windows = s["subwindows"]["items"].as_array().unwrap();
        let subwindow_charges: Vec<_> = windows
            .iter()
            .map(|w| w["bill"]["transfer"].as_f64().unwrap())
            .filter(|&usd| usd != 0.0)
            .collect();
        assert_eq!(windows[0]["bill"]["transfer"].as_f64(), Some(load));
        assert_eq!(windows[1]["bill"]["transfer"].as_f64(), Some(migration));
        assert_eq!(subwindow_charges, [load, migration]);

        let path = std::env::temp_dir().join(format!("spotlab-transfer-{}.parquet", std::process::id()));
        let (_, masks) = d.req_ok_masks();
        d.ts_fleet_table(&masks).write(&path).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let mut reader = ParquetRecordBatchReaderBuilder::try_new(file).unwrap().build().unwrap();
        let batch = reader.next().unwrap().unwrap();
        assert!(reader.next().is_none());
        drop(reader);
        std::fs::remove_file(path).unwrap();
        let column = |name| batch.column_by_name(name).unwrap().as_any().downcast_ref::<Float64Array>().unwrap();
        let charges: Vec<_> = column("t_lo")
            .values()
            .iter()
            .copied()
            .zip(column("transfer_usd").values().iter().copied())
            .filter(|&(_, usd)| usd != 0.0)
            .collect();
        assert_eq!(charges, [(4.0, load), (5.0, migration)]);
    }
}
