//! `AisimPricer` (arch.md §8.5): IL's [`StepPricer`] backed by a compiled
//! AISim engine, with per-pass reporting for CP-bound roles.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

use rustc_hash::FxHashMap;

use aisim_core::perfmodel::engine::runtime::{Engine, IterationDispatch, PassReport};
use aisim_core::{ForwardPassMetrics, ScheduledRequestMetrics};
use inference_lab::compute::{CpCounters, RankBatch, StageEndOps, StepPricer};

/// Prices IL passes with AISim's compiled engine for one tuple.
pub struct AisimPricer {
    engine: Engine,
    dispatch: IterationDispatch,
    cp: Option<AtomicCpCounters>,
    memo: Mutex<PassMemo>,
}

/// A non-CP rank's whole encoding: `[num_prefill_requests,
/// sum_prefill_tokens, sum_prefill_kv_tokens, num_decode_requests,
/// sum_decode_kv_tokens]`. [`AisimPricer::metrics_of`] builds the
/// [`ForwardPassMetrics`] from these alone (every other field, the variance
/// floats included, is its default; `dp_rank` is the rank's position), so a
/// [`PassMemo`] key of them in rank order is exactly the AISim query.
type RankAggregates = [u32; 5];

/// Entries a [`PassMemo`] keeps before it clears: 7/8 of 2^20, so the table
/// never grows past 2^20 buckets (about 50 MiB with single-rank keys).
const PASS_MEMO_CAPACITY: usize = 917_504;

/// Exact memo of non-CP passes: encoded per-rank aggregates to AISim's
/// milliseconds. AISim's forward-pass pricing is a pure function of the
/// metrics (the engine is immutable; its own rank memo relies on the same
/// purity), so a hit returns the bits a call would. Only `Ok` results are
/// kept. CP pricers bypass it: they record per-pass counters.
///
/// Limitation: a hit does not call AISim, so it does not note AISim's
/// empirical-provenance tier the way AISim's own rank memo does on its hits.
/// After a hit, [`Engine::last_provenance`] reflects only the passes that
/// missed. Nothing in SpotLab reads provenance today; a caller that needs it
/// per pass must price through the engine directly.
#[derive(Default)]
struct PassMemo {
    map: FxHashMap<Box<[RankAggregates]>, f64>,
    /// The key being looked up, reused across calls.
    scratch: Vec<RankAggregates>,
}

#[derive(Default)]
struct AtomicCpCounters {
    priced_passes: AtomicU64,
    mix_plan_passes: AtomicU64,
    g1_rows: AtomicU64,
    se_cold_rows: AtomicU64,
    se_warm_rows: AtomicU64,
    mha_rows: AtomicU64,
    cold_short_moved: AtomicU64,
    head_corr_calls: AtomicU64,
    head_corr_floored: AtomicU64,
    se_floor_bound: AtomicU64,
}

impl AtomicCpCounters {
    fn record(&self, report: PassReport) {
        self.priced_passes.fetch_add(1, Relaxed);
        self.mix_plan_passes
            .fetch_add(report.mix_plan_passes, Relaxed);
        self.g1_rows.fetch_add(report.g1_rows, Relaxed);
        self.se_cold_rows.fetch_add(report.se_cold_rows, Relaxed);
        self.se_warm_rows.fetch_add(report.se_warm_rows, Relaxed);
        self.mha_rows.fetch_add(report.mha_rows, Relaxed);
        self.cold_short_moved
            .fetch_add(report.cold_short_moved, Relaxed);
        self.head_corr_calls
            .fetch_add(report.head_corr_calls, Relaxed);
        self.head_corr_floored
            .fetch_add(report.head_corr_floored, Relaxed);
        self.se_floor_bound
            .fetch_add(report.se_floor_bound, Relaxed);
    }

    fn snapshot(&self) -> CpCounters {
        CpCounters {
            priced_passes: self.priced_passes.load(Relaxed),
            mix_plan_passes: self.mix_plan_passes.load(Relaxed),
            g1_rows: self.g1_rows.load(Relaxed),
            se_cold_rows: self.se_cold_rows.load(Relaxed),
            se_warm_rows: self.se_warm_rows.load(Relaxed),
            mha_rows: self.mha_rows.load(Relaxed),
            cold_short_moved: self.cold_short_moved.load(Relaxed),
            head_corr_calls: self.head_corr_calls.load(Relaxed),
            head_corr_floored: self.head_corr_floored.load(Relaxed),
            se_floor_bound: self.se_floor_bound.load(Relaxed),
        }
    }
}

impl std::fmt::Debug for AisimPricer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AisimPricer")
            .field("dispatch", &dispatch_name(self.dispatch))
            .field("cp_rows", &self.cp.is_some())
            .finish_non_exhaustive()
    }
}

/// `"Operations{verify_width:1,mixed:true}"` and the like.
pub fn dispatch_name(dispatch: IterationDispatch) -> String {
    match dispatch {
        IterationDispatch::Unsupported => "Unsupported".to_owned(),
        IterationDispatch::WholeModel { sd_round } => format!("WholeModel{{sd_round:{sd_round}}}"),
        IterationDispatch::Operations {
            verify_width,
            mixed,
        } => format!("Operations{{verify_width:{verify_width},mixed:{mixed}}}"),
    }
}

impl AisimPricer {
    /// Loads a compiled spec (`tools/aisim_probe/compile_spec.py`, its
    /// `systems_path` cleared) against the AIC `systems_root`.
    pub fn from_spec_bytes(bytes: &[u8], systems_root: &Path) -> Result<Self, String> {
        let engine = Engine::from_spec_bytes(bytes, systems_root).map_err(|e| e.to_string())?;
        let dispatch = engine.iteration_dispatch();
        if matches!(dispatch, IterationDispatch::Unsupported) {
            return Err("compiled engine has no iteration dispatch (Unsupported)".into());
        }
        Ok(Self {
            engine,
            dispatch,
            cp: None,
            memo: Mutex::default(),
        })
    }

    pub fn from_spec_file(spec: &Path, systems_root: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(spec).map_err(|e| format!("read {}: {e}", spec.display()))?;
        Self::from_spec_bytes(&bytes, systems_root)
    }

    /// Enable row transport for a role bound to a `cp_tuple`, including DCP1.
    /// The caller establishes the role binding before enabling transport.
    pub fn with_cp_rows(mut self) -> Result<Self, String> {
        Self::check_cp_rows_dispatch(self.dispatch)?;
        self.cp.get_or_insert_with(AtomicCpCounters::default);
        Ok(self)
    }

    fn check_cp_rows_dispatch(dispatch: IterationDispatch) -> Result<(), String> {
        if !matches!(
            dispatch,
            IterationDispatch::Operations {
                verify_width: 1,
                ..
            }
        ) {
            return Err("CP row transport requires Operations dispatch with verify width 1".into());
        }
        Ok(())
    }

    pub fn dispatch(&self) -> IterationDispatch {
        self.dispatch
    }

    /// The AISim engine. Its provenance accumulator misses passes answered by
    /// the [`PassMemo`] (see there).
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// SPOTLAB: PP per-stage timing (pp.md §3.2). The embedding and `lm_head`
    /// ops of one decode step at the reference point
    /// ([`END_OPS_POINT`]), from AISim's per-op breakdown on this engine:
    /// `*_embedding` + `*_embedding_ar` (the vocab-parallel all-reduce, zero
    /// at TP 1) and `*_logits_gemm`. Queried once per tuple: AISim's logits
    /// GEMM is bandwidth-bound and its mixed step prices it at one row
    /// whatever the batch, and the embedding is at most ~0.2 ms (an 8k-token
    /// prefill), so a per-batch query would change `τ_s` by well under 1%
    /// while doubling the per-op walks. Sampling is not an AISim op and is
    /// not included.
    pub fn end_ops(&self) -> Result<StageEndOps, String> {
        let (b, isl, osl) = END_OPS_POINT;
        let ops = self
            .engine
            .decode_step_per_op(b, isl, osl, 1.0)
            .map_err(|e| format!("AISim per-op breakdown for PP stage extras: {e}"))?;
        let sum = |pred: &dyn Fn(&str) -> bool| -> (f64, usize) {
            ops.iter()
                .filter(|(name, ..)| pred(name))
                .fold((0.0, 0), |(t, n), (_, ms, ..)| (t + ms, n + 1))
        };
        let (embed_ms, n_embed) = sum(&|n| n.ends_with("_embedding") || n.ends_with("_embedding_ar"));
        let (lm_ms, n_lm) = sum(&|n| n.ends_with("_logits_gemm"));
        if n_embed == 0 || n_lm == 0 {
            return Err(format!(
                "AISim per-op breakdown has no embedding / logits_gemm op ({} ops); use \
                 [engine.scheduler.pipeline] stage_timing = \"equal\"",
                ops.len()
            ));
        }
        if !(embed_ms.is_finite() && embed_ms >= 0.0 && lm_ms.is_finite() && lm_ms >= 0.0) {
            return Err(format!("AISim end-stage ops: embedding {embed_ms} ms, lm_head {lm_ms} ms"));
        }
        Ok(StageEndOps {
            embedding_s: embed_ms / 1000.0,
            lm_head_s: lm_ms / 1000.0,
            source: format!(
                "AISim decode_step_per_op(b={b}, isl={isl}, osl={osl}): *_embedding + \
                 *_embedding_ar, *_logits_gemm; once per tuple; sampling not modeled (no AISim op)"
            ),
        })
    }

    /// For CP, carry exact aggregates and bucket-ordered per-request lists.
    /// Otherwise build the query as AISim replay's `rank_query` does
    /// (crates/core/src/python.rs ~1443).
    ///
    /// * Prefill: exact totals; KV = prefix tokens already in KV.
    /// * Decode, Operations: `B · v` rows at the integer mean context
    ///   (including the current token). `B` is the decode request count
    ///   (`decode_contexts.len()` when given, else `num_decode_requests / v`).
    ///   SPOTLAB: patch 16 (spec). AISim prices every decode request at the
    ///   compiled width whatever its scheduled width (trimmed drafts, an
    ///   unpadded hand-off), so only `B ≤ num_decode_requests ≤ B · v` is
    ///   checked.
    /// * Decode, WholeModel: `B` requests reading `Σ context − B`. Replay also
    ///   clamps this to the rank's KV bound, which IL does not expose; the
    ///   clamp is omitted (every tuple verified so far dispatches Operations).
    pub fn encode(&self, rank: &RankBatch) -> Result<ForwardPassMetrics, String> {
        Self::encode_rank(rank, self.dispatch, self.cp.is_some())
    }

    fn encode_rank(
        rank: &RankBatch,
        dispatch: IterationDispatch,
        cp_rows: bool,
    ) -> Result<ForwardPassMetrics, String> {
        if cp_rows {
            Self::check_cp_rows_dispatch(dispatch)?;
            return Ok(ForwardPassMetrics {
                scheduled_requests: Self::encode_cp_rows(rank)?,
                ..Default::default()
            });
        }
        Ok(Self::metrics_of(Self::aggregates(rank, dispatch)?))
    }

    /// A non-CP rank's encoding as its [`RankAggregates`].
    fn aggregates(rank: &RankBatch, dispatch: IterationDispatch) -> Result<RankAggregates, String> {
        let mut a = [0_u32; 5];
        if rank.num_prefill_requests > 0 && rank.sum_prefill_tokens > 0 {
            a[0] = rank.num_prefill_requests;
            a[1] = rank.sum_prefill_tokens;
            a[2] = rank.sum_prefill_kv_tokens;
        }
        if rank.num_decode_requests > 0 {
            let (rows, kv) = match dispatch {
                IterationDispatch::Operations { verify_width, .. } => {
                    let b = if rank.decode_contexts.is_empty() {
                        rank.num_decode_requests / verify_width.max(1)
                    } else {
                        rank.decode_contexts.len() as u32
                    };
                    let rows = b
                        .checked_mul(verify_width)
                        .ok_or("decode rows overflow u32")?;
                    if b == 0 || rank.num_decode_requests < b || rank.num_decode_requests > rows {
                        return Err(format!(
                            "decode rows {} are outside {b} requests x verify width 1..={verify_width}",
                            rank.num_decode_requests
                        ));
                    }
                    let mean = rank.sum_decode_kv_tokens / b;
                    if mean == 0 {
                        return Err("mean decode context must include the current token".into());
                    }
                    (
                        rows,
                        rows.checked_mul(mean).ok_or("decode KV overflows u32")?,
                    )
                }
                IterationDispatch::WholeModel { .. } => {
                    let b = rank.num_decode_requests;
                    (b, rank.sum_decode_kv_tokens.saturating_sub(b))
                }
                IterationDispatch::Unsupported => return Err("Unsupported dispatch".into()),
            };
            a[3] = rows;
            a[4] = kv;
        }
        Ok(a)
    }

    /// The metrics of a non-CP rank: its aggregates, every other field default.
    fn metrics_of(a: RankAggregates) -> ForwardPassMetrics {
        ForwardPassMetrics {
            scheduled_requests: ScheduledRequestMetrics {
                num_prefill_requests: a[0],
                sum_prefill_tokens: a[1],
                sum_prefill_kv_tokens: a[2],
                num_decode_requests: a[3],
                sum_decode_kv_tokens: a[4],
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn encode_cp_rows(rank: &RankBatch) -> Result<ScheduledRequestMetrics, String> {
        if rank.prefill_rows.len() != rank.num_prefill_requests as usize
            || rank.decode_contexts.len() != rank.num_decode_requests as usize
        {
            return Err("CP row counts must match scheduled requests at verify width 1".into());
        }
        // Match A4's u32 token bounds and compare exact totals without wrapping.
        rank.sum_prefill_tokens
            .checked_add(rank.num_decode_requests)
            .ok_or("CP total extend tokens overflow u32")?;
        let count = rank.prefill_rows.len() + rank.decode_contexts.len();
        let mut extend = Vec::with_capacity(count);
        let mut past = Vec::with_capacity(count);
        let (mut prefill_new, mut prefill_prefix, mut decode_context) = (0_u64, 0_u64, 0_u64);
        for &(new, prefix) in &rank.prefill_rows {
            if new == 0 {
                return Err("CP prefill row must extend by at least one token".into());
            }
            new.checked_add(prefix)
                .ok_or("CP prefill row context overflows u32")?;
            prefill_new += u64::from(new);
            prefill_prefix += u64::from(prefix);
            extend.push(u64::from(new));
            past.push(u64::from(prefix));
        }
        for &context in &rank.decode_contexts {
            let prefix = context
                .checked_sub(1)
                .ok_or("decode context must include the current token")?;
            decode_context += u64::from(context);
            extend.push(1);
            past.push(u64::from(prefix));
        }
        if prefill_new != u64::from(rank.sum_prefill_tokens)
            || prefill_prefix != u64::from(rank.sum_prefill_kv_tokens)
            || decode_context != u64::from(rank.sum_decode_kv_tokens)
        {
            return Err("CP row token sums must match scheduled token aggregates".into());
        }
        Ok(ScheduledRequestMetrics {
            num_prefill_requests: rank.num_prefill_requests,
            sum_prefill_tokens: rank.sum_prefill_tokens,
            sum_prefill_kv_tokens: rank.sum_prefill_kv_tokens,
            num_decode_requests: rank.num_decode_requests,
            sum_decode_kv_tokens: rank.sum_decode_kv_tokens,
            extend_lengths: Some(extend),
            past_kv_lengths: Some(past),
            ..Default::default()
        })
    }

    /// The ranks' metrics in rank order, each carrying its attention-DP rank
    /// as `dp_rank` (patch 2b: a DP-attention replica passes every rank,
    /// idle ones empty), as an attention-DP group's telemetry does.
    pub fn encode_ranks(&self, ranks: &[RankBatch]) -> Result<Vec<ForwardPassMetrics>, String> {
        ranks
            .iter()
            .enumerate()
            .map(|(i, r)| {
                let mut m = self.encode(r)?;
                m.dp_rank = u32::try_from(i).map_err(|_| "rank index overflows u32")?;
                Ok(m)
            })
            .collect()
    }

    /// Milliseconds for the ranks, as AISim returns them (rank maximum).
    /// Non-CP passes go through the exact [`PassMemo`].
    pub fn price_ms(&self, ranks: &[RankBatch]) -> Result<f64, String> {
        if self.cp.is_some() {
            return self.price_ms_uncached(ranks);
        }
        // An encoding error (or a poisoned lock) takes the uncached path,
        // which reports it exactly as before.
        let Ok(mut memo) = self.memo.lock() else {
            return self.price_ms_uncached(ranks);
        };
        let PassMemo { map, scratch } = &mut *memo;
        scratch.clear();
        for rank in ranks {
            let Ok(a) = Self::aggregates(rank, self.dispatch) else {
                drop(memo);
                return self.price_ms_uncached(ranks);
            };
            scratch.push(a);
        }
        if let Some(&ms) = map.get(scratch.as_slice()) {
            return Ok(ms);
        }
        let key: Box<[RankAggregates]> = scratch.as_slice().into();
        drop(memo);
        // The miss prices the key itself: these are `encode_ranks`'s metrics.
        let metrics = key
            .iter()
            .enumerate()
            .map(|(i, &a)| {
                let mut m = Self::metrics_of(a);
                m.dp_rank = u32::try_from(i).map_err(|_| "rank index overflows u32")?;
                Ok(m)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let ms = self
            .engine
            .forward_pass_time_ms(&metrics)
            .map_err(|e| e.to_string())?;
        if let Ok(mut memo) = self.memo.lock() {
            if memo.map.len() >= PASS_MEMO_CAPACITY {
                memo.map.clear();
            }
            memo.map.insert(key, ms);
        }
        Ok(ms)
    }

    fn price_ms_uncached(&self, ranks: &[RankBatch]) -> Result<f64, String> {
        let metrics = self.encode_ranks(ranks)?;
        if let Some(counters) = &self.cp {
            let report = self
                .engine
                .forward_pass_report(&metrics)
                .map_err(|e| e.to_string())?;
            counters.record(report);
            return Ok(report.time_ms);
        }
        self.engine
            .forward_pass_time_ms(&metrics)
            .map_err(|e| e.to_string())
    }
}

/// `(decode rows, isl, osl)` of the step [`AisimPricer::end_ops`] reads: one
/// decode row, where the end-stage ops are the largest share of `T(b)`.
pub const END_OPS_POINT: (u32, u32, u32) = (1, 1024, 2);

impl StepPricer for AisimPricer {
    fn step_time_s(&self, ranks: &[RankBatch]) -> Result<f64, String> {
        Ok(self.price_ms(ranks)? / 1000.0)
    }

    fn needs_prefill_rows(&self) -> bool {
        self.cp.is_some()
    }

    fn cp_counters(&self) -> Option<CpCounters> {
        self.cp.as_ref().map(AtomicCpCounters::snapshot)
    }

    /// SPOTLAB: patch 16 (spec). Operations dispatch prices `nextn + 1`
    /// rows per decode request.
    fn verify_width(&self) -> Option<u32> {
        match self.dispatch {
            IterationDispatch::Operations { verify_width, .. } => Some(verify_width),
            _ => None,
        }
    }

    fn pp_end_ops(&self) -> Option<Result<StageEndOps, String>> {
        Some(self.end_ops())
    }
}

// One pricer is shared by every worker (and across rayon threads).
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<AisimPricer>();
};

#[cfg(test)]
mod tests {
    use super::*;

    const CP_DISPATCH: IterationDispatch = IterationDispatch::Operations {
        verify_width: 1,
        mixed: true,
    };

    #[test]
    fn cp_rows_reject_incompatible_dispatch() {
        let idle = RankBatch::default();
        for dispatch in [
            IterationDispatch::Unsupported,
            IterationDispatch::WholeModel { sd_round: false },
            IterationDispatch::WholeModel { sd_round: true },
            IterationDispatch::Operations {
                verify_width: 2,
                mixed: true,
            },
        ] {
            assert!(
                AisimPricer::encode_rank(&idle, dispatch, true).is_err(),
                "{dispatch:?}"
            );
        }
    }

    #[test]
    fn cp_rows_encode_idle_rank_with_present_empty_lists() {
        let metrics = AisimPricer::encode_rank(&RankBatch::default(), CP_DISPATCH, true)
            .unwrap()
            .scheduled_requests;
        assert_eq!(metrics.extend_lengths, Some(Vec::new()));
        assert_eq!(metrics.past_kv_lengths, Some(Vec::new()));
    }

    #[test]
    fn cp_rows_reject_invalid_counts_lengths_and_sums() {
        let idle = RankBatch::default();
        let mixed = RankBatch {
            num_prefill_requests: 1,
            sum_prefill_tokens: 300,
            sum_prefill_kv_tokens: 4096,
            num_decode_requests: 2,
            sum_decode_kv_tokens: 1503,
            prefill_rows: vec![(300, 4096)],
            decode_contexts: vec![501, 1002],
        };
        for (case, rank, error) in [
            (
                "missing prefill rows on zero-token prefill",
                RankBatch {
                    num_prefill_requests: 2,
                    sum_prefill_kv_tokens: 4096,
                    ..idle.clone()
                },
                "row counts",
            ),
            (
                "missing decode row",
                RankBatch {
                    decode_contexts: vec![501],
                    ..mixed.clone()
                },
                "row counts",
            ),
            (
                "zero prefill extend",
                RankBatch {
                    num_prefill_requests: 2,
                    prefill_rows: vec![(0, 4096), (300, 0)],
                    ..mixed.clone()
                },
                "extend by at least one",
            ),
            (
                "zero decode context",
                RankBatch {
                    sum_decode_kv_tokens: 501,
                    decode_contexts: vec![501, 0],
                    ..mixed.clone()
                },
                "include the current token",
            ),
            (
                "prefill new sum mismatch",
                RankBatch {
                    sum_prefill_tokens: 299,
                    ..mixed.clone()
                },
                "token sums",
            ),
            (
                "prefill prefix sum mismatch",
                RankBatch {
                    sum_prefill_kv_tokens: 4095,
                    ..mixed.clone()
                },
                "token sums",
            ),
            (
                "decode context sum mismatch",
                RankBatch {
                    sum_decode_kv_tokens: 1502,
                    ..mixed.clone()
                },
                "token sums",
            ),
            (
                "zero prefill count with new tokens",
                RankBatch {
                    sum_prefill_tokens: 300,
                    ..idle.clone()
                },
                "token sums",
            ),
            (
                "zero prefill count with prefix",
                RankBatch {
                    sum_prefill_kv_tokens: 4096,
                    ..idle.clone()
                },
                "token sums",
            ),
            (
                "zero decode count with context",
                RankBatch {
                    sum_decode_kv_tokens: 500,
                    ..idle.clone()
                },
                "token sums",
            ),
            (
                "decode sum exceeds u32",
                RankBatch {
                    num_decode_requests: 2,
                    sum_decode_kv_tokens: 1,
                    decode_contexts: vec![u32::MAX, 2],
                    ..idle.clone()
                },
                "token sums",
            ),
            (
                "prefill row context overflow",
                RankBatch {
                    num_prefill_requests: 1,
                    sum_prefill_tokens: 1,
                    sum_prefill_kv_tokens: u32::MAX,
                    prefill_rows: vec![(1, u32::MAX)],
                    ..idle.clone()
                },
                "prefill row context overflows",
            ),
            (
                "total extend overflow",
                RankBatch {
                    sum_prefill_tokens: u32::MAX,
                    prefill_rows: vec![(u32::MAX, 0)],
                    sum_prefill_kv_tokens: 0,
                    ..mixed
                },
                "total extend tokens overflow",
            ),
        ] {
            let actual = AisimPricer::encode_rank(&rank, CP_DISPATCH, true).unwrap_err();
            assert!(actual.contains(error), "{case}: {actual}");
        }
    }

    #[test]
    fn debug_reports_cp_rows_and_opt_in_checks_dispatch() {
        use aisim_core::perfmodel::engine::spec::EngineSpec;

        // An op-free estimate-only spec tests construction without timing data.
        let config = serde_json::from_value(serde_json::json!({
            "schema_version": aisim_core::ENGINE_CONFIG_SCHEMA_VERSION,
            "model_name": "MiniMaxAI/MiniMax-M2.5",
            "system_name": "h100_pcie",
            "backend": "trtllm",
            "backend_version": "estimate",
            "tp_size": 1,
            "pp_size": 1,
            "database_mode": "EMPIRICAL",
            "enable_shared_layer": false
        }))
        .unwrap();
        let spec = EngineSpec::new(config, Vec::new(), Vec::new());
        let systems = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../third_party/aisim/python/aisim/src/aisim_core/systems");
        let p = AisimPricer::from_spec_bytes(&spec.to_bincode().unwrap(), &systems).unwrap();
        assert!(format!("{p:?}").contains("cp_rows: false"));
        let mut p = p.with_cp_rows().unwrap();
        assert!(format!("{p:?}").contains("cp_rows: true"));
        p.dispatch = IterationDispatch::WholeModel { sd_round: false };
        assert!(p.with_cp_rows().is_err());
    }

    #[test]
    fn cp_rows_preserve_exact_aggregates_and_legacy_rounding() {
        let rank = RankBatch {
            num_prefill_requests: 2,
            sum_prefill_tokens: 301,
            sum_prefill_kv_tokens: 4096,
            num_decode_requests: 2,
            sum_decode_kv_tokens: 1503,
            decode_contexts: vec![501, 1002],
            prefill_rows: vec![(1, 4096), (300, 0)],
        };
        let dispatch = IterationDispatch::Operations {
            verify_width: 1,
            mixed: true,
        };
        let cp = AisimPricer::encode_rank(&rank, dispatch, true)
            .unwrap()
            .scheduled_requests;
        let extend = cp.extend_lengths.unwrap();
        let past = cp.past_kv_lengths.unwrap();
        let prefill = cp.num_prefill_requests as usize;
        assert_eq!(prefill, 2);
        assert_eq!(extend, [1, 300, 1, 1]);
        assert_eq!(past, [4096, 0, 500, 1001]);
        assert_eq!(extend.len(), prefill + cp.num_decode_requests as usize);
        assert_eq!(
            extend.iter().sum::<u64>(),
            u64::from(cp.sum_prefill_tokens + cp.num_decode_requests)
        );
        assert_eq!(
            past[..prefill].iter().sum::<u64>(),
            u64::from(cp.sum_prefill_kv_tokens)
        );
        assert_eq!(
            past[prefill..].iter().map(|p| p + 1).sum::<u64>(),
            u64::from(cp.sum_decode_kv_tokens)
        );
        assert_eq!(cp.sum_decode_kv_tokens, 1503);

        let legacy = AisimPricer::encode_rank(&rank, dispatch, false)
            .unwrap()
            .scheduled_requests;
        assert_eq!(legacy.num_prefill_requests, cp.num_prefill_requests);
        assert_eq!(legacy.sum_prefill_tokens, cp.sum_prefill_tokens);
        assert_eq!(legacy.sum_prefill_kv_tokens, cp.sum_prefill_kv_tokens);
        assert_eq!(legacy.num_decode_requests, cp.num_decode_requests);
        assert_eq!(legacy.sum_decode_kv_tokens, 1502);
        assert!(legacy.extend_lengths.is_none());
        assert!(legacy.past_kv_lengths.is_none());
    }

    /// Needs a compiled spec: `SPOTLAB_TEST_SPEC=<spec.bin>
    /// SPOTLAB_TEST_SYSTEMS=<aic systems root>`; skipped otherwise.
    fn pricer() -> Option<AisimPricer> {
        let spec = std::env::var_os("SPOTLAB_TEST_SPEC")?;
        let systems = std::env::var_os("SPOTLAB_TEST_SYSTEMS")?;
        Some(AisimPricer::from_spec_file(Path::new(&spec), Path::new(&systems)).unwrap())
    }

    /// PP per-stage extras: AISim's embedding and lm_head ops of one decode
    /// step, a small positive share of that step.
    #[test]
    fn end_ops_are_a_small_positive_share_of_a_decode_step() {
        let Some(p) = pricer() else {
            eprintln!("skipped: SPOTLAB_TEST_SPEC / SPOTLAB_TEST_SYSTEMS unset");
            return;
        };
        let ops = p.end_ops().unwrap();
        eprintln!("end ops: {ops:?}");
        assert!(ops.embedding_s >= 0.0 && ops.lm_head_s > 0.0);
        assert!(ops.embedding_s + ops.lm_head_s < 0.05, "{ops:?}");
        assert!(ops.source.contains("logits_gemm"));
    }

    /// The encoding matches the probe's (verified bit-exact against AISim
    /// replay): prefill totals as given, decode `B·v` rows at the integer
    /// mean context; and the pricer returns AISim's milliseconds / 1000.
    #[test]
    fn encodes_like_rank_query_and_converts_ms() {
        let Some(p) = pricer() else {
            eprintln!("skipped: SPOTLAB_TEST_SPEC / SPOTLAB_TEST_SYSTEMS unset");
            return;
        };
        let IterationDispatch::Operations { verify_width, .. } = p.dispatch() else {
            panic!(
                "expected Operations dispatch, got {}",
                dispatch_name(p.dispatch())
            );
        };
        assert_eq!(verify_width, 1);
        let rank = RankBatch {
            num_prefill_requests: 1,
            sum_prefill_tokens: 2048,
            sum_prefill_kv_tokens: 6144,
            num_decode_requests: 3,
            sum_decode_kv_tokens: 1000 + 2001 + 3001,
            decode_contexts: vec![1000, 2001, 3001],
            ..Default::default()
        };
        let m = p.encode(&rank).unwrap().scheduled_requests;
        assert_eq!(
            (
                m.num_prefill_requests,
                m.sum_prefill_tokens,
                m.sum_prefill_kv_tokens
            ),
            (1, 2048, 6144)
        );
        // mean = floor(6002 / 3) = 2000
        assert_eq!((m.num_decode_requests, m.sum_decode_kv_tokens), (3, 6000));
        let no_contexts = RankBatch {
            decode_contexts: Vec::new(),
            ..rank.clone()
        };
        let m2 = p.encode(&no_contexts).unwrap().scheduled_requests;
        assert_eq!((m2.num_decode_requests, m2.sum_decode_kv_tokens), (3, 6000));
        let ms = p
            .engine()
            .forward_pass_time_ms(&[p.encode(&rank).unwrap()])
            .unwrap();
        assert_eq!(
            p.step_time_s(std::slice::from_ref(&rank)).unwrap(),
            ms / 1000.0
        );
        assert!(ms > 0.0);
        let bad = RankBatch {
            num_decode_requests: 4,
            ..rank
        };
        assert!(p.encode(&bad).is_err(), "rows > contexts x verify width");
        assert_eq!(p.verify_width(), Some(1));
    }

    /// The pass memo returns the uncached bits, keys on rank order, and
    /// keeps only `Ok` results.
    #[test]
    fn pass_memo_is_exact() {
        let Some(p) = pricer() else {
            eprintln!("skipped: SPOTLAB_TEST_SPEC / SPOTLAB_TEST_SYSTEMS unset");
            return;
        };
        let decode = RankBatch {
            num_decode_requests: 2,
            sum_decode_kv_tokens: 800 + 1201,
            decode_contexts: vec![800, 1201],
            ..Default::default()
        };
        let ranks = [decode.clone(), RankBatch::default()];
        let swapped = [RankBatch::default(), decode.clone()];
        for rs in [&ranks[..], &swapped[..], std::slice::from_ref(&decode)] {
            let cold = p.price_ms_uncached(rs).unwrap();
            assert_eq!(p.price_ms(rs).unwrap().to_bits(), cold.to_bits());
            assert_eq!(p.price_ms(rs).unwrap().to_bits(), cold.to_bits());
        }
        assert_eq!(p.memo.lock().unwrap().map.len(), 3);
        let bad = RankBatch {
            num_decode_requests: 5,
            ..decode
        };
        assert!(p.price_ms(std::slice::from_ref(&bad)).is_err());
        assert_eq!(p.memo.lock().unwrap().map.len(), 3);
    }

    /// Patch 2b: a DP-attention pass hands AISim one metrics entry per rank,
    /// `dp_rank` set, idle ranks included, and AISim prices the slowest rank.
    #[test]
    fn prices_attention_dp_ranks_as_their_maximum() {
        let Some(p) = pricer() else {
            eprintln!("skipped: SPOTLAB_TEST_SPEC / SPOTLAB_TEST_SYSTEMS unset");
            return;
        };
        let prefill = RankBatch {
            num_prefill_requests: 1,
            sum_prefill_tokens: 3000,
            sum_prefill_kv_tokens: 1024,
            ..Default::default()
        };
        let decode = RankBatch {
            num_decode_requests: 2,
            sum_decode_kv_tokens: 800 + 1201,
            decode_contexts: vec![800, 1201],
            ..Default::default()
        };
        let ranks = [prefill.clone(), RankBatch::default(), decode.clone()];
        let metrics = p.encode_ranks(&ranks).unwrap();
        assert_eq!(
            metrics.iter().map(|m| m.dp_rank).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        let one = |r: &RankBatch| p.price_ms(std::slice::from_ref(r)).unwrap();
        let (a, b) = (one(&prefill), one(&decode));
        assert!(a > 0.0 && b > 0.0);
        assert_eq!(p.price_ms(&ranks).unwrap(), a.max(b));
    }
}
