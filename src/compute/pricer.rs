//! SPOTLAB (patch 2, arch.md §8.5; docs/schemas.md §7): an external step-time
//! model. A [`StepPricer`] set on a [`crate::config::ClusterSpec`] replaces
//! the roofline (or linear fit) time of every step that pool's workers run.
//! IL knows nothing about the implementation: SpotLab's `AisimPricer` lives
//! in its own crate, so IL (and its wasm build) carries no AISim types.

use crate::request::Request;

/// One rank's share of a forward pass, in the aggregates an external timing
/// model consumes.
///
/// Encoding (docs/schemas.md §7):
///
/// * `num_prefill_requests`: requests computing prompt (or recompute)
///   positions this pass;
/// * `sum_prefill_tokens`: the new positions those requests compute this
///   pass;
/// * `sum_prefill_kv_tokens`: the prefix those requests already hold in KV
///   before the pass (prefix-cache hits plus earlier chunks), **not** the
///   new tokens: AISim replay's `rank_query` convention;
/// * `num_decode_requests`: decode query rows, i.e. the decoding requests'
///   verify widths summed (one per request without speculation);
/// * `decode_contexts`: each decoding request's context length including
///   the token it consumes this pass, one entry per request;
/// * `sum_decode_kv_tokens`: the sum of `decode_contexts`.
/// * `prefill_rows`: (new tokens, past KV tokens) in prefill-bucket order,
///   collected only when requested by the pricer.
///
/// The pricer turns these raw aggregates into its own query (AISim's
/// Operations dispatch reads `num_decode_requests` rows at the integer mean
/// of `decode_contexts`; WholeModel reads `Σ context − B`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RankBatch {
    pub num_prefill_requests: u32,
    pub sum_prefill_tokens: u32,
    pub sum_prefill_kv_tokens: u32,
    pub num_decode_requests: u32,
    pub sum_decode_kv_tokens: u32,
    pub decode_contexts: Vec<u32>,
    pub prefill_rows: Vec<(u32, u32)>,
}

impl RankBatch {
    /// The rank batch of `batch[i]` computing `tokens[i]` positions, the
    /// requests as they stand before the step runs (as
    /// [`crate::compute::ComputeEngine::step_cost`] receives them).
    pub fn from_batch(batch: &[&Request], tokens: &[u32]) -> Self {
        Self::from_batch_with_prefill_rows(batch, tokens, false)
    }

    pub(crate) fn from_batch_with_prefill_rows(
        batch: &[&Request],
        tokens: &[u32],
        collect_prefill_rows: bool,
    ) -> Self {
        debug_assert_eq!(batch.len(), tokens.len(), "one token count per request");
        let mut rank = RankBatch::default();
        for (req, &n) in batch.iter().zip(tokens) {
            rank.push(req, n, collect_prefill_rows);
        }
        rank
    }

    /// SPOTLAB: patch 2b. The `ranks` rank batches of a DP-attention
    /// replica's lockstep pass: `batch[i]` computes `tokens[i]` positions on
    /// attention rank `rank_of[i]`. Every rank gets an entry, in rank order,
    /// an idle one empty (it still runs the pass: AISim replay prices an
    /// attention-DP group with its idle ranks included).
    pub fn per_rank(
        batch: &[&Request],
        tokens: &[u32],
        rank_of: &[usize],
        ranks: usize,
    ) -> Vec<Self> {
        Self::per_rank_with_prefill_rows(batch, tokens, rank_of, ranks, false)
    }

    pub(crate) fn per_rank_with_prefill_rows(
        batch: &[&Request],
        tokens: &[u32],
        rank_of: &[usize],
        ranks: usize,
        collect_prefill_rows: bool,
    ) -> Vec<Self> {
        debug_assert_eq!(batch.len(), tokens.len(), "one token count per request");
        debug_assert_eq!(batch.len(), rank_of.len(), "one rank per request");
        let mut out = vec![RankBatch::default(); ranks.max(1)];
        for ((req, &n), &r) in batch.iter().zip(tokens).zip(rank_of) {
            out[r].push(req, n, collect_prefill_rows);
        }
        out
    }

    /// Add `req` computing `n` positions this pass.
    fn push(&mut self, req: &Request, n: u32, collect_prefill_rows: bool) {
        if n == 0 {
            return;
        }
        if req.is_prefill() {
            self.num_prefill_requests += 1;
            self.sum_prefill_tokens += n;
            self.sum_prefill_kv_tokens += req.num_computed_tokens;
            if collect_prefill_rows {
                self.prefill_rows.push((n, req.num_computed_tokens));
            }
        } else {
            let context = req.num_computed_tokens + 1;
            self.num_decode_requests += n;
            self.sum_decode_kv_tokens += context;
            self.decode_contexts.push(context);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.num_prefill_requests == 0 && self.num_decode_requests == 0
    }
}

/// Cumulative CP pricing counts for a role's pricer. Rank counters sum work
/// across ranks. `priced_passes` counts successful calls, including memo hits.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CpCounters {
    pub priced_passes: u64,
    pub mix_plan_passes: u64,
    pub g1_rows: u64,
    pub se_cold_rows: u64,
    pub se_warm_rows: u64,
    pub mha_rows: u64,
    pub cold_short_moved: u64,
    pub head_corr_calls: u64,
    pub head_corr_floored: u64,
    pub se_floor_bound: u64,
}

/// Prices one forward pass of a replica from its ranks' batches.
///
/// Implementations must return deterministic costs (the same ranks always
/// cost the same), and `Send + Sync` so one pricer can be shared by every
/// worker of a pool and across simulation threads.
pub trait StepPricer: Send + Sync + std::fmt::Debug {
    /// Wall seconds of the pass. `ranks` holds one entry per attention rank
    /// in rank order: one for a TP-attention replica; under DP-attention
    /// (patch 2b) every rank of the replica, idle ones empty. The ranks run
    /// in lockstep, so the pricer decides how they combine (AISim: the
    /// slowest rank). An `Err` is a modelling failure the
    /// run cannot recover from (IL panics with its message).
    fn step_time_s(&self, ranks: &[RankBatch]) -> Result<f64, String>;

    /// Whether rank batches should retain individual prefill rows for pricing.
    fn needs_prefill_rows(&self) -> bool {
        false
    }

    /// CP counts for this pricer, available on CP-bound roles. Read after
    /// pricing finishes to obtain consistent totals across all fields.
    fn cp_counters(&self) -> Option<CpCounters> {
        None
    }

    /// SPOTLAB: patch 16 (spec). The verify width every decode request is
    /// priced at (`nextn + 1`; 1 without speculation), if the pricer fixes
    /// one. Engine setup checks it against the pool's speculation.
    fn verify_width(&self) -> Option<u32> {
        None
    }

    /// SPOTLAB: PP per-stage timing (pp.md §3.2). The pricer's own times of
    /// the ops a pipeline places on its end stages: the input embedding
    /// (stage 0) and the `lm_head` (the last stage), from its per-op
    /// breakdown. `None`: the pricer has no per-op breakdown.
    fn pp_end_ops(&self) -> Option<Result<StageEndOps, String>> {
        None
    }
}

/// SPOTLAB: the end-stage ops of one step ([`StepPricer::pp_end_ops`]).
#[derive(Debug, Clone, PartialEq)]
pub struct StageEndOps {
    /// Input embedding (and its TP all-reduce), seconds: stage 0.
    pub embedding_s: f64,
    /// `lm_head` (logits GEMM), seconds: the last stage.
    pub lm_head_s: f64,
    /// Where the values come from (the manifest label).
    pub source: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_new_prefill_tokens_prefix_and_decode_contexts() {
        // A 2048-token chunk of a prompt whose first 4096 positions are
        // already in KV (cache hit + an earlier chunk).
        let mut chunk = Request::new("c".into(), 0, 0.0, 10_000, 8);
        chunk.num_computed_tokens = 4096;
        // A fresh prompt with nothing cached.
        let fresh = Request::new("f".into(), 0, 0.0, 300, 8);
        // Decodes at 500 and 1000 resident positions.
        let mut d1 = Request::new("d1".into(), 0, 0.0, 400, 200);
        d1.record_generated_tokens(500, 0.0);
        let mut d2 = Request::new("d2".into(), 0, 0.0, 900, 200);
        d2.record_generated_tokens(1000, 0.0);
        assert!(chunk.is_prefill() && fresh.is_prefill());
        assert!(!d1.is_prefill() && !d2.is_prefill());
        let rank = RankBatch::from_batch(&[&chunk, &fresh, &d1, &d2], &[2048, 300, 1, 1]);
        assert_eq!(
            rank,
            RankBatch {
                num_prefill_requests: 2,
                sum_prefill_tokens: 2348,
                sum_prefill_kv_tokens: 4096,
                num_decode_requests: 2,
                sum_decode_kv_tokens: 501 + 1001,
                decode_contexts: vec![501, 1001],
                prefill_rows: Vec::new(),
            }
        );
        assert!(RankBatch::from_batch(&[], &[]).is_empty());

        let ranks = RankBatch::per_rank_with_prefill_rows(
            &[&d1, &chunk, &d2, &fresh],
            &[1, 1, 1, 300],
            &[1, 1, 1, 1],
            2,
            true,
        );
        assert!(ranks[0].is_empty());
        assert_eq!(ranks[1].prefill_rows, [(1, 4096), (300, 0)]);
        assert_eq!(ranks[1].decode_contexts, [501, 1001]);
    }

    #[test]
    fn per_rank_splits_by_rank_and_keeps_idle_ranks() {
        let fresh = Request::new("f".into(), 0, 0.0, 300, 8);
        let mut d1 = Request::new("d1".into(), 0, 0.0, 400, 200);
        d1.record_generated_tokens(500, 0.0);
        let mut d2 = Request::new("d2".into(), 0, 0.0, 900, 200);
        d2.record_generated_tokens(1000, 0.0);
        let batch = [&fresh, &d1, &d2];
        let tokens = [300, 1, 1];
        let ranks = RankBatch::per_rank(&batch, &tokens, &[2, 0, 2], 4);
        assert_eq!(ranks.len(), 4);
        assert_eq!(ranks[0], RankBatch::from_batch(&[&d1], &[1]));
        assert!(ranks[1].is_empty() && ranks[3].is_empty());
        assert_eq!(ranks[2], RankBatch::from_batch(&[&fresh, &d2], &[300, 1]));
        // One rank is the union batch.
        assert_eq!(
            RankBatch::per_rank(&batch, &tokens, &[0, 0, 0], 1),
            vec![RankBatch::from_batch(&batch, &tokens)]
        );
    }
}
