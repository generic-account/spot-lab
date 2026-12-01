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
}

impl RankBatch {
    /// The rank batch of `batch[i]` computing `tokens[i]` positions, the
    /// requests as they stand before the step runs (as
    /// [`crate::compute::ComputeEngine::step_cost`] receives them).
    pub fn from_batch(batch: &[&Request], tokens: &[u32]) -> Self {
        debug_assert_eq!(batch.len(), tokens.len(), "one token count per request");
        let mut rank = RankBatch::default();
        for (req, &n) in batch.iter().zip(tokens) {
            if n == 0 {
                continue;
            }
            if req.is_prefill() {
                rank.num_prefill_requests += 1;
                rank.sum_prefill_tokens += n;
                rank.sum_prefill_kv_tokens += req.num_computed_tokens;
            } else {
                let context = req.num_computed_tokens + 1;
                rank.num_decode_requests += n;
                rank.sum_decode_kv_tokens += context;
                rank.decode_contexts.push(context);
            }
        }
        rank
    }

    pub fn is_empty(&self) -> bool {
        self.num_prefill_requests == 0 && self.num_decode_requests == 0
    }
}

/// Prices one forward pass of a replica from its ranks' batches.
///
/// Implementations must be deterministic and pure (the same ranks always
/// cost the same), and `Send + Sync` so one pricer can be shared by every
/// worker of a pool and across simulation threads.
pub trait StepPricer: Send + Sync + std::fmt::Debug {
    /// Wall seconds of the pass. `ranks` holds one entry per attention rank
    /// (one for a TP-attention replica). An `Err` is a modelling failure the
    /// run cannot recover from (IL panics with its message).
    fn step_time_s(&self, ranks: &[RankBatch]) -> Result<f64, String>;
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
            }
        );
        assert!(RankBatch::from_batch(&[], &[]).is_empty());
    }
}
