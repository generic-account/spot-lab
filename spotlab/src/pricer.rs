//! `AisimPricer` (arch.md §8.5): IL's [`StepPricer`] backed by a compiled
//! AISim engine, `Engine::forward_pass_time_ms` called directly.

use std::path::Path;

use aisim_core::perfmodel::engine::runtime::{Engine, IterationDispatch};
use aisim_core::{ForwardPassMetrics, ScheduledRequestMetrics};
use inference_lab::compute::{RankBatch, StepPricer};

/// Prices IL passes with AISim's compiled engine for one tuple.
pub struct AisimPricer {
    engine: Engine,
    dispatch: IterationDispatch,
}

impl std::fmt::Debug for AisimPricer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AisimPricer")
            .field("dispatch", &dispatch_name(self.dispatch))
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
        Ok(Self { engine, dispatch })
    }

    pub fn from_spec_file(spec: &Path, systems_root: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(spec).map_err(|e| format!("read {}: {e}", spec.display()))?;
        Self::from_spec_bytes(&bytes, systems_root)
    }

    pub fn dispatch(&self) -> IterationDispatch {
        self.dispatch
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// One rank's query, as AISim replay's `rank_query` builds it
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
        let mut m = ScheduledRequestMetrics::default();
        if rank.num_prefill_requests > 0 && rank.sum_prefill_tokens > 0 {
            m.num_prefill_requests = rank.num_prefill_requests;
            m.sum_prefill_tokens = rank.sum_prefill_tokens;
            m.sum_prefill_kv_tokens = rank.sum_prefill_kv_tokens;
        }
        if rank.num_decode_requests > 0 {
            let (rows, kv) = match self.dispatch {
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
            m.num_decode_requests = rows;
            m.sum_decode_kv_tokens = kv;
        }
        Ok(ForwardPassMetrics {
            scheduled_requests: m,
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
    pub fn price_ms(&self, ranks: &[RankBatch]) -> Result<f64, String> {
        let metrics = self.encode_ranks(ranks)?;
        self.engine
            .forward_pass_time_ms(&metrics)
            .map_err(|e| e.to_string())
    }
}

impl StepPricer for AisimPricer {
    fn step_time_s(&self, ranks: &[RankBatch]) -> Result<f64, String> {
        Ok(self.price_ms(ranks)? / 1000.0)
    }

    /// SPOTLAB: patch 16 (spec). Operations dispatch prices `nextn + 1`
    /// rows per decode request.
    fn verify_width(&self) -> Option<u32> {
        match self.dispatch {
            IterationDispatch::Operations { verify_width, .. } => Some(verify_width),
            _ => None,
        }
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

    /// Needs a compiled spec: `SPOTLAB_TEST_SPEC=<spec.bin>
    /// SPOTLAB_TEST_SYSTEMS=<aic systems root>`; skipped otherwise.
    fn pricer() -> Option<AisimPricer> {
        let spec = std::env::var_os("SPOTLAB_TEST_SPEC")?;
        let systems = std::env::var_os("SPOTLAB_TEST_SYSTEMS")?;
        Some(AisimPricer::from_spec_file(Path::new(&spec), Path::new(&systems)).unwrap())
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
