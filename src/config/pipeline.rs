//! SPOTLAB: PP (docs/design/pp.md §4, §2.4–2.5). Pipeline-parallel stage
//! layout and per-rank memory, and the engine settings a configured PP pool
//! with more than one stage reads.
//!
//! A PP replica is `P` instances, one stage each, running TP = the
//! instance's GPUs. Stage `s` owns a contiguous layer range
//! ([`pp_layer_partition`], vLLM `get_pp_indices`), the embedding on stage
//! 0 and the norm and `lm_head` on the last stage. vLLM sizes one logical KV
//! space by the tightest rank ("change the num_blocks of each worker to the
//! smallest among all workers"); every stage stores only its own layers' KV.
//! [`PpLayout::resolve`] derives that block count from HBM, gpu memory
//! utilization, resident rank weights and workspace. Only plain full-context
//! GQA/MHA attention (one attention layer class, no sliding window, separate
//! K and V) has validated sizing here; other formats are rejected.
//!
//! The arithmetic mirrors the planner (`tools/planner/pp.py::resolve_layout`)
//! operation for operation in f64, so the run config's `expect` block
//! ([`PpRoleTable`]) is reproduced: bytes within rounding, block counts
//! exactly. APPROXIMATIONS (labeled, shared with the planner): decoder layers
//! hold equal resident bytes (the remainder after embedding and `lm_head`);
//! weight bytes are `resident_params x precision bytes` (quantization scale
//! groups ignored); every non-K/V-projection weight shards evenly over TP;
//! norms are ignored.

use serde::{Deserialize, Serialize};

use super::{LayerClass, ModelSpec, Precision};

/// `IntermediateTensors` a stage sends per boundary, each `[rows x hidden]` at
/// the model's activation bytes (Llama-class decoders: `hidden_states` and
/// `residual`).
pub const PP_INTERMEDIATE_TENSORS: u64 = 2;

/// Per-rank byte tolerance of [`PpLayout::check`] against the planner's
/// `expect`: both sides compute in f64 and the planner rounds to integers, so
/// a few bytes of float drift per rank are accepted. Block counts must match
/// exactly.
pub const BYTE_TOLERANCE: f64 = 4.0;

/// Model facts the stage layout needs beyond the IL model TOML. They come
/// from the planner registry through the run config (`[roles.<role>.pp]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PpModelInputs {
    /// Vocabulary rows of the input embedding and the `lm_head`.
    pub vocab_size: u64,
    /// `tie_word_embeddings`: stored once in the checkpoint, resident on both
    /// end stages.
    pub tie_word_embeddings: bool,
    /// Storage precision of the embedding and `lm_head`.
    pub embedding_precision: Precision,
}

/// Run config `[roles.<role>.pp]` of a configured PP role with P > 1
/// (docs/schemas.md §6.1 "Configured PP roles"): the layout inputs the
/// planner resolved, and the values it expects spotlab-run to recompute.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PpRoleTable {
    /// Layers per stage, stage order (must equal vLLM `get_pp_indices`).
    pub stage_layers: Vec<u32>,
    pub vocab_size: u64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// `bf16`, `fp16` or `fp8`.
    #[serde(default = "bf16")]
    pub embedding_precision: Precision,
    /// HBM bytes per GPU the planner sized the stages with; spotlab-run sizes
    /// from this value, not its hardware preset.
    pub hbm_bytes: u64,
    pub gpu_memory_utilization: f64,
    /// Integer bytes; both sides size from this integer.
    pub workspace_bytes: u64,
    /// The planner's record of the stage timing (`per_stage` / `equal`);
    /// when present it must equal the role's resolved
    /// `[engine.scheduler.pipeline] stage_timing`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage_timing: Option<StageTiming>,
    /// The planner's record of a non-default runner (pp.md §3.3 A8; absent =
    /// `sync_v1`); when present it must equal the role's resolved
    /// `[engine.scheduler.pipeline] runner`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runner: Option<PpRunner>,
    /// The planner's record of an async runner's stop rule; when present it
    /// must equal the resolved `[engine.scheduler.pipeline] async_stop`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub async_stop: Option<AsyncStop>,
    pub expect: PpExpect,
    /// SPOTLAB: PP recovery (pp.md §6.5 "Restart smaller on survivors").
    /// Narrower layouts a replica may restart on after losing members,
    /// resolved by the planner from the same inputs and admission settings
    /// (each must admit one `max_model_len` sequence). Written only for a
    /// shrink-capable policy; absent from every other run config.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shrink: Vec<PpShrinkTable>,
}

/// `[[roles.<role>.pp.shrink]]`: one prevalidated narrower layout P' < P.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PpShrinkTable {
    pub stage_layers: Vec<u32>,
    pub expect: PpExpect,
}

impl PpShrinkTable {
    /// This entry as a full table with the parent's layout inputs.
    pub fn as_table(&self, parent: &PpRoleTable) -> PpRoleTable {
        PpRoleTable {
            stage_layers: self.stage_layers.clone(),
            expect: self.expect.clone(),
            shrink: Vec::new(),
            ..parent.clone()
        }
    }
}

/// `[roles.<role>.pp.expect]`: the planner's resolved layout.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PpExpect {
    pub kv_heads_per_rank: u32,
    pub kv_head_copies: u32,
    pub weight_bytes_per_rank: Vec<u64>,
    pub kv_bytes_per_block_per_rank: Vec<u64>,
    pub kv_blocks: u64,
}

impl PpRoleTable {
    pub fn model_inputs(&self) -> PpModelInputs {
        PpModelInputs {
            vocab_size: self.vocab_size,
            tie_word_embeddings: self.tie_word_embeddings,
            embedding_precision: self.embedding_precision,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let u = self.gpu_memory_utilization;
        if !(u.is_finite() && u > 0.0 && u <= 1.0) {
            return Err(format!("[roles.<role>.pp] gpu_memory_utilization = {u} must lie in (0, 1]"));
        }
        if self.vocab_size == 0 {
            return Err("[roles.<role>.pp] vocab_size must be positive".into());
        }
        if self.hbm_bytes == 0 {
            return Err("[roles.<role>.pp] hbm_bytes must be positive".into());
        }
        if !matches!(
            self.embedding_precision,
            Precision::Bf16 | Precision::Fp16 | Precision::Fp8
        ) {
            return Err(format!(
                "[roles.<role>.pp] embedding_precision {:?}: one of bf16, fp16, fp8",
                self.embedding_precision
            ));
        }
        let p = self.stage_layers.len();
        let e = &self.expect;
        if p < 2 || e.weight_bytes_per_rank.len() != p || e.kv_bytes_per_block_per_rank.len() != p {
            return Err(format!(
                "[roles.<role>.pp] needs >= 2 stages and per-stage expect lists of the same \
                 length (stage_layers has {p})"
            ));
        }
        let mut last = p;
        for s in &self.shrink {
            let q = s.stage_layers.len();
            let e = &s.expect;
            if q == 0 || q >= last || e.weight_bytes_per_rank.len() != q
                || e.kv_bytes_per_block_per_rank.len() != q
            {
                return Err(format!(
                    "[roles.<role>.pp] shrink layouts need strictly decreasing widths below {p} \
                     and per-stage expect lists of the same length (got width {q})"
                ));
            }
            last = q;
        }
        Ok(())
    }
}

fn bf16() -> Precision {
    Precision::Bf16
}

/// vLLM CUDA graph mode (`compilation_config.cudagraph_mode`), pinned per
/// validated PP tuple. It decides how many rows a stage transmits.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaGraphMode {
    /// Uniform decode on a full graph, other eligible batches on a piecewise
    /// graph, both padded to a capture size (vLLM 0.32 default for the
    /// Llama baseline on a supporting backend).
    #[default]
    FullAndPiecewise,
    /// Piecewise graphs only (padded to a capture size).
    Piecewise,
    /// Eager everywhere: no padding.
    None,
}

/// An injected analytic full-traversal time `T(b)` for a PP pool (the §8.3 gate's shared
/// timing), used instead of the pool's pricer; each stage takes `T(b) / P`.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum AnalyticTraversal {
    /// The same `T` seconds for every batch.
    Constant(f64),
    /// `[[scheduled_tokens, seconds], ...]` ascending: piecewise-linear in the batch's total
    /// scheduled tokens, clamped at both ends.
    Table(Vec<(u32, f64)>),
}

impl AnalyticTraversal {
    pub fn validate(&self) -> Result<(), String> {
        let ok = |t: f64| t.is_finite() && t >= 0.0;
        match self {
            Self::Constant(t) if ok(*t) => Ok(()),
            Self::Table(rows)
                if !rows.is_empty()
                    && rows.iter().all(|&(_, t)| ok(t))
                    && rows.windows(2).all(|w| w[0].0 < w[1].0) =>
            {
                Ok(())
            }
            _ => Err("[scheduler.pipeline] analytic_traversal_s: seconds >= 0, or a nonempty \
                      [[tokens, seconds]] table with strictly ascending tokens"
                .into()),
        }
    }

    /// `T(b)` for a batch of `tokens` scheduled tokens.
    pub fn seconds(&self, tokens: u32) -> f64 {
        match self {
            Self::Constant(t) => *t,
            Self::Table(rows) => {
                let i = rows.partition_point(|&(n, _)| n <= tokens);
                if i == 0 {
                    return rows[0].1;
                }
                if i == rows.len() {
                    return rows[i - 1].1;
                }
                let ((n0, t0), (n1, t1)) = (rows[i - 1], rows[i]);
                t0 + (t1 - t0) * f64::from(tokens - n0) / f64::from(n1 - n0)
            }
        }
    }
}

impl crate::compute::StepPricer for AnalyticTraversal {
    fn step_time_s(&self, ranks: &[crate::compute::RankBatch]) -> Result<f64, String> {
        let tokens: u32 = ranks
            .iter()
            .map(|r| r.sum_prefill_tokens + r.num_decode_requests)
            .max()
            .unwrap_or(0);
        Ok(self.seconds(tokens))
    }
}

/// SPOTLAB: PP engine settings of a scheduler (`[engine.scheduler.pipeline]`).
/// Read only by configured PP pools with more than one stage; every field
/// defaults to the pinned vLLM 0.32 V1 behaviour.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineSettings {
    /// vLLM `max_num_scheduled_tokens` (the per-batch scheduling budget);
    /// unset = `max_num_batched_tokens`. `1 ≤ scheduled ≤ batched`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_num_scheduled_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cudagraph_mode: Option<CudaGraphMode>,
    /// Captured batch sizes; unset = vLLM's default list for
    /// `max_num_seqs` ([`default_capture_sizes`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cudagraph_capture_sizes: Option<Vec<u32>>,
    /// Gate/debug: an analytic traversal time replacing the pool's pricer (labeled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analytic_traversal_s: Option<AnalyticTraversal>,
    /// How a batch's full traversal `T(b)` splits over the stages (pp.md §3.2);
    /// unset = [`StageTiming::PerStage`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage_timing: Option<StageTiming>,
    /// Gate/debug, with `analytic_traversal_s` only: the per-stage extras
    /// `e_s` (seconds, one per stage) of the per-stage split, in place of
    /// AISim's embedding / `lm_head` ops. Unset = zero extras.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analytic_stage_extras_s: Option<Vec<f64>>,
    /// The model runner and scheduling mode (pp.md §3.3 A0, A8); unset =
    /// [`PpRunner::SyncV1`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runner: Option<PpRunner>,
    /// `async_v2` only: how a request's trace output length stops it
    /// (pp.md §3.3 A8); unset = [`AsyncStop::Eos`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub async_stop: Option<AsyncStop>,
    /// Gate/debug, `sync_v1` only: the batch queue depth `Q >= P` in place of
    /// `P` (the §8.3 depth-only sensitivity at `Q = P + 1`, labeled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue_depth: Option<u32>,
}

/// SPOTLAB: PP runner mode (pp.md §3.3 A0, A8).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PpRunner {
    /// vLLM 0.32 V1 model runner with sync scheduling
    /// (`VLLM_USE_V2_MODEL_RUNNER=0`): `Q = P`; a decode waits for its
    /// sampled token's retirement.
    #[default]
    SyncV1,
    /// Stock vLLM 0.32: Model Runner V2 with async scheduling. `Q = P + 1`;
    /// output placeholders; a request decodes again `P` scheduler steps after
    /// its last sampling entry, before that token returns; stage 0 waits for
    /// the sampled-token broadcast of the step `P` earlier.
    AsyncV2,
}

impl PpRunner {
    /// The config spelling.
    pub fn name(self) -> &'static str {
        match self {
            Self::SyncV1 => "sync_v1",
            Self::AsyncV2 => "async_v2",
        }
    }
}

/// SPOTLAB: what ends a request under async scheduling (pp.md §3.3 A8,
/// revised Dec 6): the trace's output length is reached by an EOS / stop
/// token the scheduler cannot foresee (the API length cap is vLLM's default
/// `max_model_len − prompt`, above it), or by `max_tokens` equal to it. The
/// length-cap skip and the `max_model_len` clip apply in both modes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AsyncStop {
    /// The scheduler may form one more decode after the final one (0 or 1
    /// wasted decode: none when the stop meets the length cap).
    #[default]
    Eos,
    /// vLLM skips the request once its in-flight decode will produce the
    /// last token (`scheduler.py:660-678`): no waste.
    MaxTokens,
}

impl AsyncStop {
    pub fn name(self) -> &'static str {
        match self {
            Self::Eos => "eos",
            Self::MaxTokens => "max_tokens",
        }
    }
}

/// SPOTLAB: PP stage timing (pp.md §3.2). The split of a batch's full
/// traversal `T(b)` over the `P` stages.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StageTiming {
    /// `τ_s(b) = (n_s / L)·(T(b) − E) + e_s`: stage `s` takes its layers'
    /// share of the traversal without the per-stage extras `e_s` (AISim's
    /// embedding on stage 0, its `lm_head` on the last stage), plus its own
    /// extras; `E = Σ e_s`, so `Σ τ_s = T(b)`.
    #[default]
    PerStage,
    /// `τ_s(b) = T(b) / P` on every stage (the MVP's equal-stage split).
    Equal,
}

impl StageTiming {
    /// The manifest / results label.
    pub fn label(self) -> &'static str {
        match self {
            Self::PerStage => "per-stage (AISim layers + embedding/lm_head)",
            Self::Equal => "equal-stage split",
        }
    }

    /// The config spelling (`per_stage` / `equal`).
    pub fn name(self) -> &'static str {
        match self {
            Self::PerStage => "per_stage",
            Self::Equal => "equal",
        }
    }
}

impl PipelineSettings {
    pub fn is_unset(&self) -> bool {
        *self == Self::default()
    }

    pub fn mode(&self) -> CudaGraphMode {
        self.cudagraph_mode.unwrap_or_default()
    }

    /// The resolved runner.
    pub fn runner(&self) -> PpRunner {
        self.runner.unwrap_or_default()
    }

    /// The resolved async stop rule.
    pub fn async_stop(&self) -> AsyncStop {
        self.async_stop.unwrap_or_default()
    }

    /// Batch queue depth for `stages` stages (pp.md §3.3 A0, A8): sync V1
    /// `Q = P` (or the gate/debug `queue_depth`), async V2 `Q = P + 1`.
    pub fn queue_depth(&self, stages: u32) -> usize {
        match self.runner() {
            PpRunner::SyncV1 => self.queue_depth.unwrap_or(stages) as usize,
            PpRunner::AsyncV2 => stages as usize + 1,
        }
    }

    /// The resolved capture sizes, ascending.
    pub fn capture_sizes(&self, max_num_seqs: u32, max_num_batched_tokens: u32) -> Vec<u32> {
        let mut sizes = self
            .cudagraph_capture_sizes
            .clone()
            .unwrap_or_else(|| default_capture_sizes(max_num_seqs, max_num_batched_tokens));
        sizes.sort_unstable();
        sizes.dedup();
        sizes
    }

    pub fn validate(&self, max_num_batched_tokens: u32) -> Result<(), String> {
        if let Some(s) = self.max_num_scheduled_tokens {
            if s == 0 || s > max_num_batched_tokens {
                return Err(format!(
                    "[scheduler.pipeline] max_num_scheduled_tokens = {s} must lie in \
                     1..=max_num_batched_tokens ({max_num_batched_tokens})"
                ));
            }
        }
        if let Some(a) = &self.analytic_traversal_s {
            a.validate()?;
        }
        if let Some(extras) = &self.analytic_stage_extras_s {
            if self.analytic_traversal_s.is_none() {
                return Err("[scheduler.pipeline] analytic_stage_extras_s needs analytic_traversal_s".into());
            }
            if self.stage_timing == Some(StageTiming::Equal) {
                return Err("[scheduler.pipeline] analytic_stage_extras_s needs stage_timing = \"per_stage\"".into());
            }
            if extras.is_empty() || !extras.iter().all(|e| e.is_finite() && *e >= 0.0) {
                return Err("[scheduler.pipeline] analytic_stage_extras_s: one finite value >= 0 per stage".into());
            }
        }
        if self.async_stop.is_some() && self.runner() != PpRunner::AsyncV2 {
            return Err("[scheduler.pipeline] async_stop needs runner = \"async_v2\"".into());
        }
        if self.queue_depth.is_some() && self.runner() != PpRunner::SyncV1 {
            return Err("[scheduler.pipeline] queue_depth (gate/debug) needs runner = \"sync_v1\"".into());
        }
        if self.queue_depth == Some(0) {
            return Err("[scheduler.pipeline] queue_depth must be positive".into());
        }
        if let Some(sizes) = &self.cudagraph_capture_sizes {
            if sizes.is_empty() || sizes.contains(&0) {
                return Err("[scheduler.pipeline] cudagraph_capture_sizes must be positive and nonempty".into());
            }
        }
        Ok(())
    }
}

/// vLLM's default CUDA graph capture sizes (`VllmConfig._set_cudagraph_sizes`):
/// `[1, 2, 4] + range(8, 256, 8) + range(256, max + 1, 16)` up to
/// `max_cudagraph_capture_size = min(2 × max_num_seqs × qlen, 512)` (qlen 1
/// without speculation; 1024 on Blackwell is not modeled), capped at
/// `max_num_batched_tokens` (pp.md §3.3).
pub fn default_capture_sizes(max_num_seqs: u32, max_num_batched_tokens: u32) -> Vec<u32> {
    let max = (2 * max_num_seqs).min(512).min(max_num_batched_tokens).max(1);
    let mut sizes: Vec<u32> = vec![1, 2, 4];
    sizes.extend((8..256).step_by(8));
    sizes.extend((256..=max).step_by(16));
    sizes.retain(|&s| s <= max);
    sizes
}

/// The rows a stage transmits for a batch of `rows` scheduled tokens: the
/// padded descriptor on a graph hit, the scheduled count on eager fallback
/// (graphs off, or more rows than the largest capture size). pp.md §3.3:
/// FULL graphs serve uniform decode with padded size ≤ `max_num_seqs`, and
/// PIECEWISE graphs everything else up to the largest capture size; both pad
/// to the same capture list, so the wire rows depend only on `rows`.
pub fn transmitted_rows(mode: CudaGraphMode, capture_sizes: &[u32], rows: u32) -> u32 {
    if mode == CudaGraphMode::None {
        return rows;
    }
    capture_sizes
        .iter()
        .copied()
        .find(|&s| s >= rows)
        .unwrap_or(rows)
}

/// Layers per stage, vLLM `get_pp_indices` without `VLLM_PP_LAYER_PARTITION`:
/// ⌊L/P⌋ each, the remainder one each to stages −2, −3, … (never the last).
pub fn pp_layer_partition(layers: u32, stages: u32) -> Result<Vec<u32>, String> {
    if stages == 0 || layers < stages {
        return Err(format!("cannot split {layers} layers over {stages} stages"));
    }
    let p = stages as usize;
    let mut parts = vec![layers / stages; p];
    let rem = (layers % stages) as usize;
    for i in 2..rem + 2 {
        parts[p - i] += 1;
    }
    Ok(parts)
}

/// Inputs to [`PpLayout::resolve`].
#[derive(Debug, Clone, Copy)]
pub struct PpLayoutInputs {
    pub model: PpModelInputs,
    pub stages: u32,
    /// Stage-local TP (= GPUs per instance).
    pub tp: u32,
    /// Stage-local EP (1, or TP for an MoE model with EP enabled).
    pub ep: u32,
    /// HBM per GPU, bytes.
    pub hbm_bytes: u64,
    pub gpu_memory_utilization: f64,
    pub workspace_bytes: u64,
    pub block_size: u32,
    /// The maximum full sequence the layout must admit (`max_model_len`).
    pub max_model_len: u32,
}

/// One stage of a resolved layout, per rank (every rank of a stage holds the
/// same bytes under the validated head layouts).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PpStage {
    /// Owned layers `[first_layer, end_layer)`.
    pub first_layer: u32,
    pub end_layer: u32,
    pub embedding: bool,
    pub lm_head: bool,
    pub weight_bytes_per_rank: f64,
    pub kv_bytes_per_block_per_rank: f64,
    /// Blocks this stage's ranks could hold on their own.
    pub blocks: u64,
}

impl PpStage {
    pub fn layers(&self) -> u32 {
        self.end_layer - self.first_layer
    }
}

/// A resolved PP stage layout (docs/design/pp.md §4).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PpLayout {
    pub stages: Vec<PpStage>,
    pub tp: u32,
    pub ep: u32,
    /// KV heads per rank and copies of each head across the TP group.
    pub kv_heads_per_rank: u32,
    pub kv_head_copies: u32,
    /// Usable bytes per GPU: `HBM × gpu_memory_utilization`.
    pub usable_bytes_per_gpu: f64,
    pub workspace_bytes: u64,
    /// The tightest stage's block count: the logical KV space.
    pub blocks: u64,
    /// Logical (full-model) bytes per block.
    pub logical_block_bytes: u64,
    /// `blocks × logical_block_bytes`: the scheduler's `kv_cache_capacity`.
    pub kv_cache_capacity: u64,
    pub block_size: u32,
    /// Wire bytes per transmitted row at a stage boundary, summed over the
    /// TP ranks' slices.
    pub wire_bytes_per_row: u64,
    /// SPOTLAB: PP recovery (b). Whole-model embedding bytes (the lm_head is as large); stage 0
    /// and the last stage each hold one over their TP ranks. Not serialized (outputs unchanged).
    #[serde(skip)]
    pub embed_bytes: f64,
}

impl PpLayout {
    /// Resolve the stage layout of `model` under `inputs`. Errors on an
    /// unsupported attention format or head layout, a stage whose weights
    /// and workspace leave no KV, or a tightest capacity below one full
    /// `max_model_len` sequence.
    pub fn resolve(model: &ModelSpec, inputs: PpLayoutInputs) -> Result<Self, String> {
        let PpLayoutInputs { stages, tp, ep, .. } = inputs;
        let mi = inputs.model;
        if tp == 0 || stages == 0 || inputs.block_size == 0 {
            return Err("PP layout needs positive tp, stages and block size".into());
        }
        let moe = model.weights.iter().any(|w| w.routing.is_some());
        if ep != 1 && !(moe && ep == tp) {
            return Err(format!(
                "PP stage-local EP must be 1, or TP ({tp}) for an MoE model with EP (got {ep})"
            ));
        }
        let [LayerClass::Attention {
            count,
            heads,
            head_dim,
            kv_heads,
            kv_shared: false,
            window: 0,
            kv_precision,
        }] = model.layers.as_slice()
        else {
            return Err(format!(
                "model {}: PP sizing is validated only for one full-context attention class \
                 with separate K and V (MLA, hybrid, window and state formats are not yet)",
                model.name
            ));
        };
        let (layers, hq, hd, h) = (*count, *heads, *head_dim, *kv_heads);
        if hq % tp != 0 || model.hidden_dim % tp != 0 {
            return Err(format!(
                "PP: query heads ({hq}) and hidden ({}) must divide over TP {tp}",
                model.hidden_dim
            ));
        }
        let (kv_heads_per_rank, kv_head_copies) = if h >= tp && h % tp == 0 {
            (h / tp, 1)
        } else if h < tp && tp % h == 0 {
            (1, tp / h)
        } else {
            return Err(format!("PP: {h} KV heads cannot be laid out over TP {tp}"));
        };
        let parts = pp_layer_partition(layers, stages)?;

        // f64 in the planner's operation order (module doc).
        let hidden = f64::from(model.hidden_dim);
        let weight_bytes: f64 = model
            .weights
            .iter()
            .map(|w| w.resident_params as f64 * w.precision.bytes_per_value())
            .sum();
        let embed = mi.vocab_size as f64 * hidden * mi.embedding_precision.bytes_per_value();
        let lm_head = embed;
        let body = weight_bytes - embed - if mi.tie_word_embeddings { 0.0 } else { lm_head };
        if body <= 0.0 {
            return Err(format!(
                "model {}: embedding and lm_head exceed its resident weight bytes",
                model.name
            ));
        }
        let per_layer = body / f64::from(layers);
        // K/V projections of one layer (whole model): 2 x hidden x kv_heads x
        // head_dim x wbytes, wbytes = the first weight stream's precision
        // (computed as the planner does: the K/V share of the Q/K/V/O
        // projection bytes). Replicated with their heads on each owning rank.
        let wprec = model.weights.first().map_or(2.0, |w| w.precision.bytes_per_value());
        let attn = (u64::from(layers)
            * u64::from(model.hidden_dim)
            * u64::from(hd)
            * u64::from(2 * hq + 2 * h)) as f64
            * wprec;
        let kv_proj = attn / f64::from(layers) * f64::from(h) / f64::from(hq + h);
        let layer_rank = (per_layer - kv_proj) / f64::from(tp)
            + kv_proj * f64::from(kv_heads_per_rank) / f64::from(h);
        let kv_tok_layer_rank =
            2.0 * f64::from(kv_heads_per_rank) * f64::from(hd) * kv_precision.bytes_per_value();
        let usable = inputs.hbm_bytes as f64 * inputs.gpu_memory_utilization;
        let budget = usable - inputs.workspace_bytes as f64;

        let mut out = Vec::with_capacity(parts.len());
        let mut first = 0;
        for (s, &n) in parts.iter().enumerate() {
            let embedding = s == 0;
            let last = s + 1 == parts.len();
            let mut w = f64::from(n) * layer_rank;
            if embedding {
                w += embed / f64::from(tp);
            }
            if last {
                w += lm_head / f64::from(tp);
            }
            let per_block =
                (u64::from(inputs.block_size) * u64::from(n)) as f64 * kv_tok_layer_rank;
            let free = budget - w;
            if free <= 0.0 {
                return Err(format!(
                    "PP stage {s}: rank weights {w:.0} B plus workspace {} B exceed usable \
                     HBM {usable:.0} B",
                    inputs.workspace_bytes
                ));
            }
            out.push(PpStage {
                first_layer: first,
                end_layer: first + n,
                embedding,
                lm_head: last,
                weight_bytes_per_rank: w,
                kv_bytes_per_block_per_rank: per_block,
                blocks: (free / per_block).floor() as u64,
            });
            first += n;
        }
        let blocks = out.iter().map(|s| s.blocks).min().unwrap_or(0);
        let max_tokens = blocks * u64::from(inputs.block_size);
        if max_tokens < u64::from(inputs.max_model_len) {
            return Err(format!(
                "PP layout holds {max_tokens} KV tokens on its tightest stage, below one \
                 max_model_len = {} sequence",
                inputs.max_model_len
            ));
        }
        let logical_block_bytes = model.kv_block_bytes(inputs.block_size);
        let wire_bytes_per_row = PP_INTERMEDIATE_TENSORS
            * u64::from(model.hidden_dim)
            * u64::from(model.activation_bytes);
        Ok(Self {
            stages: out,
            tp,
            ep,
            kv_heads_per_rank,
            kv_head_copies,
            usable_bytes_per_gpu: usable,
            workspace_bytes: inputs.workspace_bytes,
            blocks,
            logical_block_bytes,
            kv_cache_capacity: blocks * logical_block_bytes,
            block_size: inputs.block_size,
            wire_bytes_per_row,
            embed_bytes: embed,
        })
    }

    /// Check this layout against a run config's `[roles.<role>.pp]`: the
    /// stage split exactly, bytes within [`BYTE_TOLERANCE`] per rank, block counts and
    /// head layout exactly.
    pub fn check(&self, table: &PpRoleTable) -> Result<(), String> {
        let e = &table.expect;
        let layers: Vec<u32> = self.stages.iter().map(PpStage::layers).collect();
        let mut bad = Vec::new();
        if layers != table.stage_layers {
            bad.push(format!("stage_layers {layers:?} vs {:?}", table.stage_layers));
        }
        if (self.kv_heads_per_rank, self.kv_head_copies) != (e.kv_heads_per_rank, e.kv_head_copies) {
            bad.push(format!(
                "kv heads per rank/copies ({}, {}) vs ({}, {})",
                self.kv_heads_per_rank, self.kv_head_copies, e.kv_heads_per_rank, e.kv_head_copies
            ));
        }
        let near = |a: &[f64], b: &[u64]| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, &y)| (x - y as f64).abs() <= BYTE_TOLERANCE)
        };
        let w: Vec<f64> = self.stages.iter().map(|s| s.weight_bytes_per_rank).collect();
        if !near(&w, &e.weight_bytes_per_rank) {
            bad.push(format!("weight_bytes_per_rank {w:.0?} vs {:?}", e.weight_bytes_per_rank));
        }
        let k: Vec<f64> = self.stages.iter().map(|s| s.kv_bytes_per_block_per_rank).collect();
        if !near(&k, &e.kv_bytes_per_block_per_rank) {
            bad.push(format!(
                "kv_bytes_per_block_per_rank {k:.0?} vs {:?}",
                e.kv_bytes_per_block_per_rank
            ));
        }
        if self.blocks != e.kv_blocks {
            bad.push(format!("kv_blocks {} vs {}", self.blocks, e.kv_blocks));
        }
        if bad.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "[roles.<role>.pp] expect does not match the recomputed PP layout: {}",
                bad.join("; ")
            ))
        }
    }

    /// Resident weight bytes of stage `s` across its TP ranks (what its
    /// member loads).
    pub fn stage_weight_bytes(&self, s: usize) -> u64 {
        (self.stages[s].weight_bytes_per_rank * f64::from(self.tp)).round() as u64
    }

    /// The tightest stage.
    pub fn tightest_stage(&self) -> usize {
        self.stages
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| s.blocks)
            .map_or(0, |(i, _)| i)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Llama-3.1-70B as `spotlab/configs/models/llama-3.1-70b{,-fp8}.toml`
    /// plus its `[pipeline]` facts (vocab 128256, untied).
    fn llama70b(fp8: bool) -> ModelSpec {
        let toml = if fp8 {
            "name = \"l70-fp8\"\nhidden_dim = 8192\nmax_seq_len = 131072\nattention_precision = \"fp8\"\n\
             [[weights]]\nprecision = \"fp8\"\nactive_params = 68451041280\nresident_params = 68451041280\n\
             [[weights]]\nprecision = \"bf16\"\nactive_params = 2102665216\nresident_params = 2102665216\n\
             [[layers]]\nkind = \"attention\"\ncount = 80\nheads = 64\nhead_dim = 128\nkv_heads = 8\nkv_precision = \"bf16\"\n"
        } else {
            "name = \"l70\"\nhidden_dim = 8192\nmax_seq_len = 131072\nattention_precision = \"bf16\"\n\
             [[weights]]\nprecision = \"bf16\"\nactive_params = 70553706496\nresident_params = 70553706496\n\
             [[layers]]\nkind = \"attention\"\ncount = 80\nheads = 64\nhead_dim = 128\nkv_heads = 8\nkv_precision = \"bf16\"\n"
        };
        let m: ModelSpec = toml::from_str(toml).unwrap();
        m.validate().unwrap();
        m
    }

    fn l40s(stages: u32, tp: u32, max_model_len: u32) -> PpLayoutInputs {
        PpLayoutInputs {
            model: PpModelInputs {
                vocab_size: 128_256,
                tie_word_embeddings: false,
                embedding_precision: Precision::Bf16,
            },
            stages,
            tp,
            ep: 1,
            hbm_bytes: 44 * 1_073_741_824,
            gpu_memory_utilization: 0.9,
            workspace_bytes: 2_000_000_000,
            block_size: 16,
            max_model_len,
        }
    }

    #[test]
    fn partition_matches_vllm_get_pp_indices() {
        assert_eq!(pp_layer_partition(80, 4).unwrap(), vec![20; 4]);
        // Remainder to stages -2, -3, ...: never the last.
        assert_eq!(pp_layer_partition(80, 3).unwrap(), vec![27, 27, 26]);
        assert_eq!(pp_layer_partition(10, 4).unwrap(), vec![2, 3, 3, 2]);
        assert_eq!(pp_layer_partition(7, 4).unwrap(), vec![2, 2, 2, 1]);
        assert_eq!(pp_layer_partition(94, 12).unwrap().iter().sum::<u32>(), 94);
        assert!(pp_layer_partition(3, 4).is_err());
    }

    #[test]
    fn uneven_fp8_pp3_has_the_worked_weights_and_tightest_end_stage() {
        // pp.md §4: FP8 PP3 × g6e.2xl (27/27/26 layers), 25.2 GB max per-GPU weights.
        let l = PpLayout::resolve(&llama70b(true), l40s(3, 1, 8192)).unwrap();
        let layers: Vec<u32> = l.stages.iter().map(PpStage::layers).collect();
        assert_eq!(layers, vec![27, 27, 26]);
        assert!((l.stages[0].embedding, l.stages[2].lm_head) == (true, true));
        let max_w = l.stages.iter().map(|s| s.weight_bytes_per_rank).fold(0.0, f64::max);
        assert!((max_w / 1e9 - 25.2).abs() < 0.1, "{max_w}");
        // Stage 1 (27 layers, no embedding) holds less weight than stage 0
        // but more KV per block than stage 2; the tightest stage sets the
        // logical capacity and every other stage could hold at least it.
        let t = l.tightest_stage();
        assert!(l.stages.iter().all(|s| s.blocks >= l.stages[t].blocks));
        assert_eq!(l.blocks, l.stages[t].blocks);
        assert_eq!(l.kv_cache_capacity, l.blocks * l.logical_block_bytes);
        // ≈ 138 k tokens with BF16 KV (the worked table).
        let tokens = l.blocks * 16;
        assert!((130_000..145_000).contains(&tokens), "{tokens}");
    }

    #[test]
    fn bf16_pp4_rank_bytes_match_the_worked_table() {
        let l = PpLayout::resolve(&llama70b(false), l40s(4, 1, 8192)).unwrap();
        // 20 layers × 1.711 GB + 2.1 GB embedding = 36.3 GB on stage 0.
        let w0 = l.stages[0].weight_bytes_per_rank / 1e9;
        assert!((w0 - 36.3).abs() < 0.1, "{w0}");
        // 80 KiB per token per rank (20 layers × 4 KiB).
        assert_eq!(l.stages[1].kv_bytes_per_block_per_rank, f64::from(20 * 4096 * 16));
        let tokens = l.blocks * 16;
        assert!((48_000..56_000).contains(&tokens), "{tokens}");
        // Ends hold the embedding / lm_head: the middle stages are roomier.
        assert!(l.stages[1].blocks > l.stages[0].blocks);
        assert_eq!(l.wire_bytes_per_row, 2 * 8192 * 2);
    }

    #[test]
    fn max_context_must_fit_the_tightest_stage() {
        // ≈ 52 k tokens cannot admit one 131072-token sequence.
        let err = PpLayout::resolve(&llama70b(false), l40s(4, 1, 131_072)).unwrap_err();
        assert!(err.contains("max_model_len"), "{err}");
        // PP2 BF16 does not fit at all.
        assert!(PpLayout::resolve(&llama70b(false), l40s(2, 1, 8192)).is_err());
    }

    #[test]
    fn kv_head_layouts_shard_replicate_or_reject() {
        let mut m = llama70b(false);
        // TP4: 8 KV heads shard 2 per rank.
        let l = PpLayout::resolve(&m, PpLayoutInputs { hbm_bytes: 48 * 1_073_741_824, ..l40s(2, 4, 8192) }).unwrap();
        assert_eq!((l.kv_heads_per_rank, l.kv_head_copies), (2, 1));
        // Two KV heads at TP4: one head per rank, two copies of each.
        if let LayerClass::Attention { kv_heads, .. } = &mut m.layers[0] {
            *kv_heads = 2;
        }
        let l = PpLayout::resolve(&m, PpLayoutInputs { hbm_bytes: 48 * 1_073_741_824, ..l40s(2, 4, 8192) }).unwrap();
        assert_eq!((l.kv_heads_per_rank, l.kv_head_copies), (1, 2));
        assert_eq!(l.stages[0].kv_bytes_per_block_per_rank, f64::from(40 * 2 * 128 * 2 * 16));
        // Three KV heads at TP4: rejected.
        if let LayerClass::Attention { kv_heads, .. } = &mut m.layers[0] {
            *kv_heads = 3;
        }
        assert!(PpLayout::resolve(&m, l40s(2, 4, 8192)).is_err());
        // Dense EP > 1: rejected.
        assert!(PpLayout::resolve(&llama70b(false), PpLayoutInputs { ep: 2, ..l40s(4, 1, 8192) }).is_err());
    }

    #[test]
    fn graph_padding_and_capture_sizes() {
        let sizes = default_capture_sizes(256, 8192);
        assert_eq!(&sizes[..6], &[1, 2, 4, 8, 16, 24]);
        assert_eq!(*sizes.last().unwrap(), 512);
        assert!(!sizes.contains(&9));
        // pp.md §8.3: 9 uniform decode rows dispatch 16 on a graph, 9 eager.
        assert_eq!(transmitted_rows(CudaGraphMode::FullAndPiecewise, &sizes, 9), 16);
        assert_eq!(transmitted_rows(CudaGraphMode::None, &sizes, 9), 9);
        // Larger than the largest capture: eager.
        assert_eq!(transmitted_rows(CudaGraphMode::Piecewise, &sizes, 2048), 2048);
        // The default max capture size is capped at max_num_batched_tokens.
        assert_eq!(*default_capture_sizes(256, 64).last().unwrap(), 64);
        assert_eq!(*default_capture_sizes(16, 8192).last().unwrap(), 32);
        let wire = 2 * 8192 * 2;
        assert_eq!(16 * wire, 524_288);
        assert_eq!(9 * wire, 294_912);
    }

    #[test]
    fn analytic_traversal_constant_and_table() {
        assert_eq!(AnalyticTraversal::Constant(0.25).seconds(9), 0.25);
        let t: PipelineSettings =
            toml::from_str("analytic_traversal_s = [[1, 0.1], [101, 0.3]]").unwrap();
        let a = t.analytic_traversal_s.clone().unwrap();
        a.validate().unwrap();
        assert_eq!(a.seconds(0), 0.1);
        assert!((a.seconds(51) - 0.2).abs() < 1e-12);
        assert_eq!(a.seconds(1000), 0.3);
        let c: PipelineSettings = toml::from_str("analytic_traversal_s = 0.5").unwrap();
        assert_eq!(c.analytic_traversal_s, Some(AnalyticTraversal::Constant(0.5)));
        assert!(AnalyticTraversal::Table(vec![(5, 0.1), (5, 0.2)]).validate().is_err());
        assert!(AnalyticTraversal::Constant(-1.0).validate().is_err());
    }

    #[test]
    fn reproduces_the_planner_expect_table() {
        // docs/schemas.md §6.1 example (planner tools/planner/pp.py): the
        // checked-in fp8dyn variant (FP8 weights, BF16 scales and KV), PP3 on
        // g6e.2xlarge (L40S), block 16.
        let fp8dyn: ModelSpec =
            toml::from_str(include_str!("../../spotlab/configs/models/llama-3.1-70b-fp8dyn.toml"))
                .unwrap();
        let table: PpRoleTable = toml::from_str(
            "stage_layers = [27, 27, 26]\nvocab_size = 128256\ntie_word_embeddings = false\n\
             embedding_precision = \"bf16\"\nhbm_bytes = 47244640256\ngpu_memory_utilization = 0.9\n\
             workspace_bytes = 2000000000\n[expect]\nkv_heads_per_rank = 8\nkv_head_copies = 1\n\
             weight_bytes_per_rank = [25208997274, 23107650970, 24353158349]\n\
             kv_bytes_per_block_per_rank = [1769472, 1769472, 1703936]\nkv_blocks = 8652\n",
        )
        .unwrap();
        table.validate().unwrap();
        let inputs = PpLayoutInputs { model: table.model_inputs(), ..l40s(3, 1, 8192) };
        assert_eq!(table.hbm_bytes, inputs.hbm_bytes);
        // hbm_bytes is required; the embedding precision is bf16, fp16 or fp8.
        let text = toml::to_string(&table).unwrap();
        let without: Result<PpRoleTable, _> =
            toml::from_str(&text.replace("hbm_bytes = 47244640256\n", ""));
        assert!(without.is_err());
        let fp32: PpRoleTable = toml::from_str(
            &text.replace("embedding_precision = \"bf16\"", "embedding_precision = \"fp32\""),
        )
        .unwrap();
        assert!(fp32.validate().is_err());
        for ok in ["fp16", "fp8"] {
            let t: PpRoleTable = toml::from_str(
                &text.replace("embedding_precision = \"bf16\"", &format!("embedding_precision = {ok:?}")),
            )
            .unwrap();
            t.validate().unwrap();
        }
        // 44 GiB: the catalog's L40S hbm_gib_per_gpu.
        let l = PpLayout::resolve(&fp8dyn, inputs).unwrap();
        l.check(&table).unwrap();
        assert_eq!(l.blocks, 8652);
        assert_eq!(l.tightest_stage(), 0);
        let mut wrong = table.clone();
        wrong.expect.kv_blocks += 1;
        assert!(l.check(&wrong).unwrap_err().contains("kv_blocks"));
        let mut wrong = table.clone();
        wrong.expect.weight_bytes_per_rank[1] += 5;
        assert!(l.check(&wrong).unwrap_err().contains("weight_bytes_per_rank"));
        let mut wrong = table.clone();
        wrong.stage_layers = vec![26, 27, 27];
        assert!(l.check(&wrong).unwrap_err().contains("stage_layers"));
        // A larger HBM changes blocks but never the bytes.
        let big = PpLayout::resolve(&fp8dyn, PpLayoutInputs { hbm_bytes: 48 << 30, ..inputs }).unwrap();
        assert!(big.blocks > l.blocks);
        assert_eq!(big.stages[1].weight_bytes_per_rank, l.stages[1].weight_bytes_per_rank);
    }
}
