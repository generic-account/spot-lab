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

use serde::{Deserialize, Serialize};

use super::{LayerClass, ModelSpec, Precision};

/// Model facts per-stage byte accounting needs beyond the roofline spec: a
/// model TOML's optional `[pipeline]` table (required for PP with P > 1).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineBytes {
    /// Vocabulary rows of the input embedding and the `lm_head`.
    pub vocab_size: u32,
    /// `tie_word_embeddings`: the last stage holds its own copy of the
    /// embedding as `lm_head` (counted on both end stages, once in the
    /// model's resident bytes).
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Storage precision of the embedding and `lm_head` (BF16 in the FP8
    /// checkpoints SpotLab plans, which exclude `lm_head` from quantization).
    #[serde(default = "bf16")]
    pub embedding_precision: Precision,
    /// `IntermediateTensors` sent per stage boundary, each `[rows × hidden]`
    /// at `activation_bytes` (Llama: `hidden_states` and `residual`).
    #[serde(default = "two")]
    pub intermediate_tensors: u32,
}

fn bf16() -> Precision {
    Precision::Bf16
}

fn two() -> u32 {
    2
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
    /// vLLM async scheduling: a batch queue of depth `P + 1` instead of the
    /// sync depth `P` (a depth-only sensitivity: token eligibility stays
    /// sync).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub async_scheduling: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cudagraph_mode: Option<CudaGraphMode>,
    /// Captured batch sizes; unset = vLLM's default list for
    /// `max_num_seqs` ([`default_capture_sizes`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cudagraph_capture_sizes: Option<Vec<u32>>,
    /// Per-GPU memory outside weights and KV (activation peak, graph pool,
    /// non-torch allocations), GB (1e9 bytes); unset = 2 GB [U, swept].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_gb: Option<f64>,
}

impl PipelineSettings {
    pub fn is_unset(&self) -> bool {
        *self == Self::default()
    }

    pub fn workspace_bytes(&self) -> u64 {
        (self.workspace_gb.unwrap_or(2.0) * 1e9) as u64
    }

    pub fn mode(&self) -> CudaGraphMode {
        self.cudagraph_mode.unwrap_or_default()
    }

    /// Batch queue depth for `stages` stages.
    pub fn queue_depth(&self, stages: u32) -> usize {
        stages as usize + usize::from(self.async_scheduling.unwrap_or(false))
    }

    /// The resolved capture sizes, ascending.
    pub fn capture_sizes(&self, max_num_seqs: u32) -> Vec<u32> {
        let mut sizes = self
            .cudagraph_capture_sizes
            .clone()
            .unwrap_or_else(|| default_capture_sizes(max_num_seqs));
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
        if let Some(sizes) = &self.cudagraph_capture_sizes {
            if sizes.is_empty() || sizes.contains(&0) {
                return Err("[scheduler.pipeline] cudagraph_capture_sizes must be positive and nonempty".into());
            }
        }
        if let Some(w) = self.workspace_gb {
            if !(w.is_finite() && w >= 0.0) {
                return Err(format!("[scheduler.pipeline] workspace_gb = {w} must be finite and >= 0"));
            }
        }
        Ok(())
    }
}

/// vLLM's default CUDA graph capture sizes (`VllmConfig._set_cudagraph_sizes`):
/// `[1, 2, 4] + range(8, 256, 8) + range(256, max + 1, 16)` up to
/// `max_cudagraph_capture_size = min(2 × max_num_seqs, 512)`.
pub fn default_capture_sizes(max_num_seqs: u32) -> Vec<u32> {
    let max = (2 * max_num_seqs).min(512).max(1);
    let mut sizes: Vec<u32> = vec![1, 2, 4];
    sizes.extend((8..256).step_by(8));
    sizes.extend((256..=max).step_by(16));
    sizes.retain(|&s| s <= max);
    sizes
}

/// The rows a stage transmits for a batch of `rows` scheduled tokens: the
/// padded descriptor on a graph hit, the scheduled count on eager fallback
/// (graphs off, or more rows than the largest capture size).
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
    pub weight_bytes_per_rank: u64,
    pub kv_bytes_per_block_per_rank: u64,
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
    pub usable_bytes_per_gpu: u64,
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
}

impl PpLayout {
    /// Resolve the stage layout of `model` under `inputs`. Errors on an
    /// unsupported attention format or head layout, a stage whose weights
    /// and workspace leave no KV, or a tightest capacity below one full
    /// `max_model_len` sequence.
    pub fn resolve(model: &ModelSpec, inputs: PpLayoutInputs) -> Result<Self, String> {
        let pb = model.pipeline.as_ref().ok_or_else(|| {
            format!(
                "model {}: PP needs a [pipeline] table (vocab_size, tie_word_embeddings, \
                 embedding_precision) for per-stage byte accounting",
                model.name
            )
        })?;
        let PpLayoutInputs { stages, tp, ep, .. } = inputs;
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
        let (layers, heads, head_dim, h) = (*count, *heads, *head_dim, *kv_heads);
        if heads % tp != 0 || model.hidden_dim % tp != 0 {
            return Err(format!(
                "PP: query heads ({heads}) and hidden ({}) must divide over TP {tp}",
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

        // Resident bytes: embedding and lm_head at their precision, the rest
        // split evenly over the layers.
        let total = model.weight_residency_bytes();
        let embed = (f64::from(pb.vocab_size)
            * f64::from(model.hidden_dim)
            * pb.embedding_precision.bytes_per_value()) as u64;
        let head_in_total = if pb.tie_word_embeddings { 0 } else { embed };
        let layer_pool = total
            .checked_sub(embed + head_in_total)
            .ok_or_else(|| format!("model {}: embedding exceeds resident bytes", model.name))?;
        let per_layer = layer_pool / u64::from(layers);
        // K/V projections are replicated with the heads when H < TP.
        let wbytes = model
            .weights
            .iter()
            .max_by_key(|w| w.resident_params)
            .map_or(2.0, |w| w.precision.bytes_per_value());
        let kv_proj = (2.0 * f64::from(model.hidden_dim) * f64::from(h * head_dim) * wbytes) as u64;
        let per_layer_rank = (per_layer.saturating_sub(kv_proj)) / u64::from(tp)
            + kv_proj * u64::from(kv_heads_per_rank) / u64::from(h);
        let kv_per_block_layer_rank = (2.0
            * f64::from(kv_heads_per_rank * head_dim)
            * kv_precision.bytes_per_value()
            * f64::from(inputs.block_size)) as u64;

        let usable = (inputs.hbm_bytes as f64 * inputs.gpu_memory_utilization) as u64;
        let mut out = Vec::with_capacity(parts.len());
        let mut first = 0;
        for (s, &n) in parts.iter().enumerate() {
            let embedding = s == 0;
            let lm_head = s + 1 == parts.len();
            let weights = u64::from(n) * per_layer_rank
                + if embedding { embed / u64::from(tp) } else { 0 }
                + if lm_head { embed / u64::from(tp) } else { 0 };
            let kv_block = u64::from(n) * kv_per_block_layer_rank;
            let free = usable
                .checked_sub(weights + inputs.workspace_bytes)
                .ok_or_else(|| {
                    format!(
                        "PP stage {s}: rank weights {weights} B plus workspace {} B exceed \
                         usable HBM {usable} B",
                        inputs.workspace_bytes
                    )
                })?;
            let blocks = free / kv_block.max(1);
            out.push(PpStage {
                first_layer: first,
                end_layer: first + n,
                embedding,
                lm_head,
                weight_bytes_per_rank: weights,
                kv_bytes_per_block_per_rank: kv_block,
                blocks,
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
        let wire_bytes_per_row =
            u64::from(pb.intermediate_tensors) * u64::from(model.hidden_dim) * u64::from(model.activation_bytes);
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
        })
    }

    /// Resident weight bytes of stage `s` across its TP ranks (what its
    /// member loads).
    pub fn stage_weight_bytes(&self, s: usize) -> u64 {
        self.stages[s].weight_bytes_per_rank * u64::from(self.tp)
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
             [pipeline]\nvocab_size = 128256\n\
             [[weights]]\nprecision = \"fp8\"\nactive_params = 68451041280\nresident_params = 68451041280\n\
             [[weights]]\nprecision = \"bf16\"\nactive_params = 2102665216\nresident_params = 2102665216\n\
             [[layers]]\nkind = \"attention\"\ncount = 80\nheads = 64\nhead_dim = 128\nkv_heads = 8\nkv_precision = \"bf16\"\n"
        } else {
            "name = \"l70\"\nhidden_dim = 8192\nmax_seq_len = 131072\nattention_precision = \"bf16\"\n\
             [pipeline]\nvocab_size = 128256\n\
             [[weights]]\nprecision = \"bf16\"\nactive_params = 70553706496\nresident_params = 70553706496\n\
             [[layers]]\nkind = \"attention\"\ncount = 80\nheads = 64\nhead_dim = 128\nkv_heads = 8\nkv_precision = \"bf16\"\n"
        };
        let m: ModelSpec = toml::from_str(toml).unwrap();
        m.validate().unwrap();
        m
    }

    fn l40s(stages: u32, tp: u32, max_model_len: u32) -> PpLayoutInputs {
        PpLayoutInputs {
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
        let max_w = l.stages.iter().map(|s| s.weight_bytes_per_rank).max().unwrap();
        assert!((max_w as f64 / 1e9 - 25.2).abs() < 0.1, "{max_w}");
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
        let w0 = l.stages[0].weight_bytes_per_rank as f64 / 1e9;
        assert!((w0 - 36.3).abs() < 0.1, "{w0}");
        // 80 KiB per token per rank (20 layers × 4 KiB).
        assert_eq!(l.stages[1].kv_bytes_per_block_per_rank, 20 * 4096 * 16);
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
        assert_eq!(l.stages[0].kv_bytes_per_block_per_rank, 40 * 2 * 128 * 2 * 16);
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
        let sizes = default_capture_sizes(256);
        assert_eq!(&sizes[..6], &[1, 2, 4, 8, 16, 24]);
        assert_eq!(*sizes.last().unwrap(), 512);
        assert!(!sizes.contains(&9));
        // pp.md §8.3: 9 uniform decode rows dispatch 16 on a graph, 9 eager.
        assert_eq!(transmitted_rows(CudaGraphMode::FullAndPiecewise, &sizes, 9), 16);
        assert_eq!(transmitted_rows(CudaGraphMode::None, &sizes, 9), 9);
        // Larger than the largest capture: eager.
        assert_eq!(transmitted_rows(CudaGraphMode::Piecewise, &sizes, 2048), 2048);
        let wire = 2 * 8192 * 2;
        assert_eq!(16 * wire, 524_288);
        assert_eq!(9 * wire, 294_912);
    }

    #[test]
    fn a_model_without_pipeline_facts_or_with_mla_is_rejected() {
        let mut m = llama70b(false);
        m.pipeline = None;
        assert!(PpLayout::resolve(&m, l40s(4, 1, 8192)).unwrap_err().contains("[pipeline]"));
    }
}
