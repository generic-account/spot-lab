use crate::scheduler::SchedulingPolicy;
use serde::{Deserialize, Serialize};

use super::pipeline::{AsyncStop, PipelineSettings, PpRunner};

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SchedulerConfig {
    /// Maximum number of tokens processed in a single iteration
    pub max_num_batched_tokens: u32,

    /// Maximum number of sequences that can run concurrently
    pub max_num_seqs: u32,

    /// Bound on the waiting queue in `serve` mode. Once this many requests
    /// are queued, further arrivals are refused with HTTP 529 instead of
    /// being enqueued. `0` (the default) leaves the queue unbounded, which
    /// is the historical behaviour.
    ///
    /// Only admission is bounded: the scheduler itself queues and preempts
    /// exactly as before, and a `sim` run ignores this entirely (a trace's
    /// arrivals are the experiment, so refusing them would change what is
    /// being measured).
    #[serde(default)]
    pub max_waiting: u32,

    /// Scheduling policy: "fcfs", "priority", or a length-based variant.
    pub policy: SchedulingPolicy,

    /// Enable chunked prefilling
    pub enable_chunked_prefill: bool,

    /// Whether one step may carry prefill chunks and decodes together, as
    /// vLLM's scheduler does (the default). `false` is SGLang's default
    /// (no `--enable-mixed-chunk`): a step runs whatever prefill work it can
    /// form (the in-progress chunked prompt first, then admissions) and no
    /// decodes; decodes get a step only when no prefill can be formed.
    #[serde(default = "default_true")]
    pub mix_prefill_with_decode: bool,

    /// SGLang's overlap scheduler (on by default there): the CPU launches
    /// step k+1 before it processes step k's results, so a token step k
    /// produced reaches the client only once step k+1 has been launched.
    /// Modelled for first tokens, which an engine that is busy straight
    /// after the prefill emits at the end of its next step; later tokens
    /// shift by about one step each, which leaves their spacing alone.
    #[serde(default)]
    pub overlap_schedule: bool,

    /// SGLang's prefill delayer under DP attention (`--enable-prefill-delayer`,
    /// `max_delay_passes`, 30 by default there); 0 is off. Each pass the
    /// ranks of a replica compare whether they have prefill to run. When
    /// some do and some don't, new prompts wait until every rank has one or
    /// until this many passes have gone by, so that a prefill step (which
    /// idles the ranks without prefill) serves as many ranks as it can. A
    /// prompt mid-chunk runs regardless. Only DP-attention replicas without
    /// mixed batches use it.
    #[serde(default)]
    pub prefill_delayer_max_passes: u32,

    /// Seconds an SGLang scheduler pass takes when no rank of a DP-attention
    /// replica has a batch to run: the replica spins while the prefill
    /// delayer holds a prompt or a long prompt's decode interval runs, with
    /// nothing to decode. 0: such passes take no time, so they are not run
    /// (the delayer does not hold, the interval ends at once).
    #[serde(default)]
    pub idle_pass_s: f64,

    /// Doubleword's SGLang build (`SGLANG_LONG_PREFILL_DECODE_INTERVAL`): after
    /// a pass in which a rank of a DP-attention replica ran a chunk of a
    /// prompt of at least `long_prefill_min_tokens` tokens that still has
    /// chunks left, no rank prefills for this many passes (they decode), and
    /// while such a prompt continues on a rank the prefill delayer lets every
    /// rank's queued prompts prefill with its chunk. 0 is off.
    #[serde(default)]
    pub long_prefill_decode_interval: u32,

    /// The prompt length from which [`Self::long_prefill_decode_interval`]
    /// applies (`SGLANG_LONG_PREFILL_MIN_TOKENS`, 262144 there).
    #[serde(default = "default_long_prefill_min_tokens")]
    pub long_prefill_min_tokens: u32,

    /// Maximum tokens to prefill in a single iteration (vLLM's long_prefill_token_threshold)
    /// Defaults to 4% of max_model_len if not specified
    #[serde(default)]
    pub long_prefill_token_threshold: u32,

    /// vLLM's `max_num_partial_prefills`. Only its effect on the default
    /// `long_prefill_token_threshold` is modelled: as in vLLM's config
    /// post-init, a value above 1 with no explicit threshold sets the
    /// threshold to 4% of the model's max sequence length.
    #[serde(default = "default_max_num_partial_prefills")]
    pub max_num_partial_prefills: u32,

    /// Block size for KV cache (in tokens)
    pub block_size: u32,

    /// Fraction of GPU memory the engine may use (vLLM's
    /// `--gpu-memory-utilization`, default 0.9). The KV cache gets what is
    /// left after the model weights.
    #[serde(default = "default_gpu_memory_utilization")]
    pub gpu_memory_utilization: f64,

    /// Explicit KV cache capacity in bytes (across the TP group). 0 (default)
    /// derives it: `memory_capacity × tp × gpu_memory_utilization − weights`.
    #[serde(default)]
    pub kv_cache_capacity: u64,

    /// Serving-time context limit (vLLM's `--max-model-len`). Defaults to
    /// the model's `max_seq_len`; only the chunked-prefill threshold default
    /// depends on it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_model_len: Option<u32>,

    /// Enable preemption-free scheduling mode
    /// When enabled, uses conservative admission control to guarantee zero preemptions
    #[serde(default)]
    pub enable_preemption_free: bool,

    /// Enable cascade attention. When a batch contains requests with a shared
    /// prompt prefix, the shared portion of the KV cache is loaded once per
    /// batch instead of once per request, reducing memory bandwidth.
    #[serde(default)]
    pub enable_cascade_attention: bool,

    /// Balance-set admission control (Denning's medium-term scheduler): cap
    /// the resident working set of admitted (running) requests to a fraction
    /// of KV capacity, holding the rest in the queue, so recently-idle
    /// sessions' cached prefixes survive in the reserved headroom instead of
    /// being thrashed. Absent = overcommit (admit-and-evict, today's
    /// behaviour).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub balance_set: Option<BalanceSet>,

    /// SPOTLAB: the KV test a waiting (or preempted) request must pass to be
    /// admitted. See [`AdmissionRule`].
    #[serde(default)]
    pub admission: AdmissionRule,

    /// SPOTLAB: automatic prefix caching (vLLM `--enable-prefix-caching`,
    /// on by default in V1). Off: no request reuses another's cached blocks.
    #[serde(default = "default_true")]
    pub enable_prefix_caching: bool,

    /// SPOTLAB: patch 8. How a P/D hand-off's bytes are sized (TOML:
    /// `handoff_bytes = "sequence"` (default) or `"legacy"`). Read from the
    /// prefill (source) worker's scheduler.
    #[serde(default)]
    pub handoff_bytes: HandoffBytes,

    /// SPOTLAB: PP engine settings (`[scheduler.pipeline]`), read only by
    /// configured PP pools with more than one stage (docs/design/pp.md §3.2).
    #[serde(default, skip_serializing_if = "PipelineSettings::is_unset")]
    pub pipeline: PipelineSettings,

    /// SPOTLAB: vLLM `--async-scheduling` for a single-stage (`P = 1`) engine
    /// (docs/design/ttft-async-scheduling.md). `Some(true)`: the engine keeps a
    /// second batch formed behind the running one (`max_concurrent_batches =
    /// 2`), with output placeholders, so a request that misses a formation
    /// waits for the batch already queued. Unset or `false`: sync scheduling
    /// (`Q = 1`), the historical behaviour. Opt-in: vLLM 0.32 turns it on by
    /// default, SpotLab does not (yet). Configured PP roles use
    /// `[scheduler.pipeline] runner` instead. Read through [`Self::runner`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub async_scheduling: Option<bool>,

    /// SPOTLAB: with `async_scheduling = true`, what ends a request (see
    /// [`AsyncStop`]); unset = `eos`. Read through [`Self::async_stop`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub async_stop: Option<AsyncStop>,
}

impl SchedulerConfig {
    /// The resolved scheduling mode of this engine, the one source every
    /// reader uses: `async_scheduling = true` (single-stage) or the PP
    /// `[scheduler.pipeline] runner`.
    pub fn runner(&self) -> PpRunner {
        if self.async_scheduling == Some(true) {
            PpRunner::AsyncV2
        } else {
            self.pipeline.runner()
        }
    }

    /// The resolved async stop rule (meaningful only when [`Self::runner`] is
    /// async).
    pub fn async_stop(&self) -> AsyncStop {
        self.async_stop.or(self.pipeline.async_stop).unwrap_or_default()
    }

    /// Field-level checks of the single-stage async knobs, on the config as
    /// written (call it before [`Self::normalize_async`]). Which engines may
    /// use them (width, role, features) is the caller's to check.
    pub fn validate_async(&self) -> Result<(), String> {
        if self.async_stop.is_some() && self.async_scheduling != Some(true) {
            return Err("[scheduler] async_stop needs async_scheduling = true".into());
        }
        // Any spelling of `async_scheduling` (even `false`) names a single-stage engine:
        // `[scheduler.pipeline]` (runner, async_stop, ...) is for configured PP roles. Checked on
        // the raw config, before [`Self::normalize_async`] drops an explicit `false`.
        if self.async_scheduling.is_some() && !self.pipeline.is_unset() {
            return Err("[scheduler] async_scheduling and [scheduler.pipeline] are exclusive: \
                        configured PP roles set the pipeline runner, single-stage engines \
                        async_scheduling"
                .into());
        }
        if self.async_scheduling == Some(true) && self.overlap_schedule {
            return Err("[scheduler] async_scheduling (vLLM) and overlap_schedule (SGLang) are exclusive".into());
        }
        Ok(())
    }

    /// Normal form of the async knobs, so equal behaviour has one spelling
    /// (run identity): `async_scheduling = false` is the default (unset), and
    /// `async_scheduling = true` carries its resolved stop rule.
    pub fn normalize_async(&mut self) {
        match self.async_scheduling {
            Some(false) => self.async_scheduling = None,
            Some(true) => self.async_stop = Some(self.async_stop()),
            None => {}
        }
    }
}

/// SPOTLAB: patch 8. Sizing of a P/D hand-off transfer of an `n`-token
/// context of which `resident` prompt tokens are already on the decoder.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HandoffBytes {
    /// `sequence_transfer_bytes(n) − content_blocks_for_tokens(resident) ×
    /// bytes_per_block` on the prefill worker's KV manager: whole content
    /// blocks, sliding windows and per-sequence state, less the decoder's
    /// resident prefix blocks.
    #[default]
    Sequence,
    /// `kv_storage_bytes(n) − kv_storage_bytes(resident)` (the model curve):
    /// no state or block padding, and window bytes wrongly subtracted.
    /// Kept for the original IL hand-off timing tests.
    Legacy,
}

/// SPOTLAB: how much of a waiting request's sequence must fit in the KV cache
/// before the scheduler admits it (TOML: `admission = "full_sequence"` or
/// `"first_chunk"`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AdmissionRule {
    /// The blocks of the request's whole known sequence (prompt plus any
    /// output it generated before a preemption), less its prefix hits on
    /// blocks other requests hold, must be free (free includes evictable
    /// cached blocks). The first chunk must then fit too. A request that
    /// fails waits; it never preempts. This is vLLM's default since v0.19.0
    /// (`scheduler_reserve_full_isl = True`, `allocate_slots(...,
    /// full_sequence_must_fit=True)`; v0.32.0 `kv_cache_manager.py:522-539`,
    /// `sched/scheduler.py:1270`) and AISim's vLLM model
    /// (`vllm_backend.rs::admission_requirement`).
    #[default]
    FullSequence,
    /// Only the blocks of the first scheduled chunk must fit: vLLM before
    /// v0.19.0, or `--no-scheduler-reserve-full-isl`. Under KV pressure this
    /// admits long prompts that then cannot get their next chunk and preempt
    /// (LIFO) the prefill itself. Inference Lab's original behaviour.
    FirstChunk,
}

/// Watermarks for [`SchedulerConfig::balance_set`], as fractions of KV
/// capacity. Admission stops when the running working set reaches `high` and
/// resumes only once it falls below `low` (hysteresis).
#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BalanceSet {
    /// Stop admitting when the running working set reaches this fraction of
    /// KV capacity.
    pub high: f64,
    /// Resume admitting once it falls back below this fraction. `0` (default)
    /// means use `high` (no hysteresis band).
    #[serde(default)]
    pub low: f64,
}

impl BalanceSet {
    /// The resume watermark, defaulting to `high` when unset.
    pub fn low_or_high(&self) -> f64 {
        if self.low > 0.0 {
            self.low
        } else {
            self.high
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if !(self.high > 0.0 && self.high <= 1.0) {
            return Err(format!(
                "[scheduler] balance_set.high must be in (0, 1], got {}",
                self.high
            ));
        }
        if self.low < 0.0 || self.low > self.high {
            return Err(format!(
                "[scheduler] balance_set.low must be in [0, high], got {}",
                self.low
            ));
        }
        Ok(())
    }
}

fn default_true() -> bool {
    true
}

fn default_long_prefill_min_tokens() -> u32 {
    262_144
}

fn default_max_num_partial_prefills() -> u32 {
    1
}

fn default_gpu_memory_utilization() -> f64 {
    0.9
}

impl SchedulerConfig {
    /// Set default prefill threshold based on max model length (vLLM uses 4%)
    /// Only sets threshold if max_num_partial_prefills > 1 (matching vLLM behavior)
    pub fn set_default_prefill_threshold(&mut self, max_model_len: u32) {
        if self.enable_chunked_prefill
            && self.max_num_partial_prefills > 1
            && self.long_prefill_token_threshold == 0
        {
            self.long_prefill_token_threshold = (max_model_len as f64 * 0.04) as u32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: &str = "max_num_batched_tokens = 8192\nmax_num_seqs = 256\npolicy = \"fcfs\"\n\
                        enable_chunked_prefill = true\nblock_size = 16\n";

    #[test]
    fn prefix_caching_defaults_on_and_can_be_disabled() {
        let c: SchedulerConfig = toml::from_str(BASE).unwrap();
        assert!(c.enable_prefix_caching, "vLLM V1 default");
        let c: SchedulerConfig =
            toml::from_str(&format!("{BASE}enable_prefix_caching = false\n")).unwrap();
        assert!(!c.enable_prefix_caching);
    }
}
