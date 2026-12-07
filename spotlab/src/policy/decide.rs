//! Pure decision pieces of the decode-migration policies (docs/design/migration.md §4.3–§4.5):
//! the workload-level fits a policy may read ([`PolicyInputs`]), the migration parameters, the
//! §4.3 deadline schedule and pruning, and the §4.4 SLO / work valuations and the oracle's plan
//! class. No [`Ctx`](super::api::Ctx) access: unit-tested directly. Only observable information
//! is used: never target output lengths (except by the oracle, which is labeled so).

use spotlab_core::{RequestId, Time, WorkerRef};


/// Workload-level output-length survival, fitted on the selection seeds (an empirical
/// distribution of output lengths). Never a request's own target length.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OutputSurvival {
    /// Output lengths, ascending.
    sorted: Vec<u32>,
}

impl OutputSurvival {
    pub fn from_lengths(mut lengths: Vec<u32>) -> Self {
        lengths.sort_unstable();
        OutputSurvival { sorted: lengths }
    }

    pub fn is_empty(&self) -> bool {
        self.sorted.is_empty()
    }

    pub fn len(&self) -> usize {
        self.sorted.len()
    }

    /// Lengths in the sample strictly greater than `x`.
    fn above(&self, x: u64) -> usize {
        self.sorted.len() - self.sorted.partition_point(|&l| u64::from(l) <= x)
    }

    /// `S(k) = P(L > committed + k | L > committed)`, truncated at `max_output` (a request never
    /// outlives its `max_output_tokens`). With no sample beyond `committed` the request is taken
    /// to continue (`1`), the conservative choice for finishing in place.
    pub fn conditional(&self, committed: u32, k: u64, max_output: u32) -> f64 {
        let target = u64::from(committed) + k;
        if target >= u64::from(max_output) {
            return 0.0;
        }
        let den = self.above(u64::from(committed));
        if den == 0 {
            return 1.0;
        }
        self.above(target) as f64 / den as f64
    }
}

/// What a policy constructor may read beyond its parameters (§4: workload-level fits only).
#[derive(Clone, Debug)]
pub struct PolicyInputs {
    pub output_survival: OutputSurvival,
    /// The max-gap SLO `g` (arch §7.2) `admission_hybrid` values against, s: the tightest finite
    /// `max_gap_g_s` over the run's SLO classes; `+∞` without one.
    pub max_gap_g_s: f64,
}

impl Default for PolicyInputs {
    fn default() -> Self {
        PolicyInputs {
            output_survival: OutputSurvival::default(),
            max_gap_g_s: f64::INFINITY,
        }
    }
}

/// `migrate_all` (and later migration policies) parameters; the engine-side ones
/// (`max_concurrent_migrations_per_source`, `migration_mode`, `migration_setup_s`) are applied
/// to IL by the driver and read here for the mode-aware estimates.
#[derive(Clone, Debug, PartialEq)]
pub struct MigrateParams {
    /// Heads in flight per source; `None` = unbounded.
    pub max_concurrent_migrations_per_source: Option<u32>,
    /// `"stop_and_copy"` | `"two_phase"`.
    pub migration_mode: String,
    pub migration_setup_s: f64,
    /// Margin before the deadline: one maximal pass plus estimate error, s.
    pub safety_s: f64,
    /// Finish in place when `P_inplace` exceeds this; else replay now.
    pub p_finish: f64,
    /// `jit_hybrid` / `admission_hybrid` / `oracle_admission`: periodic re-plan interval, s
    /// (`+∞` = re-plan only at the notice and on migration events).
    pub replan_s: f64,
    /// `admission_hybrid` / `oracle_admission`: λ of `value = ΔP_SLO + λ·ΔGPU_s` (0 = pure SLO,
    /// `+∞` = pure work).
    pub lambda: f64,
}

impl Default for MigrateParams {
    fn default() -> Self {
        MigrateParams {
            max_concurrent_migrations_per_source: Some(1),
            migration_mode: "stop_and_copy".into(),
            migration_setup_s: 0.005,
            safety_s: 1.0,
            p_finish: 0.5,
            replan_s: 2.0,
            lambda: 0.0,
        }
    }
}

/// A running decode request on a noticed source, with its §4.4 value at λ = ∞.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub id: RequestId,
    /// The worker it runs on.
    pub src: WorkerRef,
    pub context_tokens: u32,
    pub bytes: u64,
    pub need_blocks: u64,
    /// Recompute GPU-seconds a migration avoids (the source's prefill estimate of its context).
    pub value_s: f64,
}

impl Candidate {
    /// Value per byte.
    pub fn density(&self) -> f64 {
        self.value_s / self.bytes.max(1) as f64
    }
}


/// §4.3 deadline schedule of `cands` (in issue order) from one source: `end_K = deadline −
/// safety_s`, `start_k = end_k − est_k`, `end_{k−1} = start_k`, with `est_k` the transfer time
/// of the bytes at `n_k = n_now + ⌈(start_k − now)/itl⌉` (bytes scaled linearly with context;
/// one refinement of the fixed point). `est(bytes)` is the mode-aware flow estimate. Returns
/// `start_k` per candidate.
pub fn deadline_schedule(
    cands: &[Candidate],
    now: Time,
    deadline: Time,
    safety_s: f64,
    itl: f64,
    est: &dyn Fn(u64) -> f64,
) -> Vec<Time> {
    deadline_schedule_by(cands, now, deadline, safety_s, &|_| itl, &|_, b| est(b))
}

/// [`deadline_schedule`] with a per-candidate `itl` and estimate: one serial schedule of
/// candidates from several sources whose copies share a bottleneck (their instance's NIC).
pub fn deadline_schedule_by(
    cands: &[Candidate],
    now: Time,
    deadline: Time,
    safety_s: f64,
    itl_of: &dyn Fn(&Candidate) -> f64,
    est: &dyn Fn(&Candidate, u64) -> f64,
) -> Vec<Time> {
    let mut starts = vec![0.0; cands.len()];
    let mut end = deadline - safety_s;
    for (k, c) in cands.iter().enumerate().rev() {
        let itl = itl_of(c);
        let grown = |start: Time| -> u64 {
            let dn = if itl > 0.0 {
                ((start - now).max(0.0) / itl).ceil()
            } else {
                0.0
            };
            let n = f64::from(c.context_tokens.max(1));
            (c.bytes as f64 * (n + dn) / n) as u64
        };
        let first = end - est(c, grown(end));
        let start = end - est(c, grown(first));
        starts[k] = start;
        end = start;
    }
    starts
}

/// Prune `cands` (descending density) from the low-density end until the schedule's first start
/// is not in the past. Returns (kept, pruned).
pub fn prune_to_deadline(
    cands: Vec<Candidate>,
    now: Time,
    deadline: Time,
    safety_s: f64,
    itl: f64,
    est: &dyn Fn(u64) -> f64,
) -> (Vec<Candidate>, Vec<Candidate>) {
    prune_to_deadline_by(cands, now, deadline, safety_s, &|_| itl, &|_, b| est(b))
}

/// [`prune_to_deadline`] over [`deadline_schedule_by`].
pub fn prune_to_deadline_by(
    cands: Vec<Candidate>,
    now: Time,
    deadline: Time,
    safety_s: f64,
    itl_of: &dyn Fn(&Candidate) -> f64,
    est: &dyn Fn(&Candidate, u64) -> f64,
) -> (Vec<Candidate>, Vec<Candidate>) {
    let (kept, pruned, _) =
        prune_to_deadline_after(cands, now, now, deadline, safety_s, itl_of, est);
    (kept, pruned)
}

/// [`prune_to_deadline_by`] whose first start may not precede `not_before` (≥ `now`: the shared
/// NIC is busy until then with copies already frozen). Returns (kept, pruned, start per kept).
pub fn prune_to_deadline_after(
    mut cands: Vec<Candidate>,
    now: Time,
    not_before: Time,
    deadline: Time,
    safety_s: f64,
    itl_of: &dyn Fn(&Candidate) -> f64,
    est: &dyn Fn(&Candidate, u64) -> f64,
) -> (Vec<Candidate>, Vec<Candidate>, Vec<Time>) {
    let mut pruned = Vec::new();
    while !cands.is_empty() {
        let starts = deadline_schedule_by(&cands, now, deadline, safety_s, itl_of, est);
        if starts[0] >= not_before {
            return (cands, pruned, starts);
        }
        pruned.push(cands.pop().expect("non-empty"));
    }
    (cands, pruned, Vec::new())
}


/// Fallback when the decode-step estimate has no answer, s.
pub const ITL_FALLBACK_S: f64 = 0.05;

/// Which of the three policies the executor runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HybridKind {
    Jit,
    Admission,
    Oracle,
}

impl HybridKind {
    pub fn name(self) -> &'static str {
        match self {
            HybridKind::Jit => "jit_hybrid",
            HybridKind::Admission => "admission_hybrid",
            HybridKind::Oracle => "oracle_admission",
        }
    }
}


/// The oracle's exhaustive class: subsets up to this many candidates ...
pub const ORACLE_MAX_K: usize = 8;
/// ... and every order of every subset up to this many.
pub const ORACLE_ALL_ORDERS_K: usize = 5;

// ---------------------------------------------------------------------------------------------
// Pure decision pieces (unit-tested directly)

/// `1 − S(⌊D/itl⌋)` from a request's own committed count (patch 11), truncated at its
/// `max_output_tokens`.
pub fn p_inplace_of(survival: &OutputSurvival, committed: u32, max_output: u32, itl: f64, d: f64) -> f64 {
    let k = if itl > 0.0 {
        (d.max(0.0) / itl).floor() as u64
    } else {
        u64::MAX / 2
    };
    1.0 - survival.conditional(committed, k, max_output)
}

/// §4.4 inputs of one candidate, all observable.
#[derive(Clone, Debug, PartialEq)]
pub struct SloInputs {
    /// `now − last_commit_t` (0 without a commit), s.
    pub since_commit_s: f64,
    /// `prefill_estimate_s(context, dst)`, s.
    pub prefill_dst_s: f64,
    /// Time before the copy can start (copies of the same NIC frozen ahead of it), s.
    pub queue_wait_s: f64,
    /// `est_r`: the copy's mode-aware transfer estimate, s.
    pub est_s: f64,
    /// Time per committed token, s.
    pub itl_s: f64,
    pub p_inplace: f64,
}

/// `ΔP_SLO = P_migrate − max(P_inplace, P_recompute)` against the max-gap SLO `g`.
pub fn delta_p_slo(x: &SloInputs, g: f64) -> f64 {
    let p_recompute = f64::from(u8::from(x.since_commit_s + x.prefill_dst_s <= g));
    let p_migrate =
        f64::from(u8::from(x.since_commit_s + x.queue_wait_s + x.est_s + x.itl_s <= g));
    p_migrate - x.p_inplace.max(p_recompute)
}

/// `ΔGPU_s` of §4.4: the expected recompute GPU-seconds a migration avoids — the recompute
/// (`value_s` wall-seconds on a `tp`-GPU replica) unless the request finishes in place.
pub fn delta_gpu_s(value_s: f64, tp: u32, p_inplace: f64) -> f64 {
    (1.0 - p_inplace).max(0.0) * f64::from(tp.max(1)) * value_s
}

/// `admission_hybrid`'s ranking of a candidate: `(selected, key)` where the key orders the
/// selected ones (descending) — `value / bytes` with `value = ΔP + λ·ΔGPU_s`; at `λ = ∞` the
/// value is pure work (`ΔGPU_s / bytes`, every candidate with work selected), at finite λ only
/// `value > 0` is selected.
pub fn admission_rank(dp: f64, gpu_s: f64, bytes: u64, lambda: f64) -> (bool, f64) {
    let b = bytes.max(1) as f64;
    if lambda.is_infinite() {
        (gpu_s > 0.0, gpu_s / b)
    } else {
        let v = dp + lambda * gpu_s;
        (v > 0.0, v / b)
    }
}

/// The oracle's plan class over `k` candidates (indices into the density order): every ordered
/// subset when `k ≤` [`ORACLE_ALL_ORDERS_K`] (326 plans at 5), else every subset in density
/// order (2^k). The empty plan comes first.
pub fn oracle_plans(k: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    if k <= ORACLE_ALL_ORDERS_K {
        fn rec(k: usize, cur: &mut Vec<usize>, used: &mut Vec<bool>, out: &mut Vec<Vec<usize>>) {
            out.push(cur.clone());
            for i in 0..k {
                if !used[i] {
                    used[i] = true;
                    cur.push(i);
                    rec(k, cur, used, out);
                    cur.pop();
                    used[i] = false;
                }
            }
        }
        rec(k, &mut Vec::new(), &mut vec![false; k], &mut out);
    } else {
        for mask in 0u32..(1u32 << k) {
            out.push((0..k).filter(|i| mask & (1 << i) != 0).collect());
        }
    }
    out
}

/// What the oracle knows about one candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct OracleCand {
    /// Output tokens still to commit (target − committed).
    pub remaining: u32,
    pub itl_s: f64,
    /// Recompute GPU-seconds a recompute costs (and a migration or in-place finish avoids).
    pub gpu_s: f64,
    /// `now − last_commit_t + prefill_estimate_s(context, dst)`: the gap of a replay now.
    pub replay_gap_s: f64,
}

impl OracleCand {
    /// When it finishes in place, left alone from `now`.
    pub fn finish(&self, now: Time) -> Time {
        now + f64::from(self.remaining) * self.itl_s
    }
}

/// One plan's outcome on the source model: (requests within the gap SLO, recompute GPU-seconds
/// avoided). `starts[j]` is the scheduled start of `plan[j]`; `est_of(i, start)` its copy
/// estimate when it starts then. A planned request that finishes before its start never moves;
/// one that moves has gap `itl + est`; an unplanned one finishes in place if it can by the
/// deadline, else is replayed now (the oracle's own fallback).
pub fn oracle_outcome(
    cands: &[OracleCand],
    plan: &[usize],
    starts: &[Time],
    est_of: &dyn Fn(usize, Time) -> f64,
    now: Time,
    deadline: Time,
    g: f64,
) -> (u32, f64) {
    let mut ok = 0u32;
    let mut saved = 0.0;
    for (i, c) in cands.iter().enumerate() {
        let finish = c.finish(now);
        if let Some(j) = plan.iter().position(|&p| p == i) {
            saved += c.gpu_s;
            if finish <= starts[j] || c.itl_s + est_of(i, starts[j]) <= g {
                ok += 1;
            }
        } else if finish <= deadline {
            saved += c.gpu_s;
            ok += 1;
        } else if c.replay_gap_s <= g {
            ok += 1;
        }
    }
    (ok, saved)
}

/// Whether outcome `a` beats `b` under λ (`ok + λ·saved`; at λ = ∞ saved first, then ok).
pub fn oracle_better(a: (u32, f64), b: (u32, f64), lambda: f64) -> bool {
    if lambda.is_infinite() {
        (a.1, a.0) > (b.1, b.0)
    } else {
        f64::from(a.0) + lambda * a.1 > f64::from(b.0) + lambda * b.1 + 1e-12
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn survival_is_conditional_and_truncated() {
        let s = OutputSurvival::from_lengths(vec![10, 20, 30, 40]);
        // P(L > 15 | L > 5) = 3/4.
        assert!((s.conditional(5, 10, 1000) - 0.75).abs() < 1e-12);
        // P(L > 35 | L > 25) = 1/2.
        assert!((s.conditional(25, 10, 1000) - 0.5).abs() < 1e-12);
        // Truncated at max_output.
        assert_eq!(s.conditional(5, 10, 15), 0.0);
        // Beyond the sample: taken to continue.
        assert_eq!(s.conditional(50, 1, 1000), 1.0);
    }

    fn cand(id: &str, n: u32, bytes: u64, value: f64) -> Candidate {
        Candidate {
            id: RequestId(id.into()),
            src: WorkerRef(0),
            context_tokens: n,
            bytes,
            need_blocks: 1,
            value_s: value,
        }
    }

    #[test]
    fn schedule_runs_back_from_the_deadline_and_prunes_low_density() {
        // 1 GB/s, no growth (itl = inf effectively 0 tokens).
        let est = |b: u64| b as f64 / 1e9;
        let c = vec![cand("a", 1000, 2_000_000_000, 4.0), cand("b", 1000, 3_000_000_000, 3.0)];
        let starts = deadline_schedule(&c, 0.0, 10.0, 1.0, 0.0, &est);
        assert!((starts[1] - 6.0).abs() < 1e-9);
        assert!((starts[0] - 4.0).abs() < 1e-9);
        // A 4 s window holds only `a` (2 s) after pruning `b`.
        let (kept, pruned) = prune_to_deadline(c, 0.0, 5.0, 1.0, 0.0, &est);
        assert_eq!(kept.len(), 1);
        assert_eq!(pruned[0].id.0, "b");
    }

    #[test]
    fn schedule_accounts_for_growth_while_waiting() {
        let est = |b: u64| b as f64 / 1e9;
        let c = vec![cand("a", 1000, 1_000_000_000, 1.0)];
        // Starting 9 s from now at 0.01 s/token the context grows by 900 tokens: 1.9 GB.
        let s = deadline_schedule(&c, 0.0, 10.0, 0.0, 0.01, &est);
        assert!(s[0] < 9.0 && s[0] > 7.9, "{s:?}");
    }
}

