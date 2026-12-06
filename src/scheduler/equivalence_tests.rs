//! CONV-DELETE (whole file, with `pp.rs` and `legacy_compat.rs`): the
//! equivalence harness between the old batch paths and the unified
//! `form_batch` / `submit_batch` / `retire_batch`.
//!
//! (a) Legacy `schedule_step` + `record_progress` vs the unified path at
//!     sync P = 1 (Q = 1): identical batches every step and identical
//!     completions (seeded random workloads: prefix sharing, tight KV,
//!     preemption, chunking, policies, admission rules, preemption-free,
//!     balance set, `max_model_len`, resubmissions, speculative decoding).
//! (b) `form_pp_batch` / `submit_pp_batch` / `retire_pp_batch` vs the unified
//!     path at P in {2, 3, 4}, sync V1 (Q = P) and async V2 (Q = P + 1):
//!     identical entries, retirements and outcomes, with free-now
//!     cancellations of running requests.

use super::*;
use crate::config::{BalanceSet, Config};
use std::collections::VecDeque;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(1);
        splitmix64(self.0)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    fn chance(&mut self, pct: u64) -> bool {
        self.below(100) < pct
    }
}

fn kv(config: &Config, blocks: u64, prefix: bool) -> KVCacheManager {
    let model = config.model.clone();
    let bs = config.scheduler.block_size;
    let bytes = blocks * model.kv_block_bytes(bs);
    KVCacheManager::new(
        bytes,
        bs,
        move |t| model.kv_storage_bytes(t),
        config.model.per_sequence_state_bytes(),
        prefix,
    )
}

/// A seeded workload: `(arrival step, request)`.
fn workload(rng: &mut Rng, n: usize, resubmissions: bool) -> Vec<(u32, Request)> {
    let bs = 16u64;
    (0..n)
        .map(|i| {
            let prompt = 1 + rng.below(90) as u32;
            let out = 1 + rng.below(30) as u32;
            let max_out = out + rng.below(8) as u32;
            let mut r = Request::new_with_target(format!("r{i}"), rng.below(3) as i32, 0.0, prompt, max_out, out);
            if rng.chance(70) {
                // A few shared prefix groups.
                let group = rng.below(3);
                let blocks = (u64::from(prompt) / bs) as usize;
                r.prompt_block_hashes = (0..blocks)
                    .map(|k| if k < 2 { 1000 * (group + 1) + k as u64 } else { splitmix64(i as u64 * 7919 + k as u64) })
                    .collect();
            }
            if resubmissions && rng.chance(15) && out > 2 {
                // A resubmission after a lost worker: outputs kept, no resume flag.
                r.num_output_tokens = 1 + rng.below(u64::from(out - 1)) as u32;
                r.first_token_time = Some(0.0);
            }
            (rng.below(40) as u32, r)
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
struct P1Case {
    seed: u64,
    blocks: u64,
    budget: u32,
    threshold: u32,
    policy: &'static str,
    full_sequence: bool,
    preemption_free: bool,
    balance: bool,
    mml: Option<u32>,
    spec: u32,
    mix: bool,
    /// DP-attention lockstep: a random `StepPlan` per step.
    plans: bool,
}

fn p1_scheduler(c: &P1Case) -> Scheduler {
    let mut config = Config::test_default();
    config.scheduler.block_size = 16;
    config.scheduler.enable_chunked_prefill = true;
    config.scheduler.max_num_batched_tokens = c.budget;
    config.scheduler.long_prefill_token_threshold = c.threshold;
    config.scheduler.policy = c.policy.parse().unwrap();
    config.scheduler.admission = if c.full_sequence { AdmissionRule::FullSequence } else { AdmissionRule::FirstChunk };
    config.scheduler.enable_preemption_free = c.preemption_free;
    config.scheduler.max_model_len = c.mml;
    config.scheduler.mix_prefill_with_decode = c.mix;
    if c.balance {
        config.scheduler.balance_set = Some(BalanceSet { high: 0.7, low: 0.5 });
    }
    let k = kv(&config, c.blocks, true);
    let mut s = Scheduler::new(config.scheduler, k);
    if c.spec > 0 {
        s.set_speculation(c.spec, 1);
    }
    s
}

type Row = (String, u32, u32, bool);

fn draft_plan(r: &Request, nextn: u32) -> (u32, Option<u32>) {
    let h = splitmix64(u64::from(r.num_output_tokens) ^ r.request_id.len() as u64 * 31);
    ((h % u64::from(nextn + 1)) as u32, None)
}

fn accepted_for(id: &str, n_out: u32, valid: u32) -> u32 {
    let h = splitmix64(u64::from(n_out) * 131 + id.len() as u64);
    (h % u64::from(valid + 1)) as u32
}

fn plans_for(s: &Scheduler, nextn: u32) -> Vec<(u32, Option<u32>)> {
    s.running()
        .iter()
        .filter(|r| !r.is_prefill() && !r.is_finished())
        .map(|r| draft_plan(r, nextn))
        .collect()
}

/// (a) One P = 1 case; returns the number of non-empty steps compared.
fn run_p1(c: P1Case) -> usize {
    let mut rng = Rng(c.seed);
    let load = workload(&mut rng, 40, true);
    let mut old = p1_scheduler(&c);
    let mut new = p1_scheduler(&c);
    let mut done_old: Vec<(String, u32, bool, Option<u64>)> = Vec::new();
    let mut done_new = done_old.clone();
    let rec = |r: &Request| (r.request_id.clone(), r.num_output_tokens, r.rejected, r.first_token_time.map(f64::to_bits));
    let mut steps = 0;
    let mut plan_rng = Rng(c.seed ^ 0x5EED);
    for step in 0..3000u32 {
        let now = f64::from(step);
        let plan = if c.plans {
            match plan_rng.below(4) {
                0 => StepPlan::Auto,
                1 => StepPlan::Prefill { admit: true },
                2 => StepPlan::Prefill { admit: false },
                _ => StepPlan::Decode,
            }
        } else {
            StepPlan::Auto
        };
        for (_, r) in load.iter().filter(|(at, _)| *at == step) {
            old.add_request_at(r.clone(), now);
            new.add_request_at(r.clone(), now);
        }
        // Legacy pass, as the old engine runs it.
        let d = old.schedule_step(now, plan);
        done_old.extend(d.completed.iter().map(rec));
        let mut rows_old: Vec<Row> = Vec::new();
        let mut adv_old = Vec::new();
        for s in &d.batch {
            let r = &old.running()[s.idx];
            rows_old.push((r.request_id.clone(), r.num_computed_tokens, s.num_tokens, r.is_prefill()));
            let extra = r.spec_extra.min(s.num_tokens);
            let adv = if r.is_prefill() {
                s.num_tokens - extra
            } else {
                let acc = accepted_for(&r.request_id, r.num_output_tokens, r.spec_valid_drafts);
                let mut target = r.target_output_tokens;
                if let (Some(m), None) = (old.config().max_model_len, r.pd_base) {
                    target = target.min(m.saturating_sub(r.num_prompt_tokens));
                }
                (s.num_tokens - extra + acc).min(target.saturating_sub(r.num_output_tokens).max(1))
            };
            adv_old.push((s.idx, adv));
        }
        for (idx, adv) in adv_old {
            old.record_progress(idx, adv, now + 0.5);
        }
        old.recycle_batch(d.batch);
        if c.spec > 0 {
            let p = plans_for(&old, c.spec);
            old.set_draft_plans(&p);
        }

        // Unified path at Q = 1.
        let f = new.form_batch(now, FormOptions { plan, async_v2: false, stages: 1 });
        done_new.extend(f.rejected.iter().map(rec));
        let rows_new: Vec<Row> = f
            .entries
            .iter()
            .map(|(i, e)| {
                assert_eq!(new.running()[*i].inflight.key, e.key);
                (e.request_id.to_string(), e.start, e.tokens, e.prefill)
            })
            .collect();
        assert_eq!(rows_old, rows_new, "case {c:?}, step {step}");
        assert_eq!(d.num_preempted, f.preempted, "case {c:?}, step {step}");
        let commits: Vec<SpecCommit> = f
            .entries
            .iter()
            .map(|(i, e)| SpecCommit {
                accepted_drafts: if e.prefill {
                    0
                } else {
                    accepted_for(&e.request_id, new.running()[*i].num_output_tokens, e.spec.valid_drafts)
                },
                ..SpecCommit::default()
            })
            .collect();
        new.submit_batch(&f, now);
        let entries: Vec<BatchEntry> = f.entries.into_iter().map(|(_, e)| e).collect();
        let r = new.retire_batch(&entries, &commits, now + 0.5);
        assert!(r.outcomes.iter().all(|o| *o == EntryOutcome::Live));
        done_new.extend(r.completed.iter().map(rec));
        if c.spec > 0 {
            let p = plans_for(&new, c.spec);
            new.set_draft_plans(&p);
        }
        // States agree after the pass.
        let st = |s: &Scheduler| -> Vec<(String, u32, u32)> {
            s.running()
                .iter()
                .filter(|r| !r.is_finished())
                .map(|r| (r.request_id.clone(), r.num_computed_tokens, r.num_output_tokens))
                .collect()
        };
        assert_eq!(st(&old), st(&new), "case {c:?}, step {step}");
        if !rows_old.is_empty() {
            steps += 1;
        }
        if step > 40 && old.is_drained() && new.is_drained() && old.running().is_empty() {
            break;
        }
    }
    // Drain the legacy side's last reap.
    let d = old.schedule_step(1e9, StepPlan::Auto);
    done_old.extend(d.completed.iter().map(rec));
    done_old.sort();
    done_new.sort();
    assert_eq!(done_old.len(), load.len(), "case {c:?}: legacy did not finish");
    assert_eq!(done_old, done_new, "case {c:?}");
    steps
}

#[test]
fn p1_unified_path_matches_legacy_schedule_step() {
    let mut total = 0;
    for seed in 0..32u64 {
        let mut rng = Rng(seed * 1_000_003);
        let pick = |rng: &mut Rng, xs: &[&'static str]| xs[rng.below(xs.len() as u64) as usize];
        let c = P1Case {
            seed,
            blocks: [12u64, 20, 40, 400][rng.below(4) as usize],
            budget: [32u32, 64, 256][rng.below(3) as usize],
            threshold: [0u32, 24][rng.below(2) as usize],
            policy: pick(&mut rng, &["fcfs", "fcfs", "sif", "priority", "lof"]),
            full_sequence: rng.chance(60),
            preemption_free: rng.chance(15),
            balance: rng.chance(15),
            mml: if rng.chance(25) { Some(64 + rng.below(40) as u32) } else { None },
            spec: if rng.chance(30) { 1 + rng.below(3) as u32 } else { 0 },
            mix: !rng.chance(15),
            plans: rng.chance(25),
        };
        total += run_p1(c);
    }
    assert!(total > 500, "the harness compared too few steps: {total}");
}

/// (b) One pipelined case.
fn run_pp(seed: u64, stages: u32, asynch: bool) -> usize {
    let mut rng = Rng(seed ^ 0xABCD);
    let blocks = [10u64, 16, 30, 300][rng.below(4) as usize];
    let budget = [24u32, 48, 128][rng.below(3) as usize];
    let threshold = [0u32, 20][rng.below(2) as usize];
    let mml = if rng.chance(30) { Some(48 + rng.below(40) as u32) } else { None };
    let stop = if rng.chance(50) { Some(AsyncStop::MaxTokens) } else { None };
    let sched_cap = if rng.chance(30) { Some(budget / 2) } else { None };
    let mk = || {
        let mut config = Config::test_default();
        config.scheduler.block_size = 16;
        config.scheduler.enable_chunked_prefill = true;
        config.scheduler.long_prefill_token_threshold = threshold;
        config.scheduler.admission = AdmissionRule::FullSequence;
        config.scheduler.max_num_batched_tokens = budget;
        config.scheduler.max_model_len = mml;
        config.scheduler.pipeline.max_num_scheduled_tokens = sched_cap;
        if asynch {
            config.scheduler.pipeline.runner = Some(PpRunner::AsyncV2);
            config.scheduler.pipeline.async_stop = stop;
        }
        let k = kv(&config, blocks, true);
        Scheduler::new(config.scheduler, k)
    };
    let mut old = mk();
    old.enable_pp(stages);
    let mut new = mk();
    let q = (stages + u32::from(asynch)) as usize;
    let opts = FormOptions { plan: StepPlan::Auto, async_v2: asynch, stages };
    let load = workload(&mut rng, 30, true);
    let mut qo: VecDeque<Vec<PpEntry>> = VecDeque::new();
    let mut qn: VecDeque<Vec<BatchEntry>> = VecDeque::new();
    let ctx = format!("seed {seed}, P {stages}, async {asynch}");
    let mut compared = 0;
    let mut now = 0.0;
    for step in 0..20_000u32 {
        now += 0.25;
        for (_, r) in load.iter().filter(|(at, _)| *at * 4 == step) {
            old.add_request_at(r.clone(), now);
            new.add_request_at(r.clone(), now);
        }
        // Occasional free-now cancellation of a running request.
        if rng.chance(2) && !old.running().is_empty() {
            let i = rng.below(old.running().len() as u64) as usize;
            let id = old.running()[i].request_id.clone();
            assert_eq!(old.pp_cancel_running(&id), new.cancel_running(&id), "{ctx}");
        }
        let idle = !old.pp_has_requests() && qo.is_empty();
        assert_eq!(idle, !new.has_requests() && qn.is_empty(), "{ctx} step {step}");
        if idle {
            if step as usize > load.len() * 4 + 200 {
                break;
            }
            continue;
        }
        let mut formed_any = false;
        if qo.len() < q && old.pp_has_requests() {
            let fo = old.form_pp_batch(now);
            let fnew = new.form_batch(now, opts);
            let a: Vec<_> = fo.entries.iter().map(|(i, e)| (*i, e.request_id.clone(), e.attempt, e.start, e.tokens, e.prefill, e.samples, e.needed, e.epoch)).collect();
            let b: Vec<_> = fnew.entries.iter().map(|(i, e)| (*i, e.request_id.to_string(), e.attempt, e.start, e.tokens, e.prefill, e.samples, e.needed, e.epoch)).collect();
            assert_eq!(a, b, "{ctx} step {step}");
            assert_eq!((fo.preempted, fo.step), (fnew.preempted, fnew.step), "{ctx} step {step}");
            let ra: Vec<_> = fo.completed.iter().map(|r| r.request_id.clone()).collect();
            let rb: Vec<_> = fnew.rejected.iter().map(|r| r.request_id.clone()).collect();
            assert_eq!(ra, rb, "{ctx} step {step}");
            if asynch {
                assert_eq!(old.pp_any_step_gated(), new.any_step_gated(), "{ctx} step {step}");
            }
            old.submit_pp_batch(&fo.entries, now);
            new.submit_batch(&fnew, now);
            if !fo.entries.is_empty() {
                compared += 1;
                formed_any = true;
                qo.push_back(fo.entries.into_iter().map(|(_, e)| e).collect());
                qn.push_back(fnew.entries.into_iter().map(|(_, e)| e).collect());
            }
        }
        if !formed_any && !qo.is_empty() {
            let bo = qo.pop_front().unwrap();
            let bn = qn.pop_front().unwrap();
            if asynch {
                assert_eq!(old.pp_any_sampler_live(&bo), new.any_sampler_live(&bn), "{ctx} step {step}");
            }
            let ro = old.retire_pp_batch(&bo, now);
            let rn = new.retire_batch(&bn, &[], now);
            let tn: Vec<_> = rn.committed_tokens.iter().map(|(id, n)| (id.to_string(), *n)).collect();
            assert_eq!(ro.tokens, tn, "{ctx} step {step}");
            let pn: Vec<_> = rn.prefilled.iter().map(|id| id.to_string()).collect();
            assert_eq!(ro.prefilled, pn, "{ctx} step {step}");
            let gn: Vec<_> = rn.progress.iter().map(|(id, a, b, c, d)| (id.to_string(), *a, *b, *c, *d)).collect();
            assert_eq!(ro.progress, gn, "{ctx} step {step}");
            let on: Vec<PpEntryOutcome> = rn
                .outcomes
                .iter()
                .map(|o| match o {
                    EntryOutcome::Live => PpEntryOutcome::Live,
                    EntryOutcome::Stale { delivered } => PpEntryOutcome::Stale { delivered: *delivered },
                    EntryOutcome::Gone => PpEntryOutcome::Gone,
                })
                .collect();
            assert_eq!(ro.outcomes, on, "{ctx} step {step}");
            let co: Vec<_> = ro.completed.iter().map(|r| (r.request_id.clone(), r.num_output_tokens, r.first_token_time.map(f64::to_bits))).collect();
            let cn: Vec<_> = rn.completed.iter().map(|r| (r.request_id.clone(), r.num_output_tokens, r.first_token_time.map(f64::to_bits))).collect();
            assert_eq!(co, cn, "{ctx} step {step}");
            for r in old.running() {
                let n = new.running().iter().find(|x| x.request_id == r.request_id).expect("same running set");
                assert_eq!(old.pp_retired_frontier(r), new.retired_frontier(n), "{ctx} step {step}");
                assert_eq!(old.pp_entries_in_flight(&r.request_id), new.entries_in_flight(&n.request_id), "{ctx}");
            }
            assert_eq!(old.pp_has_requests(), new.has_requests(), "{ctx} step {step}");
        }
        assert_eq!(old.kv_cache_manager().num_free_blocks(), new.kv_cache_manager().num_free_blocks(), "{ctx} step {step}");
        assert_eq!(old.num_preemptions(), new.num_preemptions(), "{ctx}");
    }
    assert!(qo.is_empty() && old.running().is_empty() && old.waiting().is_empty(), "{ctx}: did not drain");
    compared
}

#[test]
fn pipelined_unified_path_matches_form_pp_batch() {
    let mut total = 0;
    for stages in [2u32, 3, 4] {
        for asynch in [false, true] {
            for seed in 0..10u64 {
                total += run_pp(seed * 7 + u64::from(stages), stages, asynch);
            }
        }
    }
    assert!(total > 1000, "the harness compared too few batches: {total}");
}
