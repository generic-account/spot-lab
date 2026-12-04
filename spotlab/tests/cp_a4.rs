//! AISim A4 regression. Specs were compiled by pinned AISim + A1.
#![cfg(feature = "aisim")]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use aisim_core::perfmodel::engine::{
    Engine,
    spec::{EngineSpec, OpSpec},
};
use aisim_core::{ForwardPassMetrics, ScheduledRequestMetrics};
use inference_lab::compute::{CpCounters, RankBatch, StepPricer};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use spotlab::pricer::AisimPricer;

#[path = "../../spotlab-core/tests/support/paths.rs"]
mod paths;

fn systems() -> Option<PathBuf> {
    let repo = paths::repo_root(env!("CARGO_MANIFEST_DIR"));
    let root = paths::data_dir(&repo)
        .join("vendor/aisim_data_cache/systems/local-1532e7b8a25266a9-7874681bc00f");
    find_systems(
        root,
        std::env::var_os("AICONFIGURATOR_SYSTEMS_PATH").map(PathBuf::from),
    )
}

fn find_systems(root: PathBuf, fallback: Option<PathBuf>) -> Option<PathBuf> {
    let found = std::iter::once(root.clone())
        .chain(fallback)
        .find(|dir| dir.join("h200_sxm.yaml").is_file());
    if found.is_none() {
        eprintln!(
            "skipped AISim A4 silicon tests: no H200 systems under {}",
            root.display()
        );
    }
    found
}

#[test]
fn systems_falls_back_to_configured_path() {
    let fallback = std::env::temp_dir().join(format!("spotlab-cp-a4-{}", std::process::id()));
    std::fs::create_dir(&fallback).unwrap();
    let yaml = fallback.join("h200_sxm.yaml");
    std::fs::write(&yaml, "").unwrap();
    let found = find_systems(fallback.join("missing"), Some(fallback.clone()));
    std::fs::remove_file(yaml).unwrap();
    std::fs::remove_dir(&fallback).unwrap();
    assert_eq!(found, Some(fallback));
}

fn rank(prefill: &[(u64, u64)], decode_past: &[u64]) -> ForwardPassMetrics {
    ForwardPassMetrics {
        scheduled_requests: ScheduledRequestMetrics {
            extend_lengths: Some(
                prefill
                    .iter()
                    .map(|&(q, _)| q)
                    .chain(decode_past.iter().map(|_| 1))
                    .collect(),
            ),
            past_kv_lengths: Some(
                prefill
                    .iter()
                    .map(|&(_, p)| p)
                    .chain(decode_past.iter().copied())
                    .collect(),
            ),
            num_prefill_requests: prefill.len() as u32,
            sum_prefill_tokens: prefill.iter().map(|&(q, _)| q).sum::<u64>() as u32,
            sum_prefill_kv_tokens: prefill.iter().map(|&(_, p)| p).sum::<u64>() as u32,
            num_decode_requests: decode_past.len() as u32,
            sum_decode_kv_tokens: decode_past.iter().map(|p| p + 1).sum::<u64>() as u32,
            ..Default::default()
        },
        ..Default::default()
    }
}

const LLAMA: &[u8] = include_bytes!("fixtures/cp_a4/llama.bin");
const DEEPSEEK: &[u8] = include_bytes!("fixtures/cp_a4/deepseek.bin");
const KIMI: &[u8] = include_bytes!("fixtures/cp_a4/kimi.bin");
const KIMI2: &[u8] = include_bytes!("fixtures/cp_a4/kimi2.bin");
const KIMI8: &[u8] = include_bytes!("fixtures/cp_a4/kimi8.bin");

fn flagged_spec(bytes: &[u8]) -> EngineSpec {
    let mut spec = EngineSpec::from_bincode(bytes).unwrap();
    spec.engine
        .extra
        .insert("spotlab.mla_vllm_partition".into(), "1".into());
    spec.engine
        .extra
        .insert("spotlab.mla_decode_threshold".into(), "512".into());
    spec
}

fn flagged(bytes: &[u8], systems: &Path) -> Engine {
    Engine::from_spec_bytes(&flagged_spec(bytes).to_bincode().unwrap(), systems).unwrap()
}

#[test]
fn aisim_pricer_transports_exact_rows_to_a4() {
    let Some(systems) = systems() else { return };
    let pricer = AisimPricer::from_spec_bytes(&flagged_spec(KIMI2).to_bincode().unwrap(), &systems)
        .unwrap()
        .with_cp_rows()
        .unwrap();
    let mixed = RankBatch {
        num_prefill_requests: 2,
        sum_prefill_tokens: 1025,
        sum_prefill_kv_tokens: 4096,
        num_decode_requests: 2,
        sum_decode_kv_tokens: 1503,
        prefill_rows: vec![(1, 4096), (1024, 0)],
        decode_contexts: vec![501, 1002],
    };
    let expected = pricer
        .engine()
        .forward_pass_report(&[rank(&[(1, 4096), (1024, 0)], &[500, 1001])])
        .unwrap();
    assert!(expected.time_ms > 0.0);
    assert_eq!(expected.g1_rows, 3);
    assert_eq!(expected.mha_rows, 1);
    let actual = pricer
        .engine()
        .forward_pass_report(&pricer.encode_ranks(std::slice::from_ref(&mixed)).unwrap())
        .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(
        pricer.price_ms(&[mixed]).unwrap().to_bits(),
        expected.time_ms.to_bits()
    );
    assert_eq!(pricer.price_ms(&[RankBatch::default()]).unwrap(), 0.0);
}

fn cp_counters(
    report: aisim_core::perfmodel::engine::PassReport,
    priced_passes: u64,
) -> CpCounters {
    CpCounters {
        priced_passes,
        mix_plan_passes: report.mix_plan_passes * priced_passes,
        g1_rows: report.g1_rows * priced_passes,
        se_cold_rows: report.se_cold_rows * priced_passes,
        se_warm_rows: report.se_warm_rows * priced_passes,
        mha_rows: report.mha_rows * priced_passes,
        cold_short_moved: report.cold_short_moved * priced_passes,
        head_corr_calls: report.head_corr_calls * priced_passes,
        head_corr_floored: report.head_corr_floored * priced_passes,
        se_floor_bound: report.se_floor_bound * priced_passes,
    }
}

fn rank_batch(prefill: &[(u64, u64)], decode_past: &[u64]) -> RankBatch {
    RankBatch {
        num_prefill_requests: prefill.len() as u32,
        sum_prefill_tokens: prefill.iter().map(|&(q, _)| q as u32).sum(),
        sum_prefill_kv_tokens: prefill.iter().map(|&(_, past)| past as u32).sum(),
        num_decode_requests: decode_past.len() as u32,
        sum_decode_kv_tokens: decode_past.iter().map(|past| *past as u32 + 1).sum(),
        prefill_rows: prefill
            .iter()
            .map(|&(q, past)| (q as u32, past as u32))
            .collect(),
        decode_contexts: decode_past.iter().map(|past| *past as u32 + 1).collect(),
    }
}

/// Reference the vLLM slot rule with FIFO queues of displaced rows by
/// region. Count the slowest stripe by placing every token on its rank.
fn mla_oracle(prefill: &[(u64, u64)], decode_past: &[u64], dcp: usize) -> (CpCounters, u64) {
    let rows: Vec<_> = prefill
        .iter()
        .copied()
        .chain(decode_past.iter().map(|&past| (1, past)))
        .collect();
    let region = |i: usize| match rows[i] {
        (_, 0) => 3,
        (q, _) if q > 512 => 2,
        _ if i < prefill.len() => 1,
        _ => 0,
    };
    let targets: Vec<_> = (0..4)
        .flat_map(|group| {
            (0..rows.len())
                .filter(move |&i| region(i) == group)
                .map(move |_| group)
        })
        .collect();
    let mut displaced: [_; 4] = std::array::from_fn(|_| Vec::new());
    for (i, &target) in targets.iter().enumerate() {
        if region(i) != target {
            displaced[region(i)].push(rows[i]);
        }
    }

    let mut displaced = displaced.map(Vec::into_iter);
    let mut counts = CpCounters::default();
    let mut rank_tokens = vec![0; dcp];
    let mut mha = false;
    for (i, target) in targets.into_iter().enumerate() {
        let (q, past) = if region(i) == target {
            rows[i]
        } else {
            displaced[target].next().unwrap()
        };
        mha |= q > 512;
        match (mha, q, past) {
            (true, _, _) => {
                counts.mha_rows += 1;
                counts.cold_short_moved += u64::from(q <= 512 && past == 0);
            }
            (false, 1, _) => {
                counts.g1_rows += 1;
                for token in 0..=past {
                    rank_tokens[(token % dcp as u64) as usize] += 1;
                }
            }
            (false, _, 0) => counts.se_cold_rows += 1,
            (false, _, _) => counts.se_warm_rows += 1,
        }
    }
    let short = counts.se_cold_rows + counts.se_warm_rows;
    counts.mix_plan_passes = u64::from(short > 0 || (counts.mha_rows > 0 && counts.g1_rows > 0));
    counts.head_corr_calls =
        u64::from(dcp > 1) * (u64::from(counts.g1_rows > 0) + u64::from(counts.se_warm_rows > 0));
    (counts, rank_tokens.into_iter().max().unwrap())
}

fn check_active_dcp_pricer(bytes: &[u8], systems: &Path) {
    let pricer = AisimPricer::from_spec_bytes(bytes, systems)
        .unwrap()
        .with_cp_rows()
        .unwrap();
    let direct = Engine::from_spec_bytes(bytes, systems).unwrap();
    assert_eq!(pricer.cp_counters(), Some(CpCounters::default()));
    let mut cases = vec![
        (vec![], vec![1, 3]),
        (vec![], vec![2, 2]),
        (vec![], vec![131_071, 131_073]),
        (vec![], vec![131_072, 131_072]),
        (vec![(1, 4096)], vec![]),
        (vec![(64, 0)], vec![]),
        (vec![(1024, 0)], vec![]),
        (vec![(1, 4096), (512, 100), (513, 100)], vec![500, 1001]),
        (vec![(64, 0), (1024, 0)], vec![1024]),
        (vec![(1024, 0), (64, 0)], vec![1024]),
        (vec![(64, 0), (1024, 0), (1, 0)], vec![1024]),
        (vec![(1, 0), (1024, 0), (64, 0)], vec![1024]),
        (vec![], vec![]),
    ];
    // Fixed seed and a small row alphabet make failures reproducible.
    let mut seed = 42_u32;
    let mut next = |n| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 16) as usize % n
    };
    let rows = [
        (1, 0),
        (1, 501),
        (64, 0),
        (64, 1024),
        (512, 0),
        (512, 512),
        (513, 0),
        (513, 513),
        (1024, 0),
    ];
    for _ in 0..48 {
        let prefill = (0..next(6)).map(|_| rows[next(rows.len())]).collect();
        let decode = (0..next(6)).map(|_| 1 + next(8192) as u64).collect();
        cases.push((prefill, decode));
    }

    // These pairs have equal batch size and total KV but different stripe sums.
    for (i, expected) in [3, 4, 131_073, 131_074].into_iter().enumerate() {
        let (prefill, decode) = &cases[i];
        assert_eq!(mla_oracle(prefill, decode, 2).1, expected);
    }

    let mut total = CpCounters::default();
    for (prefill, decode) in cases {
        let input = rank_batch(&prefill, &decode);
        let expected_metrics = rank(&prefill, &decode);
        let encoded = pricer.encode(&input).unwrap().scheduled_requests;
        let expected = &expected_metrics.scheduled_requests;
        assert_eq!(encoded.num_prefill_requests, expected.num_prefill_requests);
        assert_eq!(encoded.sum_prefill_tokens, expected.sum_prefill_tokens);
        assert_eq!(
            encoded.sum_prefill_kv_tokens,
            expected.sum_prefill_kv_tokens
        );
        assert_eq!(encoded.num_decode_requests, expected.num_decode_requests);
        assert_eq!(encoded.sum_decode_kv_tokens, expected.sum_decode_kv_tokens);
        assert_eq!(encoded.extend_lengths, expected.extend_lengths);
        assert_eq!(encoded.past_kv_lengths, expected.past_kv_lengths);

        let report = direct.forward_pass_report(&[expected_metrics]).unwrap();
        let (oracle, _) = mla_oracle(&prefill, &decode, 2);
        assert_eq!(
            CpCounters {
                mix_plan_passes: report.mix_plan_passes,
                g1_rows: report.g1_rows,
                se_cold_rows: report.se_cold_rows,
                se_warm_rows: report.se_warm_rows,
                mha_rows: report.mha_rows,
                cold_short_moved: report.cold_short_moved,
                head_corr_calls: report.head_corr_calls,
                ..CpCounters::default()
            },
            oracle,
            "prefill {prefill:?}, decode past {decode:?}"
        );

        // Compare independent direct pricing to IL's actual pricing entry point,
        // once on first use and once more with the AISim rank memo populated.
        for copies in 1..=2 {
            let seconds = pricer.step_time_s(std::slice::from_ref(&input)).unwrap();
            assert_eq!(seconds.to_bits(), (report.time_ms / 1000.0).to_bits());
            let current = pricer.cp_counters().unwrap();
            assert_eq!(
                current,
                CpCounters {
                    priced_passes: total.priced_passes + copies,
                    mix_plan_passes: total.mix_plan_passes + report.mix_plan_passes * copies,
                    g1_rows: total.g1_rows + report.g1_rows * copies,
                    se_cold_rows: total.se_cold_rows + report.se_cold_rows * copies,
                    se_warm_rows: total.se_warm_rows + report.se_warm_rows * copies,
                    mha_rows: total.mha_rows + report.mha_rows * copies,
                    cold_short_moved: total.cold_short_moved + report.cold_short_moved * copies,
                    head_corr_calls: total.head_corr_calls + report.head_corr_calls * copies,
                    head_corr_floored: total.head_corr_floored + report.head_corr_floored * copies,
                    se_floor_bound: total.se_floor_bound + report.se_floor_bound * copies,
                }
            );
        }
        total = pricer.cp_counters().unwrap();
    }
    let mut invalid = rank_batch(&[(1, 4096)], &[500]);
    invalid.sum_decode_kv_tokens += 1;
    assert!(pricer.step_time_s(&[invalid]).is_err());
    assert_eq!(pricer.cp_counters(), Some(total));
}

#[test]
fn cp_active_dcp_v_int_and_partition_oracle() {
    let Some(systems) = systems() else { return };
    check_active_dcp_pricer(&flagged_spec(KIMI2).to_bincode().unwrap(), &systems);
}

#[test]
fn cp_active_dcp_v_int_final_kimi() {
    let path = std::env::var_os("SPOTLAB_S1_K2_KIMI_DCP2_SPEC");
    let Some(systems) = systems() else {
        assert!(path.is_none(), "S1-K2 systems directory is required");
        return;
    };
    let expected = include_bytes!("../../tools/planner/cp_artifacts/kimi-k2.5.h200_sxm.tp8.dcp2.bin");
    let bytes = path.map(|path| std::fs::read(path).unwrap());
    let bytes = bytes.as_deref().unwrap_or(expected);
    assert_eq!(bytes, expected);
    check_active_dcp_pricer(bytes, &systems);
    check_stripe_mean(bytes, &systems);
}

#[test]
fn cp_mla_stripe_mean_prices_like_uniform_local_kv() {
    let Some(systems) = systems() else { return };
    check_stripe_mean(&flagged_spec(KIMI2).to_bincode().unwrap(), &systems);
}

fn check_stripe_mean(bytes: &[u8], systems: &Path) {
    let mut spec = EngineSpec::from_bincode(bytes).unwrap();
    // A4 requires both phase modules. Zero the context module's contribution
    // and omit the other operators to isolate the generation lookup.
    let mut context = spec
        .context_ops
        .iter()
        .map(primary_op)
        .find_map(|op| match op {
            OpSpec::MlaModuleContext(module) => Some(module.clone()),
            _ => None,
        })
        .expect("expected an MLA context module");
    context.scale_factor = 0.0;
    spec.context_ops = vec![OpSpec::MlaModuleContext(context)];
    let mut modules = spec
        .generation_ops
        .iter()
        .map(primary_op)
        .filter_map(|op| match op {
            OpSpec::MlaModuleGeneration(module) => Some(module.clone()),
            _ => None,
        });
    let mut module = modules.next().expect("expected an MLA generation module");
    assert!(
        modules.next().is_none(),
        "expected one MLA generation module"
    );
    spec.generation_ops = vec![OpSpec::MlaModuleGeneration(module.clone())];
    let dcp = module.dcp_size;
    let scale = module.scale_factor;
    module.dcp_size = 1;
    module.scale_factor = 1.0;
    let mut gathered = module.clone();
    gathered.num_heads *= dcp;
    let pricer = AisimPricer::from_spec_bytes(&spec.to_bincode().unwrap(), systems)
        .unwrap()
        .with_cp_rows()
        .unwrap();
    let db = pricer.engine().database();

    let reference = |batch, local_kv| {
        // The unpartitioned query accepts local KV directly. Apply the
        // head correction separately, using the pinned minimum grid key.
        let query = |kv| {
            [&module, &gathered].map(|op| op.query_generation(db, batch, kv).unwrap().latency_ms)
        };
        let [local_min, gathered_min] = query(2);
        let [local, full] = query(local_kv);
        (full - (gathered_min - local_min).max(0.0)).max(local) * scale
    };

    let ragged = [131_070, 131_072, 131_072];
    let cases: [(&[(u64, u64)], &[u64]); 3] = [
        (&[], &ragged),
        (&[(1024, 0)], &ragged),
        (&[(1, 131_072)], &[]),
    ];
    let mut rejects_lower_lookup = false;
    let mut rejects_higher_lookup = false;
    for (prefill, past) in cases {
        let (counts, stripe_sum) = mla_oracle(prefill, past, dcp as usize);
        let batch = counts.g1_rows as u32;
        let local_kv = stripe_sum.div_ceil(counts.g1_rows) as u32;
        assert_eq!(local_kv, 65_537);
        let actual = pricer
            .price_ms(&[rank_batch(prefill, past)])
            .unwrap()
            .to_bits();
        assert_eq!(
            actual,
            reference(batch, local_kv).to_bits(),
            "prefill {prefill:?}, decode past {past:?}, oracle local KV {local_kv}"
        );
        // Mutation controls at the lookup boundary. The equality above
        // must fail if A4 uniformly shifts its local KV by either sign.
        rejects_lower_lookup |= actual != reference(batch, local_kv - 1).to_bits();
        rejects_higher_lookup |= actual != reference(batch, local_kv + 1).to_bits();
    }
    assert!(
        rejects_lower_lookup,
        "fixtures must detect a -1 stripe shift"
    );
    assert!(
        rejects_higher_lookup,
        "fixtures must detect a +1 stripe shift"
    );
}

fn primary_op(op: &OpSpec) -> &OpSpec {
    match op {
        OpSpec::Fallback(fallback) => primary_op(&fallback.primary),
        _ => op,
    }
}

#[test]
fn cp_baseline_reports_and_legacy_pricer_keeps_replay() {
    let Some(systems) = systems() else { return };
    let bytes = flagged_spec(KIMI).to_bincode().unwrap();
    let cp = AisimPricer::from_spec_bytes(&bytes, &systems)
        .unwrap()
        .with_cp_rows()
        .unwrap();
    let prefill = [(1, 4096), (1024, 0)];
    let decode = [500, 1001];
    let input = rank_batch(&prefill, &decode);
    let report = cp
        .engine()
        .forward_pass_report(&[rank(&prefill, &decode)])
        .unwrap();
    assert_eq!(
        cp.price_ms(std::slice::from_ref(&input)).unwrap().to_bits(),
        report.time_ms.to_bits()
    );
    assert_eq!(cp.cp_counters(), Some(cp_counters(report, 1)));

    let legacy = AisimPricer::from_spec_bytes(LLAMA, &systems).unwrap();
    let mut legacy_metrics = rank(&prefill, &decode);
    legacy_metrics.scheduled_requests.extend_lengths = None;
    legacy_metrics.scheduled_requests.past_kv_lengths = None;
    legacy_metrics.scheduled_requests.sum_decode_kv_tokens = 1502;
    let replay = legacy
        .engine()
        .forward_pass_time_ms(&[legacy_metrics])
        .unwrap();
    assert_eq!(
        legacy.price_ms(&[input]).unwrap().to_bits(),
        replay.to_bits()
    );
    assert_eq!(legacy.cp_counters(), None);
}

#[derive(Deserialize)]
struct Baseline {
    spec_sha256: String,
    prefill_bits: u64,
    decode_bits: Vec<u64>,
    mixed_bits: Vec<u64>,
}

#[test]
fn mixed_routing_probe() {
    let pinned: BTreeMap<String, Baseline> = serde_json::from_str(include_str!(
        "../../tools/validation/cp/mix_routing_pinned.json"
    ))
    .unwrap();
    let specs: [(&str, &[u8]); 3] = [("kimi", KIMI), ("deepseek", DEEPSEEK), ("llama", LLAMA)];
    for (name, bytes) in specs {
        let baseline = &pinned[name];
        assert_eq!(format!("{:x}", Sha256::digest(bytes)), baseline.spec_sha256);
        let spec = EngineSpec::from_bincode(bytes).unwrap();
        assert_eq!(spec.to_bincode().unwrap(), bytes);
        let Some(systems) = systems() else { continue };
        let engine = Engine::from_spec_bytes(bytes, &systems).unwrap();
        let prefill = [(2048, 0)];
        let prefill_ms = engine.forward_pass_time_ms(&[rank(&prefill, &[])]).unwrap();
        assert_eq!(
            prefill_ms.to_bits(),
            baseline.prefill_bits,
            "{name} prefill"
        );
        let mut previous = 0.0;
        for (index, kv) in [1024, 16384, 65536, 262144].into_iter().enumerate() {
            let decode = [kv - 1; 32];
            let decode_ms = engine.forward_pass_time_ms(&[rank(&[], &decode)]).unwrap();
            let mixed = engine
                .forward_pass_time_ms(&[rank(&prefill, &decode)])
                .unwrap();
            assert_eq!(
                decode_ms.to_bits(),
                baseline.decode_bits[index],
                "{name} decode {kv}"
            );
            if name == "llama" {
                assert_eq!(
                    mixed.to_bits(),
                    baseline.mixed_bits[index],
                    "{name} mixed {kv}"
                );
            } else {
                assert!(mixed > previous && mixed >= decode_ms && mixed >= prefill_ms);
                assert_ne!(mixed.to_bits(), baseline.mixed_bits[index]);
                let mut expected = 0.0;
                for mla in [false, true] {
                    let indices: Vec<_> = spec
                        .context_ops
                        .iter()
                        .enumerate()
                        .filter_map(|(index, op)| {
                            ((op.name() == "context_mla_block") == mla).then_some(index)
                        })
                        .collect();
                    let isl = if mla { 2048 } else { 2080 };
                    for (_, latency, _, _) in engine
                        .evaluate_context_ops(&indices, 1, isl, 0, 1.0, None)
                        .unwrap()
                    {
                        expected += latency;
                    }
                }
                let generation = spec
                    .generation_ops
                    .iter()
                    .position(|op| op.name() == "generation_mla_block")
                    .unwrap();
                expected += engine
                    .evaluate_generation_ops(&[generation], 32, kv as u32, 1.0, 0, None)
                    .unwrap()[0]
                    .1;
                assert_eq!(
                    mixed.to_bits(),
                    expected.to_bits(),
                    "{name} full FPM ledger at {kv}"
                );
            }
            println!(
                "{name} KV={kv} old={:.12} new={mixed:.12}",
                f64::from_bits(baseline.mixed_bits[index])
            );
            previous = mixed;
        }
    }
}

#[derive(Deserialize)]
struct Rows {
    rows: BTreeMap<String, [u64; 3]>,
    row_cases: Vec<RowCase>,
}

#[derive(Deserialize)]
struct RowCase {
    id: String,
    input: Vec<String>,
    mqa_rows: u64,
    mqa_tokens: u64,
}

#[test]
fn mla_partition_dispatch_and_memo() {
    let Some(systems) = systems() else { return };
    let fixtures: Rows = toml::from_str(include_str!(
        "../../tools/validation/cp/mla_expectations.toml"
    ))
    .unwrap();
    for bytes in [KIMI, KIMI2, KIMI8] {
        let engine = flagged(bytes, &systems);
        let original = Engine::from_spec_bytes(bytes, &systems).unwrap();
        assert_eq!(
            engine.forward_pass_report(&[rank(&[], &[])]).unwrap(),
            Default::default()
        );
        for case in &fixtures.row_cases {
            // The fixture expresses input-slot order. Use the prefill bucket
            // to preserve that order, representing the decode as a warm q=1 row.
            let input: Vec<_> = case
                .input
                .iter()
                .map(|name| {
                    let [q, past, _] = fixtures.rows[name];
                    (q, past)
                })
                .collect();
            let report = engine.forward_pass_report(&[rank(&input, &[])]).unwrap();
            assert_eq!(
                report.g1_rows + report.se_cold_rows + report.se_warm_rows,
                case.mqa_rows,
                "{}",
                case.id
            );
            // The fixture's short rows have fixed extents by class:
            // q=1 decode/warm1, q=64 cold and q=512 warm.
            assert_eq!(
                report.g1_rows + 64 * report.se_cold_rows + 512 * report.se_warm_rows,
                case.mqa_tokens,
                "{}",
                case.id
            );
            assert_eq!(
                report.mha_rows,
                input.len() as u64 - case.mqa_rows,
                "{}",
                case.id
            );
        }

        // Also exercise actual bucket-ordered transport. With decode
        // initially last, only the first and last slots move.
        let short_first = engine
            .forward_pass_report(&[rank(&[(64, 0), (1024, 0)], &[1024])])
            .unwrap();
        let long_first = engine
            .forward_pass_report(&[rank(&[(1024, 0), (64, 0)], &[1024])])
            .unwrap();
        assert_eq!(
            (short_first.se_cold_rows, short_first.cold_short_moved),
            (0, 1)
        );
        assert_eq!(
            (long_first.se_cold_rows, long_first.cold_short_moved),
            (1, 0)
        );

        let pure_mha = rank(&[(2048, 131_072)], &[]);
        let mha = engine.forward_pass_report(&[pure_mha.clone()]).unwrap();
        assert_eq!(mha.mix_plan_passes, 0);
        assert_eq!(
            mha.time_ms.to_bits(),
            original
                .forward_pass_time_ms(&[pure_mha])
                .unwrap()
                .to_bits()
        );
        let warm = engine
            .forward_pass_report(&[rank(&[(64, 131_072)], &[])])
            .unwrap();
        assert_eq!((warm.se_warm_rows, warm.mix_plan_passes), (1, 1));
        let cold = engine
            .forward_pass_report(&[rank(&[(64, 0)], &[])])
            .unwrap();
        assert_eq!((cold.se_cold_rows, cold.mix_plan_passes), (1, 1));
        let decode = engine
            .forward_pass_report(&[rank(&[(1, 500)], &[1001])])
            .unwrap();
        assert_eq!((decode.g1_rows, decode.mix_plan_passes), (2, 0));
        let mut prior = 0.0;
        for kv in [1024, 16384, 65536, 262144] {
            let report = engine
                .forward_pass_report(&[rank(&[(2048, 0)], &[kv - 1; 32])])
                .unwrap();
            assert!(report.time_ms > prior);
            assert_eq!(report.head_corr_calls, u64::from(bytes != KIMI));
            prior = report.time_ms;
        }

        let a = rank(&[(512, 1024), (512, 1024)], &[]);
        let b = rank(&[(64, 1024), (960, 1024)], &[]);
        let first = engine.forward_pass_report(&[a.clone()]).unwrap();
        let second = engine.forward_pass_report(&[b]).unwrap();
        assert_eq!((first.mha_rows, second.mha_rows), (0, 1));
        assert_ne!(first.time_ms, second.time_ms);
        let mut missing = a.clone();
        missing.scheduled_requests.extend_lengths = None;
        missing.scheduled_requests.past_kv_lengths = None;
        assert!(engine.forward_pass_report(&[missing]).is_err());
        let mut invalid = a.clone();
        invalid.scheduled_requests.extend_lengths = Some(vec![0, 1024]);
        assert!(engine.forward_pass_report(&[invalid]).is_err());
        let mixed = rank(&[(64, 1024)], &[4096]);
        engine.forward_pass_report(&[mixed.clone()]).unwrap(); // seed the valid memo key
        for (q, past) in [
            (vec![64, 2], vec![1024, 4096]), // decode q must be one
            (vec![63, 1], vec![1024, 4096]), // prefill q sum
            (vec![64, 1], vec![1023, 4096]), // prefill past sum
            (vec![64, 1], vec![1024, 4095]), // decode past + q sum
        ] {
            let mut invalid = mixed.clone();
            invalid.scheduled_requests.extend_lengths = Some(q);
            invalid.scheduled_requests.past_kv_lengths = Some(past);
            let err = engine.forward_pass_report(&[invalid]).unwrap_err();
            assert!(
                err.to_string()
                    .contains("lists must match exact aggregates"),
                "{err}"
            );
        }
        assert_eq!(engine.forward_pass_report(&[a]).unwrap(), first);
        let report = engine
            .forward_pass_report(&[rank(&[], &[]), rank(&[(64, 0)], &[])])
            .unwrap();
        assert_eq!(report, cold);
    }
}

#[test]
fn rejects_invalid_partition_config() {
    let Some(systems) = systems() else { return };
    for (key, value, message) in [
        ("spotlab.unknown", Some("1"), "unknown spotlab.*"),
        (
            "spotlab.mla_decode_threshold",
            Some("511"),
            "flag/threshold",
        ),
        ("spotlab.mla_decode_threshold", None, "flag/threshold"),
        ("spotlab.mla_vllm_partition", Some("0"), "flag/threshold"),
    ] {
        let mut spec = flagged_spec(KIMI);
        if let Some(value) = value {
            spec.engine.extra.insert(key.into(), value.into());
        } else {
            spec.engine.extra.remove(key);
        }
        assert_invalid_spec(spec, &systems, message);
    }
    assert_invalid_spec(flagged_spec(LLAMA), &systems, "requires phase module ops");
}

fn assert_invalid_spec(spec: EngineSpec, systems: &Path, message: &str) {
    let result = Engine::from_spec_bytes(&spec.to_bincode().unwrap(), systems);
    let Err(err) = result else {
        panic!("expected {message}")
    };
    assert!(err.to_string().contains(message), "{err}");
}

#[test]
fn sdk_pass_ledger() {
    let Some(systems) = systems() else { return };
    for (bytes, dcp) in [(KIMI, 1), (KIMI2, 2)] {
        let spec = EngineSpec::from_bincode(bytes).unwrap();
        let engine = Engine::from_spec_bytes(bytes, &systems).unwrap();
        let (shared, context, generation) = engine
            .mixed_step_breakdown_per_op(2048, 32, 2048, 2048, 0, 1.0, 1.0)
            .unwrap();
        let counts = |names: Vec<&str>| {
            let mut counts = BTreeMap::new();
            for name in names {
                *counts.entry(name.to_owned()).or_insert(0) += 1;
            }
            counts
        };
        assert_eq!(
            counts(
                shared
                    .iter()
                    .chain(&context)
                    .map(|op| op.0.as_str())
                    .collect()
            ),
            counts(spec.context_ops.iter().map(|op| op.name()).collect())
        );
        assert!(shared.iter().all(|op| op.0 != "context_mla_block"));
        assert_eq!(
            context.iter().map(|op| op.0.as_str()).collect::<Vec<_>>(),
            ["context_mla_block"]
        );
        let selected: Vec<_> = spec
            .generation_ops
            .iter()
            .map(|op| op.name())
            .filter(|name| *name == "generation_mla_block" || name.contains("_dcp_"))
            .collect();
        assert_eq!(selected.len(), if dcp > 1 { 5 } else { 1 });
        assert_eq!(
            counts(generation.iter().map(|op| op.0.as_str()).collect()),
            counts(selected)
        );
        assert!(generation.iter().all(|op| op.1 > 0.0));
        let expected: f64 = shared
            .iter()
            .chain(&context)
            .chain(&generation)
            .map(|op| op.1)
            .sum();
        // Match the SDK's decode lookup at ISL + OSL / 2 + 1.
        let mut aggregate = rank(&[(2048, 0)], &[2048 + 2048 / 2; 32]);
        aggregate.scheduled_requests.extend_lengths = None;
        aggregate.scheduled_requests.past_kv_lengths = None;
        let fpm = engine.forward_pass_time_ms(&[aggregate]).unwrap();
        assert!(
            (fpm - expected).abs() < 1e-9,
            "DCP{dcp}: {fpm} vs {expected}"
        );
    }
}

#[test]
fn mla_short_extend_and_head_correction_values() {
    let Some(systems) = systems() else { return };
    for (bytes, clamp_case) in [
        (KIMI, false),
        (KIMI2, false),
        (KIMI8, false),
        (DEEPSEEK, false),
        (KIMI2, true),
    ] {
        let original = Engine::from_spec_bytes(bytes, &systems).unwrap();
        let spec = EngineSpec::from_bincode(bytes).unwrap();
        let shared: Vec<_> = spec
            .context_ops
            .iter()
            .enumerate()
            .filter_map(|(index, op)| (op.name() != "context_mla_block").then_some(index))
            .collect();
        let collectives: Vec<_> = spec
            .generation_ops
            .iter()
            .enumerate()
            .filter_map(|(index, op)| op.name().contains("_dcp_").then_some(index))
            .collect();
        let context = spec
            .context_ops
            .iter()
            .position(|op| op.name() == "context_mla_block")
            .unwrap();
        let generation = spec
            .generation_ops
            .iter()
            .position(|op| op.name() == "generation_mla_block")
            .unwrap();
        // Address the single-layer table independently by using unflagged
        // DCP1 operators with explicit head counts and local sequence lengths.
        let mut spec_json = serde_json::to_value(&spec).unwrap();
        if clamp_case {
            let module = &mut spec_json["generation_ops"][generation]["Fallback"]["primary"]["MlaModuleGeneration"];
            module["num_heads"] = 2.into();
            module["gemm_quant_mode"] = "fp8_block".into();
        }
        let priced: EngineSpec = serde_json::from_value(spec_json.clone()).unwrap();
        let engine = flagged(&priced.to_bincode().unwrap(), &systems);
        let module =
            &spec_json["generation_ops"][generation]["Fallback"]["primary"]["MlaModuleGeneration"];
        let h = module["num_heads"].as_u64().unwrap();
        let d = module["dcp_size"].as_u64().unwrap();
        let layers = module["scale_factor"].as_f64().unwrap();
        let module_engine = |heads| {
            let mut json = spec_json.clone();
            let module = &mut json["generation_ops"][generation]["Fallback"]["primary"]["MlaModuleGeneration"];
            module["num_heads"] = heads;
            module["dcp_size"] = 1.into();
            module["scale_factor"] = 1.0.into();
            let scratch: EngineSpec = serde_json::from_value(json).unwrap();
            Engine::from_spec_bytes(&scratch.to_bincode().unwrap(), &systems).unwrap()
        };
        let local = module_engine(h.into());
        let gathered = module_engine((h * d).into());
        let lookup = |engine: &Engine, batch, seq| {
            engine
                .evaluate_generation_ops(&[generation], batch, seq, 1.0, 0, None)
                .unwrap()[0]
                .1
        };
        let overhead = |q, past| -> f64 {
            let shared = original
                .evaluate_context_ops(&shared, 1, q, past, 1.0, None)
                .unwrap();
            let comm = original
                .evaluate_generation_ops(&collectives, q, q + past, 1.0, 0, None)
                .unwrap();
            assert!(comm.iter().all(|op| op.1 > 0.0));
            shared.iter().chain(&comm).map(|op| op.1).sum()
        };
        // Only the decode module is rewritten for the synthetic clamp case.
        // The original context module is a reference for the unmodified specs.
        if !clamp_case {
            let cold = engine
                .forward_pass_report(&[rank(&[(64, 0)], &[])])
                .unwrap();
            let cold_module = original
                .evaluate_context_ops(&[context], 1, 64, 0, 1.0, None)
                .unwrap()[0]
                .1;
            assert!((cold.time_ms - overhead(64, 0) - cold_module).abs() < 1e-9);
        }

        let peak = &engine.database().system_spec.gpu;
        let peak = if bytes == DEEPSEEK {
            peak.fp8_tc_flops.unwrap()
        } else {
            peak.bfloat16_tc_flops.unwrap()
        };
        let mut clamp_observed = false;
        for q in [2, 512] {
            let past = 131_072;
            let kv = u64::from(q + past).div_ceil(d) as u32;
            let base = lookup(&local, 1, 2);
            let gathered_time = lookup(&gathered, 1, kv);
            let bracket = lookup(&gathered, 1, 2) - base;
            let raw = gathered_time - bracket.max(0.0);
            let local_time = lookup(&local, 1, kv);
            let attention = raw.max(local_time) - base;
            let floor = 2.0 * f64::from(q) * f64::from(kv) * (h * d) as f64 * (576.0 + 512.0)
                / peak
                * 1000.0;
            let projection = lookup(&local, q, 2);
            let expected = (projection + attention.max(floor)) * layers;
            if clamp_case {
                assert!(
                    bracket < 0.0,
                    "expected the pinned negative bracket, got {bracket}"
                );
                let unclamped_attention = (gathered_time - bracket).max(local_time) - base;
                let unclamped = (projection + unclamped_attention.max(floor)) * layers;
                clamp_observed |= (expected - unclamped).abs() > 1e-9;
            }
            let warm = engine
                .forward_pass_report(&[rank(&[(q.into(), past.into())], &[])])
                .unwrap();
            assert!((warm.time_ms - overhead(q, past) - expected).abs() < 1e-9);
            assert_eq!(warm.head_corr_floored, u64::from(d > 1 && raw < local_time));
            assert_eq!(warm.se_floor_bound, u64::from(floor > attention));
            if bytes == KIMI && q == 2 {
                assert_eq!(warm.se_floor_bound, 0);
            }
            if bytes == DEEPSEEK && q == 512 {
                assert_eq!(warm.se_floor_bound, 1);
            }
        }
        if clamp_case {
            assert!(
                clamp_observed,
                "clamp must affect at least one warm measurement"
            );
        }
    }
}

#[test]
fn minimum_sequence_is_checked_at_local_and_gathered_heads() {
    let Some(systems) = systems() else { return };
    let spec = flagged_spec(KIMI2);
    let generation = spec
        .generation_ops
        .iter()
        .position(|op| op.name() == "generation_mla_block")
        .unwrap();
    for (local, missing) in [(256, 256), (128, 256)] {
        // The pinned table includes 128 heads, but has no 256-head slice.
        let mut json = serde_json::to_value(&spec).unwrap();
        json["generation_ops"][generation]["Fallback"]["primary"]["MlaModuleGeneration"]["num_heads"] =
            local.into();
        assert_invalid_spec(
            serde_json::from_value(json).unwrap(),
            &systems,
            &format!("sequence key of 2 for {missing} heads"),
        );
    }
}
