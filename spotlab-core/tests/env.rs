//! Integration tests of `spotlab_core::env`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use spotlab_core::env::stats::{reference_fleet_stats, victims_per_event};
use spotlab_core::env::*;
use spotlab_core::{
    reference_stats, EnvironmentProcess, EventStream, InstanceId, InstanceSlot, KeyNs, PoolEvent,
    PoolKey, Role, Severity, VictimModel,
};

fn fx(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/env")
        .join(name)
}

fn pk(s: &str) -> PoolKey {
    s.parse().unwrap()
}

fn moderate_shape() -> Shape {
    Shape {
        pi_t: 0.1,
        kappa: 8.0,
        tau_t_s: 6.0 * 3600.0,
        severity: SeverityByRegime {
            c: SeverityDist {
                mean: 0.3,
                conc: 4.0,
            },
            t: SeverityDist {
                mean: 0.5,
                conc: 2.0,
            },
        },
        unavailable: None,
    }
}

fn spec(
    shape: Shape,
    pools: &[&str],
    h: f64,
    chain: RegimeChainMode,
    rho: Rho,
) -> RegimeCompoundSpec {
    RegimeCompoundSpec {
        shape,
        pool_universe: pools.iter().map(|p| pk(p)).collect(),
        h_per_instance_day: h,
        h_by_pool: BTreeMap::new(),
        regime_chain: chain,
        rho,
        market_h_per_instance_day: None,
        shock_severity_shared: false,
    }
}

fn drain_until(p: &mut dyn EnvironmentProcess, horizon: f64) -> Vec<PoolEvent> {
    let mut out = Vec::new();
    while p.peek_time().is_some_and(|t| t < horizon) {
        out.push(p.next().unwrap());
    }
    out
}

fn fleet(pool: &PoolKey, ns: KeyNs, n: u32, id0: u64) -> Vec<InstanceSlot> {
    (0..n)
        .map(|i| InstanceSlot {
            instance: InstanceId(id0 + u64::from(i)),
            pool: pool.clone(),
            key_ns: ns,
            slot: i,
            age_s: 0.0,
        })
        .collect()
}

const AGG: KeyNs = KeyNs::Active(Role::Aggregated);
const POOLS3: [&str; 3] = [
    "a.x|us-east-1a|spot",
    "b.x|us-east-1a|spot",
    "c.x|us-east-1a|spot",
];

// ---------------------------------------------------------------------------------------------
// determinism and pull-pattern independence
// ---------------------------------------------------------------------------------------------

#[test]
fn deterministic_and_pull_pattern_independent() {
    for chain in [RegimeChainMode::Independent, RegimeChainMode::Shared] {
        let s = spec(moderate_shape(), &POOLS3, 20.0, chain, Rho::Value(0.4));
        let horizon = 30.0 * 86400.0;
        let a = drain_until(&mut RegimeCompound::new(s.clone(), 77).unwrap(), horizon);
        assert!(a.len() > 1000, "{}", a.len());
        assert!(a.windows(2).all(|w| w[0].t <= w[1].t));
        assert!(a.iter().any(|e| e.shock_id.is_some()) && a.iter().any(|e| e.shock_id.is_none()));

        // Same spec and seed, different pull pattern (repeated peeks, bursts).
        let mut p = RegimeCompound::new(s.clone(), 77).unwrap();
        let mut b = Vec::new();
        let mut i = 0u64;
        while p.peek_time().is_some_and(|t| t < horizon) {
            for _ in 0..(i % 5) {
                let _ = p.peek_time();
            }
            b.push(p.next().unwrap());
            i += 1;
        }
        assert_eq!(a, b);

        // Universe given in another order: same process.
        let mut s2 = s.clone();
        s2.pool_universe.reverse();
        assert_eq!(
            a,
            drain_until(&mut RegimeCompound::new(s2, 77).unwrap(), horizon)
        );

        // Another seed differs.
        let c = drain_until(&mut RegimeCompound::new(s.clone(), 78).unwrap(), horizon);
        assert_ne!(a, c);

        // Each pool's sequence does not depend on the other pools of the universe (independent
        // chains; market scale and rho pinned explicitly).
        if chain == RegimeChainMode::Independent {
            let mut s1 = spec(moderate_shape(), &POOLS3[..1], 20.0, chain, Rho::Value(0.4));
            s1.market_h_per_instance_day = Some(20.0);
            let only_a = drain_until(&mut RegimeCompound::new(s1, 77).unwrap(), horizon);
            let a_from_3: Vec<_> = a
                .iter()
                .filter(|e| e.pool == pk(POOLS3[0]))
                .cloned()
                .collect();
            assert_eq!(only_a, a_from_3);
        }
    }
}

#[test]
fn event_ids_follow_registered_family() {
    let s = spec(
        moderate_shape(),
        &POOLS3,
        10.0,
        RegimeChainMode::Independent,
        Rho::Value(0.5),
    );
    let evs = drain_until(&mut RegimeCompound::new(s, 5).unwrap(), 10.0 * 86400.0);
    let mut n: BTreeMap<PoolKey, u64> = BTreeMap::new();
    for e in &evs {
        let c = n.entry(e.pool.clone()).or_default();
        let ps = e.pool.to_string();
        let want = spotlab_core::key_hash(
            5,
            &[
                spotlab_core::KeyPart::S("ev"),
                spotlab_core::KeyPart::S(&ps),
                spotlab_core::KeyPart::U(*c),
            ],
        );
        assert_eq!(e.id.0, want);
        *c += 1;
        assert!(matches!(e.severity, Severity::Fraction(f) if (0.0..=1.0).contains(&f)));
    }
    // Market-shock events of one shock share time and shock_id; at most one per pool.
    let mut by_shock: BTreeMap<u64, Vec<&PoolEvent>> = BTreeMap::new();
    for e in evs.iter().filter(|e| e.shock_id.is_some()) {
        by_shock.entry(e.shock_id.unwrap()).or_default().push(e);
    }
    assert!(!by_shock.is_empty());
    for es in by_shock.values() {
        assert!(es.iter().all(|e| e.t == es[0].t));
        let pools: std::collections::BTreeSet<_> = es.iter().map(|e| &e.pool).collect();
        assert_eq!(pools.len(), es.len());
    }
}

#[test]
fn maximal_correlation_coupling() {
    // Pools with lower rho see a subset of the shocks of pools with higher rho.
    let mut s = spec(
        moderate_shape(),
        &POOLS3,
        10.0,
        RegimeChainMode::Independent,
        Rho::Value(0.0),
    );
    s.rho = Rho::PerPool(
        [
            (pk(POOLS3[0]), 0.2),
            (pk(POOLS3[1]), 0.5),
            (pk(POOLS3[2]), 1.0),
        ]
        .into_iter()
        .collect(),
    );
    s.h_by_pool = [
        (pk(POOLS3[0]), 10.0),
        (pk(POOLS3[1]), 10.0),
        (pk(POOLS3[2]), 10.0),
    ]
    .into_iter()
    .collect();
    let evs = drain_until(&mut RegimeCompound::new(s, 9).unwrap(), 60.0 * 86400.0);
    let shocks = |i: usize| -> std::collections::BTreeSet<u64> {
        evs.iter()
            .filter(|e| e.pool == pk(POOLS3[i]))
            .filter_map(|e| e.shock_id)
            .collect()
    };
    let (s0, s1, s2) = (shocks(0), shocks(1), shocks(2));
    assert!(s0.is_subset(&s1) && s1.is_subset(&s2));
    let r0 = s0.len() as f64 / s2.len() as f64;
    let r1 = s1.len() as f64 / s2.len() as f64;
    assert!(
        (r0 - 0.2).abs() < 0.03 && (r1 - 0.5).abs() < 0.04,
        "{r0} {r1}"
    );
    // rho = 1 with h_p = h_M: pool c is pure market.
    assert!(evs
        .iter()
        .filter(|e| e.pool == pk(POOLS3[2]))
        .all(|e| e.shock_id.is_some()));
}

// ---------------------------------------------------------------------------------------------
// matched hazard
// ---------------------------------------------------------------------------------------------

fn mean_se(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let m = xs.iter().sum::<f64>() / n;
    let v = xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0);
    (m, (v / n).sqrt())
}

#[test]
fn matched_hazard_fully_exposed() {
    let fit = FitV2::load(&fx("fit_us-east-2a.json")).unwrap();
    let pools = ["p3.2xlarge|us-east-2a|spot", "p3.2xlarge|us-east-2b|spot"];
    let universe: Vec<PoolKey> = pools.iter().map(|p| pk(p)).collect();
    struct Case {
        name: &'static str,
        spec: RegimeCompoundSpec,
        count_victims: bool,
        days: f64,
    }
    let mut cases = Vec::new();
    for (sev, days) in [(0.05, 400.0), (0.3, 400.0)] {
        for rho in [Rho::Value(0.0), Rho::Value(0.5), Rho::Max] {
            for chain in [RegimeChainMode::Independent, RegimeChainMode::Shared] {
                let o = ShapeOverrides {
                    sev_mean: Some(sev),
                    ..Default::default()
                };
                let mut s =
                    RegimeCompoundSpec::from_fit(&fit, universe.clone(), &o, Some(6.0)).unwrap();
                s.regime_chain = chain;
                s.rho = rho.clone();
                s.h_by_pool = [(universe[1].clone(), 3.0)].into_iter().collect();
                cases.push(Case {
                    name: "fit2a",
                    spec: s,
                    count_victims: false,
                    days,
                });
            }
        }
    }
    let mut m = spec(
        moderate_shape(),
        &pools,
        4.0,
        RegimeChainMode::Independent,
        Rho::Value(0.3),
    );
    m.shock_severity_shared = true;
    cases.push(Case {
        name: "moderate-shared-sev",
        spec: m.clone(),
        count_victims: false,
        days: 400.0,
    });
    cases.push(Case {
        name: "moderate-count",
        spec: m,
        count_victims: true,
        days: 400.0,
    });

    for c in &cases {
        let mut per_pool: BTreeMap<PoolKey, Vec<f64>> = BTreeMap::new();
        for rep in 0..8u64 {
            let mut p = RegimeCompound::new(c.spec.clone(), 1000 + rep).unwrap();
            let mut fl = fleet(&universe[0], AGG, 16, 0);
            fl.extend(fleet(&universe[1], AGG, 16, 100));
            let mut fv = FractionVictim;
            let mut cv = CountVictim;
            let v: &mut dyn VictimModel = if c.count_victims { &mut cv } else { &mut fv };
            let rs = reference_stats(&mut p, v, &fl, 0.0, c.days * 86400.0, 1000 + rep).unwrap();
            for (k, h) in rs.realized_h {
                per_pool.entry(k).or_default().push(h);
            }
        }
        let p = RegimeCompound::new(c.spec.clone(), 0).unwrap();
        for (k, hs) in &per_pool {
            let target = p.declared_hazard_per_instance_day(k).unwrap();
            let (mean, se) = mean_se(hs);
            println!(
                "{} {:?} {:?} {k}: target {target} realized {mean:.4} ± {se:.4}",
                c.name, c.spec.rho, c.spec.regime_chain
            );
            assert!(
                (mean - target).abs() < 4.0 * se + 0.005 * target,
                "{} {k}: {mean} ± {se} vs {target}",
                c.name
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// CRN
// ---------------------------------------------------------------------------------------------

#[test]
fn crn_shared_slots_get_identical_victims() {
    let s = spec(
        moderate_shape(),
        &POOLS3[..2],
        30.0,
        RegimeChainMode::Independent,
        Rho::Value(0.5),
    );
    let evs = drain_until(&mut RegimeCompound::new(s, 3).unwrap(), 20.0 * 86400.0);
    let pa = pk(POOLS3[0]);
    // Fleet A: 4 active + 1 standby slots; fleet B: 8 active + 2 standby, different instance ids.
    let standby = KeyNs::Standby(Role::Aggregated);
    let mut fa = fleet(&pa, AGG, 4, 0);
    fa.extend(fleet(&pa, standby, 1, 50));
    let mut fb = fleet(&pa, AGG, 8, 1000);
    fb.extend(fleet(&pa, standby, 2, 2000));
    let key = |s: &InstanceSlot| (s.key_ns, s.slot);
    let mut hits = 0;
    for v in [
        &mut FractionVictim as &mut dyn VictimModel,
        &mut CountVictim,
    ] {
        for e in evs.iter().filter(|e| e.pool == pa) {
            let va = v.select(e, &fa, 3);
            let vb = v.select(e, &fb, 3);
            let ka: Vec<_> = fa
                .iter()
                .filter(|s| va.contains(&s.instance))
                .map(key)
                .collect();
            let kb: Vec<_> = fb
                .iter()
                .filter(|s| vb.contains(&s.instance))
                .map(key)
                .collect();
            let shared: Vec<_> = kb
                .iter()
                .filter(|k| fa.iter().any(|s| key(s) == **k))
                .cloned()
                .collect();
            if matches!(e.severity, Severity::Fraction(_))
                && v.crn_keys() == FractionVictim.crn_keys()
            {
                assert_eq!(ka, shared, "event {}", e.id);
            }
            hits += ka.len();
        }
    }
    assert!(hits > 100);
    // Count/cap: the order of keyed U is shared, so lowest-U among a subset is consistent.
    let e = PoolEvent {
        id: spotlab_core::EventId(42),
        t: 0.0,
        pool: pa.clone(),
        severity: Severity::Count(1),
        unavailable_s: None,
        shock_id: None,
    };
    let vb = FractionVictim.select(&e, &fb, 3);
    let vb_slot = fb.iter().find(|s| s.instance == vb[0]).map(key).unwrap();
    if fa.iter().any(|s| key(s) == vb_slot) {
        let va = FractionVictim.select(&e, &fa, 3);
        assert_eq!(
            fa.iter().find(|s| s.instance == va[0]).map(key).unwrap(),
            vb_slot
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Python cross-check
// ---------------------------------------------------------------------------------------------

#[test]
fn python_crosscheck() {
    let fxj: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fx("env_crosscheck.json")).unwrap()).unwrap();
    let pool = pk(fxj["pool"].as_str().unwrap());
    let n_ref = fxj["n_ref"].as_u64().unwrap() as u32;
    let reps = fxj["reps"].as_u64().unwrap();
    for case in fxj["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let mut sh = case["shape"].clone();
        sh.as_object_mut().unwrap().remove("unavailable");
        let shape: Shape = serde_json::from_value(sh).unwrap();
        let h = case["h"].as_f64().unwrap();
        let horizon = case["horizon_days"].as_f64().unwrap() * 86400.0;
        let s = RegimeCompoundSpec {
            shape,
            pool_universe: vec![pool.clone()],
            h_per_instance_day: h,
            h_by_pool: BTreeMap::new(),
            regime_chain: RegimeChainMode::Independent,
            rho: Rho::Value(0.0),
            market_h_per_instance_day: None,
            shock_severity_shared: false,
        };
        let mut rs: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
        let mut shares: Vec<[f64; 4]> = Vec::new();
        for seed in 0..reps {
            let evs = drain_until(&mut RegimeCompound::new(s.clone(), seed).unwrap(), horizon);
            let st = reference_fleet_stats(&evs, n_ref, horizon, seed, 120.0, 3600.0).unwrap();
            rs.entry("h").or_default().push(st.hazard_per_instance_day);
            rs.entry("B").or_default().push(st.b);
            rs.entry("fano").or_default().push(st.fano);
            let tot: f64 = st.cluster_rate_per_day.values().sum();
            let mut sk = [0.0; 4];
            for (k, r) in &st.cluster_rate_per_day {
                sk[(*k as usize).min(4) - 1] += r / tot;
            }
            shares.push(sk);
        }
        for key in ["h", "B", "fano"] {
            let py: Vec<f64> = case["python"][key]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect();
            let (mp, sp) = mean_se(&py);
            let (mr, sr) = mean_se(&rs[key]);
            let z = (mr - mp) / (sp * sp + sr * sr).sqrt();
            println!("crosscheck {name} {key}: python {mp:.4} ± {sp:.4}  rust {mr:.4} ± {sr:.4}  z = {z:.2}");
            assert!(z.abs() < 4.0, "{name} {key}: z = {z}");
        }
        for k in 0..4 {
            let py: Vec<f64> = case["python"]["share_k"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x[k].as_f64().unwrap())
                .collect();
            let ru: Vec<f64> = shares.iter().map(|x| x[k]).collect();
            let (mp, sp) = mean_se(&py);
            let (mr, sr) = mean_se(&ru);
            let z = (mr - mp) / (sp * sp + sr * sr).sqrt().max(1e-12);
            println!("crosscheck {name} share_k{}: python {mp:.4} ± {sp:.4}  rust {mr:.4} ± {sr:.4}  z = {z:.2}", k + 1);
            assert!(z.abs() < 4.0, "{name} share k={}: z = {z}", k + 1);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// trace replay
// ---------------------------------------------------------------------------------------------

#[test]
fn trace_replay_reproduces_file() {
    for name in [
        "skypilot_us-east-2a_R2_cluster",
        "skypilot_us-east-2a_R1_indep_unavail-below-target",
        "spotserve_g4dn_cap",
    ] {
        let path = fx(&format!("{name}.jsonl"));
        let raw: Vec<serde_json::Value> = std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let meta: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(fx(&format!("{name}.meta.json"))).unwrap(),
        )
        .unwrap();
        let mut tr = TraceReplay::from_paths(&[(path, BTreeMap::new())]).unwrap();
        let pool = pk(raw[0]["pool"].as_str().unwrap());
        assert_eq!(
            tr.declared_hazard_per_instance_day(&pool),
            meta["realized_hazard_per_instance_day"].as_f64()
        );
        let got = drain_until(&mut tr, f64::INFINITY);
        assert_eq!(got.len(), raw.len());
        // Files are in (t, id) order already, so replay order = file order.
        for (e, r) in got.iter().zip(&raw) {
            assert_eq!(e.id.0, r["event_id"].as_u64().unwrap());
            assert_eq!(e.t.to_bits(), r["t_s"].as_f64().unwrap().to_bits());
            assert_eq!(e.pool.to_string(), r["pool"].as_str().unwrap());
            assert_eq!(serde_json::to_value(&e.severity).unwrap(), r["severity"]);
            assert_eq!(e.unavailable_s, r["unavailable_s"].as_f64());
            assert_eq!(e.shock_id, r["shock_id"].as_u64());
            // Round trip through the file form.
            assert_eq!(serde_json::to_value(e).unwrap(), *r);
        }
    }
}

#[test]
fn trace_replay_pool_map_and_collisions() {
    let a = fx("skypilot_us-east-2a_R2_cluster.jsonl");
    let b = fx("skypilot_us-east-2a_R1_indep_unavail-below-target.jsonl");
    let sim1 = pk("p5.48xlarge|us-east-1a|spot");
    // Map by source pool (meta pool_map key) and by file pool.
    let m1: BTreeMap<String, PoolKey> =
        [("skypilot:p3.2xlarge|us-east-2a".to_string(), sim1.clone())]
            .into_iter()
            .collect();
    let m2: BTreeMap<String, PoolKey> = [(
        "p3.2xlarge|us-east-2a|spot".to_string(),
        pk("p5.48xlarge|us-east-1b|spot"),
    )]
    .into_iter()
    .collect();
    let mut tr = TraceReplay::from_paths(&[(a.clone(), m1.clone()), (b.clone(), m2)]).unwrap();
    assert_eq!(tr.pools().len(), 2);
    assert!(tr.declared_hazard_per_instance_day(&sim1).is_some());
    let evs = drain_until(&mut tr, f64::INFINITY);
    assert!(evs.windows(2).all(|w| w[0].t <= w[1].t));
    assert_eq!(evs.iter().filter(|e| e.pool == sim1).count(), 60);
    // Two files onto one simulated pool is an error.
    assert!(TraceReplay::from_paths(&[(a.clone(), m1.clone()), (b, m1)]).is_err());
    assert!(TraceReplay::from_paths(&[
        (a.clone(), BTreeMap::new()),
        (fx("skypilot_us-east-2a_R2_cluster.jsonl"), BTreeMap::new())
    ])
    .is_err());
}

#[test]
fn cap_to_replay_with_victims() {
    // SpotServe capacity series: our fleet of 24 is cut to each cap (lowest U first).
    let mut tr =
        TraceReplay::from_paths(&[(fx("spotserve_g4dn_cap.jsonl"), BTreeMap::new())]).unwrap();
    let pool = pk("g4dn.12xlarge|us-east-1a|spot");
    let mut live = fleet(&pool, AGG, 24, 0);
    while let Some(e) = tr.next() {
        let Severity::CapTo(c) = e.severity else {
            panic!()
        };
        let v = FractionVictim.select(&e, &live, 1);
        assert_eq!(v.len(), live.len().saturating_sub(c as usize));
        live.retain(|s| !v.contains(&s.instance));
        assert!(live.len() <= c as usize || v.is_empty());
    }
}

// ---------------------------------------------------------------------------------------------
// reference_stats
// ---------------------------------------------------------------------------------------------

#[test]
fn reference_stats_rk_matches_direct_count() {
    let s = spec(
        moderate_shape(),
        &POOLS3[..2],
        40.0,
        RegimeChainMode::Shared,
        Rho::Value(0.6),
    );
    let horizon = 50.0 * 86400.0;
    let seed = 21;
    let pa = pk(POOLS3[0]);
    let pb = pk(POOLS3[1]);
    let mut fl = fleet(&pa, AGG, 6, 0);
    fl.extend(fleet(&pb, KeyNs::Active(Role::Decode), 3, 10));
    let rs = reference_stats(
        &mut RegimeCompound::new(s.clone(), seed).unwrap(),
        &mut FractionVictim,
        &fl,
        0.0,
        horizon,
        seed,
    )
    .unwrap();

    // Direct: with zero replacement delay the fleet is always full.
    let evs = drain_until(&mut RegimeCompound::new(s, seed).unwrap(), horizon);
    let mut by_cluster: BTreeMap<(u64, u64), u32> = BTreeMap::new(); // (t bits or shock id, tag)
    let mut kills = 0u64;
    for e in &evs {
        let ns = if e.pool == pa {
            AGG
        } else {
            KeyNs::Active(Role::Decode)
        };
        let n_slots = if e.pool == pa { 6 } else { 3 };
        let ex: Vec<_> = fl.iter().filter(|x| x.pool == e.pool).cloned().collect();
        let v = victims_per_event(std::slice::from_ref(e), n_slots, seed, ns).unwrap()[0];
        assert_eq!(v as usize, FractionVictim.select(e, &ex, seed).len());
        kills += u64::from(v);
        // Shock events share one timestamp, so clustering by time is exact here.
        *by_cluster.entry((e.t.to_bits(), 0)).or_default() += v;
    }
    let mut counts: BTreeMap<u32, u64> = BTreeMap::new();
    for k in by_cluster.into_values().filter(|&k| k > 0) {
        *counts.entry(k).or_default() += 1;
    }
    let direct: BTreeMap<u32, f64> = counts
        .into_iter()
        .map(|(k, c)| (k, c as f64 / horizon))
        .collect();
    assert_eq!(rs.r_k, direct);
    assert_eq!(rs.age_at_kill_s.len() as u64, kills);
    assert!(direct.keys().any(|&k| k >= 2));
    // r_k is per second: sum_k k r_k T = total kills.
    let tot: f64 = rs
        .r_k
        .iter()
        .map(|(k, r)| f64::from(*k) * r * horizon)
        .sum();
    assert!((tot - kills as f64).abs() < 1e-6);
}

#[test]
fn reference_stats_replacement_delay_and_ages() {
    // Count(1) events every 1000 s in one pool; fleet of 2 with delay 1500 s.
    let pool = pk("x|z|spot");
    let evs: Vec<PoolEvent> = (1..=10)
        .map(|i| PoolEvent {
            id: spotlab_core::EventId(i),
            t: 1000.0 * i as f64,
            pool: pool.clone(),
            severity: Severity::Count(1),
            unavailable_s: None,
            shock_id: None,
        })
        .collect();
    let mut tr = TraceReplay::from_events(evs, BTreeMap::new());
    let mut fl = fleet(&pool, AGG, 2, 0);
    fl[1].age_s = 500.0;
    let rs = reference_stats(&mut tr, &mut FractionVictim, &fl, 1500.0, 10_500.0, 1).unwrap();
    // t=1000 kill one (ready 2500); t=2000 kill the other (ready 3500); t=3000: first back
    // (age 500) killed; ... every event kills exactly one live instance.
    assert_eq!(rs.age_at_kill_s.len(), 10);
    assert_eq!(rs.r_k, [(1, 10.0 / 10_500.0)].into_iter().collect());
    for a in &rs.age_at_kill_s[2..] {
        assert_eq!(*a, 500.0);
    }
    // Exposure: total 2 * 10500 minus dead time (each kill dead 1500 s, the last ones truncated).
    let h = rs.realized_h[&pool];
    assert!(h > 10.0 / (2.0 * 10_500.0 / 86400.0));
}

// ---------------------------------------------------------------------------------------------
// fit file and statistics helpers
// ---------------------------------------------------------------------------------------------

#[test]
fn fit_file_parses_and_overrides() {
    let fit = FitV2::load(&fx("fit_us-east-2a.json")).unwrap();
    assert_eq!(fit.params.severity.c.mean, SEV_MEAN_FLOOR);
    let o = ShapeOverrides {
        kappa: Some(3.0),
        sev_c: Some(SeverityDist {
            mean: 0.2,
            conc: 2.0,
        }),
        ..Default::default()
    };
    let s = RegimeCompoundSpec::from_fit(&fit, vec![pk("p3.2xlarge|us-east-2a|spot")], &o, None)
        .unwrap();
    assert_eq!(s.shape.kappa, 3.0);
    assert_eq!(s.h_per_instance_day, fit.h_estimate_per_instance_day);
    let lam = s.shape.lambdas_per_s(2.0);
    assert!((s.shape.hazard_per_day(lam) - 2.0).abs() < 1e-12);
    let bad = ShapeOverrides {
        sev_mean: Some(0.001),
        ..Default::default()
    };
    assert!(RegimeCompoundSpec::from_fit(&fit, vec![], &bad, None).is_err());
}
