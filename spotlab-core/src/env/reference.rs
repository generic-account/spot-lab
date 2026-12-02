//! `reference_stats` (schemas §7, arch §6.4): environment-only simulation of a slot fleet.
//!
//! Every slot of `fleet` starts live at t = 0 with its given `age_s`. Events with `t < horizon_s`
//! are pulled from the process; at each event, replacements that became ready at or before the
//! event time are applied first, then the victim model selects among the live slots of the
//! event's pool (sorted by instance id; no notices in an environment-only run, so every live
//! slot is exposed). A victim is killed at the event time and its slot is relaunched
//! `replace_delay_s` later as a new instance (fresh id, age 0, same slot and keys).
//!
//! Outputs:
//!
//! * `r_k`: rate **per simulated second** of shock clusters whose total victims (across pools
//!   and roles) is k ≥ 1. A cluster is the connected component of "same `shock_id`" ∪ "same
//!   timestamp". Per second because arch §6.4 combines `T · Σ_k r_k ΔC_k` with T in seconds.
//! * `compositions`: per k, the observed victims-per-pool compositions of those clusters with
//!   their counts (the event-conditioned victim mapping given k, arch §6.4).
//! * `age_at_kill_s`: age (since `running`) of every killed instance, in kill order.
//! * `realized_h`: per pool, kills per instance-day of exposed (live) time — the fully-exposed
//!   per-instance hazard when `replace_delay_s` is small.

use std::collections::BTreeMap;

use super::fit::DAY_S;
use crate::error::CoreError;
use crate::traits::{ClusterComposition, EnvironmentProcess, ReferenceStats, VictimModel};
use crate::types::{InstanceId, InstanceSlot, PoolKey};

struct SlotState {
    slot: InstanceSlot,
    live: bool,
    /// Time the current instance became running.
    start: f64,
    /// Age at `start`.
    age0: f64,
    /// Relaunch time while dead.
    ready_at: f64,
}

struct PoolCache {
    /// Indices into the slot states of this pool.
    idx: Vec<usize>,
    /// Live slots sorted by instance id, and their slot-state indices.
    exposed: Vec<InstanceSlot>,
    map: Vec<usize>,
    dirty: bool,
}

/// See the module docs.
pub fn reference_stats(
    p: &mut dyn EnvironmentProcess,
    v: &mut dyn VictimModel,
    fleet: &[InstanceSlot],
    replace_delay_s: f64,
    horizon_s: f64,
    seed: u64,
) -> Result<ReferenceStats, CoreError> {
    if !(horizon_s > 0.0 && horizon_s.is_finite()) {
        return Err(CoreError::invalid(
            "horizon_s",
            format!("{horizon_s} must be finite and > 0"),
        ));
    }
    if !(replace_delay_s >= 0.0 && replace_delay_s.is_finite()) {
        return Err(CoreError::invalid(
            "replace_delay_s",
            format!("{replace_delay_s}"),
        ));
    }
    let mut keys = std::collections::BTreeSet::new();
    let mut ids = std::collections::BTreeSet::new();
    for s in fleet {
        if !keys.insert((s.pool.clone(), s.key_ns, s.slot)) {
            return Err(CoreError::invalid(
                "fleet",
                format!("duplicate slot ({}, {}, {})", s.pool, s.key_ns, s.slot),
            ));
        }
        if !ids.insert(s.instance) {
            return Err(CoreError::invalid(
                "fleet",
                format!("duplicate instance id {}", s.instance),
            ));
        }
    }
    let mut next_id = fleet.iter().map(|s| s.instance.0 + 1).max().unwrap_or(0);

    // Slot indices per pool.
    let mut by_pool: BTreeMap<PoolKey, PoolCache> = BTreeMap::new();
    let mut st: Vec<SlotState> = fleet
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let pc = by_pool.entry(s.pool.clone()).or_insert_with(|| PoolCache {
                idx: Vec::new(),
                exposed: Vec::new(),
                map: Vec::new(),
                dirty: true,
            });
            pc.idx.push(i);
            SlotState {
                slot: s.clone(),
                live: true,
                start: 0.0,
                age0: s.age_s,
                ready_at: 0.0,
            }
        })
        .collect();

    let mut exposure: BTreeMap<PoolKey, f64> = by_pool.keys().map(|k| (k.clone(), 0.0)).collect();
    let mut kills: BTreeMap<PoolKey, u64> = by_pool.keys().map(|k| (k.clone(), 0)).collect();
    let mut ages = Vec::new();
    // (t, shock_id, victims) of events that can matter for clusters, and the event's pool.
    let mut cl: Vec<(f64, Option<u64>, u32)> = Vec::new();
    let mut cl_pool: Vec<PoolKey> = Vec::new();

    while let Some(t) = p.peek_time() {
        if t >= horizon_s || t.is_nan() {
            break;
        }
        let ev = p.next().expect("peek_time returned Some");
        let mut n_victims = 0u32;
        if let Some(pc) = by_pool.get_mut(&ev.pool) {
            for &i in &pc.idx {
                let s = &mut st[i];
                if !s.live && s.ready_at <= ev.t {
                    s.live = true;
                    s.start = s.ready_at;
                    s.age0 = 0.0;
                    s.slot.instance = InstanceId(next_id);
                    next_id += 1;
                    pc.dirty = true;
                }
            }
            if pc.dirty {
                // Rebuild the exposed list (sorted by instance id) only when membership changed.
                let mut live: Vec<usize> = pc.idx.iter().copied().filter(|&i| st[i].live).collect();
                live.sort_by_key(|&i| st[i].slot.instance);
                pc.exposed = live.iter().map(|&i| st[i].slot.clone()).collect();
                pc.map = live;
                pc.dirty = false;
            }
            for (x, &i) in pc.exposed.iter_mut().zip(&pc.map) {
                x.age_s = ev.t - st[i].start + st[i].age0;
            }
            let victims = v.select(&ev, &pc.exposed, seed);
            for vid in victims {
                let Some(pos) = pc.exposed.iter().position(|x| x.instance == vid) else {
                    continue;
                };
                let s = &mut st[pc.map[pos]];
                if !s.live {
                    continue; // duplicate id in the victim list
                }
                s.live = false;
                s.ready_at = ev.t + replace_delay_s;
                *exposure.get_mut(&ev.pool).expect("pool of fleet") += ev.t - s.start;
                *kills.get_mut(&ev.pool).expect("pool of fleet") += 1;
                ages.push(pc.exposed[pos].age_s);
                n_victims += 1;
                pc.dirty = true;
            }
        }
        if n_victims > 0 || ev.shock_id.is_some() {
            cl.push((ev.t, ev.shock_id, n_victims));
            cl_pool.push(ev.pool.clone());
        }
    }

    for s in &st {
        let live_from = if s.live {
            Some(s.start)
        } else {
            (s.ready_at < horizon_s).then_some(s.ready_at)
        };
        if let Some(a) = live_from {
            *exposure.get_mut(&s.slot.pool).expect("pool of fleet") += horizon_s - a;
        }
    }

    let realized_h = exposure
        .iter()
        .filter(|(_, &e)| e > 0.0)
        .map(|(k, &e)| (k.clone(), kills[k] as f64 / (e / DAY_S)))
        .collect();

    let clusters = cluster_compositions(&cl, &cl_pool);
    let mut compositions: BTreeMap<u32, BTreeMap<BTreeMap<PoolKey, u32>, u64>> = BTreeMap::new();
    for comp in clusters {
        let k: u32 = comp.values().sum();
        *compositions.entry(k).or_default().entry(comp).or_default() += 1;
    }
    let r_k = compositions
        .iter()
        .map(|(&k, m)| (k, m.values().sum::<u64>() as f64 / horizon_s))
        .collect();
    Ok(ReferenceStats {
        r_k,
        compositions: compositions
            .into_iter()
            .map(|(k, m)| {
                let v = m
                    .into_iter()
                    .map(|(pools, count)| ClusterComposition { pools, count })
                    .collect();
                (k, v)
            })
            .collect(),
        age_at_kill_s: ages,
        realized_h,
    })
}

/// Cluster roots: union of "same shock_id" and "same timestamp" components; returns the root
/// index of every entry.
fn cluster_roots(cl: &[(f64, Option<u64>, u32)]) -> Vec<usize> {
    let n = cl.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let mut first_t: BTreeMap<u64, usize> = BTreeMap::new();
    let mut first_s: BTreeMap<u64, usize> = BTreeMap::new();
    for (i, (t, sid, _)) in cl.iter().enumerate() {
        let tb = t.to_bits();
        for j in [
            first_t.get(&tb).copied(),
            sid.and_then(|s| first_s.get(&s).copied()),
        ]
        .into_iter()
        .flatten()
        {
            let (a, b) = (find(&mut parent, i), find(&mut parent, j));
            if a != b {
                parent[a] = b;
            }
        }
        first_t.entry(tb).or_insert(i);
        if let Some(s) = sid {
            first_s.entry(*s).or_insert(i);
        }
    }
    (0..n).map(|i| find(&mut parent, i)).collect()
}

/// Per cluster with ≥ 1 victim: victims per pool (`pools[i]` is the pool of entry i).
fn cluster_compositions(
    cl: &[(f64, Option<u64>, u32)],
    pools: &[PoolKey],
) -> Vec<BTreeMap<PoolKey, u32>> {
    let roots = cluster_roots(cl);
    let mut by_root: BTreeMap<usize, BTreeMap<PoolKey, u32>> = BTreeMap::new();
    for (i, (_, _, k)) in cl.iter().enumerate() {
        let c = by_root.entry(roots[i]).or_default();
        if *k > 0 {
            *c.entry(pools[i].clone()).or_default() += k;
        }
    }
    by_root.into_values().filter(|c| !c.is_empty()).collect()
}

/// Cluster totals: rate per second of clusters with k ≥ 1 total victims.
#[cfg(test)]
fn cluster_rates(cl: &[(f64, Option<u64>, u32)], horizon_s: f64) -> BTreeMap<u32, f64> {
    let roots = cluster_roots(cl);
    let mut tot: BTreeMap<usize, u32> = BTreeMap::new();
    for (i, (_, _, k)) in cl.iter().enumerate() {
        *tot.entry(roots[i]).or_default() += k;
    }
    let mut counts: BTreeMap<u32, u64> = BTreeMap::new();
    for k in tot.into_values().filter(|&k| k > 0) {
        *counts.entry(k).or_default() += 1;
    }
    counts
        .into_iter()
        .map(|(k, c)| (k, c as f64 / horizon_s))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clusters_union_time_and_shock() {
        let cl = vec![
            (1.0, Some(7), 1),
            (2.0, Some(7), 0),
            (2.0, None, 2),
            (5.0, None, 1),
            (5.0, None, 1),
            (9.0, Some(8), 3),
        ];
        let r = cluster_rates(&cl, 10.0);
        // {1,2,2} -> 3 ; {5,5} -> 2 ; {9} -> 3
        assert_eq!(r, [(2, 0.1), (3, 0.2)].into_iter().collect());
    }

    #[test]
    fn cluster_compositions_split_by_pool() {
        let a: PoolKey = "p5.48xlarge|z|spot".parse().unwrap();
        let b: PoolKey = "p4d.24xlarge|z|spot".parse().unwrap();
        let cl = vec![(1.0, Some(7), 1), (1.0, Some(7), 2), (5.0, None, 1), (6.0, None, 0)];
        let pools = vec![a.clone(), b.clone(), a.clone(), b.clone()];
        let got = cluster_compositions(&cl, &pools);
        assert_eq!(
            got,
            vec![
                BTreeMap::from([(a.clone(), 1), (b, 2)]),
                BTreeMap::from([(a, 1)]),
            ]
        );
    }
}
