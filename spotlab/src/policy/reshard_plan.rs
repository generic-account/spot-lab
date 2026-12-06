//! Pure planning for `pp_spotserve` (pp.md §6.5 "SpotServe-style recovery with vLLM-class
//! inference"): pick one uniform `(D, P)` for a role among its prevalidated layouts, then map
//! devices to stage positions with Kuhn–Munkres, maximizing retained weight and KV bytes.
//!
//! Restricted search (pp.md §9 "SpotServe re-shard choice"): no offline service table or arrival
//! rate. The configuration that serves on the most devices wins (`D·P`, capped at the planned
//! device count); ties go to the wider layout (the planned one first). Width-1 layouts are not
//! candidates (a P = 1 engine runs the pass path, which has no batch-boundary freeze).
//!
//! Whole replicas per zone and market: each `(zone, market)` group of devices forms
//! `⌊n_g / P⌋` replicas on its own devices only, and matching runs per group. Matching crosses
//! old replica boundaries within a group. Ties break by instance id: among maximum-reuse
//! mappings, lower instance ids are used first and paired with earlier positions.

use std::collections::{BTreeMap, BTreeSet};

use spotlab_core::{ExecutionKey, InstanceId, LayoutId, Market, PpStageInfo};

/// Maximum-weight assignment of `w.len()` rows to distinct columns (`rows ≤ cols`), by the
/// Hungarian algorithm with potentials (O(rows² · cols)). `None` marks a forbidden pair.
/// Returns the column of each row; `None` when some row has no allowed column left.
pub fn kuhn_munkres(w: &[Vec<Option<u128>>]) -> Option<Vec<usize>> {
    let n = w.len();
    if n == 0 {
        return Some(Vec::new());
    }
    let m = w[0].len();
    if n > m || w.iter().any(|r| r.len() != m) {
        return None;
    }
    let top = w.iter().flatten().flatten().copied().max().unwrap_or(0);
    // Minimize cost = top − w; a forbidden pair costs more than any complete allowed mapping.
    let forbid: i128 = (top as i128 + 1) * (n as i128 + 1);
    let cost = |i: usize, j: usize| -> i128 { w[i][j].map_or(forbid, |x| (top - x) as i128) };
    // 1-indexed e-maxx formulation: p[j] = row matched to column j (0 = none).
    let inf = i128::MAX / 4;
    let (mut u, mut v) = (vec![0i128; n + 1], vec![0i128; m + 1]);
    let (mut p, mut way) = (vec![0usize; m + 1], vec![0usize; m + 1]);
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0;
        let mut minv = vec![inf; m + 1];
        let mut used = vec![false; m + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let (mut delta, mut j1) = (inf, 0);
            for j in 1..=m {
                if !used[j] {
                    let cur = cost(i0 - 1, j - 1) - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut out = vec![0; n];
    for j in 1..=m {
        if p[j] != 0 {
            out[p[j] - 1] = j - 1;
        }
    }
    out.iter().enumerate().all(|(i, &j)| w[i][j].is_some()).then_some(out)
}

/// A device the plan may place: alive, booted, unnoticed, of the role.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    pub id: InstanceId,
    pub zone: String,
    pub market: Market,
    /// GPU-resident stage `(layout, slot)`, if any.
    pub resident: Option<(LayoutId, usize)>,
}

/// A current replica of the role (every group is enumerated: retained, replaced or retired).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OldReplica {
    pub key: ExecutionKey,
    /// Serving with every member available: its contexts can move.
    pub intact: bool,
    pub layout: LayoutId,
    /// Ordered members of the serving execution (empty unless serving).
    pub members: Vec<InstanceId>,
    pub kv_bytes: u64,
    /// Zone and market of its members, if it has any.
    pub place: Option<(String, Market)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    Existing(ExecutionKey),
    New,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetReplica {
    pub target: Target,
    /// The old replica whose contexts this one takes over (an intact serving one).
    pub source: Option<ExecutionKey>,
    pub zone: String,
    pub market: Market,
    /// Devices by stage.
    pub devices: Vec<InstanceId>,
    /// Retained weight + KV bytes of this replica's mapping (the matching objective).
    pub reuse: u128,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Choice {
    pub layout: LayoutId,
    pub width: usize,
    pub replicas: Vec<TargetReplica>,
    /// Old replicas that no target takes over.
    pub retire: Vec<ExecutionKey>,
}

impl Choice {
    pub fn devices_used(&self) -> usize {
        self.width * self.replicas.len()
    }
}

/// Layer range `[a, b)` of `slot` in `stages`.
fn range(stages: &[PpStageInfo], slot: usize) -> (u32, u32) {
    let a: u32 = stages[..slot].iter().map(|s| s.layers).sum();
    (a, a + stages[slot].layers)
}

fn overlap((a, b): (u32, u32), (c, d): (u32, u32)) -> u32 {
    b.min(d).saturating_sub(a.max(c))
}

/// Bytes of layers `[x, y)` within stage `slot` of `stages` (exact integer split, so a stage's
/// pieces sum to its bytes).
pub fn stage_bytes(stages: &[PpStageInfo], slot: usize, (x, y): (u32, u32)) -> u64 {
    let (a, b) = range(stages, slot);
    let n = u128::from(b - a);
    let w = u128::from(stages[slot].weight_bytes);
    if n == 0 {
        return 0;
    }
    let at = |l: u32| (w * u128::from(l.clamp(a, b) - a) / n) as u64;
    at(y) - at(x)
}

/// Retained weight bytes if `device` takes stage `slot` of `layout`.
pub fn weight_reuse(
    layouts: &BTreeMap<LayoutId, Vec<PpStageInfo>>,
    resident: Option<(LayoutId, usize)>,
    layout: LayoutId,
    slot: usize,
) -> u64 {
    let Some((old, old_slot)) = resident else { return 0 };
    let (Some(o), Some(n)) = (layouts.get(&old), layouts.get(&layout)) else { return 0 };
    if old_slot >= o.len() {
        return 0;
    }
    let (r, t) = (range(o, old_slot), range(n, slot));
    let (x, y) = (r.0.max(t.0), r.1.min(t.1));
    if y <= x {
        return 0;
    }
    stage_bytes(n, slot, (x, y))
}

/// Retained KV bytes if a device at `old_slot` of `source` takes stage `slot` of `layout` in the
/// replica that takes over `source`'s contexts (the layers both stages own, pro rata).
fn kv_reuse(
    layouts: &BTreeMap<LayoutId, Vec<PpStageInfo>>,
    source: &OldReplica,
    old_slot: usize,
    layout: LayoutId,
    slot: usize,
) -> u64 {
    let (Some(o), Some(n)) = (layouts.get(&source.layout), layouts.get(&layout)) else { return 0 };
    let total: u32 = o.iter().map(|s| s.layers).sum();
    if total == 0 || old_slot >= o.len() {
        return 0;
    }
    let shared = overlap(range(o, old_slot), range(n, slot));
    (u128::from(source.kv_bytes) * u128::from(shared) / u128::from(total)) as u64
}

/// Plan the role: the best `(D, P)` over `layouts` (planned first, then narrower, as
/// [`spotlab_core::Ctx::pp_layouts`] lists them) for `devices`, with targets and mapping.
/// `None` when no layout of width ≥ 2 fits one replica.
pub fn plan(
    layouts: &[(LayoutId, usize)],
    stages: &BTreeMap<LayoutId, Vec<PpStageInfo>>,
    planned_devices: usize,
    devices: &[Device],
    old: &[OldReplica],
) -> Option<Choice> {
    let mut devices = devices.to_vec();
    devices.sort_by_key(|d| d.id);
    let mut groups: BTreeMap<(String, Market), Vec<Device>> = BTreeMap::new();
    for d in &devices {
        groups.entry((d.zone.clone(), d.market)).or_default().push(d.clone());
    }
    // (D, P): the most devices serving (at most the planned count), then the wider layout.
    let (layout, width, per_group) = layouts
        .iter()
        .filter(|&&(l, w)| w >= 2 && stages.get(&l).is_some_and(|s| s.len() == w))
        .filter_map(|&(l, w)| {
            let mut left = planned_devices / w;
            let per: Vec<usize> = groups
                .values()
                .map(|g| {
                    let k = (g.len() / w).min(left);
                    left -= k;
                    k
                })
                .collect();
            let d: usize = per.iter().sum();
            (d > 0).then_some((l, w, per, d * w))
        })
        .max_by(|a, b| a.3.cmp(&b.3).then(a.1.cmp(&b.1)).then(b.0.cmp(&a.0)))
        .map(|(l, w, per, _)| (l, w, per))?;
    let mut replicas = Vec::new();
    let mut claimed: BTreeSet<ExecutionKey> = BTreeSet::new();
    for (((zone, market), group), &d) in groups.iter().zip(&per_group) {
        if d == 0 {
            continue;
        }
        // Context sources: intact replicas here, the most context first, then by replica id.
        let mut sources: Vec<&OldReplica> = old
            .iter()
            .filter(|o| o.intact && o.place.as_ref() == Some(&(zone.clone(), *market)))
            .collect();
        sources.sort_by(|a, b| b.kv_bytes.cmp(&a.kv_bytes).then(a.key.cmp(&b.key)));
        sources.truncate(d);
        let mut targets: Vec<(Target, Option<&OldReplica>)> = Vec::new();
        for s in &sources {
            claimed.insert(s.key);
            targets.push((Target::Existing(s.key), Some(s)));
        }
        // Other targets reuse an unclaimed replica identity here (else any unclaimed), then new.
        let mut spare: Vec<&OldReplica> = old
            .iter()
            .filter(|o| !claimed.contains(&o.key) && !o.intact)
            .collect();
        spare.sort_by_key(|o| (o.place.as_ref() != Some(&(zone.clone(), *market)), o.key));
        let mut spare = spare.into_iter();
        while targets.len() < d {
            match spare.next() {
                Some(o) => {
                    claimed.insert(o.key);
                    targets.push((Target::Existing(o.key), None));
                }
                None => targets.push((Target::New, None)),
            }
        }
        // Kuhn–Munkres over (target, stage) positions × this group's devices.
        let n = group.len();
        let rows = d * width;
        let tie_use = (rows * n + 1) as u128;
        let scale = (tie_use * n as u128 + (rows * n) as u128) * rows as u128 + 1;
        let slot_in = |src: &OldReplica, id: InstanceId| src.members.iter().position(|&m| m == id);
        let mut reuse = vec![vec![0u128; n]; rows];
        let w: Vec<Vec<Option<u128>>> = (0..rows)
            .map(|row| {
                let (t, slot) = (row / width, row % width);
                (0..n)
                    .map(|i| {
                        let dev = &group[i];
                        let mut r = u128::from(weight_reuse(stages, dev.resident, layout, slot));
                        if let Some(src) = targets[t].1 {
                            if let Some(old_slot) = slot_in(src, dev.id) {
                                r += u128::from(kv_reuse(stages, src, old_slot, layout, slot));
                            }
                        }
                        reuse[row][i] = r;
                        // Ties: prefer lower ids (usage), then lower ids on earlier positions.
                        let tie = tie_use * (n - 1 - i) as u128 + (i * row) as u128;
                        Some(r * scale + tie)
                    })
                    .collect()
            })
            .collect();
        let cols = kuhn_munkres(&w)?;
        for (t, (target, src)) in targets.into_iter().enumerate() {
            let rows_t = t * width..(t + 1) * width;
            replicas.push(TargetReplica {
                target,
                source: src.map(|s| s.key),
                zone: zone.clone(),
                market: *market,
                devices: rows_t.clone().map(|row| group[cols[row]].id).collect(),
                reuse: rows_t.map(|row| reuse[row][cols[row]]).sum(),
            });
        }
    }
    let retire = old.iter().map(|o| o.key).filter(|k| !claimed.contains(k)).collect();
    Some(Choice { layout, width, replicas, retire })
}

#[cfg(test)]
mod tests {
    use super::*;
    use spotlab_core::ReplicaId;

    fn st(layers: &[u32]) -> Vec<PpStageInfo> {
        layers.iter().map(|&l| PpStageInfo { layers: l, weight_bytes: u64::from(l) * 100 }).collect()
    }

    fn key(r: usize, g: u64) -> ExecutionKey {
        ExecutionKey { replica: ReplicaId(r), generation: g }
    }

    fn dev(id: u64, zone: &str, resident: Option<(u64, usize)>) -> Device {
        Device {
            id: InstanceId(id),
            zone: zone.into(),
            market: Market::Spot,
            resident: resident.map(|(l, s)| (LayoutId(l), s)),
        }
    }

    #[test]
    fn kuhn_munkres_finds_the_maximum_and_respects_forbidden_pairs() {
        // Greedy row-by-row would take (0,0)=9 then (1,1)=1: total 10; optimal is 8 + 7 = 15.
        let w = vec![vec![Some(9), Some(8)], vec![Some(7), Some(1)]];
        assert_eq!(kuhn_munkres(&w), Some(vec![1, 0]));
        // Rectangular, with a forbidden pair steering row 0 off its best column.
        let w = vec![vec![None, Some(5), Some(1)], vec![Some(3), Some(6), Some(2)]];
        assert_eq!(kuhn_munkres(&w), Some(vec![1, 0]));
        // No allowed column for a row.
        assert_eq!(kuhn_munkres(&[vec![None, None]]), None);
    }

    /// Two PP4 replicas (layers 4 x [2]), replica 1 lost its stage-1 member (id 5): 7 devices,
    /// P' = 3 ([3, 3, 2]) fits D = 2 on 6 devices and beats P = 4 (D = 1, 4 devices).
    #[test]
    fn reshard_two_pp4_to_two_pp3_maximizes_reuse() {
        let layouts = [(LayoutId(0), 4), (LayoutId(300), 3), (LayoutId(100), 1)];
        let stages: BTreeMap<_, _> =
            [(LayoutId(0), st(&[2, 2, 2, 2])), (LayoutId(300), st(&[3, 3, 2])), (LayoutId(100), st(&[8]))]
                .into_iter()
                .collect();
        let devices: Vec<Device> = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 0), (6, 2), (7, 3)]
            .into_iter()
            .map(|(id, slot)| dev(id, "z", Some((0, slot))))
            .collect();
        let old = vec![
            OldReplica {
                key: key(0, 0),
                intact: true,
                layout: LayoutId(0),
                members: (0..4).map(InstanceId).collect(),
                kv_bytes: 8000,
                place: Some(("z".into(), Market::Spot)),
            },
            OldReplica {
                key: key(1, 1),
                intact: false,
                layout: LayoutId(0),
                members: Vec::new(),
                kv_bytes: 0,
                place: Some(("z".into(), Market::Spot)),
            },
        ];
        let c = plan(&layouts, &stages, 8, &devices, &old).unwrap();
        assert_eq!((c.layout, c.width, c.devices_used()), (LayoutId(300), 3, 6));
        assert!(c.retire.is_empty());
        let a = &c.replicas[0];
        assert_eq!(a.target, Target::Existing(key(0, 0)));
        assert_eq!(a.source, Some(key(0, 0)));
        // Replica 0 keeps its first three members in order: stage [0,3) on 0 (holds [0,2)),
        // [3,6) on 1 ([2,4)) or 2 ([4,6)) ... the exact optimum below.
        assert_eq!(a.devices, vec![InstanceId(0), InstanceId(2), InstanceId(3)]);
        let b = &c.replicas[1];
        assert_eq!(b.target, Target::Existing(key(1, 1)));
        assert_eq!(b.source, None);
        assert_eq!(b.devices, vec![InstanceId(4), InstanceId(6), InstanceId(7)]);
        // Instance 1 is left idle; the total is the matching optimum (brute force).
        let used: BTreeSet<_> = c.replicas.iter().flat_map(|r| r.devices.clone()).collect();
        assert!(!used.contains(&InstanceId(1)));
        let best = brute_force(&layouts, &stages, &devices, &old, &c);
        assert_eq!(c.replicas.iter().map(|r| r.reuse).sum::<u128>(), best);
    }

    /// Exhaustive optimum of the same positions (`c`'s targets and sources) over all mappings.
    fn brute_force(
        _: &[(LayoutId, usize)],
        stages: &BTreeMap<LayoutId, Vec<PpStageInfo>>,
        devices: &[Device],
        old: &[OldReplica],
        c: &Choice,
    ) -> u128 {
        let positions: Vec<(Option<&OldReplica>, usize)> = c
            .replicas
            .iter()
            .flat_map(|r| {
                let src = r.source.and_then(|k| old.iter().find(|o| o.key == k));
                (0..c.width).map(move |s| (src, s))
            })
            .collect();
        fn go(
            k: usize, used: &mut Vec<bool>, positions: &[(Option<&OldReplica>, usize)],
            devices: &[Device], stages: &BTreeMap<LayoutId, Vec<PpStageInfo>>, layout: LayoutId,
        ) -> u128 {
            if k == positions.len() {
                return 0;
            }
            let mut best = 0;
            for i in 0..devices.len() {
                if used[i] {
                    continue;
                }
                used[i] = true;
                let (src, slot) = positions[k];
                let mut r = u128::from(weight_reuse(stages, devices[i].resident, layout, slot));
                if let Some(s) = src {
                    if let Some(o) = s.members.iter().position(|&m| m == devices[i].id) {
                        r += u128::from(kv_reuse(stages, s, o, layout, slot));
                    }
                }
                best = best.max(r + go(k + 1, used, positions, devices, stages, layout));
                used[i] = false;
            }
            best
        }
        go(0, &mut vec![false; devices.len()], &positions, devices, stages, c.layout)
    }

    /// Equal reuse everywhere (no resident weights, no contexts): the lowest ids are used, in
    /// id order across positions.
    #[test]
    fn ties_break_by_instance_id() {
        let layouts = [(LayoutId(0), 2)];
        let stages: BTreeMap<_, _> = [(LayoutId(0), st(&[4, 4]))].into_iter().collect();
        let devices: Vec<Device> = [9, 3, 7, 5].into_iter().map(|id| dev(id, "z", None)).collect();
        let c = plan(&layouts, &stages, 2, &devices, &[]).unwrap();
        assert_eq!(c.replicas.len(), 1);
        assert_eq!(c.replicas[0].target, Target::New);
        assert_eq!(c.replicas[0].devices, vec![InstanceId(3), InstanceId(5)]);
        // Deterministic whatever the input order.
        let mut rev = devices.clone();
        rev.reverse();
        assert_eq!(plan(&layouts, &stages, 2, &rev, &[]), Some(c));
    }

    /// Whole replicas per zone: 3 devices in zone a and 3 in zone b cannot form two PP3
    /// replicas across zones; each zone forms one on its own devices, even where a cross-zone
    /// mapping would retain more weights.
    #[test]
    fn replicas_never_span_zones() {
        let layouts = [(LayoutId(0), 3)];
        let stages: BTreeMap<_, _> = [(LayoutId(0), st(&[3, 3, 2]))].into_iter().collect();
        // Zone b's devices hold stages 0 and 1; zone a's hold stage 2 (and nothing).
        let devices = vec![
            dev(1, "a", Some((0, 2))),
            dev(2, "a", None),
            dev(3, "a", None),
            dev(4, "b", Some((0, 0))),
            dev(5, "b", Some((0, 1))),
            dev(6, "b", None),
            dev(7, "b", None),
        ];
        let c = plan(&layouts, &stages, 6, &devices, &[]).unwrap();
        assert_eq!(c.replicas.len(), 2);
        for r in &c.replicas {
            let zones: BTreeSet<_> = r
                .devices
                .iter()
                .map(|id| devices.iter().find(|d| d.id == *id).unwrap().zone.clone())
                .collect();
            assert_eq!(zones.len(), 1, "{r:?}");
        }
        let a = c.replicas.iter().find(|r| r.zone == "a").unwrap();
        assert_eq!(a.devices[2], InstanceId(1), "stage 2 stays on its holder");
        let b = c.replicas.iter().find(|r| r.zone == "b").unwrap();
        assert_eq!(&b.devices[..2], &[InstanceId(4), InstanceId(5)]);
        // Zone b's spare device (7) idles rather than completing a zone-a replica.
        assert_eq!(b.devices[2], InstanceId(6));
    }

    /// The planned width wins a device-count tie; width-1 layouts are never chosen.
    #[test]
    fn ties_in_device_count_prefer_the_wider_layout() {
        let layouts = [(LayoutId(0), 4), (LayoutId(200), 2), (LayoutId(100), 1)];
        let stages: BTreeMap<_, _> =
            [(LayoutId(0), st(&[2; 4])), (LayoutId(200), st(&[4, 4])), (LayoutId(100), st(&[8]))]
                .into_iter()
                .collect();
        let devices: Vec<Device> = (0..4).map(|id| dev(id, "z", None)).collect();
        assert_eq!(plan(&layouts, &stages, 8, &devices, &[]).unwrap().width, 4);
        let one = vec![dev(0, "z", None)];
        assert_eq!(plan(&layouts, &stages, 8, &one, &[]), None);
    }
}
