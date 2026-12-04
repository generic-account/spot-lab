//! Environment-only replay of the design arms in availability.md §2.4.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use spotlab_core::env::{
    DurationDist, FitV2, FractionVictim, RegimeCompound, RegimeCompoundSpec, Trigger, WindowParams,
    WindowStart, Windowed, WindowedSpec, DAY_S,
};
use spotlab_core::{
    Availability, EventStream, InstanceId, InstanceSlot, KeyNs, LaunchDecision, LaunchKey,
    PoolEvent, PoolKey, Role, VictimModel,
};

const TARGET: usize = 4;
const TICK_S: f64 = 300.0;
const REPLACE_DELAY_S: f64 = 150.0;
const SEEDS: std::ops::Range<u64> = 11..311;
const INPUTS: &str = include_str!("../../../tests/fixtures/availability/refstats_inputs.json");
const PREDCHECK: &str = "docs/design/availability_fit/results/predcheck.txt";
const METRICS: [&str; 5] = ["below", "zero", "ep/day", "spells/day", "spell_med"];

#[derive(Deserialize)]
struct Inputs {
    zones: BTreeMap<String, Zone>,
    sets: BTreeMap<String, Samples>,
}

#[derive(Deserialize)]
struct Zone {
    days: f64,
    fit: serde_json::Value,
}

#[derive(Deserialize)]
struct Samples {
    samples_s: Vec<f64>,
    censored_s: Vec<f64>,
}

#[derive(Serialize)]
struct Band {
    median: f64,
    p05: f64,
    p95: f64,
}

#[derive(Serialize)]
struct Check {
    schema: &'static str,
    seed_start: u64,
    seed_end_exclusive: u64,
    tick_s: f64,
    replace_delay_s: f64,
    fleet_size: usize,
    zones: BTreeMap<String, ZoneCheck>,
}

type Metrics = BTreeMap<&'static str, Option<Band>>;

#[derive(Serialize)]
struct ZoneCheck {
    days: f64,
    h_per_instance_day: f64,
    arms: BTreeMap<&'static str, Metrics>,
}

pub(super) fn run(output: &Path) -> Result<(), String> {
    let inputs: Inputs = serde_json::from_str(INPUTS).map_err(|e| e.to_string())?;
    let mut zones = BTreeMap::new();
    for (zone, input) in inputs.zones {
        let fit = FitV2::from_json_str(&input.fit.to_string()).map_err(|e| e.to_string())?;
        let pool: PoolKey = format!("p3.2xlarge|{zone}|spot")
            .parse::<PoolKey>()
            .map_err(|e| e.to_string())?;
        let spec =
            RegimeCompoundSpec::from_fit(&fit, vec![pool.clone()], &Default::default(), None)
                .map_err(|e| e.to_string())?;
        let horizon = input.days * DAY_S;
        let own = format!("skypilot:{zone}");
        let arms = [
            ("own_az", &inputs.sets[&own]),
            ("pooled", &inputs.sets["pooled"]),
        ];
        let mut reps = BTreeMap::<_, Vec<_>>::new();

        for seed in SEEDS {
            let mut process = RegimeCompound::new(spec.clone(), seed).map_err(|e| e.to_string())?;
            let mut events = Vec::new();
            while process.peek_time().is_some_and(|t| t < horizon) {
                events.push(process.next().expect("peeked event"));
            }
            for (arm, samples) in arms {
                let window = window(&pool, samples, seed, horizon)?;
                let live = replay(&events, window, &pool, seed, horizon)?;
                reps.entry(arm).or_default().push(trace_stats(&live));
            }
        }

        zones.insert(
            zone,
            ZoneCheck {
                days: input.days,
                h_per_instance_day: fit.h_estimate_per_instance_day,
                arms: reps
                    .into_iter()
                    .map(|(arm, rows)| (arm, aggregate(&rows)))
                    .collect(),
            },
        );
    }
    let check = Check {
        schema: "refstats.availability.v1",
        seed_start: SEEDS.start,
        seed_end_exclusive: SEEDS.end,
        tick_s: TICK_S,
        replace_delay_s: REPLACE_DELAY_S,
        fleet_size: TARGET,
        zones,
    };
    let json = serde_json::to_value(&check).map_err(|e| e.to_string())?;
    spotlab::driver::record::write_json(output, &json)?;
    print_comparison(&check);
    Ok(())
}

fn window(pool: &PoolKey, samples: &Samples, seed: u64, horizon: f64) -> Result<Windowed, String> {
    Windowed::new(
        WindowedSpec {
            nominal_lead_s: 0.0,
            window_start: WindowStart::Event,
            fallback: Default::default(),
            spot: Default::default(),
            on_demand: Default::default(),
            respect_cap: true,
            params: Some(WindowParams {
                trigger: Trigger::ReferenceLoss {
                    n_ref: TARGET as u32,
                },
                overlap: Default::default(),
                scale: 1.0,
                sets: [(
                    "T1".into(),
                    DurationDist::empirical(&samples.samples_s, &samples.censored_s),
                )]
                .into(),
                default_set: None,
                pool_map: [(pool.clone(), "T1".into())].into(),
                shock_coupled: false,
            }),
            od_in_spot_window: None,
        },
        seed,
        (0.0, horizon),
    )
    .map_err(|e| e.to_string())
}

struct Slot {
    instance: InstanceSlot,
    attempt: u32,
    due: Option<f64>,
}

impl Slot {
    fn check(
        &mut self,
        availability: &mut Windowed,
        now: f64,
        seed: u64,
        live: u32,
    ) -> Result<Option<f64>, String> {
        let key = LaunchKey {
            seed,
            pool: self.instance.pool.clone(),
            key_ns: self.instance.key_ns,
            slot: self.instance.slot,
            attempt: self.attempt,
        };
        self.attempt += 1;
        match availability.can_launch(now, &key, live) {
            LaunchDecision::Now => Ok(None),
            LaunchDecision::At(t) | LaunchDecision::Unavailable { until: t, .. }
                if t.is_finite() && t > now =>
            {
                Ok(Some(t))
            }
            decision => Err(format!(
                "invalid reference-fleet launch decision at {now}: {decision:?}"
            )),
        }
    }
}

fn replay(
    events: &[PoolEvent],
    mut availability: Windowed,
    pool: &PoolKey,
    seed: u64,
    horizon: f64,
) -> Result<Vec<usize>, String> {
    let mut slots: [_; TARGET] = std::array::from_fn(|i| Slot {
        instance: InstanceSlot {
            instance: InstanceId(i as u64),
            pool: pool.clone(),
            key_ns: KeyNs::Active(Role::Aggregated),
            slot: i as u32,
            age_s: 0.0,
        },
        attempt: 0,
        due: None,
    });
    let mut victim = FractionVictim;
    let mut next_id = TARGET as u64;
    let mut events = events.iter().peekable();
    let mut counts = Vec::new();
    for tick in 0..(horizon / TICK_S).floor() as usize {
        let sample_t = tick as f64 * TICK_S;
        loop {
            let launch_t = slots
                .iter()
                .filter_map(|s| s.due)
                .fold(f64::INFINITY, f64::min);
            if let Some(event) = events.next_if(|e| e.t <= launch_t.min(sample_t)) {
                availability.on_event(event);
                let mut exposed: Vec<_> = slots
                    .iter()
                    .filter(|s| s.due.is_none())
                    .map(|s| s.instance.clone())
                    .collect();
                exposed.sort_by_key(|s| s.instance);
                let killed = victim.select(event, &exposed, seed);
                let live = (exposed.len() - killed.len()) as u32;
                for slot in slots
                    .iter_mut()
                    .filter(|s| killed.contains(&s.instance.instance))
                {
                    // T1 already includes observed relaunch latency. Outside a window, the
                    // unwindowed return takes 150 s; either kind of return is checked when due.
                    slot.due = slot
                        .check(&mut availability, event.t, seed, live)?
                        .or(Some(event.t + REPLACE_DELAY_S));
                }
            } else if launch_t <= sample_t {
                let mut live = slots.iter().filter(|s| s.due.is_none()).count() as u32;
                for slot in slots.iter_mut().filter(|s| s.due == Some(launch_t)) {
                    slot.due = slot.check(&mut availability, launch_t, seed, live)?;
                    if slot.due.is_none() {
                        slot.instance.instance = InstanceId(next_id);
                        next_id += 1;
                        live += 1;
                    }
                }
            } else {
                break;
            }
        }
        counts.push(slots.iter().filter(|s| s.due.is_none()).count());
    }
    Ok(counts)
}

fn trace_stats(counts: &[usize]) -> [Option<f64>; METRICS.len()] {
    // As in predcheck.py, an episode is a drop from target. A T1 spell starts on
    // any drop, ends at the first increase, and is omitted if right-censored.
    let days = counts.len() as f64 * TICK_S / DAY_S;
    let below = counts.iter().filter(|&&live| live < TARGET).count();
    let zero = counts.iter().filter(|&&live| live == 0).count();
    let episodes = counts
        .windows(2)
        .filter(|p| p[0] == TARGET && p[1] < TARGET)
        .count();
    let mut spells = Vec::new();
    let mut start = None;
    for (i, pair) in counts.windows(2).enumerate() {
        if pair[1] > pair[0] {
            if let Some(from) = start.take() {
                spells.push((i - from) as f64 * TICK_S);
            }
        } else if pair[1] < pair[0] {
            start.get_or_insert(i);
        }
    }
    spells.sort_by(f64::total_cmp);
    [
        Some(below as f64 / counts.len() as f64),
        Some(zero as f64 / counts.len() as f64),
        Some(episodes as f64 / days),
        Some(spells.len() as f64 / days),
        (!spells.is_empty()).then(|| quantile(&spells, 0.5)),
    ]
}

fn quantile(sorted: &[f64], p: f64) -> f64 {
    let position = p * (sorted.len() - 1) as f64;
    let lo = position.floor() as usize;
    sorted[lo] + (sorted[position.ceil() as usize] - sorted[lo]) * position.fract()
}

fn aggregate(rows: &[[Option<f64>; METRICS.len()]]) -> Metrics {
    METRICS
        .into_iter()
        .enumerate()
        .map(|(i, key)| {
            let mut values: Vec<_> = rows.iter().filter_map(|r| r[i]).collect();
            values.sort_by(f64::total_cmp);
            let band = (!values.is_empty()).then(|| Band {
                median: quantile(&values, 0.5),
                p05: quantile(&values, 0.05),
                p95: quantile(&values, 0.95),
            });
            (key, band)
        })
        .collect()
}

fn print_comparison(check: &Check) {
    let reference = match std::fs::read_to_string(PREDCHECK) {
        Ok(text) => text,
        Err(err) => {
            println!("{PREDCHECK}: {err}. Empirical comparison unavailable.");
            return;
        }
    };
    println!("Empirical comparison with {PREDCHECK} (Rust vs Python median [p05, p95]):");
    for (zone, stats) in &check.zones {
        let lines = reference
            .lines()
            .skip_while(|l| !l.starts_with(&format!("{zone} ")))
            .skip(1)
            .take_while(|l| !l.trim().is_empty());
        for (arm, source) in [("own_az", zone.as_str()), ("pooled", "pooled")] {
            let label = format!("{source}|all");
            let row = lines
                .clone()
                .map(|l| l.split_whitespace())
                .find_map(|mut fields| {
                    (fields.next() == Some(label.as_str()) && fields.next() == Some("design"))
                        .then_some(fields)
                });
            let Some(row) = row else {
                println!("{zone} {arm}: design arm missing from {PREDCHECK}");
                continue;
            };
            let fields: Vec<_> = row.collect();
            println!("{zone} {arm}");
            for (i, key) in METRICS.into_iter().enumerate() {
                let python = fields
                    .get(i * 4 + 1..i * 4 + 4)
                    .map_or_else(|| "unavailable".into(), |v| v.join(" "));
                let rust = stats.arms[arm][key].as_ref().map_or_else(
                    || "unavailable".into(),
                    |b| format!("{:.2} [{:.2}, {:.2}]", b.median, b.p05, b.p95),
                );
                println!("  {key}: {rust} vs {python}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spotlab_core::{EventId, Severity};

    #[test]
    fn queued_return_checks_window_opened_without_a_loss() {
        let pool: PoolKey = "p3.2xlarge|us-east-1f|spot".parse().unwrap();
        let event = |id, t, count, duration| PoolEvent {
            id: EventId(id),
            t,
            pool: pool.clone(),
            severity: Severity::Count(count),
            unavailable_s: Some(duration),
            shock_id: None,
        };
        let events = [event(1, 250.0, 1, 0.0), event(2, 350.0, 0, 300.0)];
        let samples = Samples {
            samples_s: vec![300.0],
            censored_s: vec![],
        };
        let availability = window(&pool, &samples, 11, 1200.0).unwrap();
        assert_eq!(
            replay(&events, availability, &pool, 11, 1200.0).unwrap(),
            [4, 3, 3, 4],
        );
    }
}
