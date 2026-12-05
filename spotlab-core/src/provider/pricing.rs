//! Catalog pricing: on-demand from the catalog, spot = on-demand × (1 − discount) (arch §12.4).

use std::sync::Arc;

use super::Catalog;
use crate::error::CoreError;
use crate::traits::Pricing;
use crate::types::{Market, PoolKey, Time};

/// Time-invariant pricing from the catalog's `on_demand_per_hour` and a swept spot discount.
#[derive(Clone, Debug)]
pub struct CatalogPricing {
    catalog: Arc<Catalog>,
    spot_discount: f64,
}

impl CatalogPricing {
    /// `spot_discount` ∈ [0, 1).
    pub fn new(catalog: Arc<Catalog>, spot_discount: f64) -> Result<Self, CoreError> {
        if !(spot_discount.is_finite() && (0.0..1.0).contains(&spot_discount)) {
            return Err(CoreError::invalid(
                "spot_discount",
                format!("{spot_discount} not in [0, 1)"),
            ));
        }
        Ok(CatalogPricing {
            catalog,
            spot_discount,
        })
    }

    pub fn spot_discount(&self) -> f64 {
        self.spot_discount
    }

    /// Checks that `instance_type` exists and has an on-demand price. Planners call this for every
    /// candidate type before running, because [`Pricing::price_per_s`] cannot return an error.
    pub fn check_priced(&self, instance_type: &str) -> Result<(), CoreError> {
        match self.catalog.instance_type(instance_type) {
            None => Err(CoreError::invalid(
                "instance_type",
                format!("{instance_type:?} not in catalog"),
            )),
            Some(t) if t.on_demand_per_hour.is_none() => Err(CoreError::invalid(
                "instance_type",
                format!("{instance_type:?} has no on_demand_per_hour"),
            )),
            Some(_) => Ok(()),
        }
    }

    /// Validates a pool that bills at a catalog price (on-demand or discount-based spot).
    pub fn check_pool(&self, pool: &PoolKey) -> Result<(), CoreError> {
        self.check_priced(&pool.instance_type)
            .map_err(|_| CoreError::PricePoolMissing { pool: pool.clone() })
    }

    /// $/hour for a type and market, or `None` if unpriced/unknown.
    pub fn price_per_hour(&self, instance_type: &str, m: Market) -> Option<f64> {
        let od = self
            .catalog
            .instance_type(instance_type)?
            .on_demand_per_hour?;
        Some(match m {
            Market::OnDemand => od,
            Market::Spot => od * (1.0 - self.spot_discount),
        })
    }
}

impl Pricing for CatalogPricing {
    /// # Panics
    /// If the type is unknown or unpriced (an invariant violation: call
    /// [`CatalogPricing::check_priced`] at planning time).
    fn price_per_s(&self, pool: &PoolKey, _t: Time) -> f64 {
        let (instance_type, m) = (&pool.instance_type, pool.market);
        match self.price_per_hour(instance_type, m) {
            Some(p) => p / 3600.0,
            None => panic!("no price for instance type {instance_type:?} ({m}); check_priced must reject it at planning"),
        }
    }
}

use std::collections::BTreeMap;
use std::io::BufRead;
use std::path::Path;

use jiff::{tz::TimeZone, Timestamp};
use serde::{Deserialize, Serialize};

/// Parses an absolute instant for use in both pricing and run identity.
pub fn price_timestamp(text: &str) -> Result<Timestamp, String> {
    text.parse()
        .map_err(|e| format!("price timestamp {text:?}: {e}"))
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PriceClock {
    None,
    UtcHour,
    DayUsPacific,
    QuarterHour,
}

impl PriceClock {
    fn boundary(self, origin: Timestamp, t: Time, ceiling: bool) -> Result<Time, String> {
        if self == Self::None {
            return Ok(t);
        }
        // Work relative to the origin's whole second to preserve subsecond steps.
        let fraction = origin.subsec_nanosecond() as f64 / 1e9;
        let relative = fraction + t;
        let epoch_s = origin.as_second();
        let second = epoch_s
            .checked_add(relative.floor() as i64)
            .and_then(|second| Timestamp::from_second(second).ok())
            .ok_or_else(|| "price timestamp outside supported range".to_string())?
            .as_second();
        let boundary = match self {
            Self::None => unreachable!(),
            Self::UtcHour => second.div_euclid(3600) * 3600,
            Self::QuarterHour => second.div_euclid(900) * 900,
            Self::DayUsPacific => {
                let zone = TimeZone::get("America/Los_Angeles").map_err(|e| e.to_string())?;
                let day = Timestamp::from_second(second)
                    .and_then(|stamp| stamp.to_zoned(zone).start_of_day())
                    .map_err(|e| e.to_string())?;
                if ceiling && ((day.timestamp().as_second() - epoch_s) as f64) < relative {
                    return day
                        .tomorrow()
                        .map(|next| (next.timestamp().as_second() - epoch_s) as f64 - fraction)
                        .map_err(|e| e.to_string());
                }
                day.timestamp().as_second()
            }
        };
        let offset = (boundary - epoch_s) as f64;
        let period = match self {
            Self::UtcHour => 3600.0,
            Self::QuarterHour => 900.0,
            _ => 0.0,
        };
        Ok(offset
            + if ceiling && offset < relative {
                period
            } else {
                0.0
            }
            - fraction)
    }
}

#[derive(Debug, Deserialize)]
pub struct PriceMetadata {
    schema: String,
    pub provider: String,
    pub t0_utc: String,
    pub clock: PriceClock,
    #[serde(default)]
    pub az_map: BTreeMap<String, String>,
    currency: String,
    unit: String,
}

impl PriceMetadata {
    pub fn load(path: &Path) -> Result<Self, String> {
        let meta: Self =
            serde_json::from_reader(open(path)?).map_err(|e| format!("{}: {e}", path.display()))?;
        if meta.schema != "prices.spot.v1"
            || meta.currency != "USD"
            || meta.unit != "per_instance_hour"
        {
            return Err(format!(
                "{}: expected prices.spot.v1 in USD per instance hour",
                path.display()
            ));
        }
        price_timestamp(&meta.t0_utc)?;
        Ok(meta)
    }
}

fn open(path: &Path) -> Result<std::io::BufReader<std::fs::File>, String> {
    std::fs::File::open(path)
        .map(std::io::BufReader::new)
        .map_err(|e| format!("{}: {e}", path.display()))
}

fn spot_pool(pool: &PoolKey, az_map: &BTreeMap<String, String>) -> PoolKey {
    PoolKey {
        zone: az_map.get(&pool.zone).unwrap_or(&pool.zone).clone(),
        ..pool.clone()
    }
}

fn check_rate(rate: f64) -> Result<(), String> {
    if !(rate.is_finite() && rate >= 0.0) {
        return Err(format!(
            "invalid spot rate {rate}: expected finite nonnegative USD/hour"
        ));
    }
    Ok(())
}

/// Planner-resolved constant spot prices per instance type and AZ ID.
pub struct PoolConstant {
    catalog: CatalogPricing,
    rates: BTreeMap<PoolKey, f64>,
    az_map: BTreeMap<String, String>,
}

impl PoolConstant {
    pub fn new(
        catalog: CatalogPricing,
        rates: &BTreeMap<String, f64>,
        az_map: BTreeMap<String, String>,
    ) -> Result<Self, String> {
        let rates = rates
            .iter()
            .map(|(key, &rate)| {
                check_rate(rate)?;
                let pool = format!("{key}|spot")
                    .parse::<PoolKey>()
                    .map_err(|e| e.to_string())?;
                Ok((pool, rate / 3600.0))
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            catalog,
            rates,
            az_map,
        })
    }

    fn rate(&self, pool: &PoolKey) -> Option<f64> {
        self.rates.get(&spot_pool(pool, &self.az_map)).copied()
    }

    pub fn check_pool(&self, pool: &PoolKey) -> Result<(), String> {
        if pool.market == Market::Spot && self.rate(pool).is_none() {
            return Err(format!("price_pool_missing: {pool}"));
        }
        Ok(())
    }
}

impl Pricing for PoolConstant {
    fn price_per_s(&self, pool: &PoolKey, t: Time) -> f64 {
        match pool.market {
            Market::OnDemand => self.catalog.price_per_s(pool, t),
            Market::Spot => self
                .rate(pool)
                .unwrap_or_else(|| panic!("price_pool_missing: {pool}")),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PriceRow {
    pool_type: String,
    zone: String,
    t_s: Time,
    usd_per_hour: f64,
}

#[derive(Deserialize)]
struct Coverage {
    schema: String,
    coverage: Vec<PoolCoverage>,
}

#[derive(Deserialize)]
struct PoolCoverage {
    pool_type: String,
    zone: String,
    intervals: Vec<PriceInterval>,
}

#[derive(Deserialize)]
struct PriceInterval {
    start_s: Time,
    end_s: Time,
    end_inclusive: bool,
}

/// Billed steps in simulation time. Raw steps within a billing period land on
/// the following boundary, and only the last such step takes effect there.
pub struct Trace {
    catalog: CatalogPricing,
    az_map: BTreeMap<String, String>,
    steps: BTreeMap<PoolKey, Vec<(Time, f64)>>,
    coverage: BTreeMap<PoolKey, Vec<PriceInterval>>,
    clock: PriceClock,
    origin: Timestamp,
    // Simulation zero relative to the price rows' origin.
    offset: Time,
}

impl Trace {
    pub fn load(
        catalog: CatalogPricing,
        rows: &Path,
        meta: PriceMetadata,
        coverage: &Path,
        start: Timestamp,
        quantize: PriceClock,
    ) -> Result<Self, String> {
        if meta.clock != quantize {
            return Err("pricing.quantize disagrees with price metadata clock".into());
        }
        let origin = price_timestamp(&meta.t0_utc)?;
        let offset = (start.as_second() - origin.as_second()) as f64
            + (start.subsec_nanosecond() - origin.subsec_nanosecond()) as f64 / 1e9;
        let mut steps: BTreeMap<PoolKey, Vec<(Time, f64)>> = BTreeMap::new();
        let mut previous = BTreeMap::new();
        for (index, line) in open(rows)?.lines().enumerate() {
            let line = line.map_err(|e| format!("{}: {e}", rows.display()))?;
            let row: PriceRow = serde_json::from_str(&line)
                .map_err(|e| format!("{}:{}: {e}", rows.display(), index + 1))?;
            check_rate(row.usd_per_hour)?;
            let key =
                PoolKey::new(row.pool_type, row.zone, Market::Spot).map_err(|e| e.to_string())?;
            let pool = spot_pool(&key, &meta.az_map);
            let t = row.t_s;
            if !t.is_finite()
                || previous
                    .insert(pool.clone(), (t, row.usd_per_hour))
                    .is_some_and(|(last_t, last_rate)| t <= last_t || last_rate == row.usd_per_hour)
            {
                return Err(format!(
                    "{}:{}: expected increasing timestamps and changed prices for {pool}",
                    rows.display(),
                    index + 1
                ));
            }
            let billed_at = quantize.boundary(origin, t, true)? - offset;
            let series = steps.entry(pool).or_default();
            if series.last().is_some_and(|&(at, _)| at == billed_at) {
                series.pop();
            }
            series.push((billed_at, row.usd_per_hour / 3600.0));
        }
        for series in steps.values_mut() {
            series.dedup_by(|later, earlier| later.1 == earlier.1);
        }
        let report: Coverage = serde_json::from_reader(open(coverage)?)
            .map_err(|e| format!("{}: {e}", coverage.display()))?;
        if report.schema != "prices.coverage.v1" {
            return Err(format!(
                "{}: expected prices.coverage.v1",
                coverage.display()
            ));
        }
        let mut intervals = BTreeMap::new();
        for entry in report.coverage {
            let key = PoolKey::new(entry.pool_type, entry.zone, Market::Spot)
                .map_err(|e| e.to_string())?;
            let pool = spot_pool(&key, &meta.az_map);
            if entry
                .intervals
                .iter()
                .any(|i| !i.start_s.is_finite() || !i.end_s.is_finite() || i.start_s > i.end_s)
                || intervals.insert(pool.clone(), entry.intervals).is_some()
            {
                return Err(format!("invalid price coverage intervals for {pool}"));
            }
        }
        Ok(Self {
            catalog,
            az_map: meta.az_map,
            steps,
            coverage: intervals,
            clock: quantize,
            origin,
            offset,
        })
    }

    fn series(&self, pool: &PoolKey) -> &[(Time, f64)] {
        &self.steps[&spot_pool(pool, &self.az_map)]
    }

    /// Require a usable predecessor and evidence over the half-open billed interval.
    pub fn check_pool(&self, pool: &PoolKey, window: (Time, Time)) -> Result<(), String> {
        if pool.market != Market::Spot {
            return Ok(());
        }
        let key = spot_pool(pool, &self.az_map);
        let series = self
            .steps
            .get(&key)
            .ok_or_else(|| format!("price_pool_missing: {pool}"))?;
        if series[0].0 > window.0 {
            return Err(format!("price_no_predecessor: {pool} at {}", window.0));
        }
        let start = self
            .clock
            .boundary(self.origin, self.offset + window.0, false)?;
        let end = self.offset + window.1;
        if !self.coverage.get(&key).is_some_and(|intervals| {
            intervals.iter().any(|i| {
                i.start_s <= start && end <= i.end_s && (start < i.end_s || i.end_inclusive)
            })
        }) {
            return Err(format!(
                "price_window_uncovered: {pool} over [{start}, {end})"
            ));
        }
        Ok(())
    }
}

impl Pricing for Trace {
    fn price_per_s(&self, pool: &PoolKey, t: Time) -> f64 {
        if pool.market == Market::OnDemand {
            return self.catalog.price_per_s(pool, t);
        }
        let series = self.series(pool);
        let n = series.partition_point(|&(at, _)| at <= t);
        assert!(n > 0, "price_no_predecessor: {pool} at {t}");
        series[n - 1].1
    }

    fn next_change_after(&self, pool: &PoolKey, t: Time) -> Option<Time> {
        if pool.market == Market::OnDemand {
            return None;
        }
        let series = self.series(pool);
        series
            .get(series.partition_point(|&(at, _)| at <= t))
            .map(|&(at, _)| at)
    }
}
