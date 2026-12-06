//! Availability models (arch §5.2, schemas §7, docs/design/availability.md).
//!
//! * [`AlwaysAvailable`]: every launch proceeds now (the V0 / "always available" arm).
//! * [`Windowed`]: per-event unavailability windows, plus a keyed launch-success draw per market
//!   (spot / on-demand fallback) and the `cap_to` capacity cap.
//!
//! `Windowed` has two window forms. **Legacy** (`params = None`; `unavailable.from_fit` /
//! `samples_s` and explicit event `unavailable_s`), unchanged:
//!
//! * A pool event opens the window `[start, t_s + lead + d)` in its pool, where `lead` is the
//!   configured nominal notice lead (`unavailable_s` is measured from the kill time, schemas
//!   §2.1), `start` is `t_s` ([`WindowStart::Event`], default: launches at notice time also meet
//!   the unavailability) or `t_s + lead` ([`WindowStart::Kill`]), and `d` is the event's
//!   `unavailable_s` or, when that is null, a draw from the fallback distribution (fit
//!   `params.unavailable`) keyed per (pool, event):
//!   `keyed_uniform(rep_seed, ["unavail", pool, U(event_id)])`, picking the sample at
//!   `⌊u · n⌋`. Every event opens its window, whether or not it hits our fleet (exogenous, CRN).
//!   Overlapping windows are unioned (and so extend each other). `on_event` reports
//!   [`WindowOutcome::NotApplicable`].
//!
//! **Episode windows** (`params = Some(WindowParams)`, availability.md §3.1–3.3, `unavailable.params`):
//!
//! * **Trigger** (§3.1). `cap_to` events never trigger (`NotApplicable`). An explicit event
//!   `unavailable_s` always triggers with that duration (with `cap_to` it is a config error, see
//!   [`Windowed::validate_event`]). Otherwise the event triggers iff
//!   `keyed_uniform(rep_seed, ["unavail_trigger", pool, U(event_id)]) < p_trig`, with
//!   `p_trig = 1 − (1 − f)^n_ref` for a fraction `f` and `1` for a count `c ≥ 1` (`0` for
//!   `c = 0`) under [`Trigger::ReferenceLoss`], and `1` under [`Trigger::EveryEvent`].
//! * **Duration** (§3.2). `u = keyed_uniform(rep_seed, ["unavail", pool, U(event_id)])` and
//!   `d = Q_set(pool)(u)`: empirical (sorted samples, completed + censored, index `⌊u·n⌋`) or
//!   lognormal (`exp(μ + σΦ⁻¹(u))`). The set is `pool_map[pool]`, else `default_set`; a pool
//!   with neither gets `NotApplicable` (the config layer maps every universe spot pool).
//! * **Openers and bracket** (§3.3, `no_extend`). Openers are decided at scale 1: a triggered
//!   event opens iff `t_s ≥ end₁` of the pool's last opener (a tie opens), else it is
//!   `Suppressed`. At scale `s` each opener contributes the raw interval
//!   `[start, t_s + lead + s·d)` and the pool is unavailable on their union. Openers, `u`, `d`
//!   and `end₁` do not depend on `s`, so for `s₁ < s₂` every raw interval at `s₁` is inside the
//!   one at `s₂` and the unions nest pointwise.
//! * **Shock coupling.** With `shock_coupled`, an event carrying a `shock_id` keys both draws on
//!   the pseudo-pool `"@shock"` and `U(shock_id)` instead of `(pool, U(event_id))`, so all pools
//!   hit by one shock share the trigger and duration uniforms.
//! * **Refusals** report `until` = end of the merged window containing `t` (the true end; the
//!   driver converts it to a probe) and `window_event` = the opener whose raw interval contains
//!   `t` with the latest end (ties: lowest event id).
//! * **Coverage**: a per-pool incremental merged-union [`CoverageAcc`] over the costed window
//!   given at construction, fed at open time; `coverage(pool, sim_end)` reports its totals.
//!
//! Launch checks, in order: a window on the launch's own pool (`Window`); for an on-demand launch
//! with `od_in_spot_window = Some(p)`, a window on the same type|zone spot pool refuses unless
//! `keyed_uniform(seed, ["od_in_window", pool, key_ns, U(slot), U(attempt)]) < p`
//! (`OdInSpotWindow`, until the spot window's end); with `respect_cap`, `live_in_pool >= cap`
//! refuses until `t + retry_s` (`Cap`); then the launch family
//! `u = keyed_uniform(key.seed, ["launch", pool, key_ns, U(slot), U(attempt)])` (schemas §0.5):
//! `u < p_available` launches (now, or at `t + delay_s`), else `Unavailable { until: t +
//! retry_s }` (`LaunchDraw`). Parameters are per market.
//!
//! Every draw is keyed, so windows are a pure function of (rep_seed, pool, the pool's events):
//! identical across candidates and variants up to scale (availability.md §3.8).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::error::CoreError;
use crate::keyhash::{keyed_uniform, KeyPart};
use crate::traits::Availability;
use crate::types::{
    CoverageAcc, CoverageTotals, EventId, LaunchDecision, LaunchKey, Market, PoolEvent, PoolKey,
    SetId, Severity, Time, UnavailReason, WindowOutcome,
};

/// Launch success probability and delay for one market.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LaunchParams {
    pub p_available: f64,
    pub delay_s: f64,
    /// Retry horizon reported in `Unavailable { until }` for a failed draw or a full cap.
    pub retry_s: f64,
}

impl Default for LaunchParams {
    fn default() -> Self {
        LaunchParams {
            p_available: 1.0,
            delay_s: 0.0,
            retry_s: 60.0,
        }
    }
}

impl LaunchParams {
    fn validate(&self, field: &str) -> Result<(), CoreError> {
        if !(0.0..=1.0).contains(&self.p_available) {
            return Err(CoreError::invalid(
                format!("{field}.p_available"),
                format!("{}", self.p_available),
            ));
        }
        if !(self.delay_s >= 0.0 && self.delay_s.is_finite()) {
            return Err(CoreError::invalid(
                format!("{field}.delay_s"),
                format!("{}", self.delay_s),
            ));
        }
        if !(self.retry_s > 0.0 && self.retry_s.is_finite()) {
            return Err(CoreError::invalid(
                format!("{field}.retry_s"),
                format!("{}", self.retry_s),
            ));
        }
        Ok(())
    }
}

/// Unavailability duration used when an event's `unavailable_s` is null (legacy form).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnavailFallback {
    #[default]
    None,
    /// Empirical samples (seconds), e.g. fit `params.unavailable.samples_s`.
    Empirical(Vec<f64>),
}

impl UnavailFallback {
    /// From fit `params.unavailable` (`dist = "none" | "empirical"`).
    pub fn from_fit(u: Option<&super::fit::UnavailableParams>) -> Result<Self, CoreError> {
        match u {
            None => Ok(UnavailFallback::None),
            Some(p) => match p.dist.as_str() {
                "none" => Ok(UnavailFallback::None),
                "empirical" if !p.samples_s.is_empty() => {
                    Ok(UnavailFallback::Empirical(p.samples_s.clone()))
                }
                "empirical" => Err(CoreError::invalid("unavailable.samples_s", "empty")),
                other => Err(CoreError::UnknownImpl {
                    component: "unavailable.dist",
                    name: other.into(),
                }),
            },
        }
    }
}

/// Where an unavailability window opens (its end is always `t_s + lead + d`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowStart {
    /// At the event time `t_s` (the notice): replacements launched during the notice are refused.
    #[default]
    Event,
    /// At the nominal kill time `t_s + lead`.
    Kill,
}

impl std::str::FromStr for WindowStart {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "event" => Ok(WindowStart::Event),
            "kill" => Ok(WindowStart::Kill),
            o => Err(format!(
                "window_start {o:?}: expected \"event\" or \"kill\""
            )),
        }
    }
}

/// Window trigger rule (availability.md §3.1). `auto` is resolved by the config layer
/// (`every_event` for trace replays, `reference_loss` otherwise) before reaching the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Trigger {
    /// An independent keyed draw with `p_trig = 1 − (1 − f)^n_ref` (fraction `f`), `1` (count
    /// `c ≥ 1`), `0` (count 0).
    ReferenceLoss { n_ref: u32 },
    /// Every non-`cap_to` event triggers.
    EveryEvent,
}

/// Overlap rule of episode windows (availability.md §3.3). Only `no_extend` is specified.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Overlap {
    /// A trigger inside an open scale-1 opener is suppressed; nothing is extended.
    #[default]
    NoExtend,
}

/// Window duration distribution of one parameter set (availability.md §3.2), seconds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "dist", rename_all = "snake_case")]
pub enum DurationDist {
    /// Empirical quantile: sample `⌊u·n⌋` of the sorted samples (completed spells and censored
    /// spells at their elapsed length, merged). [`Windowed::new`] sorts them.
    Empirical { samples_s: Vec<f64> },
    /// `exp(μ + σΦ⁻¹(u))`.
    Lognormal { mu: f64, sigma: f64 },
}

impl DurationDist {
    /// Empirical set from completed spells plus right-censored spells at their elapsed length
    /// (`env.availability.v3` keeps them separate; the sampler merges them, §3.2).
    pub fn empirical(samples_s: &[f64], censored_s: &[f64]) -> Self {
        let mut v: Vec<f64> = samples_s.iter().chain(censored_s).copied().collect();
        v.sort_by(f64::total_cmp);
        DurationDist::Empirical { samples_s: v }
    }

    /// Quantile at `u ∈ [0, 1)`.
    /// Quantile at `u ∈ [0, 1)`. An empty empirical set (rejected by [`Windowed::new`]) gives 0;
    /// a degenerate lognormal (`σ = 0`) gives `exp(μ)` at every `u`, including `u = 0` where
    /// `σ·Φ⁻¹(0) = 0·(−∞)` would be NaN.
    pub fn quantile(&self, u: f64) -> f64 {
        match self {
            DurationDist::Empirical { samples_s: s } if s.is_empty() => 0.0,
            DurationDist::Empirical { samples_s: s } => {
                s[((u * s.len() as f64) as usize).min(s.len() - 1)]
            }
            DurationDist::Lognormal { mu, sigma } if *sigma == 0.0 => mu.exp(),
            DurationDist::Lognormal { mu, sigma } => (mu + sigma * norm_ppf(u)).exp(),
        }
    }

    fn validate(&mut self, field: &str) -> Result<(), CoreError> {
        match self {
            DurationDist::Empirical { samples_s } => {
                if samples_s.is_empty() || samples_s.iter().any(|x| !(*x >= 0.0 && x.is_finite())) {
                    return Err(CoreError::invalid(
                        format!("{field}.samples_s"),
                        "must be non-empty, finite, >= 0",
                    ));
                }
                samples_s.sort_by(f64::total_cmp);
            }
            DurationDist::Lognormal { mu, sigma } => {
                if !mu.is_finite() || !(*sigma >= 0.0 && sigma.is_finite()) {
                    return Err(CoreError::invalid(
                        field.to_string(),
                        format!("lognormal mu {mu}, sigma {sigma}: need finite mu, sigma >= 0"),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Episode-window parameters (availability.md §3.1–3.3), resolved from `unavailable.params`
/// and its overrides by the config layer.
///
/// Built from an `env.availability.v3` file by [`super::avail_params::ParamsFileV3::resolve`]
/// (R2, R1 review M4), which resolves the file's wildcard `pool_map` into the exact per-pool map
/// below and rejects a universe spot pool that no rule maps. The config layer leaves
/// `default_set = None`, so a pool is never silently given a set: an event in a pool with no set
/// (outside the universe, or on-demand) whose duration would be sampled is `NotApplicable`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WindowParams {
    pub trigger: Trigger,
    #[serde(default)]
    pub overlap: Overlap,
    /// Bracket factor on durations (×0.5 / ×1 / ×2); must be finite and > 0. The "always
    /// available" arm is [`AlwaysAvailable`], not scale 0 (a window would keep its lead part).
    pub scale: f64,
    /// Duration distributions by parameter set id.
    pub sets: BTreeMap<SetId, DurationDist>,
    /// Set used by pools absent from `pool_map`; `None` (the config layer's choice) = no
    /// fallback (see the type docs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_set: Option<SetId>,
    /// Per-pool set overrides.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub pool_map: BTreeMap<PoolKey, SetId>,
    /// Key the trigger and duration draws on the event's `shock_id` (when present).
    #[serde(default)]
    pub shock_coupled: bool,
}

impl WindowParams {
    /// Checks scale, `n_ref`, set references and set contents (sorts empirical samples).
    pub(crate) fn validate(&mut self) -> Result<(), CoreError> {
        if !(self.scale > 0.0 && self.scale.is_finite()) {
            return Err(CoreError::invalid(
                "unavailable.scale",
                format!("{}: must be finite and > 0", self.scale),
            ));
        }
        if let Trigger::ReferenceLoss { n_ref } = self.trigger {
            if n_ref == 0 {
                return Err(CoreError::invalid("unavailable.n_ref", "must be >= 1"));
            }
        }
        if let Some(d) = &self.default_set {
            if !self.sets.contains_key(d) {
                return Err(CoreError::invalid(
                    "unavailable.parameter_set",
                    format!("{d:?} is not a parameter set"),
                ));
            }
        }
        for (pool, set) in &self.pool_map {
            if !self.sets.contains_key(set) {
                return Err(CoreError::invalid(
                    format!("unavailable.pool_map.{pool}"),
                    format!("{set:?} is not a parameter set"),
                ));
            }
        }
        for (id, d) in self.sets.iter_mut() {
            d.validate(&format!("unavailable.sets.{id}"))?;
        }
        Ok(())
    }

    /// `p_trig` of an event's severity (availability.md §3.1); `None` for `cap_to`.
    /// A NaN fraction (rejected by [`Windowed::validate_event`]) gives 0, never `Some(NaN)`.
    pub fn p_trig(&self, s: &Severity) -> Option<f64> {
        match (s, self.trigger) {
            (Severity::CapTo(_), _) => None,
            (_, Trigger::EveryEvent) => Some(1.0),
            (Severity::Fraction(f), Trigger::ReferenceLoss { .. }) if f.is_nan() => Some(0.0),
            (Severity::Fraction(f), Trigger::ReferenceLoss { n_ref }) => {
                let f = f.clamp(0.0, 1.0);
                Some(1.0 - (1.0 - f).powi(n_ref.min(i32::MAX as u32) as i32))
            }
            (Severity::Count(c), Trigger::ReferenceLoss { .. }) => {
                Some(if *c >= 1 { 1.0 } else { 0.0 })
            }
        }
    }

    /// The pool's parameter set: `pool_map[pool]`, else `default_set`, else none.
    pub fn set_for(&self, pool: &PoolKey) -> Option<&SetId> {
        self.pool_map.get(pool).or(self.default_set.as_ref())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WindowedSpec {
    /// Nominal notice lead: windows end at `t_s + nominal_lead_s + d`.
    pub nominal_lead_s: f64,
    #[serde(default)]
    pub window_start: WindowStart,
    #[serde(default)]
    pub fallback: UnavailFallback,
    #[serde(default)]
    pub spot: LaunchParams,
    #[serde(default)]
    pub on_demand: LaunchParams,
    #[serde(default = "yes")]
    pub respect_cap: bool,
    /// Episode windows (`unavailable.params`); `None` = the legacy form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<WindowParams>,
    /// `launch.on_demand.in_spot_window.p_available`: on-demand launches of type T in zone Z
    /// succeed with this probability while `T|Z|spot` is in a window (V1-od). `None` = no
    /// coupling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_in_spot_window: Option<f64>,
}

fn yes() -> bool {
    true
}

/// Every launch proceeds now.
#[derive(Clone, Copy, Debug, Default)]
pub struct AlwaysAvailable;

impl Availability for AlwaysAvailable {
    fn on_event(&mut self, _ev: &PoolEvent) -> WindowOutcome {
        WindowOutcome::NotApplicable
    }

    fn can_launch(&mut self, _t: Time, _key: &LaunchKey, _live_in_pool: u32) -> LaunchDecision {
        LaunchDecision::Now
    }
}

/// One episode opener's raw interval `[start, end)` at the configured scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opener {
    pub event: EventId,
    pub start: Time,
    pub end: Time,
}

/// Per-pool episode state.
#[derive(Clone, Debug)]
struct PoolEpisodes {
    /// Scale-1 end of the last opener (the `no_extend` suppression horizon).
    last_end1: Option<Time>,
    /// Openers whose raw interval has not ended by the latest event, in start order.
    active: Vec<Opener>,
    cov: CoverageAcc,
}

/// Per-event unavailability windows (see module docs).
#[derive(Clone, Debug)]
pub struct Windowed {
    seed: u64,
    spec: WindowedSpec,
    /// Legacy form: disjoint, sorted `[start, end)` per pool.
    windows: BTreeMap<PoolKey, Vec<(f64, f64)>>,
    /// Episode form: per-pool openers and coverage.
    episodes: BTreeMap<PoolKey, PoolEpisodes>,
    /// Costed window `(t_warm, t_end)`: the window scope of the coverage accumulators.
    costed: (Time, Time),
    caps: BTreeMap<PoolKey, u32>,
}

/// Pseudo-pool of shock-coupled draws (no `|`, so it cannot collide with a [`PoolKey`]).
pub const SHOCK_POOL: &str = "@shock";

/// `keyed_uniform(rep_seed, ["unavail", pool, U(event_id)])`.
pub fn unavail_uniform(seed: u64, pool: &PoolKey, event_id: u64) -> f64 {
    let p = pool.to_string();
    keyed_uniform(
        seed,
        &[KeyPart::S("unavail"), KeyPart::S(&p), KeyPart::U(event_id)],
    )
}

/// `keyed_uniform(rep_seed, ["unavail_trigger", pool, U(event_id)])`.
pub fn unavail_trigger_uniform(seed: u64, pool: &PoolKey, event_id: u64) -> f64 {
    let p = pool.to_string();
    keyed_uniform(
        seed,
        &[
            KeyPart::S("unavail_trigger"),
            KeyPart::S(&p),
            KeyPart::U(event_id),
        ],
    )
}

/// `keyed_uniform(seed, ["launch", pool, key_ns, U(slot), U(attempt)])`.
pub fn launch_uniform(key: &LaunchKey) -> f64 {
    slot_uniform("launch", key)
}

/// `keyed_uniform(seed, ["od_in_window", pool, key_ns, U(slot), U(attempt)])` (pool = the
/// on-demand launch's pool).
pub fn od_in_window_uniform(key: &LaunchKey) -> f64 {
    slot_uniform("od_in_window", key)
}

fn slot_uniform(family: &str, key: &LaunchKey) -> f64 {
    let p = key.pool.to_string();
    let ns = key.key_ns.to_string();
    keyed_uniform(
        key.seed,
        &[
            KeyPart::S(family),
            KeyPart::S(&p),
            KeyPart::S(&ns),
            KeyPart::U(u64::from(key.slot)),
            KeyPart::U(u64::from(key.attempt)),
        ],
    )
}

/// Standard normal quantile Φ⁻¹(p) (Wichura 1988, AS241 `PPND16`; relative error ~1e-16).
/// `p = 0` gives −∞ and `p = 1` gives +∞.
pub fn norm_ppf(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180625 - q * q;
        return q
            * (((((((2509.080_928_730_122_7 * r + 33430.575_583_588_128) * r
                + 67265.770_927_008_700_853)
                * r
                + 45921.953_931_549_871_457)
                * r
                + 13731.693_765_509_461_125)
                * r
                + 1971.590_950_306_551_442_7)
                * r
                + 133.141_667_891_784_377_21)
                * r
                + 3.387_132_872_796_366_608)
            / (((((((5226.495_278_852_545_925 * r + 28729.085_735_721_942_674) * r
                + 39307.895_800_092_710_61)
                * r
                + 21213.794_301_586_595_867)
                * r
                + 5394.196_021_424_751_077_1)
                * r
                + 687.187_007_492_057_908_95)
                * r
                + 42.313_330_701_600_911_252)
                * r
                + 1.0);
    }
    let mut r = if q < 0.0 { p } else { 1.0 - p };
    r = (-r.ln()).sqrt();
    let val = if r <= 5.0 {
        r -= 1.6;
        (((((((7.745_450_142_783_413_68e-4 * r + 0.022_723_844_989_269_184_7) * r
            + 0.241_780_725_177_450_611_77)
            * r
            + 1.270_458_252_452_368_382_58)
            * r
            + 3.647_848_324_763_204_605_04)
            * r
            + 5.769_497_221_460_691_405_5)
            * r
            + 4.630_337_846_156_545_295_9)
            * r
            + 1.423_437_110_749_683_577_34)
            / (((((((1.050_750_071_644_416_843_24e-9 * r + 5.475_938_084_995_344_946e-4) * r
                + 0.015_198_666_563_616_457_2)
                * r
                + 0.148_103_976_427_480_074_59)
                * r
                + 0.689_767_334_985_100_004_55)
                * r
                + 1.676_384_830_183_803_849_4)
                * r
                + 2.053_191_626_637_758_821_87)
                * r
                + 1.0)
    } else {
        r -= 5.0;
        (((((((2.010_334_399_292_288_132_65e-7 * r + 2.711_555_568_743_487_578_15e-5) * r
            + 0.001_242_660_947_388_078_438_6)
            * r
            + 0.026_532_189_526_576_123_093)
            * r
            + 0.296_560_571_828_504_891_23)
            * r
            + 1.784_826_539_917_291_335_8)
            * r
            + 5.463_784_911_164_114_369_9)
            * r
            + 6.657_904_643_501_103_777_2)
            / (((((((2.044_263_103_389_939_785_64e-15 * r + 1.421_511_758_316_445_887_88e-7)
                * r
                + 1.846_318_317_510_054_681_9e-5)
                * r
                + 7.868_691_311_456_132_591e-4)
                * r
                + 0.014_875_361_290_850_614_852_6)
                * r
                + 0.136_929_880_922_735_805_31)
                * r
                + 0.599_832_206_555_887_937_69)
                * r
                + 1.0)
    };
    if q < 0.0 {
        -val
    } else {
        val
    }
}

impl Windowed {
    /// `rep_seed` keys the duration and trigger draws; `costed = (t_warm, t_end)` is the window
    /// scope of the coverage accumulators (availability.md rev. 4 §4.3).
    pub fn new(
        mut spec: WindowedSpec,
        rep_seed: u64,
        costed: (Time, Time),
    ) -> Result<Self, CoreError> {
        if !(spec.nominal_lead_s >= 0.0 && spec.nominal_lead_s.is_finite()) {
            return Err(CoreError::invalid(
                "nominal_lead_s",
                format!("{}", spec.nominal_lead_s),
            ));
        }
        if let UnavailFallback::Empirical(s) = &spec.fallback {
            if s.is_empty() || s.iter().any(|x| !(*x >= 0.0 && x.is_finite())) {
                return Err(CoreError::invalid(
                    "unavailable.samples_s",
                    "must be non-empty, finite, >= 0",
                ));
            }
        }
        if let Some(p) = spec.params.as_mut() {
            if spec.fallback != UnavailFallback::None {
                return Err(CoreError::invalid(
                    "unavailable",
                    "params excludes the legacy from_fit / samples_s forms",
                ));
            }
            p.validate()?;
        }
        if let Some(p) = spec.od_in_spot_window {
            if !(0.0..=1.0).contains(&p) {
                return Err(CoreError::invalid(
                    "launch.on_demand.in_spot_window.p_available",
                    format!("{p}"),
                ));
            }
        }
        spec.spot.validate("spot")?;
        spec.on_demand.validate("on_demand")?;
        let (t_warm, t_end) = costed;
        if !(t_warm >= 0.0 && t_warm <= t_end && t_warm.is_finite()) {
            return Err(CoreError::invalid(
                "availability costed window",
                format!("[{t_warm}, {t_end})"),
            ));
        }
        Ok(Windowed {
            seed: rep_seed,
            spec,
            windows: BTreeMap::new(),
            episodes: BTreeMap::new(),
            costed,
            caps: BTreeMap::new(),
        })
    }

    /// Whether an episode-form event carries an unusable explicit duration (cap_to + duration,
    /// or a non-finite / negative duration); `on_event` treats such events as `NotApplicable`.
    fn bad_explicit_duration(ev: &PoolEvent) -> Option<&'static str> {
        match ev.unavailable_s {
            Some(_) if matches!(ev.severity, Severity::CapTo(_)) => {
                Some("explicit unavailable_s on a cap_to event (cap_to never opens a window)")
            }
            Some(d) if !(d >= 0.0 && d.is_finite()) => {
                Some("explicit unavailable_s must be finite and >= 0")
            }
            _ => None,
        }
    }

    fn legacy_duration(&self, ev: &PoolEvent) -> f64 {
        if let Some(d) = ev.unavailable_s {
            return d.max(0.0);
        }
        match &self.spec.fallback {
            UnavailFallback::None => 0.0,
            UnavailFallback::Empirical(s) => {
                let u = unavail_uniform(self.seed, &ev.pool, ev.id.0);
                s[((u * s.len() as f64) as usize).min(s.len() - 1)]
            }
        }
    }

    /// Legacy-form windows of `pool` (disjoint, sorted). Empty in the episode form.
    pub fn windows(&self, pool: &PoolKey) -> &[(f64, f64)] {
        self.windows.get(pool).map_or(&[], Vec::as_slice)
    }

    /// Episode-form openers of `pool` whose raw interval had not ended at the latest event.
    pub fn active_openers(&self, pool: &PoolKey) -> &[Opener] {
        self.episodes.get(pool).map_or(&[], |e| e.active.as_slice())
    }

    /// End of the (merged) window containing `t`, if any.
    pub fn unavailable_until(&self, pool: &PoolKey, t: Time) -> Option<Time> {
        self.window_at(pool, t).map(|(e, _)| e)
    }

    /// `(merged end, attributed opener)` of the window containing `t` in `pool`.
    fn window_at(&self, pool: &PoolKey, t: Time) -> Option<(Time, Option<EventId>)> {
        if self.spec.params.is_none() {
            return self
                .windows(pool)
                .iter()
                .find(|(s, e)| *s <= t && t < *e)
                .map(|&(_, e)| (e, None));
        }
        let active = self.active_openers(pool);
        let mut best: Option<&Opener> = None;
        for o in active.iter().filter(|o| o.start <= t && t < o.end) {
            best = match best {
                Some(b) if b.end > o.end || (b.end == o.end && b.event.0 <= o.event.0) => Some(b),
                _ => Some(o),
            };
        }
        let best = best?;
        // Merged end: openers are in start order, so one pass extends the segment.
        let mut end = best.end;
        for o in active {
            if o.start <= end && o.end > end {
                end = o.end;
            }
        }
        Some((end, Some(best.event)))
    }

    fn episode_event(&mut self, ev: &PoolEvent) -> WindowOutcome {
        let params = self.spec.params.as_ref().expect("episode form");
        let Some(p_trig) = params.p_trig(&ev.severity) else {
            return WindowOutcome::NotApplicable;
        };
        if Self::bad_explicit_duration(ev).is_some() {
            // A config error caught by `validate_event`; never opens a window here.
            return WindowOutcome::NotApplicable;
        }
        let (pool_part, id_part) = match (params.shock_coupled, ev.shock_id) {
            (true, Some(s)) => (SHOCK_POOL.to_string(), s),
            _ => (ev.pool.to_string(), ev.id.0),
        };
        let (d, u, set) = match ev.unavailable_s {
            Some(d) => (d, None, None),
            None => {
                // A sampled duration needs the pool's set; a pool without one gets no window.
                let Some(set) = params.set_for(&ev.pool).cloned() else {
                    return WindowOutcome::NotApplicable;
                };
                let v = keyed_uniform(
                    self.seed,
                    &[
                        KeyPart::S("unavail_trigger"),
                        KeyPart::S(&pool_part),
                        KeyPart::U(id_part),
                    ],
                );
                if !(v < p_trig) {
                    return WindowOutcome::NotTriggered;
                }
                let u = keyed_uniform(
                    self.seed,
                    &[
                        KeyPart::S("unavail"),
                        KeyPart::S(&pool_part),
                        KeyPart::U(id_part),
                    ],
                );
                (params.sets[&set].quantile(u), Some(u), Some(set))
            }
        };
        let lead = self.spec.nominal_lead_s;
        let scale = params.scale;
        let costed = self.costed;
        let pe = self
            .episodes
            .entry(ev.pool.clone())
            .or_insert_with(|| PoolEpisodes {
                last_end1: None,
                active: Vec::new(),
                cov: CoverageAcc::new(costed),
            });
        // Time only moves forward: raw intervals ended by now can no longer refuse.
        pe.active.retain(|o| o.end > ev.t);
        if let Some(e1) = pe.last_end1 {
            if ev.t < e1 {
                return WindowOutcome::Suppressed { open_until: e1 };
            }
        }
        let start = match self.spec.window_start {
            WindowStart::Event => ev.t,
            WindowStart::Kill => ev.t + lead,
        };
        let end1 = ev.t + lead + d;
        let end = ev.t + lead + scale * d;
        pe.last_end1 = Some(end1);
        pe.active.push(Opener {
            event: ev.id,
            start,
            end,
        });
        pe.cov.add(start, end);
        WindowOutcome::Opened {
            start,
            end1,
            end,
            d_s: d,
            u,
            set,
        }
    }
}

/// Insert `[s, e)` into a sorted disjoint list, merging overlaps (and touching intervals).
fn insert_union(ws: &mut Vec<(f64, f64)>, mut s: f64, mut e: f64) {
    let mut out = Vec::with_capacity(ws.len() + 1);
    let mut placed = false;
    for &(a, b) in ws.iter() {
        if b < s {
            out.push((a, b));
        } else if e < a {
            if !placed {
                out.push((s, e));
                placed = true;
            }
            out.push((a, b));
        } else {
            s = s.min(a);
            e = e.max(b);
        }
    }
    if !placed {
        out.push((s, e));
    }
    *ws = out;
}

impl Availability for Windowed {
    fn on_event(&mut self, ev: &PoolEvent) -> WindowOutcome {
        if let Severity::CapTo(c) = ev.severity {
            self.caps.insert(ev.pool.clone(), c);
        }
        if self.spec.params.is_some() {
            return self.episode_event(ev);
        }
        let d = self.legacy_duration(ev);
        if d > 0.0 {
            let end = ev.t + self.spec.nominal_lead_s + d;
            let s = match self.spec.window_start {
                WindowStart::Event => ev.t,
                WindowStart::Kill => ev.t + self.spec.nominal_lead_s,
            };
            let ws = self.windows.entry(ev.pool.clone()).or_default();
            // Drop windows that ended before this event (time only moves forward).
            ws.retain(|&(_, e)| e > ev.t);
            insert_union(ws, s, end);
        }
        WindowOutcome::NotApplicable
    }

    fn can_launch(&mut self, t: Time, key: &LaunchKey, live_in_pool: u32) -> LaunchDecision {
        if let Some((until, window_event)) = self.window_at(&key.pool, t) {
            return LaunchDecision::Unavailable {
                until,
                reason: UnavailReason::Window,
                window_event,
            };
        }
        let params = match key.pool.market {
            Market::Spot => self.spec.spot,
            Market::OnDemand => self.spec.on_demand,
        };
        if let (Market::OnDemand, Some(p)) = (key.pool.market, self.spec.od_in_spot_window) {
            let spot = PoolKey {
                market: Market::Spot,
                ..key.pool.clone()
            };
            if let Some((until, window_event)) = self.window_at(&spot, t) {
                if !(p >= 1.0 || od_in_window_uniform(key) < p) {
                    return LaunchDecision::Unavailable {
                        until,
                        reason: UnavailReason::OdInSpotWindow,
                        window_event,
                    };
                }
            }
        }
        if self.spec.respect_cap {
            if let Some(&c) = self.caps.get(&key.pool) {
                if live_in_pool >= c {
                    return LaunchDecision::Unavailable {
                        until: t + params.retry_s,
                        reason: UnavailReason::Cap,
                        window_event: None,
                    };
                }
            }
        }
        if params.p_available >= 1.0 || launch_uniform(key) < params.p_available {
            if params.delay_s > 0.0 {
                LaunchDecision::At(t + params.delay_s)
            } else {
                LaunchDecision::Now
            }
        } else {
            LaunchDecision::Unavailable {
                until: t + params.retry_s,
                reason: UnavailReason::LaunchDraw,
                window_event: None,
            }
        }
    }

    /// Episode form (availability.md §3.1): an explicit `unavailable_s` on a `cap_to` event, a
    /// non-finite or negative `unavailable_s`, and a NaN fraction severity are config errors
    /// (`on_event` treats the first two as `NotApplicable`, the last as `NotTriggered`). The
    /// legacy form accepts every event, as before.
    fn validate_event(&self, ev: &PoolEvent) -> Result<(), CoreError> {
        if self.spec.params.is_none() {
            return Ok(());
        }
        if let Some(why) = Self::bad_explicit_duration(ev) {
            return Err(CoreError::invalid(
                format!("event {} unavailable_s", ev.id.0),
                why,
            ));
        }
        if matches!(ev.severity, Severity::Fraction(f) if f.is_nan()) {
            return Err(CoreError::invalid(
                format!("event {} severity", ev.id.0),
                "fraction is NaN",
            ));
        }
        Ok(())
    }

    /// Episode form: the pool's totals (zero for a pool with no opener). Legacy form: `None`.
    fn coverage(&self, pool: &PoolKey, sim_end: Time) -> Option<CoverageTotals> {
        self.spec.params.as_ref()?;
        Some(
            self.episodes
                .get(pool)
                .map_or_else(CoverageTotals::default, |e| e.cov.totals(sim_end)),
        )
    }

    fn info(&self) -> serde_json::Value {
        let Some(p) = &self.spec.params else {
            return serde_json::Value::Null;
        };
        let dist = |d: &DurationDist| match d {
            DurationDist::Empirical { samples_s } => {
                json!({ "dist": "empirical", "n": samples_s.len() })
            }
            DurationDist::Lognormal { mu, sigma } => {
                json!({ "dist": "lognormal", "mu": mu, "sigma": sigma })
            }
        };
        let sets: BTreeMap<&SetId, serde_json::Value> =
            p.sets.iter().map(|(k, d)| (k, dist(d))).collect();
        json!({
            "form": "episodes",
            "trigger": p.trigger,
            "overlap": p.overlap,
            "scale": p.scale,
            "default_set": p.default_set,
            "pool_map": p.pool_map,
            "shock_coupled": p.shock_coupled,
            "sets": sets,
            "od_in_spot_window": self.spec.od_in_spot_window,
        })
    }
}

/// The provider term `[capacity] on_demand_guaranteed = true` (e.g. an on-demand capacity
/// reservation) over any availability model: an on-demand launch the inner model refuses (a
/// window or cap on the on-demand pool itself) launches anyway, at `t + delay_s` (the
/// experiment's on-demand launch delay). Spot launches and every other call are the inner
/// model's. The build rejects experiment keys that make on-demand refusal a modelled draw
/// (`launch.on_demand.p_available < 1`, `in_spot_window.p_available < 1`) under this term, so
/// the remaining refusals are pool windows and caps. Reservation billing (paying for unused
/// reserved capacity) is not modelled.
pub struct OnDemandGuaranteed {
    pub inner: Box<dyn Availability>,
    pub delay_s: f64,
}

impl Availability for OnDemandGuaranteed {
    fn on_event(&mut self, ev: &PoolEvent) -> WindowOutcome {
        self.inner.on_event(ev)
    }

    fn can_launch(&mut self, t: Time, key: &LaunchKey, live_in_pool: u32) -> LaunchDecision {
        match self.inner.can_launch(t, key, live_in_pool) {
            LaunchDecision::Unavailable { .. } if key.pool.market == Market::OnDemand => {
                if self.delay_s > 0.0 {
                    LaunchDecision::At(t + self.delay_s)
                } else {
                    LaunchDecision::Now
                }
            }
            d => d,
        }
    }

    fn validate_event(&self, ev: &PoolEvent) -> Result<(), CoreError> {
        self.inner.validate_event(ev)
    }

    fn coverage(&self, pool: &PoolKey, sim_end: Time) -> Option<CoverageTotals> {
        self.inner.coverage(pool, sim_end)
    }

    fn info(&self) -> serde_json::Value {
        self.inner.info()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{EventId, KeyNs, Role};

    /// `on_demand_guaranteed`: a cap and a legacy window on the on-demand pool refuse an
    /// on-demand launch of the bare model; under the guarantee it launches (after the on-demand
    /// delay), while spot refusals are untouched.
    #[test]
    fn on_demand_guaranteed_overrides_on_demand_refusals_only() {
        let od: PoolKey = "a|z|on_demand".parse().unwrap();
        let sp: PoolKey = "a|z|spot".parse().unwrap();
        let spec = WindowedSpec {
            nominal_lead_s: 120.0,
            window_start: WindowStart::Kill,
            fallback: UnavailFallback::Empirical(vec![500.0]),
            spot: LaunchParams::default(),
            on_demand: LaunchParams::default(),
            respect_cap: true,
            params: None,
            od_in_spot_window: None,
        };
        let mk = || {
            let mut w = Windowed::new(spec.clone(), 9, ALL).unwrap();
            w.on_event(&ev(&od, 1, 1000.0, Some(100.0), Severity::CapTo(0)));
            w.on_event(&ev(&sp, 2, 1000.0, Some(100.0), Severity::Count(1)));
            w
        };
        let mut bare = mk();
        assert!(matches!(
            bare.can_launch(1150.0, &key(&od, 0), 0),
            LaunchDecision::Unavailable { .. }
        ));
        assert!(matches!(
            bare.can_launch(5000.0, &key(&od, 0), 0),
            LaunchDecision::Unavailable { .. }
        ));
        for (delay_s, want) in [
            (0.0, LaunchDecision::Now),
            (30.0, LaunchDecision::At(1180.0)),
        ] {
            let mut g = OnDemandGuaranteed {
                inner: Box::new(mk()),
                delay_s,
            };
            assert_eq!(g.can_launch(1150.0, &key(&od, 0), 0), want);
            assert!(matches!(
                g.can_launch(1150.0, &key(&sp, 0), 0),
                LaunchDecision::Unavailable {
                    reason: UnavailReason::Window,
                    ..
                }
            ));
            assert_eq!(g.can_launch(5000.0, &key(&sp, 0), 0), LaunchDecision::Now);
        }
    }

    /// Costed window covering everything (tests that do not look at coverage scopes).
    const ALL: (f64, f64) = (0.0, f64::INFINITY);

    fn ev(pool: &PoolKey, id: u64, t: f64, un: Option<f64>, s: Severity) -> PoolEvent {
        PoolEvent {
            id: EventId(id),
            t,
            pool: pool.clone(),
            severity: s,
            unavailable_s: un,
            shock_id: None,
        }
    }

    fn key(pool: &PoolKey, attempt: u32) -> LaunchKey {
        LaunchKey {
            seed: 3,
            pool: pool.clone(),
            key_ns: KeyNs::Active(Role::Aggregated),
            slot: 0,
            attempt,
        }
    }

    #[test]
    fn union_of_windows() {
        let mut ws = vec![];
        insert_union(&mut ws, 10.0, 20.0);
        insert_union(&mut ws, 30.0, 40.0);
        insert_union(&mut ws, 15.0, 32.0);
        assert_eq!(ws, vec![(10.0, 40.0)]);
        insert_union(&mut ws, 0.0, 5.0);
        insert_union(&mut ws, 50.0, 60.0);
        assert_eq!(ws, vec![(0.0, 5.0), (10.0, 40.0), (50.0, 60.0)]);
    }

    #[test]
    fn windows_from_events_and_fallback() {
        let p: PoolKey = "a|z|spot".parse().unwrap();
        let spec = WindowedSpec {
            nominal_lead_s: 120.0,
            window_start: WindowStart::Kill,
            fallback: UnavailFallback::Empirical(vec![500.0]),
            spot: LaunchParams::default(),
            on_demand: LaunchParams::default(),
            respect_cap: true,
            params: None,
            od_in_spot_window: None,
        };
        let mut w = Windowed::new(spec, 9, ALL).unwrap();
        w.on_event(&ev(&p, 1, 1000.0, Some(100.0), Severity::Count(1)));
        w.on_event(&ev(&p, 2, 1050.0, None, Severity::Count(1)));
        // [1120, 1220) ∪ [1170, 1670) = [1120, 1670)
        assert_eq!(w.windows(&p), &[(1120.0, 1670.0)]);
        assert_eq!(w.can_launch(1100.0, &key(&p, 0), 0), LaunchDecision::Now);
        assert_eq!(
            w.can_launch(1300.0, &key(&p, 0), 0),
            LaunchDecision::Unavailable {
                until: 1670.0,
                reason: UnavailReason::Window,
                window_event: None
            }
        );
        assert_eq!(w.can_launch(1670.0, &key(&p, 0), 0), LaunchDecision::Now);
        w.on_event(&ev(&p, 3, 2000.0, None, Severity::CapTo(2)));
        // The cap event's own fallback window [2120, 2620) has ended by 2900.
        assert_eq!(
            w.can_launch(2900.0, &key(&p, 0), 2),
            LaunchDecision::Unavailable {
                until: 2960.0,
                reason: UnavailReason::Cap,
                window_event: None
            }
        );
        assert_eq!(w.can_launch(2900.0, &key(&p, 0), 1), LaunchDecision::Now);
    }

    /// Review finding 3: with the default `window_start = event` the window opens at the notice,
    /// so a replacement launched during the notice is refused; `kill` keeps the old start.
    #[test]
    fn window_start_event_vs_kill() {
        let p: PoolKey = "a|z|spot".parse().unwrap();
        let mk = |ws| {
            let spec = WindowedSpec {
                nominal_lead_s: 120.0,
                window_start: ws,
                fallback: UnavailFallback::None,
                spot: LaunchParams::default(),
                on_demand: LaunchParams::default(),
                respect_cap: true,
                params: None,
                od_in_spot_window: None,
            };
            let mut w = Windowed::new(spec, 9, ALL).unwrap();
            w.on_event(&ev(&p, 1, 1000.0, Some(300.0), Severity::Count(1)));
            w
        };
        let mut w = mk(WindowStart::default());
        assert_eq!(w.windows(&p), &[(1000.0, 1420.0)]);
        assert_eq!(
            w.can_launch(1000.0, &key(&p, 0), 0),
            LaunchDecision::Unavailable {
                until: 1420.0,
                reason: UnavailReason::Window,
                window_event: None
            }
        );
        let mut w = mk(WindowStart::Kill);
        assert_eq!(w.windows(&p), &[(1120.0, 1420.0)]);
        assert_eq!(w.can_launch(1000.0, &key(&p, 0), 0), LaunchDecision::Now);
        assert_eq!("kill".parse::<WindowStart>(), Ok(WindowStart::Kill));
        assert!("x".parse::<WindowStart>().is_err());
    }

    #[test]
    fn on_demand_fallback_probability_and_delay() {
        let p: PoolKey = "a|z|on_demand".parse().unwrap();
        let spec = WindowedSpec {
            nominal_lead_s: 0.0,
            window_start: WindowStart::default(),
            fallback: UnavailFallback::None,
            spot: LaunchParams::default(),
            on_demand: LaunchParams {
                p_available: 0.7,
                delay_s: 30.0,
                retry_s: 300.0,
            },
            respect_cap: true,
            params: None,
            od_in_spot_window: None,
        };
        let mut w = Windowed::new(spec, 0, ALL).unwrap();
        let n = 10_000;
        let mut ok = 0;
        for a in 0..n {
            match w.can_launch(10.0, &key(&p, a), 0) {
                LaunchDecision::At(t) => {
                    assert_eq!(t, 40.0);
                    ok += 1;
                }
                LaunchDecision::Unavailable { until, reason, .. } => {
                    assert_eq!(until, 310.0);
                    assert_eq!(reason, UnavailReason::LaunchDraw);
                }
                LaunchDecision::Now => panic!("delay expected"),
            }
        }
        let frac = f64::from(ok) / f64::from(n);
        assert!((frac - 0.7).abs() < 0.02, "{frac}");
    }

    // ---- episode windows (docs/design/availability.md §3.1–3.3, WP R1) ----------------------

    fn sets() -> BTreeMap<SetId, DurationDist> {
        let mut m = BTreeMap::new();
        m.insert(
            "pooled".to_string(),
            DurationDist::empirical(&[600.0, 1800.0, 3600.0, 300.0, 7200.0], &[50_000.0]),
        );
        m.insert(
            "ln".to_string(),
            DurationDist::Lognormal {
                mu: 7.43,
                sigma: 1.33,
            },
        );
        m
    }

    fn ep_params(scale: f64, trigger: Trigger) -> WindowParams {
        WindowParams {
            trigger,
            overlap: Overlap::NoExtend,
            scale,
            sets: sets(),
            default_set: Some("pooled".into()),
            pool_map: BTreeMap::new(),
            shock_coupled: false,
        }
    }

    /// R2 review minor 5: with `default_set = None`, an event in a pool absent from `pool_map`
    /// whose duration would be sampled opens nothing (`NotApplicable`); an explicit duration
    /// still opens; a mapped pool opens as usual.
    #[test]
    fn unmapped_pool_without_default_set_is_not_applicable() {
        let mapped: PoolKey = "a|z|spot".parse().unwrap();
        let unmapped: PoolKey = "b|z|spot".parse().unwrap();
        let mut params = ep_params(1.0, Trigger::EveryEvent);
        params.default_set = None;
        params.pool_map.insert(mapped.clone(), "pooled".into());
        let mut w = Windowed::new(ep_spec(params, WindowStart::Event, 0.0), 3, ALL).unwrap();
        assert_eq!(
            w.on_event(&ev(&unmapped, 1, 0.0, None, Severity::Count(1))),
            WindowOutcome::NotApplicable
        );
        assert!(matches!(
            w.on_event(&ev(&unmapped, 2, 1.0, Some(10.0), Severity::Count(1))),
            WindowOutcome::Opened { u: None, set: None, .. }
        ));
        assert!(matches!(
            w.on_event(&ev(&mapped, 3, 0.0, None, Severity::Count(1))),
            WindowOutcome::Opened { .. }
        ));
    }

    fn ep_spec(params: WindowParams, ws: WindowStart, lead: f64) -> WindowedSpec {
        WindowedSpec {
            nominal_lead_s: lead,
            window_start: ws,
            fallback: UnavailFallback::None,
            spot: LaunchParams::default(),
            on_demand: LaunchParams::default(),
            respect_cap: true,
            params: Some(params),
            od_in_spot_window: None,
        }
    }

    fn ep(scale: f64, trigger: Trigger, ws: WindowStart, lead: f64, seed: u64) -> Windowed {
        Windowed::new(ep_spec(ep_params(scale, trigger), ws, lead), seed, ALL).unwrap()
    }

    fn refused_window(d: &LaunchDecision) -> Option<(f64, Option<EventId>)> {
        match d {
            LaunchDecision::Unavailable {
                until,
                reason: UnavailReason::Window,
                window_event,
            } => Some((*until, *window_event)),
            _ => None,
        }
    }

    const RL4: Trigger = Trigger::ReferenceLoss { n_ref: 4 };

    #[test]
    fn p_trig_cases() {
        let p = ep_params(1.0, RL4);
        let close = |a: Option<f64>, b: f64| (a.unwrap() - b).abs() < 1e-15;
        assert!(close(
            p.p_trig(&Severity::Fraction(0.25)),
            1.0 - 0.75f64.powi(4)
        ));
        assert!(close(p.p_trig(&Severity::Fraction(0.0)), 0.0));
        assert!(close(p.p_trig(&Severity::Fraction(1.0)), 1.0));
        assert!(close(p.p_trig(&Severity::Fraction(1.5)), 1.0));
        assert!(close(p.p_trig(&Severity::Count(1)), 1.0));
        assert!(close(p.p_trig(&Severity::Count(7)), 1.0));
        assert!(close(p.p_trig(&Severity::Count(0)), 0.0));
        assert_eq!(p.p_trig(&Severity::CapTo(2)), None);
        let p1 = ep_params(1.0, Trigger::ReferenceLoss { n_ref: 1 });
        assert!(close(p1.p_trig(&Severity::Fraction(0.3)), 0.3));
        let pe = ep_params(1.0, Trigger::EveryEvent);
        assert!(close(pe.p_trig(&Severity::Fraction(0.001)), 1.0));
        assert!(close(pe.p_trig(&Severity::Count(0)), 1.0));
        assert_eq!(pe.p_trig(&Severity::CapTo(0)), None);

        // Empirical trigger rate of the keyed draw: one pool per event, so nothing suppresses.
        let mut w = ep(1.0, RL4, WindowStart::Event, 120.0, 11);
        let n = 20_000u64;
        let mut trig = 0u32;
        for i in 0..n {
            let pool: PoolKey = format!("t|z{i}|spot").parse().unwrap();
            match w.on_event(&ev(&pool, i, 100.0, None, Severity::Fraction(0.1))) {
                WindowOutcome::Opened { .. } => trig += 1,
                WindowOutcome::NotTriggered => {}
                o => panic!("{o:?}"),
            }
        }
        let want = 1.0 - 0.9f64.powi(4);
        let got = f64::from(trig) / n as f64;
        assert!((got - want).abs() < 0.01, "{got} vs {want}");
    }

    #[test]
    fn suppression_tie_at_end1_and_provenance() {
        let p: PoolKey = "a|z|spot".parse().unwrap();
        let mut w = ep(2.0, Trigger::EveryEvent, WindowStart::Event, 120.0, 1);
        let o1 = w.on_event(&ev(&p, 1, 1000.0, Some(300.0), Severity::Fraction(0.1)));
        assert_eq!(
            o1,
            WindowOutcome::Opened {
                start: 1000.0,
                end1: 1420.0,
                end: 1720.0,
                d_s: 300.0,
                u: None,
                set: None
            }
        );
        // Inside the scale-1 opener: suppressed, nothing extended.
        assert_eq!(
            w.on_event(&ev(&p, 2, 1419.0, Some(5000.0), Severity::Count(1))),
            WindowOutcome::Suppressed { open_until: 1420.0 }
        );
        // Tie at end₁ opens (t_s ≥ end₁), although the scale-2 raw interval is still open.
        assert_eq!(
            w.on_event(&ev(&p, 3, 1420.0, Some(100.0), Severity::Count(1))),
            WindowOutcome::Opened {
                start: 1420.0,
                end1: 1640.0,
                end: 1740.0,
                d_s: 100.0,
                u: None,
                set: None
            }
        );
        // Refusal provenance: latest raw end containing t; `until` = merged end.
        let k = key(&p, 0);
        assert_eq!(
            refused_window(&w.can_launch(1000.0, &k, 0)),
            Some((1740.0, Some(EventId(1))))
        );
        assert_eq!(
            refused_window(&w.can_launch(1500.0, &k, 0)),
            Some((1740.0, Some(EventId(3))))
        );
        assert_eq!(
            refused_window(&w.can_launch(1730.0, &k, 0)),
            Some((1740.0, Some(EventId(3))))
        );
        assert_eq!(w.can_launch(1740.0, &k, 0), LaunchDecision::Now);
        assert_eq!(w.can_launch(999.0, &k, 0), LaunchDecision::Now);
        let c = w.coverage(&p, 1730.0).unwrap();
        assert_eq!(c.coverage_s_window, 740.0);
        assert_eq!(c.coverage_s_run, 730.0);
        // A pool with no opener reports zero, not None.
        let none: PoolKey = "zz|z|spot".parse().unwrap();
        assert_eq!(w.coverage(&none, 1.0), Some(CoverageTotals::default()));
        // A later event prunes ended raw intervals.
        w.on_event(&ev(&p, 4, 1800.0, Some(0.0), Severity::Count(1)));
        assert_eq!(w.active_openers(&p).len(), 1);

        // Equal raw ends: ties go to the lowest event id.
        let q: PoolKey = "b|z|spot".parse().unwrap();
        let mut w = ep(2.0, Trigger::EveryEvent, WindowStart::Event, 0.0, 1);
        w.on_event(&ev(&q, 9, 0.0, Some(100.0), Severity::Count(1))); // [0, 200), end1 100
        w.on_event(&ev(&q, 4, 100.0, Some(50.0), Severity::Count(1))); // [100, 200)
        assert_eq!(
            refused_window(&w.can_launch(150.0, &key(&q, 0), 0)),
            Some((200.0, Some(EventId(4))))
        );
        assert_eq!(
            refused_window(&w.can_launch(50.0, &key(&q, 0), 0)),
            Some((200.0, Some(EventId(9))))
        );
    }

    #[test]
    fn window_start_kill_episode() {
        let p: PoolKey = "a|z|spot".parse().unwrap();
        let mut w = ep(0.5, Trigger::EveryEvent, WindowStart::Kill, 120.0, 1);
        assert_eq!(
            w.on_event(&ev(&p, 1, 1000.0, Some(400.0), Severity::Count(1))),
            WindowOutcome::Opened {
                start: 1120.0,
                end1: 1520.0,
                end: 1320.0,
                d_s: 400.0,
                u: None,
                set: None
            }
        );
        assert_eq!(w.can_launch(1100.0, &key(&p, 0), 0), LaunchDecision::Now);
        assert!(refused_window(&w.can_launch(1200.0, &key(&p, 0), 0)).is_some());
        // Suppression is on t_s vs the scale-1 end, not the scaled one.
        assert_eq!(
            w.on_event(&ev(&p, 2, 1400.0, Some(10.0), Severity::Count(1))),
            WindowOutcome::Suppressed { open_until: 1520.0 }
        );
    }

    #[test]
    fn cap_to_not_applicable_and_config_error() {
        let p: PoolKey = "a|z|spot".parse().unwrap();
        let mut w = ep(1.0, Trigger::EveryEvent, WindowStart::Event, 120.0, 1);
        assert_eq!(
            w.on_event(&ev(&p, 1, 10.0, None, Severity::CapTo(1))),
            WindowOutcome::NotApplicable
        );
        assert!(w.active_openers(&p).is_empty());
        assert_eq!(
            w.can_launch(20.0, &key(&p, 0), 1),
            LaunchDecision::Unavailable {
                until: 80.0,
                reason: UnavailReason::Cap,
                window_event: None
            }
        );
        let bad = ev(&p, 2, 30.0, Some(100.0), Severity::CapTo(1));
        assert!(w.validate_event(&bad).is_err());
        assert_eq!(w.on_event(&bad), WindowOutcome::NotApplicable);
        assert!(w
            .validate_event(&ev(&p, 3, 30.0, Some(100.0), Severity::Count(1)))
            .is_ok());
        // The legacy form keeps accepting it.
        let legacy = Windowed::new(
            WindowedSpec {
                params: None,
                ..ep_spec(ep_params(1.0, RL4), WindowStart::Event, 0.0)
            },
            1,
            ALL,
        )
        .unwrap();
        assert!(legacy.validate_event(&bad).is_ok());
    }

    #[test]
    fn legacy_and_always_report_not_applicable() {
        let p: PoolKey = "a|z|spot".parse().unwrap();
        let mut legacy = Windowed::new(
            WindowedSpec {
                params: None,
                fallback: UnavailFallback::Empirical(vec![500.0]),
                ..ep_spec(ep_params(1.0, RL4), WindowStart::Event, 120.0)
            },
            1,
            ALL,
        )
        .unwrap();
        assert_eq!(
            legacy.on_event(&ev(&p, 1, 0.0, None, Severity::Fraction(0.0))),
            WindowOutcome::NotApplicable
        );
        assert_eq!(legacy.windows(&p), &[(0.0, 620.0)]);
        assert_eq!(legacy.coverage(&p, 1e9), None);
        assert_eq!(legacy.info(), serde_json::Value::Null);
        let mut a = AlwaysAvailable;
        assert_eq!(
            a.on_event(&ev(&p, 1, 0.0, Some(1e6), Severity::Count(9))),
            WindowOutcome::NotApplicable
        );
        assert_eq!(a.can_launch(1.0, &key(&p, 0), 0), LaunchDecision::Now);
        assert_eq!(a.coverage(&p, 1e9), None);
        assert_eq!(a.info(), serde_json::Value::Null);
    }

    #[test]
    fn duration_quantiles() {
        let d = DurationDist::empirical(&[30.0, 10.0, 20.0], &[25.0]);
        assert_eq!(
            d,
            DurationDist::Empirical {
                samples_s: vec![10.0, 20.0, 25.0, 30.0]
            }
        );
        assert_eq!(d.quantile(0.0), 10.0);
        assert_eq!(d.quantile(0.2499), 10.0);
        assert_eq!(d.quantile(0.25), 20.0);
        assert_eq!(d.quantile(0.999_999), 30.0);
        let ln = DurationDist::Lognormal {
            mu: 7.43,
            sigma: 1.33,
        };
        assert!((ln.quantile(0.5) / 7.43f64.exp() - 1.0).abs() < 1e-14);
        // Φ⁻¹ reference values (scipy.stats.norm.ppf).
        for (p, z) in [
            (0.5, 0.0),
            (0.975, 1.959_963_984_540_054),
            (0.025, -1.959_963_984_540_054),
            (0.001, -3.090_232_306_167_813_5),
            (0.9, 1.281_551_565_544_600_5),
            (1e-10, -6.361_340_902_404_056),
            (0.3, -0.524_400_512_708_041_2),
        ] {
            assert!(
                (norm_ppf(p) - z).abs() <= 1e-14 * z.abs().max(1.0),
                "{p}: {}",
                norm_ppf(p)
            );
        }
        assert_eq!(norm_ppf(0.0), f64::NEG_INFINITY);
        // Windowed sorts unsorted empirical input and uses the mapped set per pool.
        let p: PoolKey = "a|z|spot".parse().unwrap();
        let q: PoolKey = "b|z|spot".parse().unwrap();
        let mut params = ep_params(1.0, Trigger::EveryEvent);
        params.sets.insert(
            "raw".into(),
            DurationDist::Empirical {
                samples_s: vec![3.0, 1.0, 2.0],
            },
        );
        params.default_set = Some("raw".into());
        params.pool_map.insert(q.clone(), "ln".into());
        let mut w = Windowed::new(ep_spec(params, WindowStart::Event, 0.0), 5, ALL).unwrap();
        match w.on_event(&ev(&p, 1, 0.0, None, Severity::Count(1))) {
            WindowOutcome::Opened { d_s, u, set, .. } => {
                let u = u.unwrap();
                assert_eq!(u, unavail_uniform(5, &p, 1));
                assert_eq!(d_s, [1.0, 2.0, 3.0][(u * 3.0) as usize]);
                assert_eq!(set.as_deref(), Some("raw"));
            }
            o => panic!("{o:?}"),
        }
        match w.on_event(&ev(&q, 2, 0.0, None, Severity::Count(1))) {
            WindowOutcome::Opened { d_s, u, set, .. } => {
                assert_eq!(d_s, (7.43 + 1.33 * norm_ppf(u.unwrap())).exp());
                assert_eq!(set.as_deref(), Some("ln"));
            }
            o => panic!("{o:?}"),
        }
    }

    /// Keyed families vs the Python reference (`tools/common/keyhash.py`; also in
    /// `tests/fixtures/keyhash_vectors.json`).
    #[test]
    fn keyed_vectors() {
        let p: PoolKey = "p5.48xlarge|us-east-1a|spot".parse().unwrap();
        assert_eq!(unavail_trigger_uniform(42, &p, 7), 0.909_764_823_020_903_2);
        let k = LaunchKey {
            seed: 42,
            pool: "p5.48xlarge|us-east-1a|on_demand".parse().unwrap(),
            key_ns: KeyNs::Active(Role::Aggregated),
            slot: 0,
            attempt: 2,
        };
        assert_eq!(od_in_window_uniform(&k), 0.930_663_722_676_822_8);
        // The model uses exactly this trigger family.
        for (seed, f) in [(42u64, 0.2), (1, 0.05), (2, 0.6), (3, 0.3)] {
            let mut w = ep(1.0, RL4, WindowStart::Event, 0.0, seed);
            let v = unavail_trigger_uniform(seed, &p, 7);
            let p_trig = 1.0 - (1.0f64 - f).powi(4);
            let o = w.on_event(&ev(&p, 7, 0.0, None, Severity::Fraction(f)));
            assert_eq!(
                matches!(o, WindowOutcome::Opened { .. }),
                v < p_trig,
                "{o:?}"
            );
        }
    }

    #[test]
    fn shock_coupling_shares_draws() {
        let p: PoolKey = "a|z1|spot".parse().unwrap();
        let q: PoolKey = "a|z2|spot".parse().unwrap();
        let shock = |id: u64, pool: &PoolKey, s: u64, t: f64, sev: Severity| PoolEvent {
            shock_id: Some(s),
            ..ev(pool, id, t, None, sev)
        };
        let u_of = |o: WindowOutcome| match o {
            WindowOutcome::Opened { u, .. } => u.unwrap(),
            o => panic!("{o:?}"),
        };
        let coupled = || {
            let mut params = ep_params(1.0, RL4);
            params.shock_coupled = true;
            Windowed::new(ep_spec(params, WindowStart::Event, 0.0), 3, ALL).unwrap()
        };
        let mut w = coupled();
        let a = u_of(w.on_event(&shock(10, &p, 77, 0.0, Severity::Count(1))));
        let b = u_of(w.on_event(&shock(11, &q, 77, 0.0, Severity::Count(1))));
        assert_eq!(a, b);
        assert_eq!(
            a,
            keyed_uniform(
                3,
                &[
                    KeyPart::S("unavail"),
                    KeyPart::S(SHOCK_POOL),
                    KeyPart::U(77)
                ]
            )
        );
        // Shared trigger uniform: with equal fractional severities both pools agree on firing.
        let mut w = coupled();
        let mut fired = 0;
        for s in 0..200u64 {
            let t = 1e6 * s as f64;
            let fa = w.on_event(&shock(2 * s, &p, s, t, Severity::Fraction(0.1)));
            let fb = w.on_event(&shock(2 * s + 1, &q, s, t, Severity::Fraction(0.1)));
            let na = matches!(fa, WindowOutcome::NotTriggered);
            assert_eq!(na, matches!(fb, WindowOutcome::NotTriggered));
            fired += usize::from(!na);
        }
        assert!(fired > 0 && fired < 200);
        // Uncoupled (default): per-pool event keys.
        let mut w = ep(1.0, RL4, WindowStart::Event, 0.0, 3);
        let a = u_of(w.on_event(&shock(10, &p, 77, 0.0, Severity::Count(1))));
        let b = u_of(w.on_event(&shock(11, &q, 77, 0.0, Severity::Count(1))));
        assert_eq!(a, unavail_uniform(3, &p, 10));
        assert_eq!(b, unavail_uniform(3, &q, 11));
    }

    #[test]
    fn od_in_spot_window() {
        let s: PoolKey = "g|z|spot".parse().unwrap();
        let od: PoolKey = "g|z|on_demand".parse().unwrap();
        let od_other: PoolKey = "g|y|on_demand".parse().unwrap();
        let mk = |p_od: Option<f64>| {
            let mut spec = ep_spec(ep_params(1.0, Trigger::EveryEvent), WindowStart::Event, 0.0);
            spec.od_in_spot_window = p_od;
            let mut w = Windowed::new(spec, 8, ALL).unwrap();
            w.on_event(&ev(&s, 5, 100.0, Some(1000.0), Severity::Count(1)));
            w
        };
        let mut w = mk(Some(0.0));
        assert_eq!(
            w.can_launch(200.0, &key(&od, 0), 0),
            LaunchDecision::Unavailable {
                until: 1100.0,
                reason: UnavailReason::OdInSpotWindow,
                window_event: Some(EventId(5))
            }
        );
        assert_eq!(w.can_launch(1100.0, &key(&od, 0), 0), LaunchDecision::Now);
        assert_eq!(
            w.can_launch(200.0, &key(&od_other, 0), 0),
            LaunchDecision::Now
        );
        assert_eq!(
            mk(Some(1.0)).can_launch(200.0, &key(&od, 0), 0),
            LaunchDecision::Now
        );
        // Without the coupling on-demand ignores spot windows.
        assert_eq!(
            mk(None).can_launch(200.0, &key(&od, 0), 0),
            LaunchDecision::Now
        );
        let mut w = mk(Some(0.3));
        let n = 10_000u32;
        let ok = (0..n)
            .filter(|&a| w.can_launch(200.0, &key(&od, a), 0) == LaunchDecision::Now)
            .count();
        let frac = ok as f64 / f64::from(n);
        assert!((frac - 0.3).abs() < 0.02, "od frac {frac}");
    }

    #[test]
    fn validation_errors() {
        let bad = |f: &dyn Fn(&mut WindowedSpec)| {
            let mut s = ep_spec(ep_params(1.0, RL4), WindowStart::Event, 0.0);
            f(&mut s);
            Windowed::new(s, 0, ALL).is_err()
        };
        fn par(s: &mut WindowedSpec) -> &mut WindowParams {
            s.params.as_mut().unwrap()
        }
        assert!(!bad(&|_| {}));
        assert!(bad(&|s| par(s).scale = 0.0));
        assert!(bad(&|s| par(s).scale = f64::INFINITY));
        assert!(bad(
            &|s| par(s).trigger = Trigger::ReferenceLoss { n_ref: 0 }
        ));
        assert!(bad(&|s| par(s).default_set = Some("nope".into())));
        assert!(bad(&|s| {
            par(s)
                .pool_map
                .insert("a|z|spot".parse().unwrap(), "nope".into());
        }));
        assert!(bad(&|s| {
            par(s)
                .sets
                .insert("e".into(), DurationDist::Empirical { samples_s: vec![] });
        }));
        assert!(bad(&|s| {
            par(s).sets.insert(
                "e".into(),
                DurationDist::Lognormal {
                    mu: 1.0,
                    sigma: -1.0,
                },
            );
        }));
        assert!(bad(&|s| s.fallback = UnavailFallback::Empirical(vec![1.0])));
        assert!(bad(&|s| s.od_in_spot_window = Some(1.5)));
        let spec = || ep_spec(ep_params(1.0, RL4), WindowStart::Event, 0.0);
        assert!(Windowed::new(spec(), 0, (10.0, 5.0)).is_err());
        assert!(Windowed::new(spec(), 0, (-1.0, 5.0)).is_err());
        assert!(Windowed::new(spec(), 0, (f64::NAN, 5.0)).is_err());
        assert!(Windowed::new(spec(), 0, (5.0, 5.0)).is_ok());
    }

    #[test]
    fn spec_serde_skips_absent_episode_fields() {
        // Legacy manifests embed the spec: the new fields must not appear when unset.
        let legacy = WindowedSpec {
            params: None,
            ..ep_spec(ep_params(1.0, RL4), WindowStart::Event, 0.0)
        };
        let v = serde_json::to_value(&legacy).unwrap();
        assert!(
            v.get("params").is_none() && v.get("od_in_spot_window").is_none(),
            "{v}"
        );
        let full = ep_spec(ep_params(2.0, RL4), WindowStart::Kill, 120.0);
        let back: WindowedSpec =
            serde_json::from_value(serde_json::to_value(&full).unwrap()).unwrap();
        assert_eq!(back, full);
        let w = Windowed::new(full, 0, ALL).unwrap();
        assert_eq!(
            w.info()["trigger"],
            serde_json::json!({"kind": "reference_loss", "n_ref": 4})
        );
        assert_eq!(w.info()["scale"], 2.0);
    }

    // ---- property tests over random event streams --------------------------------------------

    /// A deterministic random event stream over `pools` (keyed, so reproducible).
    fn random_events(seed: u64, pools: &[PoolKey], n: u64) -> Vec<PoolEvent> {
        let u = |tag: &str, i: u64| keyed_uniform(seed, &[KeyPart::S(tag), KeyPart::U(i)]);
        let mut t = 0.0;
        let mut out = Vec::new();
        for i in 0..n {
            // Bursty: mostly short gaps (inside windows), sometimes long quiet spells.
            let gap = if u("burst", i) < 0.7 { 400.0 } else { 20_000.0 };
            t += (-(1.0 - u("gap", i)).ln() * gap).round();
            let pool = &pools[(u("pool", i) * pools.len() as f64) as usize];
            let r = u("sev", i);
            let severity = if r < 0.6 {
                Severity::Fraction((u("f", i) * 0.5 * 64.0).round() / 64.0)
            } else if r < 0.92 {
                Severity::Count((u("c", i) * 3.0) as u32)
            } else {
                Severity::CapTo((u("c", i) * 3.0) as u32)
            };
            let explicit = !matches!(severity, Severity::CapTo(_)) && u("x", i) < 0.1;
            out.push(PoolEvent {
                id: EventId(i * 3 + 1),
                t,
                pool: pool.clone(),
                severity,
                unavailable_s: explicit.then(|| (u("xd", i) * 4000.0).round()),
                shock_id: None,
            });
        }
        out
    }

    fn brute_union(mut iv: Vec<(f64, f64)>, lo: f64, hi: f64) -> f64 {
        iv.retain(|(s, e)| e > s);
        iv.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut total = 0.0;
        let mut cur: Option<(f64, f64)> = None;
        for (s, e) in iv {
            let (s, e) = (s.max(lo), e.min(hi));
            if e <= s {
                continue;
            }
            cur = match cur {
                Some((a, b)) if s <= b => Some((a, b.max(e))),
                Some((a, b)) => {
                    total += b - a;
                    Some((s, e))
                }
                None => Some((s, e)),
            };
        }
        total + cur.map_or(0.0, |(a, b)| b - a)
    }

    /// Probe every pool at `t` in every model; assert ×0.5 ⊆ ×1 ⊆ ×2 pointwise (and that
    /// always-available refuses nothing). Counts refusals per scale.
    fn probe_nested(
        models: &mut [Windowed],
        pools: &[PoolKey],
        t: f64,
        attempt: &mut u32,
        refused: &mut [usize; 3],
        ctx: u64,
    ) {
        for pool in pools {
            *attempt += 1;
            let k = key(pool, *attempt);
            let until: Vec<Option<f64>> = models
                .iter_mut()
                .map(|m| refused_window(&m.can_launch(t, &k, 0)).map(|(u, _)| u))
                .collect();
            let r: Vec<bool> = until.iter().map(Option::is_some).collect();
            assert_eq!(AlwaysAvailable.can_launch(t, &k, 0), LaunchDecision::Now);
            assert!(!r[0] || r[1], "seed {ctx} {pool} t={t}: ×0.5 not inside ×1");
            assert!(!r[1] || r[2], "seed {ctx} {pool} t={t}: ×1 not inside ×2");
            // The merged window containing t nests too, so its end does.
            if let [Some(a), Some(b), Some(c)] = until[..] {
                assert!(a <= b && b <= c, "seed {ctx} {pool} t={t}: until {until:?}");
            }
            for (i, x) in r.iter().enumerate() {
                refused[i] += usize::from(*x);
            }
        }
    }

    fn strip_end(o: &WindowOutcome) -> WindowOutcome {
        match o {
            WindowOutcome::Opened {
                start,
                end1,
                d_s,
                u,
                set,
                ..
            } => WindowOutcome::Opened {
                start: *start,
                end1: *end1,
                end: 0.0,
                d_s: *d_s,
                u: *u,
                set: set.clone(),
            },
            o => o.clone(),
        }
    }

    /// WP R1 property: with common random numbers across scales, every t refused at ×0.5 is
    /// refused at ×1 and ×2 (and always-available refuses nothing), at every probe time, for
    /// random streams, both triggers, both window starts and both duration families. Openers
    /// (event, start, end₁, d, u, set) are identical across scales; only the raw end moves.
    /// Coverage accumulators equal the brute-force union of the logged raw intervals.
    #[test]
    fn pointwise_nesting_property() {
        let pools: Vec<PoolKey> = ["g|a|spot", "g|b|spot", "h|a|spot"]
            .iter()
            .map(|s| s.parse().unwrap())
            .collect();
        let scales = [0.5, 1.0, 2.0];
        let (t_warm, t_end) = (3600.0, 40_000.0);
        let mut refused = [0usize; 3];
        let mut kill_lead_runs = 0;
        for seed in 0..36u64 {
            // Trigger, window start and lead vary independently (R1 review M3): k = seed / 2
            // walks every (window start, lead) pair.
            let trigger = if seed % 2 == 0 {
                RL4
            } else {
                Trigger::EveryEvent
            };
            let k = seed / 2;
            let ws = if k % 2 == 0 {
                WindowStart::Kill
            } else {
                WindowStart::Event
            };
            let lead = [0.0, 120.0, 30.0][((k / 2) % 3) as usize];
            kill_lead_runs += usize::from(ws == WindowStart::Kill && lead > 0.0);
            let mut models: Vec<Windowed> = scales
                .iter()
                .map(|&s| {
                    let mut p = ep_params(s, trigger);
                    p.pool_map.insert(pools[2].clone(), "ln".into());
                    Windowed::new(ep_spec(p, ws, lead), 1000 + seed, (t_warm, t_end)).unwrap()
                })
                .collect();
            let events = random_events(seed, &pools, 120);
            let t_last = events.last().unwrap().t;
            let mut raw: Vec<BTreeMap<PoolKey, Vec<(f64, f64)>>> = vec![BTreeMap::new(); 3];
            let mut grid = 0.0;
            // Raw-interval boundary points (start, end, end − ε, end₁) still to probe.
            let mut pending: Vec<f64> = Vec::new();
            let mut attempt = 0u32;
            let horizon = t_last + 200_000.0;
            let probe_until = |models: &mut Vec<Windowed>,
                               pending: &mut Vec<f64>,
                               grid: &mut f64,
                               limit: f64,
                               attempt: &mut u32,
                               refused: &mut [usize; 3]| {
                // Probes strictly before `limit`, in time order (pool events precede launches
                // at equal t).
                pending.sort_by(f64::total_cmp);
                pending.dedup();
                loop {
                    let next_pending = pending.first().copied().unwrap_or(f64::INFINITY);
                    let t = grid.min(next_pending);
                    if t >= limit {
                        break;
                    }
                    probe_nested(models, &pools, t, attempt, refused, seed);
                    if next_pending <= *grid {
                        pending.remove(0);
                    } else {
                        *grid += 97.0;
                    }
                }
            };
            for e in &events {
                probe_until(
                    &mut models,
                    &mut pending,
                    &mut grid,
                    e.t,
                    &mut attempt,
                    &mut refused,
                );
                assert_eq!(AlwaysAvailable.on_event(e), WindowOutcome::NotApplicable);
                let outs: Vec<WindowOutcome> = models.iter_mut().map(|m| m.on_event(e)).collect();
                for (i, o) in outs.iter().enumerate() {
                    if let WindowOutcome::Opened {
                        start, end, end1, ..
                    } = o
                    {
                        raw[i]
                            .entry(e.pool.clone())
                            .or_default()
                            .push((*start, *end));
                        pending.extend([*start, *end, *end - 1e-6, *end1]);
                    }
                }
                // CRN: same decision and same opener up to the raw end; raw ends nest.
                assert_eq!(
                    strip_end(&outs[0]),
                    strip_end(&outs[1]),
                    "seed {seed} {:?}",
                    e.id
                );
                assert_eq!(
                    strip_end(&outs[1]),
                    strip_end(&outs[2]),
                    "seed {seed} {:?}",
                    e.id
                );
                if let [WindowOutcome::Opened { end: a, .. }, WindowOutcome::Opened { end: b, end1, .. }, WindowOutcome::Opened { end: c, .. }] =
                    &outs[..]
                {
                    assert!(a <= b && b <= c && b == end1, "{outs:?}");
                }
                // And right at the event time, after it.
                probe_nested(&mut models, &pools, e.t, &mut attempt, &mut refused, seed);
            }
            probe_until(
                &mut models,
                &mut pending,
                &mut grid,
                horizon,
                &mut attempt,
                &mut refused,
            );
            // Coverage = brute-force union of the logged raw intervals, in both scopes, at a
            // run end right after the last event and at a later one; and it nests across scales.
            for sim_end in [t_last, t_last + 1000.0] {
                for pool in &pools {
                    let mut prev = (0.0, 0.0);
                    for i in 0..3 {
                        let iv = raw[i].get(pool).cloned().unwrap_or_default();
                        let c = models[i].coverage(pool, sim_end).unwrap();
                        let (w, r) = (c.coverage_s_window, c.coverage_s_run);
                        let (bw, br) = (
                            brute_union(iv.clone(), t_warm, t_end),
                            brute_union(iv, 0.0, sim_end),
                        );
                        let ctx = format!("seed {seed} {pool} x{} sim_end {sim_end}", scales[i]);
                        assert!((w - bw).abs() < 1e-6, "{ctx}: window {w} vs {bw}");
                        assert!((r - br).abs() < 1e-6, "{ctx}: run {r} vs {br}");
                        assert!(w >= prev.0 && r >= prev.1, "{ctx}");
                        prev = (w, r);
                    }
                }
            }
        }
        assert!(kill_lead_runs >= 6, "{kill_lead_runs}");
        // Not vacuous: windows refused probes, strictly more at larger scales.
        assert!(refused[0] > 100, "{refused:?}");
        assert!(
            refused[0] < refused[1] && refused[1] < refused[2],
            "{refused:?}"
        );
    }

    #[test]
    fn coverage_acc_matches_brute_force() {
        for seed in 0..50u64 {
            let u = |tag: &str, i: u64| keyed_uniform(seed, &[KeyPart::S(tag), KeyPart::U(i)]);
            let mut s = 0.0;
            let mut iv = Vec::new();
            for i in 0..40 {
                s += (u("gap", i) * 500.0).round();
                iv.push((s, s + (u("len", i) * 1500.0).round()));
            }
            let lo = (u("lo", 0) * 5000.0).round();
            let hi = 5000.0 + (u("hi", 0) * 20_000.0).round();
            let mut acc = CoverageAcc::new((lo, hi));
            for &(a, b) in &iv {
                acc.add(a, b);
            }
            let sim_end = s + 100.0 * u("end", 0);
            let t = acc.totals(sim_end);
            let (bw, br) = (
                brute_union(iv.clone(), lo, hi),
                brute_union(iv, 0.0, sim_end),
            );
            assert!((t.coverage_s_window - bw).abs() < 1e-9, "{seed}");
            assert!((t.coverage_s_run - br).abs() < 1e-9, "{seed}");
        }
    }

    /// §3.8: windows are a pure function of (rep_seed, pool, the pool's events). Other pools'
    /// events, launch calls, live counts and attempts do not change them.
    #[test]
    fn windows_depend_only_on_seed_pool_and_events() {
        let p: PoolKey = "g|a|spot".parse().unwrap();
        let q: PoolKey = "g|b|spot".parse().unwrap();
        let all = random_events(5, &[p.clone(), q.clone()], 200);
        let mut alone = ep(1.0, RL4, WindowStart::Event, 120.0, 9);
        let mut mixed = ep(1.0, RL4, WindowStart::Event, 120.0, 9);
        let mut other_seed = ep(1.0, RL4, WindowStart::Event, 120.0, 10);
        let mut differs = false;
        for (i, e) in all.iter().enumerate() {
            // Launch traffic in the mixed model only.
            for a in 0..(i % 4) as u32 {
                mixed.can_launch(e.t, &key(&p, a), a);
                mixed.can_launch(e.t, &key(&q, a + 7), 3);
            }
            let m = mixed.on_event(e);
            if e.pool == p {
                assert_eq!(alone.on_event(e), m, "{:?}", e.id);
                differs |= other_seed.on_event(e) != m;
            }
        }
        assert!(differs, "the rep seed must matter");
        assert_eq!(alone.coverage(&p, 1e9), mixed.coverage(&p, 1e9));
    }

    // ---- R1 review fixes --------------------------------------------------------------------

    /// M1: σ = 0 at u = 0 is exp(μ), not NaN; empty empirical sets do not underflow (m4).
    #[test]
    fn degenerate_lognormal_and_empty_empirical() {
        let d = DurationDist::Lognormal {
            mu: 6.0,
            sigma: 0.0,
        };
        for u in [0.0, 0.3, 0.999_999] {
            assert_eq!(d.quantile(u), 6.0f64.exp());
        }
        assert_eq!(
            DurationDist::Empirical { samples_s: vec![] }.quantile(0.5),
            0.0
        );
        // Through the model: every opener gets a finite window of exp(μ).
        let mut params = ep_params(1.0, Trigger::EveryEvent);
        params.sets.insert("ln".into(), d);
        params.default_set = Some("ln".into());
        let mut w = Windowed::new(ep_spec(params, WindowStart::Event, 0.0), 1, ALL).unwrap();
        let p: PoolKey = "a|z|spot".parse().unwrap();
        match w.on_event(&ev(&p, 1, 0.0, None, Severity::Count(1))) {
            WindowOutcome::Opened { end, .. } => assert_eq!(end, 6.0f64.exp()),
            o => panic!("{o:?}"),
        }
        let c = w.coverage(&p, 1e9).unwrap();
        assert_eq!(c.coverage_s_run, 6.0f64.exp());
    }

    /// M1: non-finite intervals and a NaN `sim_end` cannot poison the accumulator.
    #[test]
    fn coverage_acc_ignores_non_finite() {
        let mut acc = CoverageAcc::new((0.0, 1000.0));
        acc.add(10.0, f64::NAN);
        acc.add(10.0, f64::INFINITY);
        acc.add(f64::NAN, 20.0);
        acc.add(20.0, 20.0);
        acc.add(20.0, 50.0);
        acc.add(60.0, f64::NAN);
        acc.add(70.0, 100.0);
        let t = acc.totals(1e9);
        assert_eq!(t.coverage_s_window, 60.0);
        assert_eq!(t.coverage_s_run, 60.0);
        assert_eq!(acc.totals(80.0).coverage_s_run, 40.0);
        assert_eq!(acc.totals(f64::NAN).coverage_s_run, 0.0);
        assert_eq!(acc.totals(f64::INFINITY).coverage_s_run, 60.0);
    }

    /// M2: with `window_start = "kill"`, lead > 0 and scale > 1, a closed segment can end after
    /// `sim_end`; the run scope must still be clipped exactly.
    #[test]
    fn coverage_run_scope_clips_closed_segments() {
        let p: PoolKey = "a|z|spot".parse().unwrap();
        let mut w = ep(2.0, Trigger::EveryEvent, WindowStart::Kill, 120.0, 1);
        // [920, 1020), end₁ 970.
        let o = w.on_event(&ev(&p, 1, 800.0, Some(50.0), Severity::Count(1)));
        assert!(matches!(o, WindowOutcome::Opened { start, end, end1, .. }
            if start == 920.0 && end == 1020.0 && end1 == 970.0));
        // t = 980 ≥ end₁ opens [1100, 1200), closing [920, 1020).
        let o = w.on_event(&ev(&p, 2, 980.0, Some(50.0), Severity::Count(1)));
        assert!(matches!(o, WindowOutcome::Opened { start, .. } if start == 1100.0));
        let c = w.coverage(&p, 1000.0).unwrap();
        assert_eq!(c.coverage_s_run, 80.0);
        assert_eq!(c.coverage_s_window, 200.0);
        assert_eq!(w.coverage(&p, 1150.0).unwrap().coverage_s_run, 150.0);
    }

    /// m2: the start-order check is against the previous interval's start.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "start order")]
    fn coverage_acc_debug_asserts_start_order() {
        let mut acc = CoverageAcc::new((0.0, 1000.0));
        acc.add(100.0, 200.0);
        acc.add(150.0, 250.0);
        acc.add(120.0, 180.0);
    }

    /// m1, m3: `validate_event` is on the trait; the episode form rejects bad explicit
    /// durations and NaN fractions, and `on_event` never opens a window from them.
    #[test]
    fn validate_event_and_bad_inputs() {
        let p: PoolKey = "a|z|spot".parse().unwrap();
        let mut w = ep(1.0, RL4, WindowStart::Event, 0.0, 1);
        for d in [f64::NAN, f64::INFINITY, -10.0] {
            let e = ev(&p, 1, 0.0, Some(d), Severity::Count(1));
            assert!(w.validate_event(&e).is_err(), "{d}");
            assert_eq!(w.on_event(&e), WindowOutcome::NotApplicable, "{d}");
            assert!(w.active_openers(&p).is_empty());
        }
        let nan = ev(&p, 2, 0.0, None, Severity::Fraction(f64::NAN));
        assert!(w.validate_event(&nan).is_err());
        assert_eq!(w.on_event(&nan), WindowOutcome::NotTriggered);
        assert_eq!(
            ep_params(1.0, RL4).p_trig(&Severity::Fraction(f64::NAN)),
            Some(0.0)
        );
        assert!(w
            .validate_event(&ev(&p, 3, 0.0, Some(0.0), Severity::Count(1)))
            .is_ok());
        // Trait default and the legacy form accept everything.
        let bad = ev(&p, 4, 0.0, Some(f64::NAN), Severity::CapTo(1));
        let a: &dyn Availability = &AlwaysAvailable;
        assert!(a.validate_event(&bad).is_ok());
        let legacy = Windowed::new(
            WindowedSpec {
                params: None,
                ..ep_spec(ep_params(1.0, RL4), WindowStart::Event, 0.0)
            },
            1,
            ALL,
        )
        .unwrap();
        assert!(legacy.validate_event(&bad).is_ok());
    }
}
