//! The `env.availability.v3` parameter file (availability.md §4.2) and its resolution, with the
//! run's overrides (§4.1), into [`WindowParams`] (R2; R1 review M4).
//!
//! Read by Rust (†): `schema` (must be `"env.availability.v3"`), `defaults` (`trigger`, `n_ref`,
//! `overlap`, `duration`; all four required), `sets.<name>.samples_s` / `censored_s` / `n`
//! (validation) / `lognormal.{mu, sigma}`, and `pool_map` (ordered rules
//! `{ match = "type|zone|market", set }` with `*` wildcards per field; first match wins). Every
//! other key is informational and ignored.
//!
//! Resolution ([`ParamsFileV3::resolve`]):
//! * Each key is the override if given, else the file's `defaults`.
//! * `trigger = "auto"` (override or file) resolves to `every_event` for trace replays and to
//!   `reference_loss` otherwise (§3.1).
//! * Pool map: with a `parameter_set` override, every universe spot pool uses that set;
//!   otherwise each universe pool gets the set of the first matching rule. A **spot** pool with no
//!   match is an error; an on-demand pool with no match stays unmapped (no events, §3.1).
//!   `default_set` stays `None`, so nothing falls back silently.
//! * Sets: the durations of every set the resolved map uses, empirical (sorted completed +
//!   censored samples) or lognormal per `duration`. Unused sets are validated (samples, `n`)
//!   but not carried.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::availability::{DurationDist, Overlap, Trigger, WindowParams};
use super::fit::{Shape, DAY_S};
use crate::error::CoreError;
use crate::types::{Market, PoolKey, SetId};

pub const AVAILABILITY_PARAMS_SCHEMA: &str = "env.availability.v3";

/// The Rust-read part of an `env.availability.v3` file.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct ParamsFileV3 {
    pub schema: String,
    pub defaults: ParamsDefaults,
    pub sets: BTreeMap<SetId, ParamSetV3>,
    pub pool_map: Vec<PoolMapRule>,
}

/// `defaults`: the model choices the fit was made for.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParamsDefaults {
    pub trigger: String,
    pub n_ref: u32,
    pub overlap: String,
    pub duration: String,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct ParamSetV3 {
    pub samples_s: Vec<f64>,
    #[serde(default)]
    pub censored_s: Vec<f64>,
    pub n: u64,
    #[serde(default)]
    pub n_censored: Option<u64>,
    #[serde(default)]
    pub lognormal: Option<LognormalV3>,
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct LognormalV3 {
    pub mu: f64,
    pub sigma: f64,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoolMapRule {
    #[serde(rename = "match")]
    pub pattern: String,
    pub set: SetId,
}

/// Trigger choice as written in a config or the file (`auto` resolved by [`ParamsFileV3::resolve`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TriggerChoice {
    ReferenceLoss,
    EveryEvent,
    Auto,
}

impl std::str::FromStr for TriggerChoice {
    type Err = CoreError;
    fn from_str(s: &str) -> Result<Self, CoreError> {
        match s {
            "reference_loss" => Ok(TriggerChoice::ReferenceLoss),
            "every_event" => Ok(TriggerChoice::EveryEvent),
            "auto" => Ok(TriggerChoice::Auto),
            o => Err(CoreError::invalid(
                "unavailable.trigger",
                format!("{o:?}: expected \"reference_loss\", \"every_event\" or \"auto\""),
            )),
        }
    }
}

/// Duration family (§3.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DurationChoice {
    Empirical,
    Lognormal,
}

impl std::str::FromStr for DurationChoice {
    type Err = CoreError;
    fn from_str(s: &str) -> Result<Self, CoreError> {
        match s {
            "empirical" => Ok(DurationChoice::Empirical),
            "lognormal" => Ok(DurationChoice::Lognormal),
            o => Err(CoreError::invalid(
                "unavailable.duration",
                format!("{o:?}: expected \"empirical\" or \"lognormal\""),
            )),
        }
    }
}

fn parse_overlap(s: &str) -> Result<Overlap, CoreError> {
    match s {
        "no_extend" => Ok(Overlap::NoExtend),
        o => Err(CoreError::invalid(
            "unavailable.overlap",
            format!("{o:?}: only \"no_extend\" is specified"),
        )),
    }
}

/// Run-config overrides of the file's defaults (run.v2 `[environment.unavailable]`, §4.1).
/// `None` keeps the file's value.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParamsOverrides {
    pub trigger: Option<String>,
    pub n_ref: Option<u32>,
    pub overlap: Option<String>,
    pub duration: Option<String>,
    pub parameter_set: Option<SetId>,
    pub shock_coupled: Option<bool>,
}

/// What [`ParamsFileV3::resolve`] chose, for the manifest.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ResolvedChoices {
    /// The trigger as configured (override, else file) before resolving `auto`.
    pub trigger_configured: TriggerChoice,
    /// Where it came from: `"override"` or `"file_defaults"`.
    pub trigger_source: &'static str,
    pub duration: DurationChoice,
    /// The `parameter_set` override, if any (then every spot pool uses it).
    pub parameter_set: Option<SetId>,
}

impl ParamsFileV3 {
    /// Parses and validates the file's bytes (the same buffer whose SHA-256 was checked).
    pub fn from_slice(bytes: &[u8]) -> Result<Self, CoreError> {
        let f: ParamsFileV3 = serde_json::from_slice(bytes)
            .map_err(|e| CoreError::invalid("availability params", e.to_string()))?;
        f.validate()?;
        Ok(f)
    }

    fn validate(&self) -> Result<(), CoreError> {
        if self.schema != AVAILABILITY_PARAMS_SCHEMA {
            return Err(CoreError::invalid(
                "availability params schema",
                format!("{:?}: expected {AVAILABILITY_PARAMS_SCHEMA:?}", self.schema),
            ));
        }
        // defaults: closed enums and n_ref >= 1 (R2 review major 2).
        self.defaults.trigger.parse::<TriggerChoice>()?;
        parse_overlap(&self.defaults.overlap)?;
        self.defaults.duration.parse::<DurationChoice>()?;
        if self.defaults.n_ref == 0 {
            return Err(CoreError::invalid("defaults.n_ref", "must be >= 1"));
        }
        if self.sets.is_empty() {
            return Err(CoreError::invalid("availability params sets", "empty"));
        }
        for (id, s) in &self.sets {
            let field = format!("sets.{id}");
            if s
                .samples_s
                .iter()
                .chain(&s.censored_s)
                .any(|x| !(x.is_finite() && *x >= 0.0))
            {
                return Err(CoreError::invalid(
                    format!("{field}.samples_s"),
                    "samples must be finite and >= 0",
                ));
            }
            if s.samples_s.is_empty() && s.censored_s.is_empty() {
                return Err(CoreError::invalid(format!("{field}.samples_s"), "empty"));
            }
            let n = (s.samples_s.len() + s.censored_s.len()) as u64;
            if s.n != n {
                return Err(CoreError::invalid(
                    format!("{field}.n"),
                    format!("{} != len(samples_s) + len(censored_s) = {n}", s.n),
                ));
            }
            if let Some(nc) = s.n_censored {
                if nc != s.censored_s.len() as u64 {
                    return Err(CoreError::invalid(
                        format!("{field}.n_censored"),
                        format!("{nc} != len(censored_s) = {}", s.censored_s.len()),
                    ));
                }
            }
        }
        for (i, r) in self.pool_map.iter().enumerate() {
            parse_pattern(&r.pattern)
                .map_err(|e| CoreError::invalid(format!("pool_map[{i}].match"), e))?;
            if !self.sets.contains_key(&r.set) {
                return Err(CoreError::invalid(
                    format!("pool_map[{i}].set"),
                    format!("{:?} is not a parameter set", r.set),
                ));
            }
        }
        Ok(())
    }

    /// The set of the first rule matching `pool`.
    pub fn match_pool(&self, pool: &PoolKey) -> Option<&SetId> {
        self.pool_map
            .iter()
            .find(|r| {
                parse_pattern(&r.pattern)
                    .map(|p| pattern_matches(&p, pool))
                    .unwrap_or(false)
            })
            .map(|r| &r.set)
    }

    /// Resolves the file plus `ov` into [`WindowParams`] at `scale` over `universe`.
    /// `trace_replay` selects what `auto` means (§3.1).
    pub fn resolve(
        &self,
        ov: &ParamsOverrides,
        scale: f64,
        universe: &[PoolKey],
        trace_replay: bool,
    ) -> Result<(WindowParams, ResolvedChoices), CoreError> {
        let (trig_s, trigger_source) = match &ov.trigger {
            Some(t) => (t.as_str(), "override"),
            None => (self.defaults.trigger.as_str(), "file_defaults"),
        };
        let trigger_configured: TriggerChoice = trig_s.parse()?;
        let n_ref = ov.n_ref.unwrap_or(self.defaults.n_ref);
        if n_ref == 0 {
            return Err(CoreError::invalid("unavailable.n_ref", "must be >= 1"));
        }
        let trigger = match trigger_configured {
            TriggerChoice::ReferenceLoss => Trigger::ReferenceLoss { n_ref },
            TriggerChoice::EveryEvent => Trigger::EveryEvent,
            TriggerChoice::Auto if trace_replay => Trigger::EveryEvent,
            TriggerChoice::Auto => Trigger::ReferenceLoss { n_ref },
        };
        let overlap = parse_overlap(ov.overlap.as_deref().unwrap_or(&self.defaults.overlap))?;
        let duration: DurationChoice = ov
            .duration
            .as_deref()
            .unwrap_or(&self.defaults.duration)
            .parse()?;
        let mut pool_map = BTreeMap::new();
        if let Some(ps) = &ov.parameter_set {
            if !self.sets.contains_key(ps) {
                return Err(CoreError::invalid(
                    "unavailable.parameter_set",
                    format!("{ps:?} is not a parameter set of the params file"),
                ));
            }
            for p in universe.iter().filter(|p| p.market == Market::Spot) {
                pool_map.insert(p.clone(), ps.clone());
            }
        } else {
            for p in universe {
                match (self.match_pool(p), p.market) {
                    (Some(s), _) => {
                        pool_map.insert(p.clone(), s.clone());
                    }
                    (None, Market::Spot) => {
                        return Err(CoreError::invalid(
                            "availability params pool_map",
                            format!("universe spot pool {p} matches no rule"),
                        ))
                    }
                    (None, Market::OnDemand) => {}
                }
            }
        }
        let mut sets = BTreeMap::new();
        for id in pool_map.values() {
            if sets.contains_key(id) {
                continue;
            }
            let s = &self.sets[id];
            let d = match duration {
                DurationChoice::Empirical => DurationDist::empirical(&s.samples_s, &s.censored_s),
                DurationChoice::Lognormal => {
                    let ln = s.lognormal.ok_or_else(|| {
                        CoreError::invalid(
                            format!("sets.{id}.lognormal"),
                            "missing (duration = \"lognormal\")",
                        )
                    })?;
                    DurationDist::Lognormal {
                        mu: ln.mu,
                        sigma: ln.sigma,
                    }
                }
            };
            sets.insert(id.clone(), d);
        }
        let mut params = WindowParams {
            trigger,
            overlap,
            scale,
            sets,
            default_set: None,
            pool_map,
            shock_coupled: ov.shock_coupled.unwrap_or(false),
        };
        // Scale, set contents (e.g. a non-finite lognormal) and references: the same checks
        // `Windowed::new` applies, so a resolved value is always a valid one.
        params.validate()?;
        Ok((
            params,
            ResolvedChoices {
                trigger_configured,
                trigger_source,
                duration,
                parameter_set: ov.parameter_set.clone(),
            },
        ))
    }
}

/// Stationary expected pool events and window triggers per day (manifest "resolved trigger
/// rate", §3.1) of a regime-compound pool whose events arrive at `lam_per_s` (calm, turbulent;
/// idiosyncratic plus ρ·market) with `fraction` severity f ~ Beta per regime:
/// triggers/day = 86400 · Σ_r π_r λ_r E_r[p_trig(f)], with E_r[1 − (1 − f)^n_ref] exact.
/// Returns `(events_per_day, triggers_per_day)`.
pub fn regime_trigger_rate_per_day(trigger: &Trigger, shape: &Shape, lam_per_s: [f64; 2]) -> (f64, f64) {
    let pi = shape.pi();
    let mut ev = 0.0;
    let mut tr = 0.0;
    for r in 0..2 {
        let p = match *trigger {
            Trigger::EveryEvent => 1.0,
            Trigger::ReferenceLoss { n_ref } => 1.0 - shape.severity(r).psi(n_ref),
        };
        ev += pi[r] * lam_per_s[r];
        tr += pi[r] * lam_per_s[r] * p;
    }
    (ev * DAY_S, tr * DAY_S)
}

/// `type|zone|market`, each `*` (any) or a literal; the market literal must be a [`Market`].
fn parse_pattern(s: &str) -> Result<[Option<String>; 3], String> {
    let parts: Vec<&str> = s.split('|').collect();
    let [ty, zone, market] = parts.as_slice() else {
        return Err(format!("{s:?}: expected type|zone|market (with * wildcards)"));
    };
    // A field is `*` (any) or a literal; partial wildcards such as `p5.*` are refused.
    let f = |x: &str| -> Result<Option<String>, String> {
        match x {
            "*" => Ok(None),
            "" => Err(format!("{s:?}: empty field")),
            x if x.contains('*') => {
                Err(format!("{s:?}: field {x:?}: only a whole-field \"*\" wildcard is allowed"))
            }
            x => Ok(Some(x.to_string())),
        }
    };
    let market = f(market)?;
    if let Some(m) = &market {
        m.parse::<Market>()
            .map_err(|_| format!("{s:?}: market {m:?} is not spot or on_demand"))?;
    }
    Ok([f(ty)?, f(zone)?, market])
}

fn pattern_matches(p: &[Option<String>; 3], pool: &PoolKey) -> bool {
    let ok = |want: &Option<String>, have: &str| want.as_deref().map_or(true, |w| w == have);
    ok(&p[0], &pool.instance_type) && ok(&p[1], &pool.zone) && ok(&p[2], pool.market.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The canonical params fixture (availability.md §4.0 / §4.2, verbatim).
    const FIXTURE: &[u8] =
        include_bytes!("../../../spotlab/tests/fixtures/availability/params_v3.json");

    fn pool(s: &str) -> PoolKey {
        s.parse().unwrap()
    }

    fn universe() -> Vec<PoolKey> {
        let mut u = vec![
            pool("p5.48xlarge|us-east-1a|spot"),
            pool("p5.48xlarge|us-east-1a|on_demand"),
            pool("p4d.24xlarge|us-east-1b|spot"),
        ];
        u.sort();
        u
    }

    #[test]
    fn parses_the_params_fixture() {
        let f = ParamsFileV3::from_slice(FIXTURE).unwrap();
        assert_eq!(f.schema, AVAILABILITY_PARAMS_SCHEMA);
        assert_eq!(
            f.defaults,
            ParamsDefaults {
                trigger: "reference_loss".into(),
                n_ref: 4,
                overlap: "no_extend".into(),
                duration: "empirical".into(),
            }
        );
        assert_eq!(f.sets.len(), 2);
        let pooled = &f.sets["pooled"];
        assert_eq!(pooled.samples_s, vec![300.0, 1800.0, 7200.0]);
        assert_eq!(pooled.censored_s, vec![3600.0]);
        assert_eq!(pooled.lognormal, Some(LognormalV3 { mu: 7.427, sigma: 1.326 }));
        assert_eq!(f.sets["skypilot:us-east-1f"].lognormal.unwrap().mu, 7.650);
        assert_eq!(f.pool_map.len(), 1);

        let (p, c) = f.resolve(&ParamsOverrides::default(), 1.0, &universe(), false).unwrap();
        assert_eq!(p.trigger, Trigger::ReferenceLoss { n_ref: 4 });
        assert_eq!(p.overlap, Overlap::NoExtend);
        assert_eq!(p.default_set, None);
        assert!(!p.shock_coupled);
        // "*|*|spot": both spot pools, not the on-demand one.
        assert_eq!(p.pool_map.len(), 2);
        assert!(p.pool_map.values().all(|s| s == "pooled"));
        assert_eq!(p.set_for(&pool("p5.48xlarge|us-east-1a|on_demand")), None);
        // Only used sets are carried; the sampler merges completed + censored, sorted.
        assert_eq!(p.sets.len(), 1);
        assert_eq!(
            p.sets["pooled"],
            DurationDist::Empirical { samples_s: vec![300.0, 1800.0, 3600.0, 7200.0] }
        );
        assert_eq!(c.trigger_configured, TriggerChoice::ReferenceLoss);
        assert_eq!(c.trigger_source, "file_defaults");
        assert_eq!(c.duration, DurationChoice::Empirical);
    }

    #[test]
    fn overrides_auto_and_parameter_set() {
        let f = ParamsFileV3::from_slice(FIXTURE).unwrap();
        let auto = ParamsOverrides { trigger: Some("auto".into()), ..Default::default() };
        let (p, c) = f.resolve(&auto, 2.0, &universe(), true).unwrap();
        assert_eq!(p.trigger, Trigger::EveryEvent);
        assert_eq!(p.scale, 2.0);
        assert_eq!((c.trigger_configured, c.trigger_source), (TriggerChoice::Auto, "override"));
        let (p, _) = f.resolve(&auto, 1.0, &universe(), false).unwrap();
        assert_eq!(p.trigger, Trigger::ReferenceLoss { n_ref: 4 });

        let ov = ParamsOverrides {
            n_ref: Some(8),
            duration: Some("lognormal".into()),
            parameter_set: Some("skypilot:us-east-1f".into()),
            shock_coupled: Some(true),
            ..Default::default()
        };
        let (p, c) = f.resolve(&ov, 1.0, &universe(), false).unwrap();
        assert_eq!(p.trigger, Trigger::ReferenceLoss { n_ref: 8 });
        assert!(p.shock_coupled);
        assert_eq!(p.pool_map.len(), 2);
        assert!(p.pool_map.values().all(|s| s == "skypilot:us-east-1f"));
        assert_eq!(p.sets["skypilot:us-east-1f"], DurationDist::Lognormal { mu: 7.650, sigma: 1.546 });
        assert_eq!(c.parameter_set.as_deref(), Some("skypilot:us-east-1f"));

        for bad in [
            ParamsOverrides { trigger: Some("sometimes".into()), ..Default::default() },
            ParamsOverrides { overlap: Some("extend".into()), ..Default::default() },
            ParamsOverrides { duration: Some("weibull".into()), ..Default::default() },
            ParamsOverrides { parameter_set: Some("nope".into()), ..Default::default() },
        ] {
            assert!(f.resolve(&bad, 1.0, &universe(), false).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn wildcard_pool_map_first_match_and_unmapped_spot_pool() {
        let mut f = ParamsFileV3::from_slice(FIXTURE).unwrap();
        f.pool_map = vec![
            PoolMapRule { pattern: "*|us-east-1a|spot".into(), set: "skypilot:us-east-1f".into() },
            PoolMapRule { pattern: "p5.48xlarge|*|*".into(), set: "pooled".into() },
        ];
        let u = [pool("p5.48xlarge|us-east-1a|on_demand"), pool("p5.48xlarge|us-east-1a|spot")];
        let (p, _) = f.resolve(&ParamsOverrides::default(), 1.0, &u, false).unwrap();
        assert_eq!(p.pool_map[&pool("p5.48xlarge|us-east-1a|spot")], "skypilot:us-east-1f");
        // The on-demand pool matches the second rule, so it is mapped too.
        assert_eq!(p.pool_map[&pool("p5.48xlarge|us-east-1a|on_demand")], "pooled");
        // p4d spot in us-east-1b matches nothing: a config error, never a silent default.
        let err = f
            .resolve(
                &ParamsOverrides::default(),
                1.0,
                &[pool("p4d.24xlarge|us-east-1b|spot")],
                false,
            )
            .unwrap_err()
            .to_string();
        assert!(err.contains("p4d.24xlarge|us-east-1b|spot"), "{err}");
    }

    #[test]
    fn regime_trigger_rate_matches_closed_form() {
        use crate::env::fit::{SeverityByRegime, SeverityDist};
        let shape = Shape {
            pi_t: 0.25,
            kappa: 4.0,
            tau_t_s: 3600.0,
            severity: SeverityByRegime {
                c: SeverityDist { mean: 0.1, conc: 2.0 },
                t: SeverityDist { mean: 0.5, conc: 4.0 },
            },
            unavailable: None,
        };
        let lam = [1.0 / DAY_S, 4.0 / DAY_S];
        let (ev, tr) = regime_trigger_rate_per_day(&Trigger::EveryEvent, &shape, lam);
        assert!((ev - (0.75 * 1.0 + 0.25 * 4.0)).abs() < 1e-12);
        assert_eq!(ev, tr);
        // n_ref = 1: E[1 − (1 − f)] = mean.
        let (_, tr1) = regime_trigger_rate_per_day(&Trigger::ReferenceLoss { n_ref: 1 }, &shape, lam);
        assert!((tr1 - (0.75 * 0.1 + 0.25 * 4.0 * 0.5)).abs() < 1e-12);
        // n_ref = 2: E[1 − (1 − f)²] = 2m − E[f²], E[f²] = m(a + 1)/(a + b + 1).
        let e2 = |m: f64, c: f64| 2.0 * m - m * (m * c + 1.0) / (c + 1.0);
        let (_, tr2) = regime_trigger_rate_per_day(&Trigger::ReferenceLoss { n_ref: 2 }, &shape, lam);
        assert!((tr2 - (0.75 * e2(0.1, 2.0) + 0.25 * 4.0 * e2(0.5, 4.0))).abs() < 1e-12);
    }

    #[test]
    fn file_validation() {
        let base: serde_json::Value = serde_json::from_slice(FIXTURE).unwrap();
        let bad = |f: &dyn Fn(&mut serde_json::Value)| {
            let mut v = base.clone();
            f(&mut v);
            ParamsFileV3::from_slice(&serde_json::to_vec(&v).unwrap()).is_err()
        };
        assert!(!bad(&|_| {}));
        assert!(bad(&|v| v["schema"] = "env.availability.v2".into()));
        assert!(bad(&|v| v["defaults"].as_object_mut().unwrap().remove("n_ref").map(|_| ()).unwrap()));
        assert!(bad(&|v| v["defaults"]["extra"] = 1.into()));
        assert!(bad(&|v| v["sets"]["pooled"]["n"] = 5.into()));
        assert!(bad(&|v| v["sets"]["pooled"]["n_censored"] = 2.into()));
        assert!(bad(&|v| v["sets"]["pooled"]["samples_s"][0] = (-1.0).into()));
        assert!(bad(&|v| v["pool_map"][0]["set"] = "nope".into()));
        assert!(bad(&|v| v["pool_map"][0]["match"] = "*|spot".into()));
        assert!(bad(&|v| v["pool_map"][0]["match"] = "*|*|preemptible".into()));
        assert!(bad(&|v| v["sets"] = serde_json::json!({})));
        // R2 review major 2: defaults are validated.
        assert!(bad(&|v| v["defaults"]["trigger"] = "sometimes".into()));
        assert!(bad(&|v| v["defaults"]["n_ref"] = 0.into()));
        assert!(bad(&|v| v["defaults"]["overlap"] = "extend".into()));
        assert!(bad(&|v| v["defaults"]["duration"] = "weibull".into()));
        assert!(!bad(&|v| v["defaults"]["trigger"] = "auto".into()));
        // R2 review minor 1: partial wildcards.
        assert!(bad(&|v| v["pool_map"][0]["match"] = "p5.*|*|spot".into()));
        assert!(bad(&|v| v["pool_map"][0]["match"] = "*|us-*|spot".into()));
        assert!(bad(&|v| v["pool_map"][0]["match"] = "*|*|*spot".into()));
    }

    /// R2 review major 2: `resolve` checks an `n_ref` override and validates what it returns.
    #[test]
    fn resolve_validates_n_ref_and_params() {
        let f = ParamsFileV3::from_slice(FIXTURE).unwrap();
        let u = [pool("p5.48xlarge|us-east-1a|spot")];
        let n0 = ParamsOverrides { n_ref: Some(0), ..Default::default() };
        assert!(f.resolve(&n0, 1.0, &u, false).is_err());
        // Even with every_event (n_ref unused), a zero n_ref is refused.
        let n0e = ParamsOverrides { trigger: Some("every_event".into()), ..n0 };
        assert!(f.resolve(&n0e, 1.0, &u, false).is_err());
        // WindowParams::validate runs: bad scale, non-finite lognormal.
        for s in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert!(f.resolve(&ParamsOverrides::default(), s, &u, false).is_err(), "{s}");
        }
        let mut g = f.clone();
        g.sets.get_mut("pooled").unwrap().lognormal = Some(LognormalV3 { mu: f64::NAN, sigma: 1.0 });
        let ln = ParamsOverrides { duration: Some("lognormal".into()), ..Default::default() };
        assert!(g.resolve(&ln, 1.0, &u, false).is_err());
        let mut g = f.clone();
        g.sets.get_mut("pooled").unwrap().lognormal = Some(LognormalV3 { mu: 7.0, sigma: -1.0 });
        assert!(g.resolve(&ln, 1.0, &u, false).is_err());
        assert!(f.resolve(&ln, 1.0, &u, false).is_ok());
    }
}
