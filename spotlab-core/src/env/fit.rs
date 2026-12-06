//! `env.fit.v2` (schemas §2.2) and the shape of the default model `regime_compound_k2`
//! (arch §12.3; Python reference `tools/env/model.py`).

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::CoreError;

/// Seconds per day (hazards are per instance-day, §0.1).
pub const DAY_S: f64 = 86_400.0;

/// Lower bound on a regime's mean severity (`SEV_MEAN_MIN` of `tools/env/fit_regime.py`).
/// Below ~1/N events act as independent per-instance losses; the bound keeps λ = h / m finite.
pub const SEV_MEAN_FLOOR: f64 = 0.01;

/// Severity f ~ Beta(mean · conc, (1 − mean) · conc).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SeverityDist {
    pub mean: f64,
    pub conc: f64,
}

impl SeverityDist {
    pub fn a(&self) -> f64 {
        self.mean * self.conc
    }

    pub fn b(&self) -> f64 {
        (1.0 - self.mean) * self.conc
    }

    /// E[(1 − f)^k].
    pub fn psi(&self, k: u32) -> f64 {
        let (a, b) = (self.a(), self.b());
        (0..k).fold(1.0, |p, i| p * (b + f64::from(i)) / (a + b + f64::from(i)))
    }

    fn validate(&self, field: &str) -> Result<(), CoreError> {
        if !(self.mean >= SEV_MEAN_FLOOR && self.mean <= 1.0) {
            return Err(CoreError::invalid(
                format!("{field}.mean"),
                format!("{} outside [{SEV_MEAN_FLOOR}, 1]", self.mean),
            ));
        }
        if !(self.conc > 0.0 && self.conc.is_finite()) {
            return Err(CoreError::invalid(
                format!("{field}.conc"),
                format!("{} must be finite and > 0", self.conc),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SeverityByRegime {
    #[serde(rename = "C")]
    pub c: SeverityDist,
    #[serde(rename = "T")]
    pub t: SeverityDist,
}

/// Pool-wipe mixture weight per regime (`env.fit.v3` and `[environment] shape.sev_wipe`,
/// multizone.md §3.3): `f ~ w_r * delta_1 + (1 - w_r) * Beta(m_r, c_r)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WipeByRegime {
    #[serde(rename = "C")]
    pub c: f64,
    #[serde(rename = "T")]
    pub t: f64,
}

impl WipeByRegime {
    pub fn is_zero(&self) -> bool {
        self.c == 0.0 && self.t == 0.0
    }

    pub fn validate(&self, field: &str) -> Result<(), CoreError> {
        for (name, v) in [("C", self.c), ("T", self.t)] {
            if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
                return Err(CoreError::invalid(
                    format!("{field}.{name}"),
                    format!("{v} must be finite and in [0, 1]"),
                ));
            }
        }
        Ok(())
    }
}

/// Unavailability part of the fitted params.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UnavailableParams {
    /// `"none"` or `"empirical"`.
    pub dist: String,
    #[serde(default)]
    pub samples_s: Vec<f64>,
}

/// Shape parameters of `regime_compound_k2` (`params` of an `env.fit.v2` file).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Shape {
    #[serde(rename = "pi_T")]
    pub pi_t: f64,
    pub kappa: f64,
    #[serde(rename = "tau_T_s")]
    pub tau_t_s: f64,
    pub severity: SeverityByRegime,
    #[serde(default)]
    pub unavailable: Option<UnavailableParams>,
}

/// Experiment overrides of fitted shape parameters (swept axes). `None` keeps the fit value.
/// Unknown keys are rejected (a misspelt axis must not silently keep the fit value).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShapeOverrides {
    pub pi_t: Option<f64>,
    pub kappa: Option<f64>,
    pub tau_t_s: Option<f64>,
    pub sev_c: Option<SeverityDist>,
    pub sev_t: Option<SeverityDist>,
    /// Sets both regimes' severity mean (concentrations kept).
    pub sev_mean: Option<f64>,
    /// Overrides per-regime pool-wipe weights (`{ C, T }`, multizone.md §3.3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sev_wipe: Option<WipeByRegime>,
}

impl Shape {
    pub fn severity(&self, regime: usize) -> &SeverityDist {
        if regime == 0 {
            &self.severity.c
        } else {
            &self.severity.t
        }
    }

    pub fn pi(&self) -> [f64; 2] {
        [1.0 - self.pi_t, self.pi_t]
    }

    /// (q_CT, q_TC) regime switching rates per second (`Model.switch_rates_per_s`).
    pub fn switch_rates_per_s(&self) -> [f64; 2] {
        let [pc, pt] = self.pi();
        let q_tc = 1.0 / self.tau_t_s;
        let q_ct = if pc > 0.0 {
            q_tc * pt / pc
        } else {
            f64::INFINITY
        };
        [q_ct, q_tc]
    }

    /// (λ_C, λ_T) in pool events per second, matched so that Σ π_r λ_r m_r = h (per day).
    pub fn lambdas_per_s(&self, h_per_day: f64) -> [f64; 2] {
        let [pc, pt] = self.pi();
        let denom = pc * self.severity.c.mean + pt * self.kappa * self.severity.t.mean;
        let lam_c_day = if h_per_day == 0.0 {
            0.0
        } else {
            h_per_day / denom
        };
        [lam_c_day / DAY_S, self.kappa * lam_c_day / DAY_S]
    }

    /// Fully-exposed per-instance hazard per day of a process with rates `lam` (per s).
    pub fn hazard_per_day(&self, lam: [f64; 2]) -> f64 {
        let pi = self.pi();
        (0..2)
            .map(|r| pi[r] * lam[r] * self.severity(r).mean)
            .sum::<f64>()
            * DAY_S
    }

    pub fn apply(&mut self, o: &ShapeOverrides) {
        if let Some(v) = o.pi_t {
            self.pi_t = v;
        }
        if let Some(v) = o.kappa {
            self.kappa = v;
        }
        if let Some(v) = o.tau_t_s {
            self.tau_t_s = v;
        }
        if let Some(m) = o.sev_mean {
            self.severity.c.mean = m;
            self.severity.t.mean = m;
        }
        if let Some(s) = o.sev_c {
            self.severity.c = s;
        }
        if let Some(s) = o.sev_t {
            self.severity.t = s;
        }
    }

    pub fn validate(&self) -> Result<(), CoreError> {
        if !(0.0..=1.0).contains(&self.pi_t) {
            return Err(CoreError::invalid(
                "pi_T",
                format!("{} outside [0, 1]", self.pi_t),
            ));
        }
        if !(self.kappa > 0.0 && self.kappa.is_finite()) {
            return Err(CoreError::invalid(
                "kappa",
                format!("{} must be > 0", self.kappa),
            ));
        }
        if !(self.tau_t_s > 0.0 && self.tau_t_s.is_finite()) {
            return Err(CoreError::invalid(
                "tau_T_s",
                format!("{} must be > 0", self.tau_t_s),
            ));
        }
        self.severity.c.validate("severity.C")?;
        self.severity.t.validate("severity.T")
    }
}

/// An `env.fit.v2` file (schemas §2.2). Unknown fields are ignored.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FitV2 {
    pub schema: String,
    pub model: String,
    #[serde(default)]
    pub fitted_on: Vec<String>,
    pub params: Shape,
    #[serde(default)]
    pub m0_mode: Option<String>,
    pub h_estimate_per_instance_day: f64,
    #[serde(default)]
    pub h_by_source: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub notes: Option<String>,
}

pub const FIT_SCHEMA: &str = "env.fit.v2";
pub const FIT_SCHEMA_V3: &str = "env.fit.v3";
pub const MODEL_REGIME_COMPOUND_K2: &str = "regime_compound_k2";
pub const MODEL_REGIME_COMPOUND_K2_WIPE: &str = "regime_compound_k2_wipe";

/// Parsed `env.fit.v2` or `env.fit.v3` file enforcing the multizone.md §3.3 reader contract:
/// - `env.fit.v2` + `regime_compound_k2` -> accepted with `sev_wipe = { C: 0, T: 0 }`;
/// - `env.fit.v3` + `regime_compound_k2_wipe` -> accepted with required `params.sev_wipe` in `[0, 1]`;
/// - every other (schema, model) combination -> refused.
#[derive(Clone, Debug, PartialEq)]
pub struct FitFile {
    pub fit: FitV2,
    pub sev_wipe: WipeByRegime,
}

impl FitFile {
    pub fn is_v3(&self) -> bool {
        self.fit.schema == FIT_SCHEMA_V3
    }

    pub fn from_json_str(s: &str) -> Result<Self, CoreError> {
        let v: serde_json::Value = serde_json::from_str(s)
            .map_err(|e| CoreError::parse("env.fit JSON", "", e.to_string()))?;
        let schema = v
            .get("schema")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_owned();
        match schema.as_str() {
            FIT_SCHEMA => {
                let fit = FitV2::from_json_str(s)?;
                Ok(FitFile {
                    fit,
                    sev_wipe: WipeByRegime::default(),
                })
            }
            FIT_SCHEMA_V3 => {
                let sev_wipe_val = v
                    .get("params")
                    .and_then(|p| p.get("sev_wipe"))
                    .ok_or_else(|| {
                        CoreError::invalid("params.sev_wipe", "required in env.fit.v3")
                    })?
                    .clone();
                let sev_wipe: WipeByRegime = serde_json::from_value(sev_wipe_val)
                    .map_err(|e| CoreError::parse("params.sev_wipe", "", e.to_string()))?;
                sev_wipe.validate("params.sev_wipe")?;
                let fit: FitV2 = serde_json::from_value(v)
                    .map_err(|e| CoreError::parse("env.fit.v3 JSON", "", e.to_string()))?;
                if fit.model != MODEL_REGIME_COMPOUND_K2_WIPE {
                    return Err(CoreError::UnknownImpl {
                        component: "env.fit.model",
                        name: fit.model,
                    });
                }
                fit.params.validate()?;
                Ok(FitFile { fit, sev_wipe })
            }
            _ => Err(CoreError::Schema {
                expected: "env.fit.v2 or env.fit.v3",
                found: schema,
            }),
        }
    }

    pub fn load(path: &Path) -> Result<Self, CoreError> {
        let s = std::fs::read_to_string(path).map_err(|source| CoreError::Io {
            path: path.to_owned(),
            source,
        })?;
        Self::from_json_str(&s)
    }
}

impl FitV2 {
    pub fn from_json_str(s: &str) -> Result<Self, CoreError> {
        let v: serde_json::Value = serde_json::from_str(s)
            .map_err(|e| CoreError::parse("env.fit.v2 JSON", "", e.to_string()))?;
        let schema = v
            .get("schema")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_owned();
        if schema != FIT_SCHEMA {
            return Err(CoreError::Schema {
                expected: FIT_SCHEMA,
                found: schema,
            });
        }
        let fit: FitV2 = serde_json::from_value(v)
            .map_err(|e| CoreError::parse("env.fit.v2 JSON", "", e.to_string()))?;
        if fit.model != MODEL_REGIME_COMPOUND_K2 {
            return Err(CoreError::UnknownImpl {
                component: "env.fit.model",
                name: fit.model,
            });
        }
        fit.params.validate()?;
        Ok(fit)
    }

    pub fn load(path: &Path) -> Result<Self, CoreError> {
        let s = std::fs::read_to_string(path).map_err(|source| CoreError::Io {
            path: path.to_owned(),
            source,
        })?;
        Self::from_json_str(&s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_overrides_reject_unknown_fields() {
        let ok: ShapeOverrides =
            toml::from_str("pi_t = 0.2\nsev_c = { mean = 0.3, conc = 4.0 }").unwrap();
        assert_eq!(ok.pi_t, Some(0.2));
        assert_eq!(ok.sev_c.map(|s| s.mean), Some(0.3));
        // A misspelt axis is an error, not a silent no-op.
        let err = toml::from_str::<ShapeOverrides>("pi_T = 0.2").unwrap_err();
        assert!(err.to_string().contains("unknown field"), "{err}");
        assert!(serde_json::from_str::<ShapeOverrides>(r#"{"tau_t": 10}"#).is_err());

        let wipe: ShapeOverrides =
            toml::from_str("sev_wipe = { C = 0.0, T = 0.2 }").unwrap();
        assert_eq!(wipe.sev_wipe, Some(WipeByRegime { c: 0.0, t: 0.2 }));
    }

    #[test]
    fn fit_file_reader_contract_matrix() {
        let base_params = r#""pi_T":0.1,"kappa":8.0,"tau_T_s":21600.0,"severity":{"C":{"mean":0.3,"conc":4.0},"T":{"mean":0.5,"conc":2.0}}"#;
        let v2_ok = format!(
            r#"{{"schema":"env.fit.v2","model":"regime_compound_k2","params":{{{base_params}}},"h_estimate_per_instance_day":10.0}}"#
        );
        let v3_ok = format!(
            r#"{{"schema":"env.fit.v3","model":"regime_compound_k2_wipe","params":{{{base_params},"sev_wipe":{{"C":0.0,"T":0.2}}}},"h_estimate_per_instance_day":10.0}}"#
        );
        let v2_bad_model = v2_ok.replace("regime_compound_k2", "regime_compound_k2_wipe");
        let v3_bad_model = v3_ok.replace("regime_compound_k2_wipe", "regime_compound_k2");
        let v3_no_wipe = format!(
            r#"{{"schema":"env.fit.v3","model":"regime_compound_k2_wipe","params":{{{base_params}}},"h_estimate_per_instance_day":10.0}}"#
        );
        let v3_oob_wipe = v3_ok.replace(r#""T":0.2"#, r#""T":1.5"#);

        // Old loader accepts v2 only; rejects v3.
        assert!(FitV2::from_json_str(&v2_ok).is_ok());
        assert!(FitV2::from_json_str(&v3_ok).is_err());

        // New loader accepts v2 (w = 0) and v3 (with sev_wipe in [0, 1]); refuses all mismatches.
        let f2 = FitFile::from_json_str(&v2_ok).unwrap();
        assert!(!f2.is_v3());
        assert!(f2.sev_wipe.is_zero());

        let f3 = FitFile::from_json_str(&v3_ok).unwrap();
        assert!(f3.is_v3());
        assert_eq!(f3.sev_wipe, WipeByRegime { c: 0.0, t: 0.2 });

        assert!(FitFile::from_json_str(&v2_bad_model).is_err());
        assert!(FitFile::from_json_str(&v3_bad_model).is_err());
        assert!(FitFile::from_json_str(&v3_no_wipe).is_err());
        assert!(FitFile::from_json_str(&v3_oob_wipe).is_err());
    }
}
