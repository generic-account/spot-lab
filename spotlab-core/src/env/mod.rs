//! Environment implementations (arch §5.2, §6.4, §12.3; schemas §2, §7).
//!
//! * Eviction processes ([`crate::traits::EnvironmentProcess`]): [`TraceReplay`],
//!   [`RegimeCompound`] (default model with common shock), [`EventConditioned`].
//! * Victim mappings: [`FractionVictim`], [`CountVictim`].
//! * Availability: [`AlwaysAvailable`], [`Windowed`].
//! * [`reference_stats`]: environment-only slot simulation (r_k, age at kill, realized hazard).
//! * [`stats`]: reference-fleet statistics mirroring `tools/env/stats.py`.
//!
//! All randomness is keyed (schemas §0.5): every process is a pure function of (spec, rep_seed).

pub mod availability;
pub mod avail_params;
pub mod conditioned;
pub mod fit;
pub mod reference;
pub mod regime;
pub mod rng;
pub mod stats;
pub mod trace;
pub mod victim;

pub use availability::{
    norm_ppf, AlwaysAvailable, DurationDist, LaunchParams, OnDemandGuaranteed, Opener, Overlap,
    Trigger, UnavailFallback, WindowParams, WindowStart, Windowed, WindowedSpec,
};
pub use avail_params::{
    regime_trigger_rate_per_day, DurationChoice, ParamsFileV3, ParamsOverrides, ResolvedChoices,
    TriggerChoice,
    AVAILABILITY_PARAMS_SCHEMA,
};
pub use conditioned::{ec_age, ec_event_id, ec_pick_composition, ec_t0, EventConditioned};
pub use fit::{
    FitFile, FitV2, SeverityByRegime, SeverityDist, Shape, ShapeOverrides, WipeByRegime, DAY_S,
    FIT_SCHEMA, FIT_SCHEMA_V3, MODEL_REGIME_COMPOUND_K2, MODEL_REGIME_COMPOUND_K2_WIPE,
    SEV_MEAN_FLOOR,
};
pub use reference::reference_stats;
pub use regime::{RegimeChainMode, RegimeCompound, RegimeCompoundSpec, Rho};
pub use rng::KeyedStream;
pub use stats::FleetStats;
pub use trace::{PoolEventsMeta, TraceFile, TraceReplay};
pub use victim::{CountVictim, FractionVictim};
