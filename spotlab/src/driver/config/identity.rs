//! Run input verification and versioned identity.

use super::multizone::{
    is_rho_frac_table, AssignPolicy, CalibProtocol, LaunchPolicy, MigrationScope, RegionCoupling,
    RhoSpec, WeightStoreMode,
};
use super::*;
use crate::driver::build::{
    canonical_json, legacy_ids, plan_roles, provider_of, resolve_placement, RolePlan,
};
use serde::Serialize;
use serde_json::{json, Value as Json};
use spotlab_core::env::{FitFile, RegimeChainMode};
use spotlab_core::input_id::{content_id, InputKind};
use spotlab_core::{key_hash, KeyPart, Market, PoolKey, ProviderModel};
use std::collections::BTreeSet;
use toml::Value;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputRef {
    pub path: PathBuf,
    pub sha256: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MarketEntry {
    pub slot: String,
    pub market: String,
    pub reservation: Option<String>,
    pub count: u32,
}

/// Parsed and fully resolved run.v3 identity data.
#[derive(Debug, Serialize)]
pub struct Resolved {
    pub run_id: String,
    pub env_id: String,
    pub candidate_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calib_key: Option<String>,
    pub inputs: BTreeMap<String, Json>,
    pub r: Json,
}

pub enum RunIdentity {
    V2(Value),
    V3(Resolved),
}

pub(in crate::driver) struct RunSetup {
    pub provider: ProviderModel,
    pub nominal_lead: f64,
    pub plans: Vec<RolePlan>,
    pub pools: Vec<PoolKey>,
}

/// Validated execution config, selected role inputs, and the setup used for v3 identity.
pub struct ResolvedRun<'a> {
    pub(in crate::driver) cfg: RunConfig,
    pub(in crate::driver) base: &'a Path,
    pub(in crate::driver) engines: BTreeMap<Role, RoleEngine>,
    pub(in crate::driver) identity: RunIdentity,
    pub(in crate::driver) setup: Option<RunSetup>,
}

impl<'a> ResolvedRun<'a> {
    pub fn parse(text: &str, path: &Path, base: &'a Path) -> Result<Self, String> {
        let (cfg, raw, engines) =
            RunConfig::parse(text).map_err(|e| format!("{}: {e}", path.display()))?;
        let (identity, setup) = match raw {
            Some(raw) => (RunIdentity::V2(without_zero_detect(raw)), None),
            None => {
                let (ids, setup) = cfg.resolve_v3(base, &engines, &mut ContentCache::default())?;
                (RunIdentity::V3(ids), Some(setup))
            }
        };
        Ok(Self { cfg, base, engines, identity, setup })
    }
}

/// arch §8.9: `[policy] detect_s = 0` is the default, so run.v2 ids hash the raw TOML without
/// it (and without a `[policy]` table it leaves empty): an explicit zero leaves every id unchanged.
/// The same pass puts the scheduler's async knobs in normal form (below).
pub(in crate::driver) fn without_zero_detect(mut raw: Value) -> Value {
    let zero = raw
        .get("policy")
        .and_then(|p| p.get("detect_s"))
        .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
        == Some(0.0);
    if zero {
        if let Some(Value::Table(p)) = raw.get_mut("policy") {
            p.remove("detect_s");
            if p.is_empty() {
                if let Value::Table(t) = &mut raw {
                    t.remove("policy");
                }
            }
        }
    }
    // ttft-async-scheduling.md §6: the scheduler's async knobs in normal form, as
    // `SchedulerConfig::normalize_async` (v3 identity hashes the parsed struct): an explicit
    // `async_scheduling = false` is the default (unset), and `async_scheduling = true` carries
    // its resolved stop rule, so equal behaviour has one v2 id.
    // As for `[policy]`, a scheduler table left empty by removing an explicit `false` goes too
    // (an empty table and an absent one configure the same engine); tables that were already
    // empty are left as written.
    fn normal(s: &mut toml::map::Map<String, Value>) -> bool {
        match s.get("async_scheduling") {
            Some(Value::Boolean(false)) => {
                s.remove("async_scheduling");
                return s.is_empty();
            }
            Some(Value::Boolean(true)) if !s.contains_key("async_stop") => {
                s.insert("async_stop".into(), Value::String("eos".into()));
            }
            _ => {}
        }
        false
    }
    if let Some(Value::Table(engine)) = raw.get_mut("engine") {
        if let Some(Value::Table(s)) = engine.get_mut("scheduler") {
            if normal(s) {
                engine.remove("scheduler");
            }
        }
        for role in ["prefill", "decode"] {
            if let Some(Value::Table(r)) = engine.get_mut(role) {
                if let Some(Value::Table(s)) = r.get_mut("scheduler") {
                    if normal(s) {
                        r.remove("scheduler");
                    }
                }
            }
        }
    }
    raw
}

/// One invocation's verified content hashes, shared by batch entries and roles.
#[derive(Default)]
pub struct ContentCache(BTreeMap<(PathBuf, InputKind), String>);

fn at_mut<'a>(mut node: &'a mut Value, field: &str) -> Option<&'a mut Value> {
    for part in field.split('.') {
        node = if let Ok(index) = part.parse::<usize>() {
            node.as_array_mut()?.get_mut(index)?
        } else {
            node.as_table_mut()?.get_mut(part)?
        };
    }
    Some(node)
}

fn input_fields(raw: &Value) -> Vec<(String, InputKind)> {
    use InputKind::{Dir, File, FileSidecar};
    let mut fields = vec![];
    for (field, kind) in [
        ("provider", File),
        ("pricing.rows", File),
        ("pricing.meta", File),
        ("pricing.coverage", File),
        ("engine.model", File),
        ("workload.file", FileSidecar),
        ("environment.process.file", FileSidecar),
        ("environment.process.fit", File),
        ("environment.process.age_file", File),
        ("environment.unavailable.params", File),
        ("environment.regional_outage.params", File),
        ("environment.regional_outage.calib", File),
    ] {
        fields.push((field.into(), kind));
    }
    for prefix in ["engine", "engine.prefill", "engine.decode"] {
        for (key, kind) in [
            ("hardware", File),
            ("hardware_file", File),
            ("spec", File),
            ("systems", Dir),
        ] {
            fields.push((format!("{prefix}.{key}"), kind));
        }
    }
    let files = raw
        .get("environment")
        .and_then(|e| e.get("process"))
        .and_then(|p| p.get("files"))
        .and_then(Value::as_array);
    for index in 0..files.map_or(0, Vec::len) {
        fields.push((
            format!("environment.process.files.{index}.file"),
            FileSidecar,
        ));
    }
    fields
}

pub(super) fn parse_v3(mut raw: Value) -> Result<RunConfig, String> {
    // Reject NaN before any typed validation or serialization can lose the field name.
    canonical(&raw, "")?;
    let mut input_refs = BTreeMap::new();
    for (field, _) in input_fields(&raw) {
        let Some(value) = at_mut(&mut raw, &field) else {
            continue;
        };
        if field.ends_with(".hardware") {
            if value.as_str().is_some_and(|s| !s.ends_with(".toml")) {
                continue;
            }
            return Err(format!(
                "{field} must be auto or a catalog name; use hardware_file for TOML"
            ));
        }
        if field == "environment.regional_outage.calib" && value.as_str() == Some("none") {
            continue;
        }
        let input: InputRef = value
            .clone()
            .try_into()
            .map_err(|e| format!("{field}: {e}"))?;
        if input.sha256.len() != 64
            || !input
                .sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(format!("{field}.sha256 must be 64 lowercase hex digits"));
        }
        *value = Value::String(
            input
                .path
                .to_str()
                .ok_or_else(|| format!("{field}: invalid UTF-8 path"))?
                .into(),
        );
        input_refs.insert(field, input);
    }
    for prefix in ["engine", "engine.prefill", "engine.decode"] {
        let Some(engine) = at_mut(&mut raw, prefix).and_then(Value::as_table_mut) else {
            continue;
        };
        if let Some(file) = engine.remove("hardware_file") {
            if engine.insert("hardware".into(), file).is_some() {
                return Err(format!(
                    "{prefix}: hardware and hardware_file are mutually exclusive"
                ));
            }
        }
    }
    if let Some(unavailable) =
        at_mut(&mut raw, "environment.unavailable").and_then(Value::as_table_mut)
    {
        if unavailable.contains_key("params_sha256") {
            return Err("environment.unavailable.params_sha256 belongs to run.v2".into());
        }
        if let Some(input) = input_refs.get("environment.unavailable.params") {
            unavailable.insert("params_sha256".into(), Value::String(input.sha256.clone()));
        }
    }
    if let Some(composition) =
        at_mut(&mut raw, "workload.composition").and_then(Value::as_table_mut)
    {
        for key in composition.keys() {
            if ![
                "op",
                "copies",
                "random_offset",
                "ns_mode",
                "rate",
                "horizon_s",
            ]
            .contains(&key.as_str())
            {
                return Err(format!("workload.composition: unknown field {key}"));
            }
        }
    }
    for field in ["timeouts.t_abandon_s", "timeouts.t_gap_s"] {
        normalize_inf(at_mut(&mut raw, field));
    }
    if let Some(slos) = at_mut(&mut raw, "slo").and_then(Value::as_array_mut) {
        for slo in slos {
            for field in ["tpot_max_s", "max_gap_g_s"] {
                normalize_inf(at_mut(slo, field));
            }
        }
    }
    let mut mixes = BTreeMap::new();
    for role in ["aggregated", "prefill", "decode"] {
        let Some(candidate) =
            at_mut(&mut raw, &format!("candidate.{role}")).and_then(Value::as_table_mut)
        else {
            continue;
        };
        if let Some(mix) = candidate.remove("market_mix") {
            if ["spot_fraction", "standby", "standby_market"]
                .iter()
                .any(|key| candidate.contains_key(*key))
            {
                return Err(format!("candidate.{role}: market_mix conflicts with spot_fraction, standby or standby_market"));
            }
            mixes.insert(
                role,
                mix.try_into()
                    .map_err(|e| format!("candidate.{role}.market_mix: {e}"))?,
            );
            candidate.insert("spot_fraction".into(), Value::Float(0.0));
        }
    }
    if let Some(value) = at_mut(&mut raw, "t0_utc") {
        let text = match value {
            Value::Datetime(stamp) => stamp.to_string(),
            Value::String(text) => text.clone(),
            _ => return Err("t0_utc must be an RFC 3339 timestamp".into()),
        };
        let stamp = spotlab_core::provider::price_timestamp(&text)?;
        *value = Value::String(stamp.to_string());
    }
    let mut cfg: RunConfig = raw.try_into().map_err(|e| format!("{e}"))?;
    for (name, mix) in mixes {
        let role = match name {
            "aggregated" => &mut cfg.candidate.aggregated,
            "prefill" => &mut cfg.candidate.prefill,
            _ => &mut cfg.candidate.decode,
        };
        if let Some(role) = role {
            role.market_mix = Some(mix);
        }
    }
    if cfg.workload.composition.op.is_empty() {
        cfg.workload.composition.op = d_replay();
    }
    if cfg.environment.process.name.is_empty() {
        cfg.environment.process.name = d_none();
    }
    let hardware_ref = |field: &'static str| input_refs.contains_key(field).then_some(field);
    cfg.engine.hardware_ref = hardware_ref("engine.hardware_file");
    if let Some(pins) = &mut cfg.engine.prefill {
        pins.hardware_ref = hardware_ref("engine.prefill.hardware_file");
    }
    if let Some(pins) = &mut cfg.engine.decode {
        pins.hardware_ref = hardware_ref("engine.decode.hardware_file");
    }
    cfg.input_refs = input_refs;
    Ok(cfg)
}

fn normalize_inf(value: Option<&mut Value>) {
    if let Some(value) = value {
        match value.as_str() {
            Some("inf") => *value = Value::Float(f64::INFINITY),
            Some("-inf") => *value = Value::Float(f64::NEG_INFINITY),
            _ => {}
        }
    }
}

fn id(text: &str) -> String {
    format!("{:016x}", key_hash(0, &[KeyPart::S(text)]))
}

fn canonical(value: &Value, field: &str) -> Result<Json, String> {
    Ok(match value {
        Value::Float(x) if x.is_nan() => return Err(format!("{field} is NaN")),
        Value::Float(x) if *x == f64::INFINITY => json!("inf"),
        Value::Float(x) if *x == f64::NEG_INFINITY => json!("-inf"),
        Value::Float(x) if *x == 0.0 => json!(0.0),
        Value::Float(x) => json!(x),
        Value::String(x) => json!(x),
        Value::Integer(x) => json!(x),
        Value::Boolean(x) => json!(x),
        Value::Datetime(x) => json!(x.to_string()),
        Value::Array(xs) => Json::Array(
            xs.iter()
                .enumerate()
                .map(|(i, x)| canonical(x, &format!("{field}.{i}")))
                .collect::<Result<_, _>>()?,
        ),
        Value::Table(xs) => Json::Object(
            xs.iter()
                .map(|(k, x)| {
                    let path = if field.is_empty() {
                        k.clone()
                    } else {
                        format!("{field}.{k}")
                    };
                    Ok((k.clone(), canonical(x, &path)?))
                })
                .collect::<Result<_, String>>()?,
        ),
    })
}

// TOML's serializer preserves floating-point infinities and omits absent table fields.
/// The run.v3 candidate projection: `r.candidate`, plus (configured PP roles only)
/// `{"candidate": …, "roles": {role: {"pp": table}}}` with each role's `[roles.<role>.pp]`
/// (the legacy `manifest::candidate_id` and planner `_id_table` form). PP1 is unchanged.
fn candidate_identity(r: &Json) -> Json {
    let pp: serde_json::Map<String, Json> = r
        .get("roles")
        .and_then(Json::as_object)
        .into_iter()
        .flatten()
        .filter_map(|(role, t)| Some((role.clone(), json!({"pp": t.get("pp")?.clone()}))))
        .collect();
    if pp.is_empty() {
        r["candidate"].clone()
    } else {
        json!({"candidate": r["candidate"], "roles": pp})
    }
}

pub(super) fn typed(value: impl Serialize, field: &str) -> Result<Json, String> {
    let value = Value::try_from(value).map_err(|e| format!("{field}: {e}"))?;
    canonical(&value, field)
}

/// B2 calibration key (`multizone.md` §5, A.4, B.4): hashes `R_env` with `regional_outage.calib`,
/// `region_coupling`, and `region_coupling_reuse_az` stripped, together with `pool_universe` and
/// the pinned calibration protocol, so both M2 arms (`regional` and `independent_az`) share one
/// calibration artifact.
pub fn calib_key(r: &Json, protocol: &CalibProtocol) -> Result<String, String> {
    let mut env = r["environment"].clone();
    if let Some(obj) = env.as_object_mut() {
        obj.remove("region_coupling");
        obj.remove("region_coupling_reuse_az");
        if let Some(ro) = obj.get_mut("regional_outage").and_then(Json::as_object_mut) {
            ro.remove("calib");
        }
    }
    let payload = json!({
        "environment": env,
        "pool_universe": r["pool_universe"],
        "protocol": {
            "fwer_alpha": typed(protocol.fwer_alpha, "protocol.fwer_alpha")?,
            "measurement_window_d": [
                typed(protocol.measurement_window_d[0], "protocol.measurement_window_d.0")?,
                typed(protocol.measurement_window_d[1], "protocol.measurement_window_d.1")?,
            ],
            "seeds_cal": protocol.seeds_cal,
            "seeds_val": protocol.seeds_val,
            "tol_cal": typed(protocol.tol_cal, "protocol.tol_cal")?,
            "tol_val": typed(protocol.tol_val, "protocol.tol_val")?,
        },
    });
    Ok(id(&payload.to_string()))
}

/// Stable matched-fleet pairing key (`multizone.md` §5): `id_of(candidate.v3)` with `placement`
/// replaced by `{preset, k, launch, assign}` so rotated single-AZ reps pair identically.
pub fn matched_fleet_key(
    r: &Json,
    preset: &str,
    k: u32,
    launch: LaunchPolicy,
    assign: AssignPolicy,
) -> String {
    let mut cand = candidate_identity(r);
    let placement = json!({
        "assign": assign,
        "k": k,
        "launch": launch,
        "preset": preset,
    });
    if cand.get("candidate").is_some() && cand.get("roles").is_some() {
        cand["candidate"]["placement"] = placement;
    } else {
        cand["placement"] = placement;
    }
    id(&cand.to_string())
}

fn cached_content(
    base: &Path,
    input: &Path,
    kind: InputKind,
    cache: &mut ContentCache,
) -> Result<String, String> {
    let path = super::resolve(base, input);
    // Check the directory entry before canonicalize or a cache hit can hide a symlink.
    let path = if kind == InputKind::Dir {
        let clean: PathBuf = path.components().collect();
        if clean.is_symlink() {
            return Err(format!("input_not_regular: {}", clean.display()));
        }
        clean
    } else {
        path
    };
    let key_path = path.canonicalize().unwrap_or_else(|_| path.clone());
    // Sidecars are adjacent to the supplied path, even when the primary file is a symlink.
    let key = (
        if kind == InputKind::FileSidecar {
            path.clone()
        } else {
            key_path
        },
        kind,
    );
    if let Some(hash) = cache.0.get(&key) {
        return Ok(hash.clone());
    }
    let hash = content_id(&path, kind)?;
    cache.0.insert(key, hash.clone());
    Ok(hash)
}

impl RunConfig {
    /// Resolve run.v3 with a fresh content cache.
    pub fn resolve(&self, base: &Path) -> Result<Resolved, String> {
        if self.schema != "run.v3" {
            return Err("resolve requires run.v3".into());
        }
        let engines = self.candidate.roles()?.into_iter()
            .map(|(role, _)| Ok((role, self.engine.for_role(role)?)))
            .collect::<Result<_, String>>()
            .map_err(|e| format!("config_error: {e}"))?;
        self.resolve_v3(base, &engines, &mut ContentCache::default())
            .map(|(ids, _)| ids)
    }

    fn resolve_v3(
        &self,
        base: &Path,
        engines: &BTreeMap<Role, RoleEngine>,
        cache: &mut ContentCache,
    ) -> Result<(Resolved, RunSetup), String> {
        let mut inputs = BTreeMap::new();
        for (field, reference) in &self.input_refs {
            let shadowed = if field == "engine.hardware_file" {
                engines.values().all(|engine| engine.hardware_ref != Some(field.as_str()))
            } else {
                self.shadowed_input(field)?
            };
            if shadowed {
                continue;
            }
            let kind = match field.rsplit('.').next().unwrap_or(field) {
                "systems" => InputKind::Dir,
                "file" => InputKind::FileSidecar,
                _ => InputKind::File,
            };
            let sha256 = cached_content(base, &reference.path, kind, cache)
                .map_err(|e| format!("{e} ({field})"))?;
            if sha256 != reference.sha256 {
                return Err(format!("input_digest_mismatch: {field}"));
            }
            inputs.insert(field.clone(), json!({"kind": kind, "sha256": sha256}));
        }
        let (r, setup) = (|| {
            let (provider, nominal_lead) = provider_of(self, base)?;
            let plans = plan_roles(self, &provider.catalog)?;
            let resolved_placement = resolve_placement(self, &plans)?;
            let pools = resolved_placement.pools.clone();
            let fit_file = self.load_verified_fit(base)?;
            self.validate_multizone_resolved(&provider, &plans, &resolved_placement, &pools)?;
            let setup = RunSetup { provider, nominal_lead, plans, pools };
            let r = self.semantic_config(engines, &setup, &inputs, fit_file.as_ref())?;
            Ok((r, setup))
        })()
        .map_err(|e: String| format!("config_error: {e}"))?;
        let mut env = json!({
            "environment": r["environment"], "lifecycle": r["lifecycle"],
            "network": r["network"], "provider": r["provider"],
        });
        if let Some(pricing) = r.get("pricing") {
            env["pricing"] = pricing.clone();
        }
        let ck = if r["environment"].get("regional_outage").is_some() {
            Some(calib_key(&r, &CalibProtocol::default()).map_err(|e| format!("config_error: {e}"))?)
        } else {
            None
        };
        let ids = Resolved {
            run_id: id(&r.to_string()),
            env_id: id(&env.to_string()),
            candidate_id: id(&candidate_identity(&r).to_string()),
            calib_key: ck,
            inputs,
            r,
        };
        Ok((ids, setup))
    }

    fn shadowed_input(&self, field: &str) -> Result<bool, String> {
        let Some(key) = field.strip_prefix("engine.") else {
            return Ok(false);
        };
        if !matches!(key, "hardware" | "spec" | "systems") {
            return Ok(false);
        }
        Ok(self.candidate.roles()?.iter().all(|(role, _)| {
            let pins = match role {
                Role::Prefill => self.engine.prefill.as_ref(),
                Role::Decode => self.engine.decode.as_ref(),
                Role::Aggregated => None,
            };
            pins.is_some_and(|pins| match key {
                "hardware" => pins.hardware.is_some(),
                "spec" => pins.spec.is_some(),
                _ => pins.systems.is_some(),
            })
        }))
    }

    /// Loads and parses the verified `process.fit` JSON (`multizone.md` §3.3, §5) when
    /// `process.name == "regime_compound_k2"` and `process.fit` is given, enforcing the
    /// `env.fit.v2` / `env.fit.v3` reader contract.
    fn load_verified_fit(&self, base: &Path) -> Result<Option<FitFile>, String> {
        let e = &self.environment;
        if e.process.name != "regime_compound_k2" {
            return Ok(None);
        }
        let Some(fp) = &e.process.fit else {
            if self.needs_resolved_markets() || e.shape.as_ref().and_then(|s| s.sev_wipe).is_some() {
                return Err("regime_compound_k2 needs process.fit".into());
            }
            return Ok(None);
        };
        let path = super::resolve(base, fp);
        let fit = FitFile::load(&path).map_err(|err| format!("{}: {err}", path.display()))?;
        Ok(Some(fit))
    }

    /// run.v2 reads `process.fit` as `env.fit.v2` only: an `env.fit.v3` (wipe) fit is refused
    /// at identify time (`multizone.md` §5) rather than later when the run is built.
    fn reject_fit_v3_on_v2(&self, base: &Path) -> Result<(), String> {
        let e = &self.environment;
        let (true, Some(fp)) = (e.process.name == "regime_compound_k2", &e.process.fit) else {
            return Ok(());
        };
        let path = super::resolve(base, fp);
        let fit = FitFile::load(&path).map_err(|err| format!("{}: {err}", path.display()))?;
        if fit.is_v3() {
            return Err(format!(
                "environment.process.fit {}: an env.fit.v3 fit requires run.v3",
                path.display()
            ));
        }
        Ok(())
    }

    fn needs_resolved_markets(&self) -> bool {
        let e = &self.environment;
        e.process.name == "regime_compound_k2"
            && (!e.regions.is_empty()
                || e.rho.as_ref().is_some_and(is_rho_frac_table)
                || e.rho_region.is_some()
                || e.regime_chain == Some(RegimeChainMode::PerRegion))
    }

    /// Provider-, fleet- and universe-aware multizone validation (runs BEFORE normalization,
    /// `multizone.md` §5, A.1).
    fn validate_multizone_resolved(
        &self,
        provider: &ProviderModel,
        plans: &[RolePlan],
        resolved_placement: &crate::driver::build::ResolvedPlacement,
        pools: &[PoolKey],
    ) -> Result<(), String> {
        let e = &self.environment;
        let non_norm_placement = self
            .placement
            .as_ref()
            .is_some_and(|p| !p.is_normalized_to(&self.zone));

        if non_norm_placement {
            for z in &resolved_placement.zones {
                if !e.az_map.contains_key(z) {
                    return Err(format!(
                        "[placement]: zone {z:?} is missing from [environment] az_map"
                    ));
                }
                if !e.regions.contains_key(z) {
                    return Err(format!(
                        "[placement]: zone {z:?} is missing from [environment] regions"
                    ));
                }
            }
        }
        if !e.az_map.is_empty() {
            for z in &resolved_placement.zones {
                if !e.az_map.contains_key(z) {
                    return Err(format!(
                        "[environment.az_map]: missing zone {z:?}"
                    ));
                }
            }
            if !e.regions.is_empty() && !provider.regions.is_empty() {
                for (z, az_id) in &e.az_map {
                    if let Some(reg) = e.regions.get(z) {
                        if let Some(rspec) = provider.regions.get(reg) {
                            if !rspec.az_ids.is_empty() && !rspec.az_ids.contains(az_id) {
                                return Err(format!(
                                    "[environment.az_map]: AZ ID {az_id:?} for zone {z:?} is not a known AZ ID of region {reg:?}"
                                ));
                            }
                        }
                    }
                }
            }
        }
        if !e.regions.is_empty() {
            for z in &resolved_placement.zones {
                if !e.regions.contains_key(z) {
                    return Err(format!(
                        "[environment.regions]: missing placement zone {z:?}"
                    ));
                }
            }
            if !e.regions.contains_key(&self.zone) {
                return Err(format!(
                    "[environment.regions]: missing top-level zone {:?}",
                    self.zone
                ));
            }
            for p in pools {
                if p.market == Market::Spot && !e.regions.contains_key(&p.zone) {
                    return Err(format!(
                        "[environment.regions]: missing zone {:?} for universe spot pool {p}",
                        p.zone
                    ));
                }
            }
        }

        // Static offering compatibility (A.1, §2.1).
        if !e.regions.is_empty() || !e.az_map.is_empty() {
            for plan in plans {
                for z in &resolved_placement.zones {
                    let az_id = e.az_map.get(z).map(String::as_str);
                    if let Some(reg) = e.regions.get(z) {
                        if !plan.ty.is_offered_in(reg, az_id) {
                            return Err(format!(
                                "instance type {:?} is not offered in zone {z:?} (region {reg:?}, az_id {az_id:?})",
                                plan.ty.name
                            ));
                        }
                    } else if let Some(id) = az_id {
                        if plan
                            .ty
                            .offered_az_ids
                            .as_ref()
                            .is_some_and(|set| !set.contains(id))
                        {
                            return Err(format!(
                                "instance type {:?} is not offered in zone {z:?} (az_id {id:?})",
                                plan.ty.name
                            ));
                        }
                    }
                }
            }
        }

        // Every reachable cross-region path needs a price (A.1).
        if !e.regions.is_empty() {
            let placement_regions: BTreeSet<&str> = resolved_placement
                .zones
                .iter()
                .filter_map(|z| e.regions.get(z).map(String::as_str))
                .collect();
            if placement_regions.len() > 1 {
                let weight_store = self
                    .network
                    .inter_zone
                    .as_ref()
                    .map_or(WeightStoreMode::PerRegion, |iz| iz.weight_store);
                let migration_scope = self
                    .network
                    .inter_zone
                    .as_ref()
                    .map_or(MigrationScope::SameZone, |iz| iz.migration_scope);
                if weight_store == WeightStoreMode::HomeRegion {
                    let home_region = e
                        .regions
                        .get(&self.zone)
                        .map(String::as_str)
                        .ok_or_else(|| {
                            format!(
                                "[environment.regions]: missing home zone {:?}",
                                self.zone
                            )
                        })?;
                    for &dst in &placement_regions {
                        if dst != home_region
                            && provider
                                .transfer
                                .store_cross_region_rate(home_region, dst)
                                .is_none()
                        {
                            return Err(format!(
                                "missing cross-region store transfer price for {home_region} -> {dst}"
                            ));
                        }
                    }
                }
                if migration_scope == MigrationScope::Allow {
                    for &src in &placement_regions {
                        for &dst in &placement_regions {
                            if src != dst
                                && provider.transfer.inter_region_rate(src, dst).is_none()
                            {
                                return Err(format!(
                                    "missing cross-region EC2 transfer price for {src} -> {dst}"
                                ));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn semantic_config(
        &self,
        engines: &BTreeMap<Role, RoleEngine>,
        setup: &RunSetup,
        inputs: &BTreeMap<String, Json>,
        fit_file: Option<&FitFile>,
    ) -> Result<Json, String> {
        let plans = &setup.plans;
        let mut pools: Vec<_> = setup.pools
            .iter()
            .map(ToString::to_string)
            .collect();
        pools.sort();
        let mut engine_roles = serde_json::Map::new();
        let mut candidate_roles = serde_json::Map::new();
        let mut specs = serde_json::Map::new();
        let mut spec_labels = serde_json::Map::new();
        for plan in plans {
            let role = plan.role.to_string();
            let engine = &engines[&plan.role];
            let input = |key: &str| {
                inputs
                    .get(&format!("engine.{role}.{key}"))
                    .or_else(|| inputs.get(&format!("engine.{key}")))
            };
            let hardware = match engine.hardware_ref {
                Some(field) => json!({"file": inputs[field]}),
                None if engine.hardware == "auto" => json!({"auto": true}),
                None => json!({"catalog": engine.hardware}),
            };
            let mut resolved_engine = json!({
                "hardware": hardware, "kv_blocks": engine.kv_blocks,
                "scheduler": typed(&engine.scheduler, "scheduler")?,
            });
            if let Some(memory) = engine.memory_metadata()? {
                resolved_engine["memory"] = memory;
            }
            for key in ["spec", "systems"] {
                if let Some(reference) = input(key) {
                    resolved_engine[key] = reference.clone();
                }
            }
            engine_roles.insert(role.clone(), resolved_engine);
            let rc = &plan.cfg;
            let mut mix: Vec<_> = plan.market_mix
                .as_ref()
                .map_err(Clone::clone)?
                .iter()
                .filter(|(_, _, count)| *count != 0)
                .map(|&(standby, market, count)| MarketEntry {
                    slot: if standby { "standby" } else { "active" }.into(),
                    market: market.to_string(),
                    reservation: None,
                    count,
                })
                .collect();
            mix.sort_by(|a, b| {
                (&a.slot, &a.market, &a.reservation).cmp(&(&b.slot, &b.market, &b.reservation))
            });
            let mix = typed(&mix, "market_mix")?;
            let mut resolved_role = json!({
                "instance_type": rc.instance_type, "tp": rc.tp, "ep": rc.ep, "pp": rc.pp,
                "replicas": rc.replicas, "replicas_per_instance": plan.rpi,
                "dp_attention": rc.dp_attention, "market_mix": mix,
            });
            if self.role_uses_pp(rc) {
                resolved_role["multi_instance"] = json!("pp");
            }
            candidate_roles.insert(role.clone(), resolved_role);
            if let Some(spec) = crate::driver::build::role_spec(self, plan.role)? {
                let (il, _) = spec.to_il()?;
                let inference_lab::config::AcceptanceModel::PerPosition { a } = il.acceptance
                else {
                    unreachable!("SpecRole::to_il always resolves per-position acceptance");
                };
                spec_labels.insert(
                    role.clone(),
                    json!(format!("{}-{}", spec.method, spec.nextn)),
                );
                let mut resolved = json!({
                    "method": spec.method, "nextn": spec.nextn,
                    "acceptance": typed(&a, &format!("roles.{role}.spec.acceptance"))?,
                    "drafter_kv": spec.drafter_kv,
                });
                if let Some(checkpoint) = spec.draft_checkpoint {
                    resolved["draft_checkpoint"] = json!(checkpoint);
                }
                specs.insert(role.clone(), json!({"spec": resolved}));
            }
            // SPOTLAB: PP package 3. A configured PP role's `[roles.<role>.pp]` (layout inputs
            // and expect, run config field names) is execution identity; absent for PP1.
            if let Some(table) = self.roles.get(&role).and_then(|r| r.pp.as_ref()) {
                let entry = specs.entry(role.clone()).or_insert_with(|| json!({}));
                entry["pp"] = typed(table, &format!("roles.{role}.pp"))?;
            }
        }
        let mut engine = json!({
            "model": inputs["engine.model"], "roles": engine_roles,
            "router": typed(self.engine.entry_router(), "engine.router")?,
        });
        if plans.len() > 1 {
            engine["decode_router"] = typed(self.engine.decode_router(), "engine.decode_router")?;
        }
        if let Some(bw) = self.engine.kv_link_bw {
            engine["kv_link_bw"] = typed(bw, "engine.kv_link_bw")?;
        }
        // Review finding 5: the P/D hand-off connector changes simulated timing, so it is
        // execution identity; recorded only when non-default so every NIXL (default) id is
        // unchanged, and an explicit `"nixl"` hashes like an absent key.
        let connector = self.engine.handoff_connector();
        if connector != inference_lab::kv_cache::HandoffConnector::default() {
            engine["handoff_connector"] = json!(connector.name());
        }
        let policy = self.policy_name()?;
        let m = self.migrate_params()?;
        let mut candidate = json!({
            "policy": policy, "roles": candidate_roles,
            "migrate": {
                "max_concurrent_migrations_per_source": m.max_concurrent_migrations_per_source.map_or(json!("inf"), |n| json!(n)),
                "migration_mode": m.migration_mode,
                "migration_setup_s": typed(m.migration_setup_s, "migration_setup_s")?,
                "safety_s": typed(m.safety_s, "safety_s")?, "p_finish": typed(m.p_finish, "p_finish")?,
                "replan_s": typed(m.replan_s, "replan_s")?, "lambda": typed(m.lambda, "lambda")?,
            },
        });
        match policy {
            "overprovision_fallback" => {
                if self.candidate.replace_at.is_some() {
                    return Err("overprovision_fallback rejects replace_at in run.v3".into());
                }
                candidate["opf"] = typed(self.opf_params()?, "policy.opf")?;
            }
            "drain" | "replay" | "migrate_all" | "jit_hybrid" | "admission_hybrid"
            | "oracle_admission" | "vllm_restart" | "pp_shrink_restart" | "pp_spotserve" => {
                let at = self.candidate.replace_at.as_deref().unwrap_or("kill");
                at.parse::<crate::policy::ReplaceAt>()?;
                candidate["replace_at"] = json!(at);
            }
            _ => return Err(format!("unknown policy {policy:?}")),
        }
        if crate::policy::supports_pp(policy) {
            candidate["pp_restart"] = json!({
                "pp_detect_s": typed(self.policy.pp_detect_s.unwrap_or(0.0), "pp_detect_s")?,
                "pp_restart_s": typed(self.policy.pp_restart_s.unwrap_or(60.0), "pp_restart_s")?,
                "pp_reload": self.policy.pp_reload.unwrap_or_default(),
                "pp_local_reload_gbps": self.policy.pp_local_reload_gbps
                    .map(|rate| typed(rate, "pp_local_reload_gbps")).transpose()?,
            });
        }
        if crate::policy::shrinks(policy) {
            candidate["pp_shrink"] = json!({
                "pp_shrink_grace_s": typed(self.policy.pp_shrink_grace_s.unwrap_or(0.0), "pp_shrink_grace_s")?,
                "pp_restore": self.policy.pp_restore.unwrap_or_default(),
            });
        }
        if let Some(guard) = self.pp_prefill_notice_guard_s()? {
            candidate["pp_prefill_notice_guard_s"] = typed(guard, "pp_prefill_notice_guard_s")?;
            if self.policy.pp_prefill_notice_guard_only_if_all_at_risk {
                candidate["pp_prefill_notice_guard_only_if_all_at_risk"] = json!(true);
            }
        }
        if self.pp_decode_fallback()? {
            candidate["pp_decode_fallback"] = json!(true);
        }
        if crate::policy::reshards(policy) {
            let restart = self.policy.pp_restart_s.unwrap_or(60.0);
            candidate["pp_spotserve"] = json!({
                "spotserve_init_s": typed(self.policy.spotserve_init_s.unwrap_or(restart), "spotserve_init_s")?,
            });
        }
        // arch §8.9: only when set (non-zero), so existing run IDs are unchanged.
        if let Some(d) = self.policy.detect_s.filter(|&d| d != 0.0) {
            candidate["detect_s"] = typed(d, "detect_s")?;
        }
        for (key, value) in [
            ("variant", &self.candidate.variant),
            ("scheduler_profile", &self.candidate.scheduler_profile),
            ("pd_ratio", &self.candidate.pd_ratio),
            ("multi_instance", &self.candidate.multi_instance),
        ] {
            if let Some(value) = value {
                candidate[key] = json!(value);
            }
        }
        if !spec_labels.is_empty() {
            candidate["spec"] = json!(spec_labels);
        }
        if let Some(p) = &self.placement {
            if !p.is_normalized_to(&self.zone) {
                candidate["placement"] = json!({
                    "zones": p.zones,
                    "launch": p.launch,
                    "assign": p.assign,
                });
            }
        }
        let mut workload = self.workload.clone();
        let c = &mut workload.composition;
        if c.op.is_empty() {
            c.op = d_replay();
        }
        if c.op == "splice" {
            c.random_offset.get_or_insert(true);
            c.ns_mode.get_or_insert_with(|| "per_copy".into());
        }
        if let Some(Value::Integer(n)) = c.rate {
            c.rate = Some(Value::Float(n as f64));
        }
        let mut workload = typed(workload, "workload")?;
        workload["file"] = inputs["workload.file"].clone();
        let mut r = json!({
            "schema": self.schema, "experiment": self.experiment, "mode": self.mode,
            "rep": self.rep, "split": self.split, "seed_base": self.seed_base, "zone": self.zone,
            "pool_universe": pools, "provider": inputs["provider"], "engine": engine,
            "workload": workload, "windows": typed(&self.windows, "windows")?,
            "slo": typed(&self.slo, "slo")?, "timeouts": typed(&self.timeouts, "timeouts")?,
            "candidate": candidate,
            "survival_seed_base": self.policy.survival_seed_base.unwrap_or(self.seed_base),
            "lifecycle": typed(&self.lifecycle, "lifecycle")?,
            "network": self.resolved_network()?,
            "environment": self.resolved_environment(setup, inputs, fit_file)?,
            "runs": typed(&self.runs, "runs")?,
        });
        if let Some(pricing) = &self.pricing {
            if !matches!(pricing, PricingConfig::Discount) {
                let mut block = typed(pricing, "pricing")?;
                for key in ["rows", "meta", "coverage"] {
                    if let Some(input) = inputs.get(&format!("pricing.{key}")) {
                        block[key] = input.clone();
                    }
                }
                r["pricing"] = block;
            }
        }
        if let Some(t0) = &self.t0_utc {
            r["t0_utc"] = json!(t0);
        }
        if let Some(pair) = &self.pair {
            if self.mode != "event_conditioned" {
                return Err("[pair] requires mode event_conditioned".into());
            }
            r["pair"] = typed(pair, "pair")?;
        }
        if !specs.is_empty() {
            r["roles"] = json!(specs);
        }
        if self.outputs.any_enabled() {
            let mut outputs = self.outputs.clone();
            outputs.fleet_mix.get_or_insert(false);
            outputs.policy_notes.get_or_insert(false);
            outputs.event_digest.get_or_insert(false);
            r["outputs"] = typed(outputs, "outputs")?;
        }
        Ok(r)
    }

    fn resolved_network(&self) -> Result<Json, String> {
        let net = &self.network;
        let mut resolved = typed(net, "network")?;
        resolved["burst_s"] = number_or(net.burst_s.as_ref(), "catalog", "network.burst_s")?;
        let source = net.weight_source();
        let per_client = match source.per_client_gbps {
            PerClient::Catalog => json!("catalog"),
            PerClient::Gbps(x) => typed(x, "network.weight_source.per_client_gbps")?,
        };
        resolved["weight_source"] = json!({
            "per_client_gbps": per_client,
            "aggregate_gbps": typed(source.aggregate_gbps.gbps(), "network.weight_source.aggregate_gbps")?,
        });
        resolved["deser_gbps_per_gpu"] = match net.deser_gbps_per_gpu {
            PerGpuDeser::Auto => json!("auto"),
            PerGpuDeser::Gbps(x) => typed(x, "network.deser_gbps_per_gpu")?,
        };
        resolved["parallel_streams"] = match net.parallel_streams {
            Streams::Auto => json!("auto"),
            Streams::N(n) => json!(n),
        };
        let sharing = net.sharing_policy()?;
        for name in ["handoff", "rec", "wl", "offload"] {
            let class = FlowClass::parse(name).expect("known flow class").idx();
            resolved["class_weights"][name] =
                typed(sharing.weights[class], "network.class_weights")?;
            resolved["class_priority"][name] = json!(sharing.priority[class]);
        }
        if let Some(iz) = &net.inter_zone {
            resolved["inter_zone"] = json!({
                "same_region": {
                    "latency_ms": typed(iz.same_region.latency_ms, "network.inter_zone.same_region.latency_ms")?,
                    "gbps_per_direction": typed(iz.same_region.gbps_per_direction.gbps(), "network.inter_zone.same_region.gbps_per_direction")?,
                },
                "cross_region": {
                    "latency_ms": typed(iz.cross_region.latency_ms, "network.inter_zone.cross_region.latency_ms")?,
                    "gbps_per_direction": typed(iz.cross_region.gbps_per_direction.gbps(), "network.inter_zone.cross_region.gbps_per_direction")?,
                },
                "weight_store": iz.weight_store,
                "migration_scope": iz.migration_scope,
            });
        }
        Ok(resolved)
    }

    fn resolved_environment(
        &self,
        setup: &RunSetup,
        inputs: &BTreeMap<String, Json>,
        fit_file: Option<&FitFile>,
    ) -> Result<Json, String> {
        let env = &self.environment;
        let mut resolved = typed(env, "environment")?;
        let process = &env.process;
        if process.name.is_empty() {
            resolved["process"]["name"] = json!("none");
        }
        if process.file.is_some() {
            if !process.files.is_empty() {
                return Err("environment.process.file and files are mutually exclusive".into());
            }
            resolved["process"]["files"] = json!([{
                "file": inputs["environment.process.file"], "pool_map": process.pool_map,
            }]);
            if let Some(table) = resolved["process"].as_object_mut() {
                table.remove("file");
            }
        } else {
            if !process.pool_map.is_empty() {
                return Err("trace: pool_map without file (use files = [...])".into());
            }
            for i in 0..process.files.len() {
                resolved["process"]["files"][i]["file"] =
                    inputs[&format!("environment.process.files.{i}.file")].clone();
            }
        }
        for key in ["fit", "age_file"] {
            if let Some(input) = inputs.get(&format!("environment.process.{key}")) {
                resolved["process"][key] = input.clone();
            }
        }
        resolved["process"]["pool_map"] = json!({});
        resolved["availability_window_start"] =
            json!(env.availability_window_start.as_deref().unwrap_or("event"));
        if let Some(input) = inputs.get("environment.unavailable.params") {
            resolved["unavailable"]["params"] = input.clone();
            resolved["unavailable"]
                .as_object_mut()
                .expect("availability table")
                .remove("params_sha256");
            let unavailable = env
                .unavailable
                .as_ref()
                .expect("params require availability table");
            resolved["unavailable"]["scale"] =
                typed(unavailable.scale.unwrap_or(1.0), "unavailable.scale")?;
            resolved["unavailable"]["probe_s"] = typed(
                unavailable.probe_s.unwrap_or(ProbeS::S(DEFAULT_PROBE_S)),
                "unavailable.probe_s",
            )?;
        }
        if let Some(ratio) = &env.per_type_hazard_ratio {
            if ratio.as_table().is_none_or(|t| {
                t.len() != 1 || t.get("mode").and_then(Value::as_str) != Some("equal")
            }) {
                return Err(
                    "environment.per_type_hazard_ratio must be { mode = \"equal\" }".into(),
                );
            }
        }
        resolved["per_type_hazard_ratio"] = json!({"mode": "equal"});
        if let Some(launch) = &env.launch {
            let on_demand = launch.on_demand.params();
            let defaults = typed(LaunchParams::default(), "environment.launch")?;
            let mut od = typed(on_demand, "environment.launch.on_demand")?;
            if let Some(window) = launch.on_demand.in_spot_window {
                od["in_spot_window"] =
                    typed(window, "environment.launch.on_demand.in_spot_window")?;
            }
            let spot = typed(launch.spot, "environment.launch.spot")?;
            if spot == defaults && od == defaults && launch.respect_cap {
                resolved
                    .as_object_mut()
                    .expect("environment table")
                    .remove("launch");
            } else {
                resolved["launch"] =
                    json!({"spot": spot, "on_demand": od, "respect_cap": launch.respect_cap});
            }
        }
        if env.process.name == "regime_compound_k2" {
            resolved["regime_chain"] = typed(
                env.regime_chain.unwrap_or_default(),
                "environment.regime_chain",
            )?;
            resolved["rho"] = json!(0.0);
        }
        let mut rho_spec = RhoSpec::Value(0.0);
        if let Some(rho) = &env.rho {
            if is_rho_frac_table(rho) {
                let spec = RhoSpec::parse(rho, "environment.rho")?;
                let RhoSpec::FracOfMax(f) = spec else {
                    unreachable!("frac_of_max table")
                };
                resolved["rho"] = json!({"frac_of_max": typed(f, "environment.rho.frac_of_max")?});
                rho_spec = spec;
            } else {
                resolved["rho"] = match rho {
                    Value::Table(entries) => Json::Object(
                        entries
                            .iter()
                            .map(|(k, v)| {
                                Ok((
                                    k.clone(),
                                    number_or(Some(v), "max", &format!("environment.rho.{k}"))?,
                                ))
                            })
                            .collect::<Result<_, String>>()?,
                    ),
                    _ => number_or(Some(rho), "max", "environment.rho")?,
                };
                if env.process.name == "regime_compound_k2" {
                    rho_spec = RhoSpec::parse(rho, "environment.rho")?;
                }
            }
        }

        // rho_region: normalize to absent when fraction is 0 and regime_chain != per_region (§5).
        let mut rho_region_spec = RhoSpec::Value(0.0);
        if let Some(rr) = &env.rho_region {
            let spec = RhoSpec::parse(rr, "environment.rho_region")?;
            if spec.is_zero() && env.regime_chain != Some(RegimeChainMode::PerRegion) {
                resolved
                    .as_object_mut()
                    .expect("environment table")
                    .remove("rho_region");
            } else {
                resolved["rho_region"] = match &spec {
                    RhoSpec::FracOfMax(f) => {
                        json!({"frac_of_max": typed(*f, "environment.rho_region.frac_of_max")?})
                    }
                    RhoSpec::Value(x) => typed(*x, "environment.rho_region")?,
                    RhoSpec::Max => json!("max"),
                    RhoSpec::PerPool(m) => Json::Object(
                        m.iter()
                            .map(|(k, &v)| {
                                Ok((k.clone(), typed(v, &format!("environment.rho_region.{k}"))?))
                            })
                            .collect::<Result<_, String>>()?,
                    ),
                };
                rho_region_spec = spec;
            }
        }
        let b1_active = env.regime_chain == Some(RegimeChainMode::PerRegion)
            || resolved.get("rho_region").is_some();

        // regional_outage: scale = 0 normalizes the entire block away AFTER InputRef verification (§5).
        if let Some(ro) = &env.regional_outage {
            if ro.scale == 0.0 {
                resolved
                    .as_object_mut()
                    .expect("environment table")
                    .remove("regional_outage");
            } else {
                let calib_json = inputs
                    .get("environment.regional_outage.calib")
                    .cloned()
                    .unwrap_or_else(|| json!("none"));
                resolved["regional_outage"] = json!({
                    "params": inputs["environment.regional_outage.params"],
                    "calib": calib_json,
                    "scale": typed(ro.scale, "environment.regional_outage.scale")?,
                    "start": ro.start,
                });
            }
        }
        let b2_active = resolved.get("regional_outage").is_some();

        // region_coupling & region_coupling_reuse_az normalization (§5).
        if !b1_active && !b2_active {
            let obj = resolved.as_object_mut().expect("environment table");
            obj.remove("region_coupling");
            obj.remove("region_coupling_reuse_az");
        } else {
            let coupling = env.region_coupling.unwrap_or(RegionCoupling::Regional);
            resolved["region_coupling"] = typed(coupling, "environment.region_coupling")?;
            if env.region_coupling_reuse_az.is_empty() {
                resolved
                    .as_object_mut()
                    .expect("environment table")
                    .remove("region_coupling_reuse_az");
            }
        }

        // shape.sev_wipe normalization (§5): {C: 0, T: 0} normalizes to absent when the fit has
        // zero wipe (or is env.fit.v2).
        if let Some(wipe) = env.shape.as_ref().and_then(|s| s.sev_wipe) {
            let fit_zero_wipe = fit_file.is_none_or(|f| f.sev_wipe.is_zero());
            if wipe.is_zero() && fit_zero_wipe {
                if let Some(shape_obj) = resolved.get_mut("shape").and_then(Json::as_object_mut) {
                    shape_obj.remove("sev_wipe");
                    if shape_obj.is_empty() {
                        resolved
                            .as_object_mut()
                            .expect("environment table")
                            .remove("shape");
                    }
                }
            } else {
                resolved["shape"]["sev_wipe"] = json!({
                    "C": typed(wipe.c, "environment.shape.sev_wipe.C")?,
                    "T": typed(wipe.t, "environment.shape.sev_wipe.T")?,
                });
            }
        }

        // resolved_markets (§3.1, §5, A.1): populated for regime_compound_k2 when regional or
        // frac_of_max market features are present (omitted for legacy single-zone runs for
        // byte-identity).
        if env.process.name == "regime_compound_k2"
            && (!env.regions.is_empty() || rho_spec.is_frac_of_max() || b1_active)
        {
            let h_base = env
                .h_per_instance_day
                .or_else(|| fit_file.map(|f| f.fit.h_estimate_per_instance_day))
                .ok_or("regime_compound_k2 needs process.fit or h_per_instance_day")?;
            if !(h_base.is_finite() && h_base >= 0.0) {
                return Err(format!(
                    "environment.h_per_instance_day {h_base} must be finite and >= 0"
                ));
            }
            let spot_pools: Vec<&PoolKey> = setup
                .pools
                .iter()
                .filter(|p| p.market == Market::Spot)
                .collect();
            let mut h_of: BTreeMap<String, f64> = BTreeMap::new();
            for p in &spot_pools {
                let ps = p.to_string();
                let h = env.h_by_pool.get(&ps).copied().unwrap_or(h_base);
                if !(h.is_finite() && h >= 0.0) {
                    return Err(format!("environment.h_by_pool[{ps}] {h} must be finite and >= 0"));
                }
                h_of.insert(ps, h);
            }
            for k in env.h_by_pool.keys() {
                if !h_of.contains_key(k) {
                    return Err(format!(
                        "environment.h_by_pool: {k} is not a spot pool of pool_universe"
                    ));
                }
            }
            let h_max = h_of.values().copied().fold(0.0_f64, f64::max);
            let h_m = env.market_h_per_instance_day.unwrap_or(h_max);
            if !(h_m.is_finite() && h_m >= 0.0) {
                return Err(format!(
                    "environment.market_h_per_instance_day {h_m} must be finite and >= 0"
                ));
            }
            let mut h_r_map: BTreeMap<String, f64> = BTreeMap::new();
            for p in &spot_pools {
                if let Some(reg) = env.regions.get(&p.zone) {
                    let h = h_of[&p.to_string()];
                    let entry = h_r_map.entry(reg.clone()).or_insert(0.0);
                    if h > *entry {
                        *entry = h;
                    }
                }
            }
            let mut rho_by_pool = serde_json::Map::new();
            for p in &spot_pools {
                let ps = p.to_string();
                let h_p = h_of[&ps];
                let rg = rho_spec.resolve_for_pool(&ps, h_p, h_m);
                let (h_r, rr) = match env.regions.get(&p.zone) {
                    Some(reg) => {
                        let hr = h_r_map.get(reg).copied().unwrap_or(0.0);
                        (hr, rho_region_spec.resolve_for_pool(&ps, h_p, hr))
                    }
                    None => (0.0, 0.0),
                };
                if !(0.0..=1.0).contains(&rg) {
                    return Err(format!("resolved global rho[{ps}] = {rg} outside [0, 1]"));
                }
                if !(0.0..=1.0).contains(&rr) {
                    return Err(format!("resolved region rho[{ps}] = {rr} outside [0, 1]"));
                }
                if h_p == 0.0 && (rg > 0.0 || rr > 0.0) {
                    return Err(format!(
                        "zero-hazard pool {ps} must have rho = 0 (got global={rg}, region={rr})"
                    ));
                }
                if rg * h_m + rr * h_r > h_p * (1.0 + 1e-9) + 1e-12 {
                    return Err(format!(
                        "pool {ps}: rho_g*h_M + rho_r*h_R = {} exceeds h_p = {h_p}",
                        rg * h_m + rr * h_r
                    ));
                }
                rho_by_pool.insert(
                    ps.clone(),
                    json!({
                        "global": typed(rg, &format!("resolved_markets.rho.{ps}.global"))?,
                        "region": typed(rr, &format!("resolved_markets.rho.{ps}.region"))?,
                    }),
                );
            }
            let mut h_r_json = serde_json::Map::new();
            for (reg, &hr) in &h_r_map {
                h_r_json.insert(reg.clone(), typed(hr, &format!("resolved_markets.h_R.{reg}"))?);
            }
            resolved["resolved_markets"] = json!({
                "h_M": typed(h_m, "resolved_markets.h_M")?,
                "h_R": h_r_json,
                "rho": rho_by_pool,
            });
        }
        Ok(resolved)
    }
}

fn number_or(value: Option<&Value>, default: &str, field: &str) -> Result<Json, String> {
    match value {
        None => Ok(json!(default)),
        Some(Value::String(s)) if s == default => Ok(json!(s)),
        Some(Value::Float(x)) => typed(*x, field),
        Some(Value::Integer(n)) => typed(*n as f64, field),
        _ => Err(format!("{field}: expected a number or {default:?}")),
    }
}

/// Resolve the identity of a v3 config, or report the legacy v2 hashes and input snapshot.
pub fn identify(text: &str, base: &Path, cache: &mut ContentCache) -> Result<Resolved, String> {
    let raw: Value = toml::from_str(text).map_err(|e| format!("config_error: {e}"))?;
    let (cfg, raw, engines) = RunConfig::parse_raw(text, raw)?;
    let Some(raw) = raw else {
        return cfg.resolve_v3(base, &engines, cache).map(|(ids, _)| ids);
    };
    cfg.reject_fit_v3_on_v2(base)
        .map_err(|e| format!("config_error: {e}"))?;
    // Same normalization as the run's manifest (arch §8.9): an explicit zero detect_s is no change.
    let raw = without_zero_detect(raw);
    let mut input_copy = raw.clone();
    let mut inputs = BTreeMap::new();
    for (field, kind) in input_fields(&raw) {
        if let Some(Value::String(path)) = at_mut(&mut input_copy, &field) {
            if (field.ends_with(".hardware") && !path.ends_with(".toml"))
                || cfg.shadowed_input(&field)?
            {
                continue;
            }
            let sha256 = cached_content(base, Path::new(path.as_str()), kind, cache)?;
            inputs.insert(field, json!({"kind": kind, "sha256": sha256}));
        }
    }
    let (run_id, env_id, candidate_id) = legacy_ids(&raw);
    Ok(Resolved {
        run_id,
        candidate_id,
        env_id,
        calib_key: None,
        inputs,
        r: serde_json::from_str(&canonical_json(&raw)).map_err(|e| e.to_string())?,
    })
}
