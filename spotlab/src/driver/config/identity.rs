//! Run input verification and versioned identity.

use super::*;
use crate::driver::build::{
    canonical_json, legacy_ids, plan_roles, pool_universe_of, provider_of, RolePlan,
};
use serde::Serialize;
use serde_json::{json, Value as Json};
use spotlab_core::input_id::{content_id, InputKind};
use spotlab_core::{key_hash, KeyPart, PoolKey, ProviderModel};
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

fn typed(value: impl Serialize, field: &str) -> Result<Json, String> {
    let value = Value::try_from(value).map_err(|e| format!("{field}: {e}"))?;
    canonical(&value, field)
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
            let pools = pool_universe_of(self, &plans)?;
            let setup = RunSetup { provider, nominal_lead, plans, pools };
            let r = self.semantic_config(engines, &setup, &inputs)?;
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
        let ids = Resolved {
            run_id: id(&r.to_string()),
            env_id: id(&env.to_string()),
            candidate_id: id(&candidate_identity(&r).to_string()),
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

    fn semantic_config(
        &self,
        engines: &BTreeMap<Role, RoleEngine>,
        setup: &RunSetup,
        inputs: &BTreeMap<String, Json>,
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
            "environment": self.resolved_environment(inputs)?,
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
        Ok(resolved)
    }

    fn resolved_environment(&self, inputs: &BTreeMap<String, Json>) -> Result<Json, String> {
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
        if let Some(rho) = &env.rho {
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
        inputs,
        r: serde_json::from_str(&canonical_json(&raw)).map_err(|e| e.to_string())?,
    })
}
