//! Per-role step pricers (AISim or IL's roofline) and speculative-decoding role specs.

use super::*;

/// Per-role AISim step pricers (absent role = IL roofline).
pub type RolePricers = BTreeMap<Role, Arc<dyn StepPricer>>;

/// SPOTLAB: patch 16 (spec). `[roles.<role>.spec]` of `role`, validated; unknown role keys are
/// an error.
pub fn role_spec(cfg: &RunConfig, role: Role) -> Result<Option<crate::driver::config::SpecRole>, String> {
    if let Some(k) = cfg
        .roles
        .keys()
        .find(|k| !matches!(k.as_str(), "aggregated" | "prefill" | "decode"))
    {
        return Err(format!("[roles.{k}]: aggregated | prefill | decode"));
    }
    let Some(s) = cfg.roles.get(&role.to_string()).and_then(|r| r.spec.clone()) else {
        return Ok(None);
    };
    s.to_il().map_err(|e| format!("[roles.{role}.spec] {e}"))?;
    Ok(Some(s))
}

/// Per-role AISim pricers of `[engine]` (`spec` + `systems` per role; a spec file shared by
/// roles is loaded once) and the timing-model label: `"aisim"` when every role has a spec,
/// `"roofline"` when none has. Mixing is an error.
pub fn load_pricers(cfg: &RunConfig, base: &Path) -> Result<(RolePricers, String), String> {
    load_pricers_with(cfg, base, None)
}

#[cfg(feature = "aisim")]
pub(super) fn load_pricers_with(
    cfg: &RunConfig,
    base: &Path,
    engines: Option<&BTreeMap<Role, RoleEngine>>,
) -> Result<(RolePricers, String), String> {
    let mut out = RolePricers::new();
    let mut cache: BTreeMap<(PathBuf, PathBuf), Arc<dyn StepPricer>> = BTreeMap::new();
    let roles = cfg.candidate.roles()?;
    for (role, _) in &roles {
        let re = cfg.role_engine(*role, engines)?;
        match (&re.spec, &re.systems) {
            (Some(spec), Some(systems)) => {
                let key = (resolve(base, spec), resolve(base, systems));
                if !cache.contains_key(&key) {
                    let p = crate::pricer::AisimPricer::from_spec_file(&key.0, &key.1)?;
                    cache.insert(key.clone(), Arc::new(p));
                }
                out.insert(*role, cache[&key].clone());
            }
            (None, None) => {}
            _ => return Err(format!("[engine] role {role} needs both spec and systems (or neither)")),
        }
    }
    label_pricers(out, roles.len())
}

/// Without the `aisim` feature: roofline only (`[engine].spec` is an error).
#[cfg(not(feature = "aisim"))]
pub(super) fn load_pricers_with(
    cfg: &RunConfig,
    _base: &Path,
    engines: Option<&BTreeMap<Role, RoleEngine>>,
) -> Result<(RolePricers, String), String> {
    for (role, _) in cfg.candidate.roles()? {
        if cfg.role_engine(role, engines)?.spec.is_some() {
            return Err("[engine].spec needs the `aisim` feature".into());
        }
    }
    Ok((RolePricers::new(), "roofline".into()))
}

#[cfg_attr(not(feature = "aisim"), allow(dead_code))]
pub(super) fn label_pricers(p: RolePricers, n_roles: usize) -> Result<(RolePricers, String), String> {
    match p.len() {
        0 => Ok((p, "roofline".into())),
        n if n == n_roles => Ok((p, "aisim".into())),
        _ => Err("[engine]: either every role has an AISim spec or none has".into()),
    }
}
