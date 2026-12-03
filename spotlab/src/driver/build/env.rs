//! The environment process (regime-compound, windowed, trace replay, event-conditioned,
//! scripted) and `refstats`.

use super::*;

/// `spotlab-refstats` (schema `refstats.v1`): [`spotlab_core::env::reference_stats`] over the
/// run's environment process and victim model and the candidate's warm-start fleet slots (the
/// ones `spotlab-run` builds, warm-start age = refund horizon + 1 s), keyed by the rep seed.
/// Environment-only: no engine, workload or hardware is built. `raw` is the parsed run TOML
/// (`run_config_hash` = the manifest `run_id` of the same file).
pub fn refstats(
    cfg: &RunConfig,
    raw: &toml::Value,
    base: &Path,
    horizon_s: f64,
    replace_delay_s: f64,
) -> Result<Value, String> {
    let seed = rep_seed(cfg.seed_base, cfg.rep);
    let (provider, nominal_lead) = provider_of(cfg, base)?;
    let plans = plan_roles(cfg, &provider.catalog)?;
    let fleet = fleet_of(cfg, &plans)?;
    let universe = pool_universe_of(cfg, &plans)?;
    let age = provider.billing.refund_horizon_s() + 1.0;
    let slots = warm_slots(
        &fleet,
        |r| plans.iter().find(|p| p.role == r).map(|p| p.ty.name.clone()),
        &cfg.zone,
        age,
    )?;
    let EnvParts {
        mut env,
        mut victim,
        ..
    } = build_environment(cfg, base, seed, nominal_lead, &universe, &pool_counts(&slots))?;
    let st = spotlab_core::env::reference_stats(
        env.as_mut(),
        victim.as_mut(),
        &slots,
        replace_delay_s,
        horizon_s,
        seed,
    )
    .map_err(|e| e.to_string())?;
    Ok(json!({
        "schema": "refstats.v1",
        "run_config_hash": id_of(&canonical_json(raw)),
        "horizon_s": horizon_s,
        "replace_delay_s": replace_delay_s,
        "fleet": slots.iter().map(|s| json!({
            "pool": s.pool.to_string(), "key_ns": s.key_ns.to_string(), "slot": s.slot,
        })).collect::<Vec<_>>(),
        "r_k_per_s": st.r_k.iter().map(|(k, r)| (k.to_string(), json!(r))).collect::<serde_json::Map<_, _>>(),
        "age_at_kill_s": st.age_at_kill_s,
        "compositions_by_k": st.compositions.iter().map(|(k, v)| (k.to_string(), json!(v.iter().map(|c| json!({
            "composition": c.pools.iter().map(|(p, n)| (p.to_string(), json!(n))).collect::<serde_json::Map<_, _>>(),
            "count": c.count,
        })).collect::<Vec<_>>()))).collect::<serde_json::Map<_, _>>(),
        "realized_h_per_instance_day": st.realized_h.iter().map(|(p, h)| (p.to_string(), json!(h))).collect::<serde_json::Map<_, _>>(),
    }))
}

/// Event-conditioned runs (`process = event_conditioned`): the injected shock and the sorted
/// stationary age-at-kill sample (`age_samples_s`, or `age_file`: a JSON list or an object with
/// `age_at_kill_s`, e.g. `reference_stats` output). `None` without a sample: victims keep their
/// warm-start age (never refund-eligible).
pub(super) fn ec_ages(cfg: &RunConfig, base: &Path, seed: u64) -> Result<Option<EcAges>, String> {
    let pc = &cfg.environment.process;
    if pc.name != "event_conditioned" {
        return Ok(None);
    }
    let mut ages = pc.age_samples_s.clone();
    if let Some(f) = &pc.age_file {
        let path = resolve(base, f);
        let v: Value = serde_json::from_str(
            &std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?,
        )
        .map_err(|e| format!("{}: {e}", path.display()))?;
        let list = v.get("age_at_kill_s").unwrap_or(&v);
        let list = list
            .as_array()
            .ok_or_else(|| format!("{}: expected a list of ages or age_at_kill_s", path.display()))?;
        for x in list {
            ages.push(x.as_f64().ok_or_else(|| format!("{}: age {x} is not a number", path.display()))?);
        }
    }
    if ages.is_empty() {
        return Ok(None);
    }
    if ages.iter().any(|a| !(a.is_finite() && *a >= 0.0)) {
        return Err("event_conditioned ages must be finite and >= 0".into());
    }
    ages.sort_by(f64::total_cmp);
    let k = pc.k.ok_or("event_conditioned needs process.k")?;
    Ok(Some(EcAges {
        event_id: spotlab_core::EventId(spotlab_core::env::ec_event_id(seed, k, pc.j)),
        k,
        j: pc.j,
        sorted_ages: ages,
    }))
}

/// Observed victim compositions given k from the event arm's reference statistics
/// (`process.age_file` with `compositions_by_k`, refstats.v1): `(composition, count)` in file
/// order. `None` when there is no file or it carries no compositions.
pub(super) fn ec_observed_compositions(
    age_file: Option<&Path>,
    base: &Path,
    k: u32,
) -> Result<Option<Vec<(BTreeMap<PoolKey, u32>, f64)>>, String> {
    let Some(f) = age_file else { return Ok(None) };
    let path = resolve(base, f);
    let v: Value = serde_json::from_str(
        &std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?,
    )
    .map_err(|e| format!("{}: {e}", path.display()))?;
    let Some(by_k) = v.get("compositions_by_k").and_then(Value::as_object) else {
        return Ok(None);
    };
    let mut out = Vec::new();
    for c in by_k.get(&k.to_string()).and_then(Value::as_array).into_iter().flatten() {
        let comp = c
            .get("composition")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("{}: composition entry {c} malformed", path.display()))?
            .iter()
            .map(|(p, n)| {
                let n = n.as_u64().ok_or_else(|| format!("{}: count {n}", path.display()))?;
                Ok((parse_pool(p)?, n as u32))
            })
            .collect::<Result<BTreeMap<_, _>, String>>()?;
        let w = c.get("count").and_then(Value::as_f64).unwrap_or(0.0);
        out.push((comp, w));
    }
    Ok(Some(out))
}

/// The environment components of a run (arch §5.2), all from `spotlab_core::env` except the
/// test-only `scripted` process.
pub struct EnvParts {
    pub env: Box<dyn EnvironmentProcess>,
    pub victim: Box<dyn VictimModel>,
    pub availability: Box<dyn Availability>,
    /// Manifest `components.process` / `components.availability`.
    pub info: Value,
}

pub(super) fn parse_pool(s: &str) -> Result<PoolKey, String> {
    s.parse::<PoolKey>().map_err(|e| format!("pool {s:?}: {e}"))
}

pub(super) fn to_json<T: serde::Serialize>(v: &T) -> Result<Value, String> {
    serde_json::to_value(v).map_err(|e| e.to_string())
}

/// Builds the eviction process, victim mapping and availability model of `[environment]`
/// (see the `run.v2` docs in [`crate::driver::config`]). `universe` is the run's sorted pool universe;
/// `fleet_pools` the warm-start fleet slots per pool (event-conditioned composition checks).
pub fn build_environment(
    cfg: &RunConfig,
    base: &Path,
    seed: u64,
    nominal_lead_s: f64,
    universe: &[PoolKey],
    fleet_pools: &BTreeMap<PoolKey, u32>,
) -> Result<EnvParts, String> {
    let e = &cfg.environment;
    let pc = &e.process;
    let name = pc.name.as_str();
    // Keys of one process given to another are configuration errors, not silently ignored.
    let misplaced = |keys_given: bool, owner: &str| -> Result<(), String> {
        if keys_given && name != owner {
            return Err(format!(
                "[environment]: keys of process {owner:?} given with process {name:?}"
            ));
        }
        Ok(())
    };
    misplaced(
        e.h_per_instance_day.is_some()
            || !e.h_by_pool.is_empty()
            || e.shape.is_some()
            || e.regime_chain.is_some()
            || e.rho.is_some()
            || e.market_h_per_instance_day.is_some()
            || e.shock_severity_shared
            || pc.fit.is_some(),
        "regime_compound_k2",
    )?;
    misplaced(
        pc.file.is_some()
            || !pc.pool_map.is_empty()
            || !pc.files.is_empty()
            || pc.semantics.is_some()
            || pc.binning.is_some()
            || pc.t_offset_s != 0.0,
        "trace",
    )?;
    misplaced(
        pc.k.is_some()
            || pc.j != 0
            || pc.t0_s.is_some()
            || !pc.composition.is_empty()
            || !pc.age_samples_s.is_empty()
            || pc.age_file.is_some(),
        "event_conditioned",
    )?;
    misplaced(!pc.events.is_empty(), "scripted")?;
    if let Some(r) = &e.per_type_hazard_ratio {
        if r.get("mode").and_then(|m| m.as_str()) != Some("equal") {
            return Err(format!(
                "per_type_hazard_ratio {r}: only {{ mode = \"equal\" }}; resolve other ratios \
                 into h_by_pool"
            ));
        }
    }
    let in_universe = |p: &PoolKey, what: &str| -> Result<(), String> {
        if universe.binary_search(p).is_err() {
            return Err(format!(
                "{what} pool {p} is not in the pool universe (missing pool_map entry?)"
            ));
        }
        Ok(())
    };

    let mut fit_unavail: Option<UnavailFallback> = None;
    let (env, mut pinfo): (Box<dyn EnvironmentProcess>, Value) = match name {
        "none" => (
            Box::new(ScriptedEnvironment::new(Vec::new())),
            json!({ "name": "none" }),
        ),
        "scripted" => (
            Box::new(ScriptedEnvironment::new(pc.events.clone())),
            json!({ "name": "scripted", "n_events": pc.events.len() }),
        ),
        "trace" => {
            let mut specs: Vec<(PathBuf, BTreeMap<String, String>)> = Vec::new();
            match &pc.file {
                Some(f) => specs.push((f.clone(), pc.pool_map.clone())),
                None if !pc.pool_map.is_empty() => {
                    return Err("trace: pool_map without file (use files = [...])".into())
                }
                None => {}
            }
            specs.extend(pc.files.iter().map(|f| (f.file.clone(), f.pool_map.clone())));
            if specs.is_empty() {
                return Err("trace process needs file or files".into());
            }
            let off = pc.t_offset_s;
            if !(off >= 0.0 && off.is_finite()) {
                return Err(format!("trace: t_offset_s {off} must be finite and >= 0"));
            }
            let mut loaded = Vec::new();
            let mut files = Vec::new();
            for (f, map) in specs {
                let path = resolve(base, &f);
                let mut tf = TraceFile::load(&path)
                    .map_err(|err| format!("{}: {err}", path.display()))?;
                let conv = tf.meta.conversion.clone().unwrap_or_default();
                for (want, have, what) in [
                    (&pc.semantics, &conv.semantics, "semantics"),
                    (&pc.binning, &conv.binning, "binning"),
                ] {
                    if want.is_some() && want != have {
                        return Err(format!(
                            "{}: conversion {what} {have:?} != configured {want:?}",
                            path.display()
                        ));
                    }
                }
                let n_file = tf.events.len();
                if off > 0.0 {
                    tf.events.retain(|ev| ev.t >= off);
                    for ev in &mut tf.events {
                        ev.t -= off;
                    }
                }
                let pmap = map
                    .iter()
                    .map(|(k, v)| Ok((k.clone(), parse_pool(v)?)))
                    .collect::<Result<BTreeMap<_, _>, String>>()?;
                files.push(json!({
                    "file": f, "pool_map": map, "semantics": conv.semantics,
                    "binning": conv.binning, "m_target": conv.m_target,
                    "duration_s": tf.meta.duration_s, "events_in_file": n_file,
                    "events_replayed": tf.events.len(),
                    "meta_realized_hazard_per_instance_day": tf.meta.realized_hazard_per_instance_day,
                }));
                loaded.push((tf, pmap));
            }
            let tr = TraceReplay::new(loaded).map_err(|err| err.to_string())?;
            for p in tr.pools() {
                in_universe(p, "trace")?;
            }
            (
                Box::new(tr),
                json!({ "name": "trace", "t_offset_s": off, "files": files }),
            )
        }
        "regime_compound_k2" => {
            let fp = pc
                .fit
                .as_ref()
                .ok_or("regime_compound_k2 needs process.fit (an env.fit.v2 file)")?;
            let path = resolve(base, fp);
            let fit = FitV2::load(&path).map_err(|err| format!("{}: {err}", path.display()))?;
            if fit.model != "regime_compound_k2" {
                return Err(format!("{}: model {:?}", path.display(), fit.model));
            }
            let mut spec = RegimeCompoundSpec::from_fit(
                &fit,
                universe.to_vec(),
                &e.shape.clone().unwrap_or_default(),
                e.h_per_instance_day,
            )
            .map_err(|err| err.to_string())?;
            for (k, v) in &e.h_by_pool {
                let p = parse_pool(k)?;
                in_universe(&p, "h_by_pool")?;
                spec.h_by_pool.insert(p, *v);
            }
            if let Some(m) = e.regime_chain {
                spec.regime_chain = m;
            }
            spec.rho = match &e.rho {
                None => Rho::default(),
                Some(toml::Value::Float(x)) => Rho::Value(*x),
                Some(toml::Value::Integer(x)) => Rho::Value(*x as f64),
                Some(toml::Value::String(s)) if s == "max" => Rho::Max,
                Some(toml::Value::Table(t)) => Rho::PerPool(
                    t.iter()
                        .map(|(k, v)| {
                            let x = v
                                .as_float()
                                .or_else(|| v.as_integer().map(|i| i as f64))
                                .ok_or_else(|| format!("rho.{k}: not a number"))?;
                            Ok((parse_pool(k)?, x))
                        })
                        .collect::<Result<_, String>>()?,
                ),
                Some(v) => return Err(format!("rho {v}: number, \"max\" or a pool table")),
            };
            spec.market_h_per_instance_day = e.market_h_per_instance_day;
            spec.shock_severity_shared = e.shock_severity_shared;
            let rc = RegimeCompound::new(spec.clone(), seed).map_err(|err| err.to_string())?;
            fit_unavail = Some(
                UnavailFallback::from_fit(fit.params.unavailable.as_ref())
                    .map_err(|err| err.to_string())?,
            );
            let info = json!({
                "name": "regime_compound_k2", "fit": fp, "fitted_on": fit.fitted_on,
                "h_estimate_per_instance_day_fit": fit.h_estimate_per_instance_day,
                "spec": to_json(&spec)?,
                "market_h_per_instance_day": rc.market_hazard_per_instance_day(),
            });
            (Box::new(rc), info)
        }
        "event_conditioned" => {
            let k = pc.k.ok_or("event_conditioned needs process.k")?;
            // Victim composition given k (arch §6.4; review finding 2): explicit, else drawn
            // (keyed `ec_victims`, CRN per (k, j)) from the reference statistics' observed
            // cluster compositions, else, with a single exposed spot pool, all k there.
            let (comp, comp_from): (BTreeMap<PoolKey, u32>, &str) = if !pc.composition.is_empty() {
                let c = pc
                    .composition
                    .iter()
                    .map(|(p, n)| Ok((parse_pool(p)?, *n)))
                    .collect::<Result<_, String>>()?;
                (c, "config")
            } else if let Some(opts) = ec_observed_compositions(pc.age_file.as_deref(), base, k)? {
                let c = spotlab_core::env::ec_pick_composition(seed, k, pc.j, &opts).ok_or_else(|| {
                    format!(
                        "event_conditioned k = {k}: the reference statistics observed no shock \
                         cluster with k victims"
                    )
                })?;
                (c.clone(), "refstats")
            } else {
                let spot: Vec<&PoolKey> = fleet_pools
                    .keys()
                    .filter(|p| p.market == Market::Spot)
                    .collect();
                match spot.as_slice() {
                    [p] => ([((*p).clone(), k)].into_iter().collect(), "single_spot_pool"),
                    _ => {
                        return Err(format!(
                            "event_conditioned k = {k}: the fleet has {} spot pools; give \
                             process.composition or an age_file with compositions_by_k \
                             (spotlab-refstats)",
                            spot.len()
                        ))
                    }
                }
            };
            for (p, n) in &comp {
                in_universe(p, "event_conditioned composition")?;
                if p.market != Market::Spot {
                    return Err(format!(
                        "event_conditioned composition: pool {p} is not a spot pool"
                    ));
                }
                let have = fleet_pools.get(p).copied().unwrap_or(0);
                if *n > have {
                    return Err(format!(
                        "event_conditioned composition: pool {p} has {have} exposed spot \
                         instances, fewer than its {n} victims (k = {k})"
                    ));
                }
            }
            let t0 = pc.t0_s.unwrap_or_else(|| {
                ec_t0(seed, k, pc.j, cfg.windows.t_warm_s, cfg.windows.t_end_s)
            });
            let ec = EventConditioned::new(seed, k, pc.j, t0, &comp).map_err(|err| err.to_string())?;
            let info = json!({
                "name": "event_conditioned", "k": k, "j": pc.j, "t0_s": t0,
                "event_id": spotlab_core::env::ec_event_id(seed, k, pc.j),
                "composition": comp.iter().map(|(p, n)| (p.to_string(), json!(n))).collect::<serde_json::Map<_, _>>(),
                "composition_from": comp_from,
            });
            (Box::new(ec), info)
        }
        other => return Err(format!("environment process {other:?} not supported")),
    };
    let declared: serde_json::Map<String, Value> = universe
        .iter()
        .map(|p| {
            (
                p.to_string(),
                json!(env.declared_hazard_per_instance_day(p)),
            )
        })
        .collect();
    pinfo["declared_hazard_per_instance_day"] = Value::Object(declared);

    let victim: Box<dyn VictimModel> = match e.victim.as_str() {
        "fraction" => Box::new(FractionVictim),
        "count" => Box::new(CountVictim),
        v => return Err(format!("victim model {v:?}: expected \"fraction\" or \"count\"")),
    };
    let (availability, ainfo): (Box<dyn Availability>, Value) = match e.availability.as_str() {
        "always" => {
            if e.unavailable.is_some() || e.launch.is_some() || e.availability_window_start.is_some() {
                return Err(
                    "availability \"always\" takes no unavailable / launch / availability_window_start keys"
                        .into(),
                );
            }
            (Box::new(AlwaysAvailable), json!({ "name": "always" }))
        }
        "windowed" => {
            let fallback = match &e.unavailable {
                None => UnavailFallback::None,
                Some(u) => match (u.from_fit, &u.samples_s) {
                    (true, None) => fit_unavail.clone().ok_or(
                        "unavailable.from_fit needs a regime_compound_k2 process (its fit)",
                    )?,
                    (false, Some(s)) => UnavailFallback::Empirical(s.clone()),
                    (false, None) => UnavailFallback::None,
                    (true, Some(_)) => {
                        return Err("unavailable: from_fit and samples_s are exclusive".into())
                    }
                },
            };
            let (spot, on_demand, respect_cap) = match &e.launch {
                Some(l) => (l.spot, l.on_demand, l.respect_cap),
                None => Default::default(),
            };
            let window_start = e
                .availability_window_start
                .as_deref()
                .map(str::parse::<WindowStart>)
                .transpose()?
                .unwrap_or_default();
            let spec = WindowedSpec {
                nominal_lead_s,
                window_start,
                fallback,
                spot,
                on_demand,
                respect_cap: e.launch.is_none() || respect_cap,
                // Episode windows (`unavailable.params`) are wired by WP R2.
                params: None,
                od_in_spot_window: None,
            };
            let costed = (cfg.windows.t_warm_s, cfg.windows.t_end_s);
            let w = Windowed::new(spec.clone(), seed, costed).map_err(|err| err.to_string())?;
            (
                Box::new(w),
                json!({ "name": "windowed", "window_start": to_json(&window_start)?, "spec": to_json(&spec)? }),
            )
        }
        a => return Err(format!("availability model {a:?}: expected \"windowed\" or \"always\"")),
    };
    Ok(EnvParts {
        env,
        victim,
        availability,
        info: json!({ "process": pinfo, "availability": ainfo }),
    })
}
