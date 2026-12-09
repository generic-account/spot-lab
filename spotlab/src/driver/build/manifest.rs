//! Run identity (`rep_seed`, canonical ids) and the run's `manifest.json`, `pair` block and
//! summary `event` object.

use super::*;
use crate::driver::config::RunIdentity;

/// Rep seed (schemas §0.5): `key_hash(seed_base, ["rep", U(i)])`.
pub fn rep_seed(seed_base: u64, rep: u64) -> u64 {
    key_hash(seed_base, &[KeyPart::S("rep"), KeyPart::U(rep)])
}

/// ttft-async-scheduling.md §6: the manifest's single-stage `scheduling` entry (run manifests'
/// engine entries and `--mode ff`), only when the engine opted in to async scheduling; `None`
/// otherwise, so sync manifests stay byte-identical. Requested = effective: unsupported
/// requests are refused at validation, never downgraded.
pub fn scheduling_manifest(s: &inference_lab::config::SchedulerConfig) -> Option<Value> {
    (s.async_scheduling == Some(true)).then(|| {
        json!({
            "mode": "async", "requested": "async", "queue_depth": 2,
            "async_stop": s.async_stop().name(),
            "label": "vLLM 0.32-class async scheduling (max_concurrent_batches = 2): a request \
                      that misses a formation waits for the batch already queued; compute only, \
                      zero-time host launch",
        })
    })
}

/// Sorted-key JSON of a TOML value (the canonical form hashed into ids, schemas §5).
pub fn canonical_json(v: &toml::Value) -> String {
    fn conv(v: &toml::Value) -> Value {
        match v {
            toml::Value::String(s) => json!(s),
            toml::Value::Integer(i) => json!(i),
            toml::Value::Float(f) => json!(f),
            toml::Value::Boolean(b) => json!(b),
            toml::Value::Datetime(d) => json!(d.to_string()),
            toml::Value::Array(a) => Value::Array(a.iter().map(conv).collect()),
            toml::Value::Table(t) => {
                let mut m = serde_json::Map::new();
                let mut keys: Vec<_> = t.keys().collect();
                keys.sort();
                for k in keys {
                    m.insert(k.clone(), conv(&t[k]));
                }
                Value::Object(m)
            }
        }
    }
    // serde_json's default Map is a BTreeMap: keys serialize sorted.
    conv(v).to_string()
}

pub(super) fn id_of(s: &str) -> String {
    format!("{:016x}", key_hash(0, &[KeyPart::S(s)]))
}

/// The run's candidate id: `[candidate]`, plus `[policy]` when present (IL patch 8 migration
/// parameters), plus the speculation of each role that speculates as `candidate.spec =
/// {role: "<method>-<nextn>"}` (the planner's `spec` axis value; review M4). Ids of runs
/// without `[policy]` or `[roles.*.spec]` are unchanged; this equals the planner's candidate
/// key.
pub fn candidate_id(raw: &toml::Value) -> String {
    let mut cand = raw
        .get("candidate")
        .cloned()
        .unwrap_or(toml::Value::Table(Default::default()));
    let spec: toml::map::Map<String, toml::Value> = raw
        .get("roles")
        .and_then(toml::Value::as_table)
        .into_iter()
        .flatten()
        .filter_map(|(role, t)| {
            let s = t.get("spec")?;
            let method = s.get("method")?.as_str()?;
            let nextn = s.get("nextn")?.as_integer()?;
            Some((role.clone(), toml::Value::String(format!("{method}-{nextn}"))))
        })
        .collect();
    if !spec.is_empty() {
        if let toml::Value::Table(t) = &mut cand {
            t.insert("spec".into(), toml::Value::Table(spec));
        }
    }
    // SPOTLAB: PP package 3/6. Configured PP roles add their `[roles.<role>.pp]` table as
    // written (inputs and `expect`): `{"candidate", ["policy"], "roles": {role: {"pp": table}}}`
    // (planner `_id_table`). Legacy and PP1 ids are unchanged.
    let pp: toml::map::Map<String, toml::Value> = raw
        .get("roles")
        .and_then(toml::Value::as_table)
        .into_iter()
        .flatten()
        .filter_map(|(role, t)| {
            let table = t.get("pp")?.clone();
            let mut m = toml::map::Map::new();
            m.insert("pp".into(), table);
            Some((role.clone(), toml::Value::Table(m)))
        })
        .collect();
    if raw.get("policy").is_none() && pp.is_empty() {
        return id_of(&canonical_json(&cand));
    }
    let mut t = toml::map::Map::new();
    t.insert("candidate".into(), cand);
    if let Some(p) = raw.get("policy") {
        t.insert("policy".into(), p.clone());
    }
    if !pp.is_empty() {
        t.insert("roles".into(), toml::Value::Table(pp));
    }
    id_of(&canonical_json(&toml::Value::Table(t)))
}

pub(in crate::driver) fn legacy_ids(raw: &toml::Value) -> (String, String, String) {
    let section = |k: &str| raw.get(k).cloned().unwrap_or(toml::Value::Table(Default::default()));
    let run_id = id_of(&canonical_json(raw));
    let candidate_id = candidate_id(raw);
    let mut env = toml::map::Map::new();
    for k in ["environment", "lifecycle", "network", "provider"] {
        env.insert(k.into(), section(k));
    }
    let env_id = id_of(&canonical_json(&toml::Value::Table(env)));
    (run_id, env_id, candidate_id)
}

/// `manifest.json` (schemas §6.2).
pub fn manifest(
    cfg: &RunConfig,
    identity: &RunIdentity,
    info: &BuildInfo,
    commits: Value,
    consumed: (u64, u64),
    status: &str,
    pair: Option<&Value>,
) -> Value {
    let (schema, run_id, env_id, candidate_id) = match identity {
        RunIdentity::V2(raw) => {
            let (run_id, env_id, candidate_id) = legacy_ids(raw);
            ("run.v2", run_id, env_id, candidate_id)
        }
        RunIdentity::V3(ids) => (
            "run.v3", ids.run_id.clone(), ids.env_id.clone(), ids.candidate_id.clone(),
        ),
    };
    let mut components = json!({
        "workload": info.workload,
        "process": info.environment["process"],
        "victim": cfg.environment.victim,
        "availability": info.environment["availability"],
        "provider": { "file": cfg.provider, "discount": cfg.environment.discount,
                      "notice_override": cfg.environment.notice.as_ref().map(|n| json!({"lead_s": n.lead_s, "p_zero": n.p_zero})) },
        "policy": info.policy,
        "replace_at": cfg.candidate.replace_at,
        "weight_load": info.weight_load,
        "engine": info.engines,
        "flow_sharing": info.flow_sharing,
        "handoff": info.handoff,
    });
    // Resolved overprovision_fallback parameters, only when `[policy]` gives any (§4.4).
    if cfg.policy.any_opf_key() {
        if let Ok(o) = cfg.opf_params() {
            components["opf"] = serde_json::to_value(o).unwrap_or(Value::Null);
        }
    }
    if let RunIdentity::V3(ids) = identity {
        let provider = &mut components["provider"];
        if let Some(pricing) = ids.r.get("pricing") {
            provider["pricing"] = pricing.clone();
            let input_digests: BTreeMap<_, _> = ids.inputs.iter()
                .filter(|(field, _)| field.starts_with("pricing."))
                .map(|(field, input)| (field, &input["sha256"]))
                .collect();
            if !input_digests.is_empty() {
                provider["input_digests"] = json!(input_digests);
            }
        }
        if let Some(t0) = ids.r.get("t0_utc") {
            provider["t0_utc"] = t0.clone();
        }
    }
    let mut m = json!({
        "schema": schema, "run_id": run_id, "experiment": cfg.experiment,
        "candidate_id": candidate_id, "env_id": env_id, "mode": cfg.mode, "rep": cfg.rep,
        "split": cfg.split, "commits": commits, "il_patches": IL_PATCHES,
        "timing_keys": [], "router": info.router, "components": components,
        "pool_universe": info.pool_universe.iter().map(|p| p.to_string()).collect::<Vec<_>>(),
        "seeds": { "run": info.rep_seed, "seed_base": cfg.seed_base },
        "consumed": { "pool_events": consumed.0, "releases": consumed.1 },
        "status": status,
        "warnings": info.warnings,
    });
    if let Some(p) = pair {
        m["pair"] = p.clone();
    }
    m
}

/// The manifest `pair` block of an event-conditioned run (schemas §6.2), or `None` for other
/// modes. Values come from `[pair]` where given, else from the run: the arm is `event` iff the
/// process is `event_conditioned`; `k`, `t0_index` (= j) and `t0_s` from the injected shock;
/// `cost_window` = the run's costed window `[t_warm, t_end)` (the planner sets it to
/// `[t₀ − H_refund, t₀ + h_rec]`); `victim_ages_s` = the ages drawn for the shock's victims.
pub fn pair_block(cfg: &RunConfig, info: &BuildInfo, victim_ages: &[f64]) -> Result<Option<Value>, String> {
    if cfg.mode != "event_conditioned" {
        if cfg.pair.is_some() {
            return Err(format!("[pair] given in mode {:?}", cfg.mode));
        }
        return Ok(None);
    }
    let p = cfg.pair.clone().unwrap_or_default();
    let pc = &cfg.environment.process;
    let is_event = pc.name == "event_conditioned";
    let arm = p.arm.clone().unwrap_or_else(|| if is_event { "event" } else { "base" }.into());
    match (arm.as_str(), is_event) {
        ("event", true) | ("base", false) => {}
        ("event", false) => return Err("[pair].arm = \"event\" needs process event_conditioned".into()),
        ("base", true) => return Err("[pair].arm = \"base\" with an injected event".into()),
        (a, _) => return Err(format!("[pair].arm {a:?}: expected \"base\" or \"event\"")),
    }
    let proc_t0 = info.environment["process"]["t0_s"].as_f64();
    if is_event {
        let clash = |what: &str, a: Option<f64>, b: Option<f64>| match (a, b) {
            (Some(x), Some(y)) if x.total_cmp(&y) != std::cmp::Ordering::Equal => {
                Err(format!("[pair].{what} {x} != process {what} {y}"))
            }
            _ => Ok(()),
        };
        clash("k", p.k.map(f64::from), pc.k.map(f64::from))?;
        clash("t0_index", p.t0_index.map(f64::from), Some(f64::from(pc.j)))?;
        clash("t0_s", p.t0_s, proc_t0)?;
    }
    let k = p.k.or(if is_event { pc.k } else { None });
    let t0_index = p.t0_index.or(if is_event { Some(pc.j) } else { None });
    let t0 = p.t0_s.or(if is_event { proc_t0 } else { None });
    let h_rec = p.h_rec_s.or(t0.map(|t| cfg.windows.t_end_s - t));
    Ok(Some(json!({
        "pair_id": p.pair_id, "arm": arm, "k": k, "t0_s": t0, "t0_index": t0_index,
        "victim_ages_s": victim_ages, "cost_window": [cfg.windows.t_warm_s, cfg.windows.t_end_s],
        "h_rec_s": h_rec, "recovery_end_s": t0.zip(h_rec).map(|(t, h)| t + h),
    })))
}

/// `summary.json` `event` object of an event-conditioned run: this arm's data for the planner's
/// paired ΔC / Δmetrics (arch §6.4) — the pair block, the injected shock's victims, and the
/// arm's additive components over the cost window (= the run's costed window).
pub fn event_summary(pair: &Value, summary: &Value, victims: &[(spotlab_core::InstanceId, f64)]) -> Value {
    let n_slo: serde_json::Map<String, Value> = summary["slo"]
        .as_object()
        .map(|m| m.iter().map(|(k, v)| (k.clone(), v["n_slo"].clone())).collect())
        .unwrap_or_default();
    json!({
        "pair_id": pair["pair_id"], "arm": pair["arm"], "k": pair["k"], "t0_s": pair["t0_s"],
        "t0_index": pair["t0_index"], "cost_window": pair["cost_window"],
        "recovery_end_s": pair["recovery_end_s"],
        "victims": victims.iter().map(|(i, a)| json!({ "instance": i.0, "age_s": a })).collect::<Vec<_>>(),
        "cost": summary["bill"]["total"], "bill": summary["bill"],
        "n_counted": summary["n_counted"], "n_slo": n_slo,
        "completed_units": summary["completed_units"], "delivered_tokens": summary["delivered_tokens"],
        "completed_tokens": summary["completed_tokens"],
    })
}

#[cfg(test)]
mod tests {
    use super::candidate_id;

    const CAND: &str = r#"
[candidate]
policy = "drain"
[candidate.aggregated]
instance_type = "p5.48xlarge"
tp = 1
replicas = 8
spot_fraction = 1.0
"#;

    const SPEC: &str = r#"
[roles.aggregated.spec]
method = "eagle3"
nextn = 3
acceptance = [0.8, 0.5, 0.3]
draft_checkpoint = "x"
"#;

    /// Review M4: `[roles.*.spec]` is part of the candidate id (as the planner's `spec` axis
    /// value); ids without it are unchanged. Expected values are the planner's
    /// `tools.planner.ids.id_of` of the same tables (`_id_table`).
    #[test]
    fn candidate_id_hashes_role_spec_like_the_planner() {
        let plain: toml::Value = toml::from_str(CAND).unwrap();
        assert_eq!(candidate_id(&plain), "895cd94d0623725c");
        let spec: toml::Value = toml::from_str(&format!("{CAND}{SPEC}")).unwrap();
        assert_eq!(candidate_id(&spec), "4b21406856afd1c5");
        // Acceptance and checkpoint are not part of the identity (the axis value is).
        let other: toml::Value =
            toml::from_str(&format!("{CAND}{}", SPEC.replace("0.8, 0.5", "0.9, 0.1"))).unwrap();
        assert_eq!(candidate_id(&other), candidate_id(&spec));
        let ngram: toml::Value =
            toml::from_str(&format!("{CAND}{}", SPEC.replace("eagle3", "ngram"))).unwrap();
        assert_ne!(candidate_id(&ngram), candidate_id(&spec));
    }

    /// arch §8.9: an explicit `[policy] detect_s = 0` leaves the run, environment and candidate
    /// ids unchanged, alone (the `[policy]` table goes) or beside other policy keys; a non-zero
    /// value changes the run and candidate ids.
    #[test]
    fn zero_detect_s_leaves_v2_ids_unchanged() {
        use crate::driver::config::without_zero_detect;
        let ids = |text: &str| {
            let raw: toml::Value = toml::from_str(text).unwrap();
            super::legacy_ids(&without_zero_detect(raw))
        };
        let plain = ids(CAND);
        assert_eq!(ids(&format!("{CAND}[policy]\ndetect_s = 0.0\n")), plain);
        assert_eq!(ids(&format!("{CAND}[policy]\ndetect_s = 0\n")), plain);
        let mig = format!("{CAND}[policy]\nname = \"migrate_all\"\n");
        assert_eq!(ids(&format!("{mig}detect_s = 0.0\n")), ids(&mig));
        let d5 = ids(&format!("{CAND}[policy]\ndetect_s = 5.0\n"));
        assert_ne!(d5.0, plain.0);
        assert_eq!(d5.1, plain.1);
        assert_ne!(d5.2, plain.2);
    }

    /// ttft-async-scheduling.md §6: v2 ids see the async knobs in normal form: an explicit
    /// `async_scheduling = false` hashes like an absent key, `true` like `true` with
    /// `async_stop = "eos"`; `max_tokens` is a different run.
    #[test]
    fn async_scheduling_spellings_share_v2_ids() {
        use crate::driver::config::without_zero_detect;
        let ids = |sched: &str| {
            let text = format!("[engine]\nmodel = \"m\"\n[engine.scheduler]\nmax_num_seqs = 8\n{sched}{CAND}");
            let raw: toml::Value = toml::from_str(&text).unwrap();
            super::legacy_ids(&without_zero_detect(raw))
        };
        assert_eq!(ids("async_scheduling = false\n"), ids(""));
        let on = ids("async_scheduling = true\n");
        assert_ne!(on.0, ids("").0);
        assert_eq!(on, ids("async_scheduling = true\nasync_stop = \"eos\"\n"));
        assert_ne!(on.0, ids("async_scheduling = true\nasync_stop = \"max_tokens\"\n").0);
        // A scheduler table emptied by dropping an explicit `false` goes too (as `[policy]`);
        // one that was already empty stays as written.
        let role = |extra: &str| {
            let text = format!("[engine]\nmodel = \"m\"\n[engine.scheduler]\nmax_num_seqs = 8\n{extra}{CAND}");
            super::legacy_ids(&without_zero_detect(toml::from_str(&text).unwrap()))
        };
        let plain = role("[engine.decode]\nkv_blocks = 9\n");
        assert_eq!(role("[engine.decode]\nkv_blocks = 9\n[engine.decode.scheduler]\nasync_scheduling = false\n"), plain);
        assert_ne!(role("[engine.decode]\nkv_blocks = 9\n[engine.decode.scheduler]\n"), plain);
        let lone = |sched: &str| {
            let text = format!("[engine]\nmodel = \"m\"\n{sched}{CAND}");
            super::legacy_ids(&without_zero_detect(toml::from_str(&text).unwrap()))
        };
        assert_eq!(lone("[engine.scheduler]\nasync_scheduling = false\n"), lone(""));
    }
}
