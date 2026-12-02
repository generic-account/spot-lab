//! Run identity (`rep_seed`, canonical ids) and the run's `manifest.json`, `pair` block and
//! summary `event` object.

use super::*;

/// Rep seed (schemas §0.5): `key_hash(seed_base, ["rep", U(i)])`.
pub fn rep_seed(seed_base: u64, rep: u64) -> u64 {
    key_hash(seed_base, &[KeyPart::S("rep"), KeyPart::U(rep)])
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

/// `manifest.json` (schemas §6.2).
pub fn manifest(
    cfg: &RunConfig,
    raw: &toml::Value,
    info: &BuildInfo,
    commits: Value,
    consumed: (u64, u64),
    status: &str,
    pair: Option<&Value>,
) -> Value {
    let section = |k: &str| raw.get(k).cloned().unwrap_or(toml::Value::Table(Default::default()));
    let run_id = id_of(&canonical_json(raw));
    // IL patch 8: a [policy] table's parameters are part of the candidate (ids of runs without
    // one are unchanged).
    let candidate_id = match raw.get("policy") {
        None => id_of(&canonical_json(&section("candidate"))),
        Some(p) => {
            let mut t = toml::map::Map::new();
            t.insert("candidate".into(), section("candidate"));
            t.insert("policy".into(), p.clone());
            id_of(&canonical_json(&toml::Value::Table(t)))
        }
    };
    let mut env = toml::map::Map::new();
    for k in ["environment", "lifecycle", "network", "provider"] {
        env.insert(k.into(), section(k));
    }
    let env_id = id_of(&canonical_json(&toml::Value::Table(env)));
    let components = json!({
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
    let mut m = json!({
        "schema": "run.v2", "run_id": run_id, "experiment": cfg.experiment,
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
