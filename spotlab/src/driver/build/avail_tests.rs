//! Availability WP R2 (docs/design/availability.md §4.1, §4.4, §7): the run config of P2's
//! fixture parses, params integrity and resolution, and the finite-bound config errors.

use super::*;
use crate::driver::config::{ProbeS, RunConfig};
use crate::policy::{OpfParams, Rebalance};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

/// P2's complete emitted run.v2 (§4.0), with `<REPO>` substituted back (the one normalization).
fn fixture_text() -> String {
    let t = std::fs::read_to_string(repo().join("tools/tests/fixtures/avail_run_v4.toml")).unwrap();
    t.replace("<REPO>", repo().to_str().unwrap())
}

fn fixture() -> RunConfig {
    RunConfig::from_toml_str(&fixture_text()).unwrap()
}

fn universe(cfg: &RunConfig) -> Vec<PoolKey> {
    let mut u: Vec<PoolKey> = cfg.pool_universe.iter().map(|p| p.parse().unwrap()).collect();
    u.sort();
    u
}

fn env_of(cfg: &RunConfig) -> Result<EnvParts, String> {
    build_environment(cfg, &repo(), rep_seed(cfg.seed_base, cfg.rep), 120.0, &universe(cfg), &BTreeMap::new())
}

/// R2 review major 1: a scripted `cap_to` event in a pool without a set (a universe on-demand
/// pool) is accepted, since `cap_to` never triggers; a sampled-duration event there is refused.
#[test]
fn scripted_cap_to_in_unmapped_pool_is_accepted() {
    use spotlab_core::{EventId, PoolEvent, Severity};
    let cfg = fixture();
    let u = cfg.environment.unavailable.as_ref().unwrap();
    let od: PoolKey = "p5.48xlarge|us-east-1a|on_demand".parse().unwrap();
    let ev = |severity| PoolEvent {
        id: EventId(9),
        t: 10.0,
        pool: od.clone(),
        severity,
        unavailable_s: None,
        shock_id: None,
    };
    let go = |e: PoolEvent| episode_params(u, &repo(), &universe(&cfg), false, None, &[e]);
    assert!(go(ev(Severity::CapTo(2))).is_ok());
    let err = go(ev(Severity::Fraction(0.5))).err().unwrap();
    assert!(err.contains("no availability parameter set"), "{err}");
    // An explicit duration needs no set either.
    assert!(go(PoolEvent { unavailable_s: Some(60.0), ..ev(Severity::Count(1)) }).is_ok());
}

/// R2 review minor 2: closed-enum overrides are parse errors on their own.
#[test]
fn closed_enum_overrides_fail_at_parse() {
    let t = fixture_text();
    let with = |extra: &str| RunConfig::from_toml_str(&t.replace("scale = 1.0\n", &format!("scale = 1.0\n{extra}\n")));
    for ok in ["trigger = \"auto\"", "trigger = \"every_event\"", "overlap = \"no_extend\"", "duration = \"lognormal\""] {
        assert!(with(ok).is_ok(), "{ok}");
    }
    for bad in ["trigger = \"sometimes\"", "overlap = \"extend\"", "duration = \"weibull\""] {
        assert!(with(bad).is_err(), "{bad}");
    }
}

#[test]
fn run_config_fixture_parses() {
    let cfg = fixture();
    assert_eq!(cfg.policy_name().unwrap(), "overprovision_fallback");
    assert_eq!(cfg.candidate.replace_at.as_deref(), Some("notice"));
    assert_eq!(
        cfg.opf_params().unwrap(),
        OpfParams {
            rebalance: Rebalance::Spothedge,
            rebalance_probe_s: 180.0,
            rebalance_cooldown_s: 0.0,
            rebalance_budget_frac: 0.1,
            rebalance_drain_timeout_s: 600.0,
            od_fallback: true,
        }
    );
    let o = &cfg.outputs;
    assert_eq!(
        (o.fleet_mix, o.policy_notes, o.event_digest, o.subwindow_s),
        (Some(true), Some(true), Some(true), Some(21600.0))
    );
    let u = cfg.environment.unavailable.as_ref().unwrap();
    assert_eq!(u.scale, Some(1.0));
    assert_eq!(u.probe(), Some(180.0));

    // The params file resolves through the environment builder: sha checked, fixture parsed.
    let parts = env_of(&cfg).unwrap();
    let a = &parts.info["availability"];
    assert_eq!(a["name"], "windowed");
    assert!(a["spec"].get("params").is_none(), "samples stay out of the manifest spec");
    let ep = &a["episodes"];
    assert_eq!(ep["params_sha256"], u.params_sha256.clone().unwrap());
    assert_eq!(ep["schema"], "env.availability.v3");
    assert_eq!(ep["probe_s"], 180.0);
    assert_eq!(ep["choices"]["trigger_configured"], "reference_loss");
    assert_eq!(ep["choices"]["trigger_source"], "file_defaults");
    assert_eq!(ep["resolved"]["trigger"], serde_json::json!({"kind": "reference_loss", "n_ref": 4}));
    assert_eq!(ep["resolved"]["pool_map"]["p5.48xlarge|us-east-1a|spot"], "pooled");
    assert!(ep["resolved"]["pool_map"].get("p5.48xlarge|us-east-1a|on_demand").is_none());
    // Resolved trigger rate of the regime process (§3.1): triggers ≤ events, p̄_trig in (0, 1].
    assert_eq!(ep["trigger_rate"]["basis"], "regime_stationary");
    let r = &ep["trigger_rate"]["per_pool"]["p5.48xlarge|us-east-1a|spot"];
    let (ev, tr) = (r["events_per_day"].as_f64().unwrap(), r["triggers_per_day"].as_f64().unwrap());
    assert!(ev > 0.0 && tr > 0.0 && tr <= ev, "{r}");
    assert_eq!(r["p_trig_mean"].as_f64().unwrap(), tr / ev);
    assert!(ep["trigger_rate"]["per_pool"].get("p5.48xlarge|us-east-1a|on_demand").is_none());

    // The v4 fixture also reaches driver construction with notice and spothedge enabled.
    assert!(build_driver(&cfg, &repo(), &Default::default()).is_ok());
}

#[test]
fn params_sha_mismatch_and_missing_are_refused() {
    let t = fixture_text();
    let sha = fixture().environment.unavailable.unwrap().params_sha256.unwrap();
    let mut bad = sha.clone();
    bad.replace_range(0..1, if sha.starts_with('0') { "1" } else { "0" });
    let cfg = RunConfig::from_toml_str(&t.replace(&sha, &bad)).unwrap();
    let err = env_of(&cfg).err().unwrap();
    assert!(err.contains("SHA-256") && err.contains(&sha), "{err}");
    // Missing, uppercase or short hashes are parse errors.
    let line = format!("params_sha256 = \"{sha}\"\n");
    assert!(RunConfig::from_toml_str(&t.replace(&line, "")).is_err());
    assert!(RunConfig::from_toml_str(&t.replace(&sha, &sha.to_uppercase())).is_err());
    assert!(RunConfig::from_toml_str(&t.replace(&sha, &sha[..63])).is_err());
}

#[test]
fn overrides_and_auto_resolve() {
    let t = fixture_text();
    let with = |extra: &str| {
        let t = t.replace("scale = 1.0\n", &format!("scale = 1.0\n{extra}\n"));
        RunConfig::from_toml_str(&t)
    };
    let cfg = with("trigger = \"auto\"\nn_ref = 2\nshock_coupled = true\nduration = \"lognormal\"\nprobe_s = \"oracle\"").unwrap();
    assert_eq!(cfg.environment.unavailable.as_ref().unwrap().probe_s, Some(ProbeS::Oracle(crate::driver::config::OracleStr::Oracle)));
    let parts = env_of(&cfg).unwrap();
    let ep = &parts.info["availability"]["episodes"];
    // auto under a regime process = reference_loss, with the n_ref override.
    assert_eq!(ep["resolved"]["trigger"], serde_json::json!({"kind": "reference_loss", "n_ref": 2}));
    assert_eq!(ep["choices"]["trigger_configured"], "auto");
    assert_eq!(ep["resolved"]["shock_coupled"], true);
    assert_eq!(ep["resolved"]["sets"]["pooled"]["dist"], "lognormal");
    assert_eq!(ep["probe_s"], "oracle");
    assert_eq!(ep["overrides"]["n_ref"], 2);
    let cfg = with("trigger = \"every_event\"\nparameter_set = \"skypilot:us-east-1f\"").unwrap();
    let ep = &env_of(&cfg).unwrap().info["availability"]["episodes"];
    assert_eq!(ep["resolved"]["trigger"], serde_json::json!({"kind": "every_event"}));
    assert_eq!(ep["resolved"]["pool_map"]["p5.48xlarge|us-east-1a|spot"], "skypilot:us-east-1f");
    let r = &ep["trigger_rate"]["per_pool"]["p5.48xlarge|us-east-1a|spot"];
    assert_eq!(r["p_trig_mean"], 1.0);
    // Resolution errors surface at build.
    for bad in ["parameter_set = \"nope\""] {
        assert!(env_of(&with(bad).unwrap()).is_err(), "{bad}");
    }
    // A second universe spot pool is mapped by the file's wildcard rule "*|*|spot" (an
    // unmapped one is a core resolve error, tested in spotlab-core avail_params).
    let t2 = t.replace(
        "    \"p5.48xlarge|us-east-1a|spot\",\n]",
        "    \"p5.48xlarge|us-east-1a|spot\",\n    \"p4d.24xlarge|us-east-1b|spot\",\n]",
    );
    assert_ne!(t2, t);
    let cfg = RunConfig::from_toml_str(&t2).unwrap();
    let ep = env_of(&cfg).unwrap().info["availability"]["episodes"].clone();
    assert_eq!(ep["resolved"]["pool_map"]["p4d.24xlarge|us-east-1b|spot"], "pooled");
}

/// §3.5.3 "Strictly advancing timers" and §4.1/§4.4 bounds: config errors at parse time.
#[test]
fn finite_bound_config_errors() {
    let t = fixture_text();
    let set = |key: &str, val: &str| {
        let mut out = String::new();
        let mut hit = false;
        for l in t.lines() {
            if l.starts_with(&format!("{key} = ")) {
                out += &format!("{key} = {val}\n");
                hit = true;
            } else {
                out += l;
                out.push('\n');
            }
        }
        assert!(hit, "{key}");
        RunConfig::from_toml_str(&out)
    };
    assert!(set("rebalance_probe_s", "180.0").is_ok());
    for (k, ok, bad) in [
        ("rebalance_probe_s", &["1.0", "1e9"][..], &["1e-15", "0.999", "0.0", "-1.0", "inf", "nan"][..]),
        ("rebalance_drain_timeout_s", &["1.0"][..], &["1e-15", "0.5", "inf", "nan"][..]),
        ("rebalance_cooldown_s", &["0.0", "900.0"][..], &["-1.0", "inf", "nan"][..]),
        ("rebalance_budget_frac", &["1.0", "1e-6"][..], &["0.0", "1.0000001", "-0.1", "nan", "inf"][..]),
        ("rebalance", &["\"none\""][..], &["\"karpenter\""][..]),
        ("subwindow_s", &["1.0"][..], &["0.0", "-5.0", "inf", "nan"][..]),
        ("scale", &["0.5", "2.0"][..], &["0.0", "-1.0", "inf", "nan"][..]),
    ] {
        for v in ok {
            assert!(set(k, v).is_ok(), "{k} = {v}: {:?}", set(k, v).err());
        }
        for v in bad {
            assert!(set(k, v).is_err(), "{k} = {v} accepted");
        }
    }
    // probe_s: finite and >= 1.0, or "oracle".
    let probe = |v: &str| RunConfig::from_toml_str(&t.replace("scale = 1.0\n", &format!("scale = 1.0\nprobe_s = {v}\n")));
    for v in ["1.0", "180.0", "\"oracle\""] {
        assert!(probe(v).is_ok(), "probe_s = {v}");
    }
    for v in ["1e-15", "0.5", "0.0", "inf", "nan", "-180.0", "\"never\""] {
        assert!(probe(v).is_err(), "probe_s = {v} accepted");
    }
    // OPF keys with another policy; params-only keys without params; params with a legacy form.
    let drain = t.replace("policy = \"overprovision_fallback\"", "policy = \"drain\"")
        .replace("name = \"overprovision_fallback\"", "name = \"drain\"");
    assert!(RunConfig::from_toml_str(&drain).unwrap_err().contains("overprovision_fallback only"));
    let no_params = t.replace("params = \"", "# params = \"");
    assert!(RunConfig::from_toml_str(&no_params).unwrap_err().contains("need"));
    let both = t.replace("scale = 1.0\n", "scale = 1.0\nfrom_fit = true\n");
    assert!(RunConfig::from_toml_str(&both).is_err());
    let n0 = t.replace("scale = 1.0\n", "scale = 1.0\nn_ref = 0\n");
    assert!(RunConfig::from_toml_str(&n0).is_err());
    // V1-od coupling.
    let od = |p: &str| {
        RunConfig::from_toml_str(&t.replace(
            "availability_window_start = \"event\"\n",
            &format!("availability_window_start = \"event\"\nlaunch = {{ on_demand = {{ in_spot_window = {{ p_available = {p} }} }} }}\n"),
        ))
    };
    let cfg = od("0.0").unwrap();
    assert_eq!(env_of(&cfg).unwrap().info["availability"]["spec"]["od_in_spot_window"], 0.0);
    assert!(od("1.5").is_err());
}

/// The OPF builder takes `replace_at` from `[candidate]`: `kill` (or absent) with legacy
/// parameters and the R4 variants all build.
#[test]
fn opf_replace_at_and_params_build() {
    use crate::policy::{by_name, PolicyInputs, PolicyParams, ReplaceAt};
    let ok = |r: Option<ReplaceAt>, opf: OpfParams| {
        by_name(
            "overprovision_fallback",
            &PolicyParams { replace_at: r, opf, ..Default::default() },
            &PolicyInputs::default(),
        )
        .is_ok()
    };
    let legacy = OpfParams::default();
    assert!(ok(None, legacy));
    assert!(ok(Some(ReplaceAt::Kill), legacy));
    // Unused numeric keys with rebalance = none are still today's behaviour.
    assert!(ok(None, OpfParams { rebalance_cooldown_s: 900.0, ..legacy }));
    assert!(ok(Some(ReplaceAt::Notice), legacy));
    assert!(ok(None, OpfParams { rebalance: Rebalance::Spothedge, ..legacy }));
    assert!(ok(None, OpfParams { od_fallback: false, ..legacy }));
}

/// Provider `[capacity] on_demand_guaranteed` (cleanup X1): without the term the parts are
/// untouched; with it, an on-demand launch the windowed model refuses (a cap on the on-demand
/// pool) launches, spot is unchanged, the manifest records the term, and an experiment that
/// models on-demand refusal (V1-od `in_spot_window`) is rejected.
#[test]
fn on_demand_guaranteed_provider_term() {
    use spotlab_core::provider::CapacityTerms;
    use spotlab_core::types::{KeyNs, Role};
    use spotlab_core::{EventId, LaunchDecision, LaunchKey, PoolEvent, Severity};
    let cfg = fixture();
    let od: PoolKey = "p5.48xlarge|us-east-1a|on_demand".parse().unwrap();
    let key = |pool: &PoolKey| LaunchKey { seed: 1, pool: pool.clone(), key_ns: KeyNs::Active(Role::Aggregated), slot: 0, attempt: 0 };
    let cap = PoolEvent { id: EventId(9), t: 10.0, pool: od.clone(), severity: Severity::CapTo(0), unavailable_s: None, shock_id: None };
    let off = apply_capacity_terms(&cfg, &CapacityTerms::default(), env_of(&cfg).unwrap()).unwrap();
    assert_eq!(off.info, env_of(&cfg).unwrap().info);
    let mut a = off.availability;
    a.on_event(&cap);
    assert!(matches!(a.can_launch(20.0, &key(&od), 0), LaunchDecision::Unavailable { .. }));
    let on = CapacityTerms { on_demand_guaranteed: true };
    let g = apply_capacity_terms(&cfg, &on, env_of(&cfg).unwrap()).unwrap();
    assert_eq!(g.info["availability"]["on_demand_guaranteed"], true);
    let mut a = g.availability;
    a.on_event(&cap);
    assert_eq!(a.can_launch(20.0, &key(&od), 0), LaunchDecision::Now);
    let t = fixture_text().replace(
        "availability_window_start = \"event\"\n",
        "availability_window_start = \"event\"\nlaunch = { on_demand = { in_spot_window = { p_available = 0.0 } } }\n",
    );
    let v1od = RunConfig::from_toml_str(&t).unwrap();
    let err = apply_capacity_terms(&v1od, &on, env_of(&v1od).unwrap()).err().unwrap();
    assert!(err.contains("on_demand_guaranteed"), "{err}");
}
