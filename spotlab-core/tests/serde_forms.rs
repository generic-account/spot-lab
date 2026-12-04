//! Serde / canonical-string round trips against the schema examples (§0.4, §2.1, §6.3, §7).

use std::collections::BTreeMap;

use serde_json::{json, Value};
use spotlab_core::{
    Bill, EventId, KeyNs, LaunchDecision, LifecycleState, Market, PoolEvent, PoolKey,
    ReferenceStats, Role, Severity, UnavailReason, WindowOutcome,
};

#[test]
fn pool_key_canonical_form() {
    let s = "p5.48xlarge|us-east-1a|spot";
    let k: PoolKey = s.parse().unwrap();
    assert_eq!(k.instance_type, "p5.48xlarge");
    assert_eq!(k.zone, "us-east-1a");
    assert_eq!(k.market, Market::Spot);
    assert_eq!(k.to_string(), s);
    assert_eq!(serde_json::to_value(&k).unwrap(), json!(s));
    assert_eq!(serde_json::from_value::<PoolKey>(json!(s)).unwrap(), k);

    let od: PoolKey = "g6e.xlarge|us-east-1b|on_demand".parse().unwrap();
    assert_eq!(od.market, Market::OnDemand);
    assert_eq!(od.to_string(), "g6e.xlarge|us-east-1b|on_demand");

    for bad in [
        "a|b",
        "a|b|spot|x",
        "|b|spot",
        "a||spot",
        "a|b|reserved",
        "",
    ] {
        assert!(bad.parse::<PoolKey>().is_err(), "{bad:?} should not parse");
    }
    assert!(serde_json::from_value::<PoolKey>(json!("a|b")).is_err());
}

#[test]
fn pool_key_order_matches_string_order() {
    let strs = [
        "a|z|spot",
        "ab|a|spot",
        "a|z|on_demand",
        "a.b|z|spot",
        "a|y|spot",
    ];
    let mut keys: Vec<PoolKey> = strs.iter().map(|s| s.parse().unwrap()).collect();
    keys.sort();
    let mut sorted_strs: Vec<&str> = strs.to_vec();
    sorted_strs.sort();
    let got: Vec<String> = keys.iter().map(ToString::to_string).collect();
    assert_eq!(got, sorted_strs);
}

#[test]
fn role_keyns_market_forms() {
    for (r, s) in [
        (Role::Aggregated, "aggregated"),
        (Role::Prefill, "prefill"),
        (Role::Decode, "decode"),
    ] {
        assert_eq!(r.to_string(), s);
        assert_eq!(serde_json::to_value(r).unwrap(), json!(s));
        assert_eq!(serde_json::from_value::<Role>(json!(s)).unwrap(), r);
    }
    for (k, s) in [
        (KeyNs::Active(Role::Aggregated), "active:aggregated"),
        (KeyNs::Standby(Role::Decode), "standby:decode"),
        (KeyNs::Active(Role::Prefill), "active:prefill"),
    ] {
        assert_eq!(k.to_string(), s);
        assert_eq!(s.parse::<KeyNs>().unwrap(), k);
        assert_eq!(
            serde_json::from_value::<KeyNs>(serde_json::to_value(k).unwrap()).unwrap(),
            k
        );
    }
    for bad in ["active", "spare:decode", "active:mixed", "active:decode:x"] {
        assert!(bad.parse::<KeyNs>().is_err(), "{bad:?}");
    }
    assert_eq!(
        serde_json::to_value(Market::OnDemand).unwrap(),
        json!("on_demand")
    );
    assert_eq!(
        serde_json::from_value::<Market>(json!("spot")).unwrap(),
        Market::Spot
    );
    assert!(serde_json::from_value::<Market>(json!("Spot")).is_err());
}

#[test]
fn severity_forms() {
    let cases = [
        (
            Severity::Fraction(0.25),
            json!({"kind": "fraction", "value": 0.25}),
        ),
        (Severity::Count(3), json!({"kind": "count", "value": 3})),
        (Severity::CapTo(5), json!({"kind": "cap_to", "value": 5})),
    ];
    for (sev, j) in cases {
        assert_eq!(serde_json::to_value(&sev).unwrap(), j);
        assert_eq!(serde_json::from_value::<Severity>(j).unwrap(), sev);
    }
}

#[test]
fn pool_event_schema_example_round_trip() {
    // §2.1 example line, verbatim.
    let line = r#"{ "event_id": 17, "t_s": 3480.0, "pool": "p3.2xlarge|us-west-2c|spot",
  "severity": { "kind": "fraction", "value": 0.25 }, "unavailable_s": null, "shock_id": null }"#;
    let ev: PoolEvent = serde_json::from_str(line).unwrap();
    assert_eq!(ev.id, EventId(17));
    assert_eq!(ev.t, 3480.0);
    assert_eq!(ev.pool.to_string(), "p3.2xlarge|us-west-2c|spot");
    assert_eq!(ev.severity, Severity::Fraction(0.25));
    assert_eq!(ev.unavailable_s, None);
    assert_eq!(ev.shock_id, None);
    let back = serde_json::to_value(&ev).unwrap();
    assert_eq!(back, serde_json::from_str::<Value>(line).unwrap());
}

#[test]
fn pool_event_large_ids_optional_and_unknown_fields() {
    let big = (1u64 << 63) + 12345; // > 2^53: must stay exact
    let line = format!(
        r#"{{"event_id": {big}, "t_s": 0.0, "pool": "g6e.xlarge|us-east-1a|on_demand",
            "severity": {{"kind": "cap_to", "value": 2}}, "extra": "ignored", "shock_id": {big}}}"#
    );
    let ev: PoolEvent = serde_json::from_str(&line).unwrap();
    assert_eq!(ev.id, EventId(big));
    assert_eq!(ev.shock_id, Some(big));
    assert_eq!(ev.unavailable_s, None);
    let s = serde_json::to_string(&ev).unwrap();
    assert!(s.contains(&big.to_string()));
    assert_eq!(serde_json::from_str::<PoolEvent>(&s).unwrap(), ev);
}

#[test]
fn bill_keys_match_summary_skeleton() {
    let v = serde_json::to_value(Bill::default()).unwrap();
    let keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
    let mut want = vec![
        "serving", "idle", "standby", "startup", "noticed", "refunded", "transfer", "total",
    ];
    want.sort();
    let mut got = keys.clone();
    got.sort();
    assert_eq!(got, want);
}

#[test]
fn pool_keyed_maps_serialize_with_canonical_keys() {
    let mut realized_h = BTreeMap::new();
    realized_h.insert(
        "p5.48xlarge|us-east-1a|spot".parse::<PoolKey>().unwrap(),
        1.5,
    );
    let rs = ReferenceStats {
        r_k: BTreeMap::from([(1, 0.2), (2, 0.05)]),
        age_at_kill_s: vec![10.0],
        realized_h,
        compositions: BTreeMap::new(),
    };
    let v = serde_json::to_value(&rs).unwrap();
    assert_eq!(v["realized_h"]["p5.48xlarge|us-east-1a|spot"], json!(1.5));
    assert_eq!(serde_json::from_value::<ReferenceStats>(v).unwrap(), rs);
}

#[test]
fn misc_enum_forms() {
    assert_eq!(
        serde_json::to_value(LifecycleState::WorkersKilled).unwrap(),
        json!("workers_killed")
    );
    assert_eq!(
        serde_json::to_value(LaunchDecision::Unavailable {
            until: 5.0,
            reason: UnavailReason::LaunchDraw,
            window_event: None
        })
        .unwrap(),
        json!({"unavailable": {"until": 5.0, "reason": "launch_draw"}})
    );
    assert_eq!(
        serde_json::to_value(LaunchDecision::Unavailable {
            until: 5.0,
            reason: UnavailReason::OdInSpotWindow,
            window_event: Some(EventId(7))
        })
        .unwrap(),
        json!({"unavailable": {"until": 5.0, "reason": "od_in_spot_window", "window_event": 7}})
    );
    assert_eq!(
        serde_json::to_value(WindowOutcome::Opened {
            start: 1.0,
            end1: 2.0,
            end: 3.0,
            d_s: 1.0,
            u: Some(0.5),
            set: Some("pooled".into())
        })
        .unwrap(),
        json!({"outcome": "opened", "start_s": 1.0, "end1_s": 2.0, "end_s": 3.0, "d_s": 1.0,
               "u": 0.5, "set": "pooled"})
    );
    assert_eq!(
        serde_json::to_value(WindowOutcome::Suppressed { open_until: 9.0 }).unwrap(),
        json!({"outcome": "suppressed", "open_until_s": 9.0})
    );
    assert_eq!(
        serde_json::to_value(WindowOutcome::NotApplicable).unwrap(),
        json!({"outcome": "not_applicable"})
    );
    assert_eq!(
        serde_json::to_value(WindowOutcome::NotTriggered).unwrap(),
        json!({"outcome": "not_triggered"})
    );
    // Explicit event `unavailable_s`: no draw and no set, serialized as nulls.
    let explicit = WindowOutcome::Opened {
        start: 1.0,
        end1: 2.0,
        end: 3.0,
        d_s: 1.0,
        u: None,
        set: None,
    };
    let v = json!({"outcome": "opened", "start_s": 1.0, "end1_s": 2.0, "end_s": 3.0, "d_s": 1.0,
                   "u": null, "set": null});
    assert_eq!(serde_json::to_value(&explicit).unwrap(), v);
    assert_eq!(
        serde_json::from_value::<WindowOutcome>(v).unwrap(),
        explicit
    );
    assert_eq!(
        serde_json::to_value(LaunchDecision::Now).unwrap(),
        json!("now")
    );
}

/// availability.md §3.5.3 / §5: `opf_note` details and `LaunchRequest.purpose` (default
/// `replacement`).
#[test]
fn policy_note_and_purpose_forms() {
    use spotlab_core::{
        InstanceId, LaunchPurpose, LaunchRequest, NoteReason, PolicyNote, RebalanceTransition,
        RecoveryOutcome, RecoveryPhase,
    };
    let cases = [
        (
            PolicyNote::Recovery {
                victim: InstanceId(0),
                phase: RecoveryPhase::Notice,
                outcome: RecoveryOutcome::Launched { inst: InstanceId(2), market: Market::OnDemand },
            },
            json!({"note": "recovery", "victim": 0, "phase": "notice", "outcome": "launched",
                   "inst": 2, "market": "on_demand"}),
        ),
        (
            PolicyNote::Recovery {
                victim: InstanceId(4),
                phase: RecoveryPhase::Retry,
                outcome: RecoveryOutcome::Retry { at: 380.0 },
            },
            json!({"note": "recovery", "victim": 4, "phase": "retry", "outcome": "retry", "at": 380.0}),
        ),
        (
            PolicyNote::Recovery { victim: InstanceId(4), phase: RecoveryPhase::Kill, outcome: RecoveryOutcome::Open },
            json!({"note": "recovery", "victim": 4, "phase": "kill", "outcome": "open"}),
        ),
        (
            PolicyNote::Rebalance {
                od: InstanceId(2),
                spot: None,
                transition: RebalanceTransition::FallbackCreated,
                reason: NoteReason::Refused,
            },
            json!({"note": "rebalance", "od": 2, "spot": null, "transition": "fallback_created",
                   "reason": "refused"}),
        ),
    ];
    for (n, want) in cases {
        assert_eq!(serde_json::to_value(&n).unwrap(), want);
        assert_eq!(serde_json::from_value::<PolicyNote>(want).unwrap(), n);
    }
    let r: LaunchRequest = serde_json::from_value(json!({"role": "aggregated", "instance_type": "t",
        "market": "spot", "standby": false, "weights_resident": false}))
    .unwrap();
    assert_eq!(r.purpose, LaunchPurpose::Replacement);
    assert_eq!(serde_json::to_value(LaunchPurpose::Fallback).unwrap(), json!("fallback"));
}
