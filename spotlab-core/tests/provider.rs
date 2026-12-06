//! `provider.v2` loading (providers/aws.toml), pricing and the `lead_mixture` notice model.

use std::path::PathBuf;

use spotlab_core::provider::{IntraNode, ProviderSpec};
use spotlab_core::{
    keyed_uniform, CoreError, DeadlineAction, EventId, InstanceId, InstanceSlot, KeyNs, KeyPart,
    LeadMixture, Market, NoticeModel, PathClass, PoolEvent, PoolKey, RefundSpec, Role, Severity,
};

fn aws_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../providers/aws.toml")
}

fn aws_text() -> String {
    std::fs::read_to_string(aws_path()).unwrap()
}

#[test]
fn loads_providers_aws_toml() {
    let spec = ProviderSpec::load(aws_path()).unwrap();
    assert_eq!(spec.name, "aws");
    assert_eq!(spec.billing.rules, "aws_linux_v1");
    assert_eq!(spec.billing.minimum_s, 60.0);
    assert_eq!(
        spec.billing.refund,
        RefundSpec::ProviderKillWithin { horizon_s: 3600.0, causes: None }
    );
    assert_eq!(spec.notice.lead_s, 120.0);
    assert_eq!(spec.notice.action, DeadlineAction::Terminate);
    assert!(!spec.capacity.on_demand_guaranteed);

    let model = spec.build(0.6).unwrap();
    assert_eq!(model.billing.refund_horizon_s(), 3600.0);
    let p5 = model.catalog.instance_type("p5.48xlarge").unwrap();
    assert_eq!(
        (p5.gpu.as_str(), p5.gpus, p5.hbm_gib_per_gpu),
        ("h100_sxm", 8, 80.0)
    );
    assert_eq!(p5.intra_node, IntraNode::Nvlink);
    assert_eq!(p5.nic_protocol_cap_gbps.ip, Some(800.0));
    assert_eq!(p5.single_flow_gbps.rdma, Some(400.0));
    assert_eq!(p5.on_demand_per_hour, Some(55.04));
    // Optional per-client weight-source throughput: measured where known, else absent.
    assert_eq!(p5.weight_source_gbps, Some(48.0));
    assert_eq!(
        model.catalog.instance_type("g6e.4xlarge").unwrap().weight_source_gbps,
        Some(16.8)
    );
    assert_eq!(model.catalog.instance_type("g6e.xlarge").unwrap().weight_source_gbps, None);

    // Shapes from arch §12.4: g6e 1/4/8 GPUs (no 2-GPU), g7e 1/2/4/8.
    let gpus = |n: &str| model.catalog.instance_type(n).unwrap().gpus;
    assert_eq!(
        (
            gpus("g6e.xlarge"),
            gpus("g6e.12xlarge"),
            gpus("g6e.48xlarge")
        ),
        (1, 4, 8)
    );
    assert_eq!(
        (
            gpus("g7e.2xlarge"),
            gpus("g7e.12xlarge"),
            gpus("g7e.24xlarge"),
            gpus("g7e.48xlarge")
        ),
        (1, 2, 4, 8)
    );
    assert!(model
        .catalog
        .iter()
        .all(|t| !(t.name.starts_with("g6e") && t.gpus == 2)));
    let g6e = model.catalog.instance_type("g6e.xlarge").unwrap();
    assert_eq!(g6e.intra_node, IntraNode::Pcie);
    let burst = g6e.burst.as_ref().unwrap();
    assert_eq!((burst.baseline_gbps, burst.burst_gbps), (2.5, 20.0));

    // Pricing: spot = on-demand × (1 − 0.6).
    let od = model
        .pricing
        .price_per_s(&PoolKey::new("p5.48xlarge", "us-east-1a", Market::OnDemand).unwrap(), 0.0);
    let spot = model.pricing.price_per_s(&PoolKey::new("p5.48xlarge", "us-east-1a", Market::Spot).unwrap(), 0.0);
    assert!((od * 3600.0 - 55.04).abs() < 1e-9);
    assert!((spot * 3600.0 - 55.04 * 0.4).abs() < 1e-9);

    // Transfer: cross-zone billed on both sides.
    let gb = 1u64 << 30;
    assert_eq!(model.transfer.cost_usd(gb, PathClass::SameZone), Some(0.0));
    assert!((model.transfer.cost_usd(gb, PathClass::CrossZone).unwrap() - 0.02).abs() < 1e-12);
    assert_eq!(model.transfer.cost_usd(gb, PathClass::Egress), None);

    // MZ0 transfer terms: inter-region EC2 and S3 -> EC2 (same-region free; cross-region OUT).
    assert_eq!(model.transfer.cost_usd(gb, PathClass::StoreSameRegion), Some(0.0));
    assert!(
        (model
            .transfer
            .cost_usd_for_regions(gb, PathClass::CrossRegion, Some("us-east-1"), Some("us-east-2"))
            .unwrap()
            - 0.01)
            .abs()
            < 1e-12
    );
    assert!(
        (model
            .transfer
            .cost_usd_for_regions(gb, PathClass::CrossRegion, Some("us-east-1"), Some("us-west-2"))
            .unwrap()
            - 0.02)
            .abs()
            < 1e-12
    );
    assert!(
        (model
            .transfer
            .cost_usd_for_regions(
                gb,
                PathClass::StoreCrossRegion,
                Some("us-east-1"),
                Some("us-west-2"),
            )
            .unwrap()
            - 0.02)
            .abs()
            < 1e-12
    );
    assert!(
        (model
            .transfer
            .cost_usd_for_regions(
                gb,
                PathClass::StoreCrossRegion,
                Some("us-east-1"),
                Some("us-east-2"),
            )
            .unwrap()
            - 0.01)
            .abs()
            < 1e-12
    );
    assert_eq!(
        model.transfer.cost_usd_for_regions(
            gb,
            PathClass::CrossRegion,
            Some("eu-west-1"),
            Some("us-east-1"),
        ),
        None
    );
    // No implicit source-region default: an unlisted corridor out of a priced region is unpriced.
    assert_eq!(model.transfer.inter_region_rate("us-east-1", "eu-west-1"), None);
    assert_eq!(model.transfer.store_cross_region_rate("us-west-2", "eu-west-1"), None);
    assert_eq!(model.transfer.inter_region_rate("us-east-2", "us-west-2"), Some(0.02));

    // MZ0 network terms, AZ IDs, and regional offerings.
    assert!(!model.network.efa_cross_zone);
    assert_eq!(model.network.cross_az_latency_ms, Some(1.0));
    assert_eq!(model.regions["us-east-1"].az_ids.len(), 6);
    assert_eq!(model.regions["us-east-2"].az_ids.len(), 3);
    assert_eq!(model.regions["us-west-2"].az_ids.len(), 4);
    for s0_type in ["p5.48xlarge", "p5en.48xlarge", "g7e.24xlarge", "g7e.48xlarge"] {
        let ty = model.catalog.instance_type(s0_type).unwrap();
        for reg in ["us-east-1", "us-east-2", "us-west-2"] {
            assert!(ty.is_offered_in(reg, None), "{s0_type} in {reg}");
        }
    }
    let p5e = model.catalog.instance_type("p5e.48xlarge").unwrap();
    assert!(!p5e.is_offered_in("us-east-1", None));
    assert!(p5e.is_offered_in("us-east-2", None));
}

#[test]
fn unpriced_type_is_rejected_by_check_priced() {
    let spec = ProviderSpec::load(aws_path()).unwrap();
    let catalog =
        std::sync::Arc::new(spotlab_core::Catalog::new(spec.instance_types.clone()).unwrap());
    let pricing = spotlab_core::CatalogPricing::new(catalog, 0.5).unwrap();
    assert!(pricing.check_priced("p5en.48xlarge").is_ok());
    assert!(pricing.check_priced("p5e.48xlarge").is_err()); // capacity-block only
    assert!(pricing.check_priced("nope").is_err());
    assert!(spotlab_core::CatalogPricing::new(
        std::sync::Arc::new(spotlab_core::Catalog::default()),
        1.0
    )
    .is_err());
}

#[test]
fn rejects_bad_files() {
    let text = aws_text();
    let v3 = text.replacen("schema = \"provider.v2\"", "schema = \"provider.v3\"", 1);
    assert!(matches!(
        ProviderSpec::from_toml_str(&v3),
        Err(CoreError::Schema { .. })
    ));

    let rules = text.replacen("rules = \"aws_linux_v1\"", "rules = \"gcp_v1\"", 1);
    assert!(matches!(
        ProviderSpec::from_toml_str(&rules),
        Err(CoreError::UnknownImpl { .. })
    ));

    let stop = text.replacen("action = \"terminate\"", "action = \"stop\"", 1);
    assert!(matches!(
        ProviderSpec::from_toml_str(&stop),
        Err(CoreError::Invalid { .. })
    ));

    let dup = format!(
        "{text}\n[[instance_type]]\nname = \"p5.48xlarge\"\ngpu = \"h100_sxm\"\ngpus = 8\nhbm_gib_per_gpu = 80\nintra_node = \"nvlink\"\nnic_total_gbps = 3200\n"
    );
    assert!(ProviderSpec::from_toml_str(&dup).is_err());
}

#[test]
fn inter_region_corridors_and_declared_defaults() {
    let text = aws_text();
    let line = text
        .lines()
        .find(|l| l.starts_with("inter_region_per_gb = "))
        .unwrap()
        .to_owned();
    // An explicitly declared "<src>->*" default covers other destinations; listed corridors win.
    let wild = text.replacen(
        &line,
        "inter_region_per_gb = { \"us-east-1->us-east-2\" = 0.01, \"us-east-1->*\" = 0.02 }",
        1,
    );
    let model = ProviderSpec::from_toml_str(&wild).unwrap().build(0.3).unwrap();
    assert_eq!(model.transfer.inter_region_rate("us-east-1", "us-east-2"), Some(0.01));
    assert_eq!(model.transfer.inter_region_rate("us-east-1", "eu-west-1"), Some(0.02));
    assert_eq!(model.transfer.inter_region_rate("us-east-2", "us-east-1"), None);

    // Keys must be directed corridors with distinct regions; "*" only as a destination.
    for bad in [
        "{ \"us-east-1\" = 0.02 }",
        "{ \"*->us-east-1\" = 0.02 }",
        "{ \"us-east-1->us-east-1\" = 0.0 }",
        "{ \"us-east-1->us-east-2\" = -0.01 }",
    ] {
        let t = text.replacen(&line, &format!("inter_region_per_gb = {bad}"), 1);
        let res = ProviderSpec::from_toml_str(&t).and_then(|s| s.build(0.3));
        assert!(res.is_err(), "{bad}");
    }
}

#[test]
fn refund_none_and_unknown_fields() {
    let text = aws_text()
        .replacen(
            "refund = { kind = \"provider_kill_within\", horizon_s = 3600 }",
            "refund = { kind = \"none\" }\nfuture_field = 3",
            1,
        )
        .replacen(
            "as_of = \"2026-11-30\"",
            "as_of = \"2026-11-30\"\nunknown_top = \"x\"",
            1,
        );
    let spec = ProviderSpec::from_toml_str(&text).unwrap();
    assert_eq!(spec.billing.refund, RefundSpec::None);
    assert_eq!(spec.build(0.3).unwrap().billing.refund_horizon_s(), 0.0);
}

fn slot(instance: u64, pool: &PoolKey, key_ns: KeyNs, slot: u32) -> InstanceSlot {
    InstanceSlot {
        instance: InstanceId(instance),
        pool: pool.clone(),
        key_ns,
        slot,
        age_s: 1234.0,
    }
}

fn event(id: u64, pool: &PoolKey) -> PoolEvent {
    PoolEvent {
        id: EventId(id),
        t: 100.0,
        pool: pool.clone(),
        severity: Severity::Fraction(0.5),
        unavailable_s: None,
        shock_id: None,
    }
}

#[test]
fn notice_draws_are_keyed_and_identical_across_calls() {
    let pool: PoolKey = "p5.48xlarge|us-east-1a|spot".parse().unwrap();
    let ns = KeyNs::Active(Role::Aggregated);
    let m = LeadMixture::new(120.0, 0.5, DeadlineAction::Terminate).unwrap();
    let seed = 0xDEAD_BEEF;

    let mut zeros = 0;
    for e in 0..2000u64 {
        let ev = event(e * 7 + 3, &pool);
        let a = m.notice(&ev, &slot(1, &pool, ns, 2), seed);
        // Different instance id / age, same (pool, key_ns, slot, event): same draw (CRN).
        let b = m.notice(&ev, &slot(99, &pool, ns, 2), seed);
        let c = m.clone().notice(&ev, &slot(1, &pool, ns, 2), seed);
        assert_eq!(a, b);
        assert_eq!(a, c);
        assert_eq!(a.action, DeadlineAction::Terminate);
        assert_eq!(a.early_signal_s, None);
        let u = keyed_uniform(
            seed,
            &[
                KeyPart::S("notice_zero"),
                KeyPart::S(&pool.to_string()),
                KeyPart::S("active:aggregated"),
                KeyPart::U(2),
                KeyPart::U(ev.id.0),
            ],
        );
        assert_eq!(a.lead_s, if u < 0.5 { 0.0 } else { 120.0 });
        if a.lead_s == 0.0 {
            zeros += 1;
        }
    }
    assert!((800..1200).contains(&zeros), "zero-lead share {zeros}/2000");

    let always = LeadMixture::new(120.0, 0.0, DeadlineAction::Terminate).unwrap();
    let never = LeadMixture::new(120.0, 1.0, DeadlineAction::Terminate).unwrap();
    for e in 0..100 {
        assert_eq!(
            always
                .notice(&event(e, &pool), &slot(1, &pool, ns, 0), seed)
                .lead_s,
            120.0
        );
        assert_eq!(
            never
                .notice(&event(e, &pool), &slot(1, &pool, ns, 0), seed)
                .lead_s,
            0.0
        );
    }
    assert!(LeadMixture::new(120.0, 0.0, DeadlineAction::Stop).is_err());
    assert!(LeadMixture::new(-1.0, 0.0, DeadlineAction::Terminate).is_err());
    assert!(LeadMixture::new(120.0, 1.5, DeadlineAction::Terminate).is_err());
}
