//! Hand-computed billing timelines for `aws_linux_v1` (arch §9 "Billing").
//!
//! A flat test price of $1/s makes every expected amount equal to billed seconds.

use spotlab_core::{
    AwsLinuxV1, Bill, BillingRules, Initiator, InstanceId, InstanceSlot, KeyNs,
    LifecycleState as S, Market, PhysicalInstance, PoolKey, Pricing, RefundSpec, Role, Time,
    Timeline,
};

struct Flat;
impl Pricing for Flat {
    fn price_per_s(&self, _: &PoolKey, _: Time) -> f64 {
        1.0
    }
}

const H: f64 = 3600.0;
const BIG: (Time, Time) = (0.0, 1e9);

fn rules() -> AwsLinuxV1 {
    AwsLinuxV1::new(
        1.0,
        60.0,
        RefundSpec::ProviderKillWithin {
            horizon_s: H,
            causes: None,
        },
    )
    .unwrap()
}

fn inst(tl: Timeline) -> PhysicalInstance {
    PhysicalInstance {
        id: InstanceId(1),
        slot: InstanceSlot {
            instance: InstanceId(1),
            pool: "p5.48xlarge|us-east-1a|spot".parse().unwrap(),
            key_ns: KeyNs::Active(Role::Aggregated),
            slot: 0,
            age_s: 0.0,
        },
        market: Market::Spot,
        instance_type: "p5.48xlarge".into(),
        weights_resident: false,
        timeline: tl,
    }
}

/// running at 0: boot 0–100, weights 100–250, init 250–300, serving from 300.
fn serving_from_zero() -> Timeline {
    let mut tl = Timeline {
        running_at: Some(0.0),
        ..Timeline::default()
    };
    tl.push(0.0, S::Booting);
    tl.push(100.0, S::LoadingWeights);
    tl.push(250.0, S::Initializing);
    tl.push(300.0, S::Serving);
    tl
}

fn bill(tl: Timeline, w: (Time, Time)) -> Bill {
    rules().bill(&inst(tl), w, &Flat)
}

fn assert_bill(b: Bill, want: Bill) {
    let close = |a: f64, b: f64| (a - b).abs() < 1e-9;
    assert!(
        close(b.serving, want.serving)
            && close(b.idle, want.idle)
            && close(b.standby, want.standby)
            && close(b.startup, want.startup)
            && close(b.noticed, want.noticed)
            && close(b.refunded, want.refunded)
            && close(b.total, want.total),
        "got {b:?}\nwant {want:?}"
    );
    assert!(close(
        b.total,
        b.serving + b.idle + b.standby + b.startup + b.noticed - b.refunded
    ));
}

fn b(serving: f64, idle: f64, standby: f64, startup: f64, noticed: f64, refunded: f64) -> Bill {
    let mut x = Bill {
        serving,
        idle,
        standby,
        startup,
        noticed,
        refunded,
        transfer: 0.0,
        total: 0.0,
    };
    x.finalize();
    x
}

#[test]
fn aws_kill_at_40_min_is_free() {
    let mut tl = serving_from_zero();
    tl.noticed = Some((2280.0, 2400.0));
    tl.push(2400.0, S::Ended);
    tl.end = Some((2400.0, Initiator::Provider));
    // gross: startup 300, serving 300..2280 = 1980, noticed 120; all refunded.
    assert_bill(bill(tl, BIG), b(1980.0, 0.0, 0.0, 300.0, 120.0, 2400.0));
}

#[test]
fn drain_then_user_terminate_at_40_min_is_billed() {
    let mut tl = serving_from_zero();
    tl.noticed = Some((2280.0, 2400.0));
    tl.push(2400.0, S::Ended);
    tl.end = Some((2400.0, Initiator::User));
    assert_bill(bill(tl, BIG), b(1980.0, 0.0, 0.0, 300.0, 120.0, 0.0));
}

#[test]
fn early_user_terminate_of_noticed_instance_forfeits_refund() {
    let mut tl = serving_from_zero();
    tl.noticed = Some((2280.0, 2400.0));
    tl.push(2300.0, S::Ended);
    tl.end = Some((2300.0, Initiator::User));
    assert_bill(bill(tl, BIG), b(1980.0, 0.0, 0.0, 300.0, 20.0, 0.0));
}

#[test]
fn provider_kill_after_first_hour_is_billed() {
    let mut tl = serving_from_zero();
    tl.noticed = Some((3880.0, 4000.0));
    tl.end = Some((4000.0, Initiator::Provider));
    assert_bill(bill(tl, BIG), b(3580.0, 0.0, 0.0, 300.0, 120.0, 0.0));
}

#[test]
fn sixty_second_minimum_goes_to_startup() {
    let mut tl = Timeline {
        running_at: Some(0.0),
        ..Timeline::default()
    };
    tl.push(0.0, S::Booting);
    tl.end = Some((30.0, Initiator::User));
    assert_bill(bill(tl.clone(), BIG), b(0.0, 0.0, 0.0, 60.0, 0.0, 0.0));
    // Same timeline killed by the provider: the minimum is refunded as well.
    tl.end = Some((30.0, Initiator::Provider));
    assert_bill(bill(tl, BIG), b(0.0, 0.0, 0.0, 60.0, 0.0, 60.0));
}

#[test]
fn per_second_granularity_rounds_up_lifetime() {
    let mut tl = Timeline {
        running_at: Some(0.0),
        ..Timeline::default()
    };
    tl.push(0.0, S::Serving);
    tl.end = Some((100.4, Initiator::User));
    assert_bill(bill(tl.clone(), BIG), b(100.4, 0.0, 0.0, 0.6, 0.0, 0.0));
    // Float noise just above an integer does not round up a whole second.
    tl.end = Some((100.0 + 1e-12, Initiator::User));
    let got = bill(tl, BIG);
    assert!((got.total - 100.0).abs() < 1e-9, "{got:?}");
}

#[test]
fn pending_is_unbilled() {
    let mut tl = Timeline::default();
    tl.push(0.0, S::Pending);
    tl.push(50.0, S::Booting);
    tl.push(150.0, S::Serving);
    tl.running_at = Some(50.0);
    assert_bill(bill(tl, (0.0, 1000.0)), b(850.0, 0.0, 0.0, 100.0, 0.0, 0.0));
}

#[test]
fn censored_alive_at_window_end_billed_in_window_only() {
    let mut tl = Timeline {
        running_at: Some(2000.0),
        ..Timeline::default()
    };
    tl.push(2000.0, S::Serving);
    // Never ends: billed [2000, 3000).
    assert_bill(
        bill(tl.clone(), (0.0, 3000.0)),
        b(1000.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    );
    // Ends by the user after the window: still only in-window time, no termination charge.
    tl.end = Some((5000.0, Initiator::User));
    assert_bill(bill(tl, (0.0, 3000.0)), b(1000.0, 0.0, 0.0, 0.0, 0.0, 0.0));
}

#[test]
fn censored_no_minimum_when_end_after_window() {
    let mut tl = Timeline {
        running_at: Some(2990.0),
        ..Timeline::default()
    };
    tl.push(2990.0, S::Serving);
    tl.end = Some((3020.0, Initiator::User)); // lifetime 30 s < 60 s minimum, but ends after w1
    assert_bill(bill(tl, (0.0, 3000.0)), b(10.0, 0.0, 0.0, 0.0, 0.0, 0.0));
}

#[test]
fn censored_then_provider_kill_inside_refund_horizon_is_refunded() {
    let mut tl = Timeline {
        running_at: Some(2000.0),
        ..Timeline::default()
    };
    tl.push(2000.0, S::Serving);
    tl.noticed = Some((3880.0, 4000.0));
    tl.end = Some((4000.0, Initiator::Provider)); // age 2000 < 3600; 4000 < 3000 + 3600
    assert_bill(
        bill(tl, (0.0, 3000.0)),
        b(1000.0, 0.0, 0.0, 0.0, 0.0, 1000.0),
    );
}

#[test]
fn censored_then_provider_kill_after_refund_horizon_is_billed() {
    let mut tl = Timeline {
        running_at: Some(2000.0),
        ..Timeline::default()
    };
    tl.push(2000.0, S::Serving);
    tl.end = Some((6000.0, Initiator::Provider)); // age 4000 >= 3600
    assert_bill(bill(tl, (0.0, 3000.0)), b(1000.0, 0.0, 0.0, 0.0, 0.0, 0.0));
}

#[test]
fn refund_eligibility_uses_kill_time_not_notice() {
    // Noticed at age 3500 (< 1 h) but killed at age 3620 (> 1 h): billed.
    let mut tl = serving_from_zero();
    tl.noticed = Some((3500.0, 3620.0));
    tl.end = Some((3620.0, Initiator::Provider));
    assert_bill(bill(tl, BIG), b(3200.0, 0.0, 0.0, 300.0, 120.0, 0.0));
}

#[test]
fn refund_age_at_kill_override() {
    // Warm-start instance (never eligible by its own age) with an event-conditioned victim age.
    let mut tl = Timeline::warm_start(H, S::Serving);
    tl.end = Some((500.0, Initiator::Provider));
    tl.refund_age_at_kill = Some(100.0);
    // Only [500 − 100, 500) is refunded (review finding 1).
    assert_bill(
        bill(tl.clone(), (0.0, 1000.0)),
        b(500.0, 0.0, 0.0, 0.0, 0.0, 100.0),
    );
    tl.refund_age_at_kill = Some(4000.0);
    assert_bill(bill(tl, (0.0, 1000.0)), b(500.0, 0.0, 0.0, 0.0, 0.0, 0.0));
}

#[test]
fn noticed_time_takes_precedence() {
    // Serving, noticed at 900, workers killed at 1000 (Replay policy), provider kill at 1100.
    let mut tl = Timeline::warm_start(H, S::Serving);
    tl.push(1000.0, S::WorkersKilled);
    tl.noticed = Some((900.0, 1100.0));
    tl.end = Some((1100.0, Initiator::Provider));
    assert_bill(bill(tl, (0.0, 2000.0)), b(900.0, 0.0, 0.0, 0.0, 200.0, 0.0));

    // Workers killed before the notice: idle until the notice, then noticed.
    let mut tl = Timeline::warm_start(H, S::Serving);
    tl.push(800.0, S::WorkersKilled);
    tl.noticed = Some((900.0, 1100.0));
    tl.end = Some((1100.0, Initiator::Provider));
    assert_bill(
        bill(tl, (0.0, 2000.0)),
        b(800.0, 100.0, 0.0, 0.0, 200.0, 0.0),
    );
}

#[test]
fn standby_and_promotion_latency_billed_as_standby() {
    // Standby launched at 0; promotion requested at 1000 with 30 s latency -> Serving at 1030.
    let mut tl = Timeline {
        running_at: Some(0.0),
        ..Timeline::default()
    };
    tl.push(0.0, S::Booting);
    tl.push(100.0, S::LoadingWeights);
    tl.push(200.0, S::Initializing);
    tl.push(300.0, S::Standby);
    tl.push(1030.0, S::Serving);
    assert_bill(
        bill(tl, (0.0, 2000.0)),
        b(970.0, 0.0, 730.0, 300.0, 0.0, 0.0),
    );
}

#[test]
fn refund_kind_none_never_refunds() {
    let rules = AwsLinuxV1::new(1.0, 60.0, RefundSpec::None).unwrap();
    assert_eq!(rules.refund_horizon_s(), 0.0);
    let mut tl = serving_from_zero();
    tl.noticed = Some((2280.0, 2400.0));
    tl.end = Some((2400.0, Initiator::Provider));
    let got = rules.bill(&inst(tl), BIG, &Flat);
    assert_bill(got, b(1980.0, 0.0, 0.0, 300.0, 120.0, 0.0));
}

#[test]
fn warm_start_running_at_is_not_refund_eligible() {
    let tl = Timeline::warm_start(H, S::Serving);
    assert_eq!(tl.running_at, Some(-(H + 1.0)));
    let mut tl2 = tl.clone();
    tl2.noticed = Some((0.0, 120.0));
    tl2.end = Some((120.0, Initiator::Provider)); // age 3721 >= 3600
    assert_bill(bill(tl2, (0.0, 1000.0)), b(0.0, 0.0, 0.0, 0.0, 120.0, 0.0));
    // Window reaching back before t = 0 bills the warm-start time from running_at.
    assert_bill(
        bill(tl, (-10_000.0, 0.0)),
        b(H + 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    );
}

#[test]
fn windowed_slice_and_unlaunched() {
    // Only [1000, 1500) of a long-lived serving instance.
    let tl = Timeline::warm_start(H, S::Serving);
    assert_bill(
        bill(tl, (1000.0, 1500.0)),
        b(500.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    );
    // Never reached running.
    let mut tl = Timeline::default();
    tl.push(0.0, S::Pending);
    tl.end = Some((10.0, Initiator::User));
    assert_bill(bill(tl, BIG), Bill::default());
}

/// Review finding 1: an event-conditioned warm-start victim of age a = 1800 s < H, killed at
/// t_kill = t0 + lead, is refunded (a)·p of in-window time, not (H + lead)·p.
#[test]
fn ec_refund_covers_only_drawn_age() {
    let (t0, lead) = (10_000.0, 120.0);
    let t_kill = t0 + lead;
    let a = 1800.0;
    let mut tl = Timeline::warm_start(H, S::Serving);
    tl.noticed = Some((t0, t_kill));
    tl.end = Some((t_kill, Initiator::Provider));
    tl.refund_age_at_kill = Some(a);
    // EC costing window [t0 − H, t0 + h_rec).
    let w = (t0 - H, t0 + 900.0);
    let got = bill(tl, w);
    // Billed: serving [t0 − H, t0) = H, noticed [t0, t_kill) = lead.
    // Refunded: [t_kill − a, t_kill) = a (1680 serving + 120 noticed).
    assert_bill(got, b(H, 0.0, 0.0, 0.0, lead, a));
    assert!((got.total - (H + lead - a)).abs() < 1e-9);
}

// ---------------------------------------------------------------------------------------------
// `gross` (run outputs v1, `final_bill_split.v1`): usage only, no top-up, no refund.

fn gross(tl: &Timeline, w: (Time, Time)) -> Bill {
    rules().gross(&inst(tl.clone()), w, &Flat)
}

fn add(a: Bill, c: Bill) -> Bill {
    b(
        a.serving + c.serving,
        a.idle + c.idle,
        a.standby + c.standby,
        a.startup + c.startup,
        a.noticed + c.noticed,
        a.refunded + c.refunded,
    )
}

/// Σ gross over a 10 s grid on `[0, upto)`; asserts no interval refunds.
fn gross_partition(tl: &Timeline, upto: f64) -> Bill {
    let mut sum = Bill::default();
    let mut t = 0.0;
    while t < upto {
        let g = gross(tl, (t, t + 10.0));
        assert_eq!(g.refunded, 0.0, "gross never refunds");
        sum = add(sum, g);
        t += 10.0;
    }
    sum
}

#[test]
fn gross_is_usage_without_refund() {
    let mut tl = serving_from_zero();
    tl.noticed = Some((2280.0, 2400.0));
    tl.push(2400.0, S::Ended);
    tl.end = Some((2400.0, Initiator::Provider));
    // `bill` refunds everything; gross keeps the usage, additively over any partition.
    assert_bill(gross(&tl, BIG), b(1980.0, 0.0, 0.0, 300.0, 120.0, 0.0));
    assert_bill(
        gross_partition(&tl, 3000.0),
        b(1980.0, 0.0, 0.0, 300.0, 120.0, 0.0),
    );
    // Settlement = bill − Σ gross = −refund.
    let settle = bill(tl.clone(), BIG).total - gross_partition(&tl, 3000.0).total;
    assert!((settle + 2400.0).abs() < 1e-9, "{settle}");
}

#[test]
fn gross_has_no_minimum_top_up() {
    let mut tl = Timeline {
        running_at: Some(0.0),
        ..Timeline::default()
    };
    tl.push(0.0, S::Booting);
    tl.push(20.0, S::Ended);
    tl.end = Some((20.0, Initiator::User));
    assert_bill(gross(&tl, BIG), b(0.0, 0.0, 0.0, 20.0, 0.0, 0.0));
    // The 60 s minimum is settlement: bill − Σ gross = top-up.
    let settle = bill(tl.clone(), BIG).total - gross_partition(&tl, 100.0).total;
    assert!((settle - 40.0).abs() < 1e-9, "{settle}");
}

#[test]
fn gross_equals_bill_for_survivors() {
    // Alive past the window: no top-up and no refund either way.
    let tl = serving_from_zero();
    for w in [(0.0, 1000.0), (250.0, 260.0), (500.0, 500.0)] {
        assert_bill(gross(&tl, w), bill(tl.clone(), w));
    }
}

/// Long timelines (more cut points than `usage`'s stack buffer) bill the same way.
#[test]
fn many_transitions_use_the_heap_path_identically() {
    let mut tl = serving_from_zero();
    // 20 × (standby 10 s, serving 10 s) on [300, 700): 40 transitions + 4.
    for k in 0..20 {
        let t = 300.0 + 20.0 * f64::from(k);
        tl.push(t, S::Standby);
        tl.push(t + 10.0, S::Serving);
    }
    tl.push(1000.0, S::Ended);
    tl.end = Some((1000.0, Initiator::User));
    let want = b(500.0, 0.0, 200.0, 300.0, 0.0, 0.0);
    assert_bill(bill(tl.clone(), BIG), want);
    assert_bill(gross(&tl, BIG), want);
    assert_bill(gross_partition(&tl, 1100.0), want);
}

mod trace_pricing {
    use super::*;
    use serde_json::json;
    use spotlab_core::provider::{
        price_timestamp, CatalogPricing, PriceClock, PriceMetadata, ProviderSpec, Trace,
    };
    use spotlab_core::KillCause;

    fn trace(origin: &str, start: &str, clock: PriceClock, steps: &[(f64, f64)]) -> Trace {
        let root = std::env::temp_dir().join(format!(
            "spotlab-price-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let rows = root.join("spot.jsonl");
        let meta = root.join("spot.meta.json");
        let coverage = root.join("spot.coverage.json");
        let lines: String = steps.iter().map(|&(t, per_hour)| format!("{}\n", json!({
            "pool_type": "p5.48xlarge", "zone": "use1-az1", "t_s": t, "usd_per_hour": per_hour,
        }))).collect();
        std::fs::write(&rows, lines).unwrap();
        std::fs::write(&meta, json!({
            "schema": "prices.spot.v1", "provider": "aws", "t0_utc": origin, "clock": clock,
            "currency": "USD", "unit": "per_instance_hour", "az_map": {"us-east-1a": "use1-az1"},
        }).to_string()).unwrap();
        std::fs::write(&coverage, json!({
            "schema": "prices.coverage.v1", "coverage": [{
                "pool_type": "p5.48xlarge", "zone": "use1-az1",
                "intervals": [{"start_s": -172800.0, "end_s": 172800.0, "end_inclusive": false}],
            }],
        }).to_string()).unwrap();
        let provider = ProviderSpec::load(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../providers/aws.toml"),
        )
        .unwrap()
        .build(0.6)
        .unwrap();
        let catalog = CatalogPricing::new(provider.catalog, 0.6).unwrap();
        let trace = Trace::load(
            catalog,
            &rows,
            PriceMetadata::load(&meta).unwrap(),
            &coverage,
            price_timestamp(start).unwrap(),
            clock,
        )
        .unwrap();
        std::fs::remove_dir_all(root).unwrap();
        trace
    }

    fn aws_trace(steps: &[(f64, f64)]) -> Trace {
        trace(
            "2026-12-04T10:00:00Z",
            "2026-12-04T09:59:40Z",
            PriceClock::UtcHour,
            steps,
        )
    }

    fn short_life(cause: KillCause) -> PhysicalInstance {
        let initiator = match cause {
            KillCause::Capacity => Initiator::Provider,
            KillCause::User => Initiator::User,
        };
        inst(Timeline {
            transitions: vec![(0.0, S::Serving), (35.0, S::Ended)],
            running_at: Some(0.0),
            end: Some((35.0, initiator)),
            kill_cause: Some(cause),
            ..Timeline::default()
        })
    }

    #[test]
    fn utc_hour_capacity_refunds_both_prices_and_launch_top_up() {
        let price = aws_trace(&[(-3600.0, 3600.0), (-60.0, 7200.0)]);
        let billed = rules().bill(&short_life(KillCause::Capacity), (0.0, 60.0), &price);
        assert_bill(billed, b(20.0 + 15.0 * 2.0, 0.0, 0.0, 25.0, 0.0, 75.0));
    }

    #[test]
    fn utc_hour_user_termination_pays_both_prices_and_launch_top_up() {
        let price = aws_trace(&[(-3600.0, 3600.0), (-60.0, 7200.0)]);
        let billed = rules().bill(&short_life(KillCause::User), (0.0, 60.0), &price);
        assert_bill(billed, b(20.0 + 15.0 * 2.0, 0.0, 0.0, 25.0, 0.0, 0.0));
    }

    #[test]
    fn warm_start_rounding_uses_origin_rate() {
        let price = trace(
            "2026-12-04T10:00:00Z",
            "2026-12-04T10:00:00Z",
            PriceClock::UtcHour,
            &[(-7200.0, 3600.0), (0.0, 7200.0)],
        );
        let end = 50.25;
        let instance = inst(Timeline {
            transitions: vec![(0.0, S::Serving), (end, S::Ended)],
            running_at: Some(-3601.0),
            end: Some((end, Initiator::Provider)),
            kill_cause: Some(KillCause::Capacity),
            ..Timeline::default()
        });
        let billed = rules().bill(&instance, (0.0, 60.0), &price);
        // Charge 0.75 s at the origin rate; the instance's synthetic age excludes refunds.
        assert_bill(billed, b(100.5, 0.0, 0.0, 1.5, 0.0, 0.0));
    }

    #[test]
    fn utc_hour_post_window_refund_ignores_step_outside_window() {
        let instance = short_life(KillCause::Capacity);
        let window = (0.0, 10.0);
        for next_rate in [7200.0, 10800.0] {
            let price = aws_trace(&[(-3600.0, 3600.0), (-60.0, next_rate)]);
            let gross = rules().gross(&instance, window, &price);
            let billed = rules().bill(&instance, window, &price);
            assert_eq!(gross.serving, 10.0);
            assert_eq!(billed.total - gross.serving, -10.0);
            assert_bill(billed, b(10.0, 0.0, 0.0, 0.0, 0.0, 10.0));
        }
    }

    #[test]
    fn next_change_after_skips_intrahour_reversals_and_is_strict() {
        let price = aws_trace(&[
            (-3600.0, 3600.0),
            (-60.0, 7200.0),
            (10.0, 10800.0),
            (3599.0, 7200.0),
            (3600.0, 14400.0),
        ]);
        let pool = short_life(KillCause::Capacity).slot.pool;
        assert_eq!(price.price_per_s(&pool, 19.999), 1.0);
        assert_eq!(price.next_change_after(&pool, 19.999), Some(20.0));
        assert_eq!(price.price_per_s(&pool, 20.0), 2.0);
        assert_eq!(price.price_per_s(&pool, 3619.999), 2.0);
        assert_eq!(price.next_change_after(&pool, 20.0), Some(3620.0));
        assert_eq!(price.price_per_s(&pool, 3620.0), 4.0);
        assert_eq!(price.next_change_after(&pool, 3620.0), None);
        let od = PoolKey {
            market: Market::OnDemand,
            ..pool
        };
        assert_eq!(price.next_change_after(&od, 0.0), None);
        assert_eq!(price.price_per_s(&od, 20.0), price.price_per_s(&od, 3620.0));
    }

    #[test]
    fn raw_quarter_hour_and_pacific_clocks() {
        let pool = short_life(KillCause::Capacity).slot.pool;
        let origin = "2026-03-08T08:00:00Z"; // Pacific midnight, start of the 23-hour day
        let steps = &[(0.0, 3600.0), (60.0, 7200.0)];
        for (clock, next) in [
            (PriceClock::None, 60.0),
            (PriceClock::QuarterHour, 900.0),
            (PriceClock::DayUsPacific, 23.0 * 3600.0),
        ] {
            let price = trace(origin, origin, clock, steps);
            assert_eq!(price.next_change_after(&pool, 0.0), Some(next));
            assert_eq!(price.price_per_s(&pool, next - 0.001), 1.0);
            assert_eq!(price.price_per_s(&pool, next), 2.0);
            assert_eq!(price.next_change_after(&pool, next), None);
        }
    }

    #[test]
    fn refund_causes_select_capacity_and_user() {
        let price = aws_trace(&[(-3600.0, 3600.0), (-60.0, 7200.0)]);
        for (causes, capacity, user) in [
            (r#"["capacity"]"#, 75.0, 0.0),
            (r#"["user"]"#, 0.0, 75.0),
            (r#"["capacity", "user"]"#, 75.0, 75.0),
            ("[]", 0.0, 0.0),
        ] {
            let spec: spotlab_core::BillingSpec = toml::from_str(&format!(
                "rules = \"aws_linux_v1\"\ngranularity_s = 1\nminimum_s = 60\nrefund = {{ kind = \"provider_kill_within\", horizon_s = 3600, causes = {causes} }}"
            )).unwrap();
            let rules = AwsLinuxV1::from_spec(&spec).unwrap();
            for (cause, refund) in [(KillCause::Capacity, capacity), (KillCause::User, user)] {
                assert_eq!(
                    rules.bill(&short_life(cause), (0.0, 60.0), &price).refunded,
                    refund
                );
            }
        }
    }
}
