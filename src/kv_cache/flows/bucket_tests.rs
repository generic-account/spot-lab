use super::*;

fn flow(f: &mut Flows, id: &str, path: &[EdgeId], bytes: u64) {
    f.submit(
        id.into(),
        Owner::External,
        path.to_vec(),
        bytes,
        0.0,
        f.now(),
    );
}

fn finish(f: &mut Flows, id: &str) -> f64 {
    f.take_flow_stat(id).unwrap().completed_at
}

fn levels(f: &Flows, edges: &[EdgeId]) -> Vec<f64> {
    edges
        .iter()
        .map(|&e| f.bucket_level_at(e, f.now()).unwrap())
        .collect()
}

fn two_buckets() -> (Flows, [EdgeId; 2]) {
    let mut f = Flows::new();
    let tx = f.add_edge("tx", 16.0);
    let rx = f.add_edge("rx", 16.0);
    f.set_bucket(tx, 8.0, 16.0, 8.0, 1.0);
    f.set_bucket(rx, 4.0, 16.0, 20.0, 1.0);
    flow(&mut f, "probe", &[tx, rx], 48);
    (f, [tx, rx])
}

fn exact_step(f: &mut Flows, at: f64) -> Vec<(Owner, String)> {
    assert_eq!(f.next_completion_delay(), Some(at - f.now()));
    f.advance(at)
}

#[test]
fn advance_across_tx_rx_and_resume_matches_incremental_and_projection() {
    let (f, edges) = two_buckets();
    let mut one = f.clone();
    let mut many = f.clone();
    assert!(exact_step(&mut many, 1.0).is_empty()); // TX depletes
    assert_eq!(levels(&many, &edges), [0.0, 8.0]);
    assert!(exact_step(&mut many, 3.0).is_empty()); // RX depletes
    assert_eq!(levels(&many, &edges), [0.0, 0.0]);
    assert!(exact_step(&mut many, 5.0).is_empty()); // TX resumes
    assert_eq!(levels(&many, &edges), [8.0, 0.0]);
    let done = exact_step(&mut many, 7.0);
    assert_eq!(one.advance(7.0), done);
    assert_eq!(finish(&mut one, "probe"), 7.0);
    assert_eq!(finish(&mut many, "probe"), 7.0);
    assert_eq!(levels(&one, &edges), levels(&many, &edges));
    for e in edges {
        assert_eq!(f.bucket_level_at(e, 7.0), one.bucket_level_at(e, 7.0));
    }
    assert_eq!(f.project_completions(&|_, _| true), [("probe".into(), 7.0)]);
    let pending = [pending(&edges, 8.0, 0.0)];
    assert_eq!(
        f.project_admission_at(7.0, &|_| true, 1, &pending),
        one.project_admission(&|_| true, 1, &pending),
    );
    assert_eq!(f.now(), 0.0);
}

#[test]
fn submit_cancel_and_capacity_changes_settle_old_rates() {
    let (mut f, edges) = two_buckets();
    // Submission itself crosses both depletions, a resume and a completion.
    f.submit("new".into(), Owner::External, edges.to_vec(), 40, 0.0, 11.0);
    assert_eq!(levels(&f, &edges), [8.0, 16.0]);
    assert_eq!(finish(&mut f, "probe"), 7.0);
    assert!(f.advance(11.0).iter().any(|(_, id)| id == "probe"));
    assert!(f.take_completed(Owner::External).unwrap().contains("probe"));

    let mut cancel = f.clone();
    let mut resize = f;
    for sim in [&mut cancel, &mut resize] {
        sim.advance(13.0); // TX depletes at 12 s and RX depletes at 13 s.
        sim.advance(13.25); // Progress is lazy after the boundary.
    }
    let sent = 16.0 + 8.0 + 4.0 * 0.25;
    cancel.cancel("new");
    assert!((cancel.edges()[edges[1]].bytes_moved - (48.0 + sent)).abs() < 1e-10);
    resize.set_capacity(edges[1], 2.0);
    assert_eq!(resize.bucket_level_at(edges[1], 13.25), None);
    assert_eq!(resize.rate_of("new"), Some(2.0));
    assert!((resize.cancel_remaining("new").unwrap() - (40.0 - sent)).abs() < 1e-10);
}

#[test]
fn one_flow_has_analytic_depletion_completion_and_idle_refill() {
    let mut f = Flows::new();
    let e = f.add_edge("nic", 100.0);
    f.set_bucket(e, 20.0, 100.0, 160.0, 1.0);
    flow(&mut f, "a", &[e], 240);
    assert_eq!(f.rate_of("a"), Some(100.0));
    exact_step(&mut f, 2.0);
    assert_eq!(f.bucket_level_at(e, 2.0), Some(0.0));
    assert_eq!(f.rate_of("a"), Some(20.0));
    exact_step(&mut f, 4.0);
    assert_eq!(finish(&mut f, "a"), 4.0);
    assert_eq!(f.next_completion_delay(), None);
    assert_eq!(f.bucket_level_at(e, 6.0), Some(40.0));
    assert_eq!(f.bucket_level_at(e, 20.0), Some(160.0));
}

#[test]
fn tiny_buckets_use_base() {
    let mut f = Flows::new();
    let e = f.add_edge("nic", 10.0);
    for max in [0.0, 1.0] {
        f.set_bucket(e, 2.0, 10.0, max, 1.0);
        assert_eq!(f.bucket_level_at(e, 0.0), None);
        assert_eq!(f.edges()[e].capacity, 2.0);
    }
    f.set_bucket(e, 2.0, 3.0, 10.0, 1.0);
    assert_eq!(f.bucket_level_at(e, 0.0), None);
}

#[test]
fn two_flows_share_base_and_a_second_bottleneck_prevents_depletion() {
    let mut f = Flows::new();
    let e = f.add_edge("nic", 10.0);
    let cap = f.add_edge("other", 1.0);
    f.set_bucket(e, 4.0, 10.0, 12.0, 1.0);
    flow(&mut f, "constrained", &[e, cap], 100);
    f.advance(3.0);
    assert_eq!(f.bucket_level_at(e, 3.0), Some(12.0));
    flow(&mut f, "shared", &[e], 100);
    assert_eq!(f.rate_of("shared"), Some(9.0));
    exact_step(&mut f, 5.0);
    assert_eq!(f.rate_of("constrained"), Some(1.0));
    assert_eq!(f.rate_of("shared"), Some(3.0));
    assert_eq!(f.edges()[e].capacity, 4.0);
}

#[test]
fn one_weight_load_matches_the_fixed_peak_schedule() {
    let mut legacy = Flows::new();
    let rx = legacy.add_edge("rx", 100.0);
    let mut bucketed = legacy.clone();
    bucketed.set_bucket(rx, 20.0, 100.0, 1000.0, 1.0);
    for f in [&mut legacy, &mut bucketed] {
        flow(f, "wl:model", &[rx], 40);
        exact_step(f, 0.4);
        assert_eq!(finish(f, "wl:model"), 0.4);
        assert_eq!(f.edges()[rx].bytes_moved, 40.0);
    }
}

#[test]
fn shared_rx_completion_and_migration_cancel_at_depletion() {
    let mut f = Flows::new();
    let rx = f.add_edge("rx", 12.0);
    f.mark_nic(rx);
    f.set_bucket(rx, 4.0, 12.0, 16.0, 1.0);
    flow(&mut f, "wl:model", &[rx], 12);
    f.submit("rec:mig:0".into(), Owner::Migration, vec![rx], 40, 0.0, 0.0);
    assert_eq!(f.rate_of("wl:model"), Some(6.0));
    assert_eq!(f.rate_of("rec:mig:0"), Some(6.0));
    assert_eq!(
        exact_step(&mut f, 2.0),
        [(Owner::External, "wl:model".into())]
    );
    assert_eq!(f.edges()[rx].capacity, 4.0);
    assert_eq!(f.cancel_remaining("rec:mig:0"), Some(28.0));
    assert_eq!(f.edges()[rx].bytes_moved, 24.0);
    assert_eq!(f.bucket_level_at(rx, 2.0), Some(0.0));
}

#[test]
fn sub_tick_bucket_boundary_is_exact_inside_advance() {
    let mut f = Flows::new();
    let e = f.add_edge("nic", 1e14);
    f.set_bucket(e, 1.0, 1e14, 1.25, 1.0);
    flow(&mut f, "a", &[e], 10);
    let at = 1.25 / (1e14 - 1.0);
    assert!(at < f.done_eps());
    assert_eq!(f.next_completion_delay(), Some(f.done_eps()));
    let mut incremental = f.clone();
    incremental.advance(at);
    f.advance(1e-12);
    incremental.advance(1e-12);
    assert_eq!(levels(&f, &[e]), levels(&incremental, &[e]));
    assert_eq!(f.rate_of("a"), Some(1.0));
    assert_eq!(incremental.rate_of("a"), Some(1.0));
    assert_eq!(f.edges()[e].bytes_moved, incremental.edges()[e].bytes_moved);
    assert!(f.edges()[e].bytes_moved < 1.26);
}

#[test]
fn short_bucket_resumes_only_after_full_refill_even_when_already_due() {
    let mut f = Flows::new();
    let e = f.add_edge("nic", 10.0);
    f.set_bucket(e, 2.0, 10.0, 4.0, 1.0);
    flow(&mut f, "a", &[e], 100);
    exact_step(&mut f, 0.5);
    f.cancel("a");
    assert_eq!(f.next_completion_delay(), None);
    f.advance(2.25);
    assert_eq!(f.bucket_level_at(e, 2.25), Some(3.5));
    assert_eq!(f.edges()[e].capacity, 2.0);
    f.submit("b".into(), Owner::External, vec![e], 100, 0.0, 2.5);
    assert_eq!(f.rate_of("b"), Some(10.0));
    exact_step(&mut f, 3.0);
    assert_eq!(f.rate_of("b"), Some(2.0));
}

#[test]
fn advance_fast_path_does_not_skip_a_pending_depletion() {
    let (mut f, edges) = two_buckets();
    assert_eq!(f.next_completion_delay(), Some(1.0));
    f.advance(0.875);
    assert_eq!(f.edges()[edges[0]].bytes_moved, 0.0);
    assert_eq!(f.bucket_level_at(edges[0], 0.875), Some(1.0));
    f.advance(1.25);
    assert_eq!(f.edges()[edges[0]].bytes_moved, 18.0);
    assert_eq!(f.rate_of("probe"), Some(8.0));
}

#[test]
fn reusing_a_nic_slot_replaces_capacity_and_credits() {
    let (mut f, [tx, rx]) = two_buckets();
    f.mark_nic(tx);
    f.advance(1.0);
    assert_eq!(f.bucket_level_at(tx, 1.0), Some(0.0));
    f.cancel("probe");
    f.set_capacity(tx, 9.0);
    assert_eq!(f.bucket_level_at(tx, 1.0), None);
    assert_eq!(f.edges()[tx].capacity, 9.0);
    f.set_bucket(tx, 5.0, 15.0, 30.0, 0.5);
    assert_eq!(f.bucket_level_at(tx, 1.0), Some(15.0));
    f.set_bucket(tx, 2.0, 12.0, 20.0, 1.0);
    flow(&mut f, "replacement", &[tx], 100);
    assert_eq!(f.bucket_level_at(tx, 1.0), Some(20.0));
    assert_eq!(f.bucket_level_at(rx, 1.0), Some(8.0));
    assert_eq!(f.rate_of("replacement"), Some(12.0));
}

fn pending(path: &[EdgeId], bytes: f64, latency: f64) -> PendingFlow {
    PendingFlow {
        path: path.to_vec(),
        bytes,
        latency,
        cap: None,
        class: FlowClass::Wl,
        deadline: None,
    }
}

fn projection_fixture() -> (Flows, [EdgeId; 2]) {
    let (mut f, edges) = two_buckets();
    f.submit(
        "wl:late".into(),
        Owner::External,
        vec![edges[1]],
        4,
        3.5,
        0.0,
    );
    (f, edges)
}

#[test]
fn project_completions_matches_the_simulation_without_arrivals_with_buckets() {
    let (mut f, edges) = projection_fixture();
    f.next_completion_delay();
    f.advance(0.25);
    let expected = f.project_completions(&|_, _| true);
    assert_eq!(expected, [("probe".into(), 8.0), ("wl:late".into(), 5.5)]);
    f.advance(9.0);
    for (id, at) in expected {
        assert_eq!(finish(&mut f, &id), at);
    }
    assert_eq!(f.edges()[edges[1]].bytes_moved, 52.0);
}

#[test]
fn project_admission_at_a_later_clock_matches_an_advance_there_with_buckets() {
    let (f, edges) = projection_fixture();
    let pending = [pending(&edges, 12.0, 0.5), pending(&edges, 8.0, 0.0)];
    let active = |id: &str| id == "probe";
    let projected = f.project_admission_at(5.75, &active, 1, &pending);
    let mut live = f.clone();
    live.advance(5.75);
    assert_eq!(projected, live.project_admission(&active, 1, &pending));
    live.advance(8.0);
    let mut enter = finish(&mut live, "probe");
    for (i, p) in pending.iter().enumerate() {
        let id = format!("{VIRTUAL_ID}{i:08}");
        live.submit(
            id.clone(),
            Owner::External,
            p.path.clone(),
            p.bytes as u64,
            p.latency,
            enter,
        );
        assert_eq!(projected[i].enter, enter);
        assert_eq!(projected[i].flowing, enter);
        assert_eq!(projected[i].latency_left, p.latency);
        while live.contains(&id) {
            let at = live
                .next_boundary()
                .or_else(|| {
                    live.next_completion_delay();
                    live.next_boundary()
                })
                .unwrap();
            live.advance(at);
        }
        enter = finish(&mut live, &id);
        assert_eq!(projected[i].end, enter);
    }
}

#[test]
fn deadline_projection_rejects_a_flow_that_fits_at_peak_rate() {
    let mut f = Flows::new();
    let e = f.add_edge("tx", 10.0);
    f.set_bucket(e, 2.0, 10.0, 8.0, 1.0);
    let mut p = pending(&[e], 20.0, 0.0);
    p.deadline = Some(3.0);
    let deadline = p.deadline.unwrap();
    assert!(f.estimate_new(&p.path, p.bytes, p.latency) <= deadline);
    let admitted = f.project_admission(&|_| false, 1, &[p])[0];
    assert_eq!(admitted.end, 6.0);
    assert!(admitted.end > deadline);
}

#[test]
fn admission_settles_lazy_progress_before_reallocating() {
    let mut f = Flows::new();
    let e = f.add_edge("nic", 10.0);
    f.set_bucket(e, 2.0, 10.0, 80.0, 1.0);
    flow(&mut f, "live", &[e], 100);
    assert_eq!(f.next_completion_delay(), Some(10.0));

    let arrivals = [pending(&[e], 50.0, 0.0)];
    let projected = f.project_admission_at(5.0, &|_| false, 1, &arrivals);
    assert_eq!(projected[0].end, 35.0);
    f.advance(5.0);
    assert_eq!(f.edges()[e].bytes_moved, 0.0);
    assert_eq!(f.project_admission(&|_| false, 1, &arrivals), projected);
    flow(&mut f, "new", &[e], 50);
    f.advance(35.0);
    assert_eq!(finish(&mut f, "new"), projected[0].end);
}

#[test]
fn depletion_at_zero_is_independent_of_intermediate_steps_and_disjoint_events() {
    let mut f = Flows::new();
    let e = f.add_edge("nic", 10.0);
    let other = f.add_edge("other", 10.0);
    f.set_bucket(e, 2.0, 10.0, 9.0, 1.0);
    flow(&mut f, "a", &[e], 100);
    let mut split = f.clone();
    let mut disjoint = f.clone();

    split.advance(1.0);
    assert_eq!(split.bucket_level_at(e, 1.0), Some(1.0));
    assert_eq!(split.rate_of("a"), Some(10.0));
    disjoint.submit("latent".into(), Owner::External, vec![other], 10, 1.0, 0.0);
    assert_eq!(
        disjoint.project_completions(&|_, _| true),
        [("a".into(), 45.5), ("latent".into(), 2.0)]
    );
    for sim in [&mut f, &mut split, &mut disjoint] {
        sim.advance(45.5);
        assert_eq!(finish(sim, "a"), 45.5);
        assert_eq!(sim.bucket_level_at(e, 45.5), Some(0.0));
    }
}

#[test]
fn projected_admission_reports_unpaid_setup_like_legacy() {
    let mut legacy = Flows::new();
    let e = legacy.add_edge("nic", 2000.0);
    let mut bucketed = legacy.clone();
    bucketed.set_bucket(e, 1000.0, 2000.0, 10000.0, 1.0);
    let setup = 0.5;
    let arrivals = [pending(&[e], 2000.0, setup)];
    let expected = legacy.project_admission(&|_| false, 1, &arrivals);
    let projected = bucketed.project_admission(&|_| false, 1, &arrivals);
    assert_eq!(projected, expected);
    let a = projected[0];
    assert_eq!(a.flowing, 0.0);
    assert_eq!(a.latency_left, setup);
    let copy_s = a.end - a.flowing - setup.min(a.latency_left);
    assert_eq!(copy_s, 1.0);
    assert_eq!(a.flowing + setup + copy_s, 1.5);
}

#[test]
fn paying_latency_does_not_count_as_starvation() {
    let mut f = Flows::new();
    let e = f.add_edge("nic", 2000.0);
    f.set_bucket(e, 1000.0, 2000.0, 10000.0, 1.0);
    f.submit("rec:mig:0".into(), Owner::Migration, vec![e], 1000, 0.5, 0.0);
    f.advance(1.0);
    assert_eq!(f.class_stats[FlowClass::Rec.idx()].starved_s, 0.0);

    f.set_capacity(e, 0.0);
    f.submit("rec:mig:1".into(), Owner::Migration, vec![e], 1000, 0.5, 1.0);
    f.advance(2.0);
    assert_eq!(f.class_stats[FlowClass::Rec.idx()].starved_s, 0.5);
}

#[test]
fn remaining_time_includes_latency_and_depletion() {
    let mut f = Flows::new();
    let e = f.add_edge("nic", 10.0);
    f.set_bucket(e, 2.0, 10.0, 8.0, 1.0);
    f.submit("a".into(), Owner::External, vec![e], 20, 1.0, 0.0);
    assert_eq!(f.estimate_remaining("a"), 7.0);
    assert_eq!(f.estimate_remaining("missing"), 0.0);
    f.advance(0.5);
    assert_eq!(f.estimate_remaining("a"), 6.5);
}

#[test]
fn latency_expiry_is_anchored_to_unmaterialized_transfer() {
    let mut f = Flows::new();
    let e = f.add_edge("nic", 10.0);
    f.set_bucket(e, 2.0, 10.0, 8.0, 1.0);
    f.submit("a".into(), Owner::External, vec![e], 20, 2.0, 0.0);
    assert_eq!(f.next_completion_delay(), Some(2.0));
    f.advance(0.5);
    assert_eq!(f.in_flight["a"].last_update, 0.0);
    f.schedule_bucket_boundaries();
    assert_eq!(f.next_completion_delay(), Some(1.5));
}

#[test]
fn widen_uses_capacity_after_an_idle_resume() {
    let mut f = Flows::new();
    let e = f.add_edge("nic", 10.0);
    f.set_bucket(e, 2.0, 10.0, 4.0, 0.0);
    assert_eq!(f.next_completion_delay(), None);
    // Construct a lazy idle resume directly. Public advance normally
    // materializes it because it guards the fast path on next_idle_resume_at.
    f.now = 2.0;
    assert_eq!(f.edges()[e].capacity, 2.0);
    f.widen(e, 3.0);
    assert_eq!(f.edges()[e].capacity, 13.0);
    assert_eq!(f.bucket_level_at(e, 2.0), None);
}

#[test]
fn clearing_the_last_bucket_keeps_latency_out_of_bandwidth_allocation() {
    let mut f = Flows::new();
    let nic = f.add_edge("nic", 10.0);
    let other = f.add_edge("other", 10.0);
    f.set_bucket(nic, 2.0, 10.0, 8.0, 1.0);
    f.submit("latent".into(), Owner::External, vec![other], 100, 2.0, 0.0);
    flow(&mut f, "live", &[other], 100);
    assert_eq!(f.rate_of("live"), Some(10.0));
    f.advance(0.5);
    f.set_capacity(nic, 10.0);
    assert_eq!(f.bucket_level_at(nic, 0.5), None);
    assert_eq!(f.rate_of("latent"), Some(0.0));
    assert_eq!(f.rate_of("live"), Some(10.0));
    assert_eq!(f.next_completion_delay(), Some(1.5));
    f.advance(2.0);
    assert_eq!(f.rate_of("live"), Some(5.0));
    assert_eq!(f.rate_of("latent"), Some(5.0));
}
