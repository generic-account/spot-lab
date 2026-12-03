//! `[workload] fixed_concurrency = N` end to end (schemas §5; `SessionFormSource` module docs):
//! the golden `sessions` fixture (12-session file, a full spot kill at t = 20 s with a 2 s
//! notice) rerun at a fixed client count through the real config and driver.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use spotlab::driver::build::{build_driver, load_pricers};
use spotlab::driver::config::RunConfig;
use spotlab_core::workload::sources::{SessionRecord, SessionStatus};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

const REPLAY: &str = r#"composition = { op = "replay" }"#;

/// The `sessions` golden fixture with its `[workload]` composition line replaced by `comp`.
fn fixture_with(comp: &str) -> String {
    let text = std::fs::read_to_string(repo().join("spotlab/tests/golden/fixtures/sessions.toml"))
        .unwrap();
    assert_eq!(text.matches(REPLAY).count(), 1);
    text.replace(REPLAY, comp)
}

/// A finished request: (id, unit, attempts, completion time).
type Req = (String, String, u32, Option<f64>);

fn run_full(text: &str) -> (Vec<SessionRecord>, Vec<Req>) {
    let cfg = RunConfig::from_toml_str(text).unwrap();
    let (pricers, _) = load_pricers(&cfg, &repo()).unwrap();
    let (d, _) = build_driver(&cfg, &repo(), &pricers).unwrap();
    let r = d.run().unwrap();
    let reqs = r
        .driver
        .requests()
        .iter()
        .map(|q| (q.id.0.clone(), q.unit.0.clone(), q.attempts, q.completion_t))
        .collect();
    (r.driver.session_records().expect("closed loop"), reqs)
}

fn run(text: &str) -> Vec<SessionRecord> {
    run_full(text).0
}

/// Session end as its slot sees it (the refill time).
fn end(r: &SessionRecord) -> Option<f64> {
    match r.status {
        SessionStatus::Abandoned => r.abandoned_at,
        SessionStatus::Completed => r.last_outcome_t,
        SessionStatus::Active => None,
    }
}

#[test]
fn fixed_concurrency_through_driver_with_a_kill() {
    let n = 5u32;
    let horizon = 60.0;
    // Zero notice lead: the t = 20 s kill lands on in-flight turns (with the fixture's 2 s
    // notice, drain lets these short turns finish first).
    let text = fixture_with(&format!(
        "composition = {{ op = \"sessions\", horizon_s = {horizon:?} }}\nfixed_concurrency = {n}"
    ))
    .replace("notice = { lead_s = 2 }", "notice = { lead_s = 0 }");
    let (recs, reqs) = run_full(&text);
    let mut by_slot: BTreeMap<u32, Vec<&SessionRecord>> = BTreeMap::new();
    for r in &recs {
        by_slot.entry(r.slot.expect("slot")).or_default().push(r);
    }
    assert_eq!(by_slot.len(), n as usize);
    assert!(recs.len() > 2 * n as usize, "{} sessions", recs.len());
    // The kill does not end sessions: a killed turn is resubmitted under the same request id
    // (one logical request, attempts > 1) and completes; its session's slot refills only at
    // that session's terminal outcome, never at the kill.
    let mut ids: Vec<&str> = reqs.iter().map(|q| q.0.as_str()).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), reqs.len(), "one logical request per id");
    let resubmitted: Vec<&Req> = reqs.iter().filter(|q| q.2 > 1).collect();
    assert!(!resubmitted.is_empty(), "the kill resubmitted no turn");
    for q in &resubmitted {
        let done = q.3.expect("a resubmitted turn completes");
        let s = recs.iter().find(|r| r.unit.0 == q.1).expect("its session");
        assert_eq!(s.status, SessionStatus::Completed, "{}", q.1);
        let e = end(s).unwrap();
        assert!(e >= done, "{}: session ended before its resubmitted turn", q.1);
        let next = recs
            .iter()
            .filter(|r| r.slot == s.slot && r.start > s.start)
            .min_by(|a, b| a.start.total_cmp(&b.start));
        if let Some(next) = next {
            assert_eq!(next.start, e, "{}: refill at the terminal outcome", q.1);
            assert!(next.start > 20.0, "{}: no refill at the kill", q.1);
        }
    }
    // Sessions straddling the t = 20 s kill still run (killed turns are resubmitted, not
    // failed): at least one session spans it.
    assert!(recs
        .iter()
        .any(|r| r.start < 20.0 && end(r).is_some_and(|e| e > 22.0)));
    for (k, mut v) in by_slot {
        v.sort_by(|a, b| a.start.total_cmp(&b.start));
        assert_eq!(v[0].start, 0.0, "slot {k}");
        for w in v.windows(2) {
            assert_eq!(Some(w[1].start), end(w[0]), "slot {k}: refill at the session's end");
        }
        // Coverage up to the horizon: the slot's last session ends at/after it (or is still
        // running at the stop).
        let last = v.last().unwrap();
        assert!(last.start < horizon);
        assert!(end(last).is_none_or(|e| e >= horizon), "slot {k}");
    }
    // Exactly N live sessions at every probe time before the horizon.
    for i in 0..600 {
        let t = i as f64 * 0.1;
        let live = recs
            .iter()
            .filter(|r| r.start <= t && end(r).is_none_or(|e| t < e))
            .count();
        assert_eq!(live, n as usize, "t = {t}");
    }
    // Deterministic.
    assert_eq!(recs, run(&text));
}

/// Exactly what the planner's frontier stage emits: `composition = { op = "sessions" }` (no
/// rate, no horizon_s) plus the key. No horizon = the existing `sessions` default (unbounded):
/// slots keep restarting through t_end until the run stops, so N sessions are live throughout
/// the costed window.
#[test]
fn fixed_concurrency_planner_form_without_horizon() {
    let n = 3u32;
    let text = fixture_with(&format!(
        "composition = {{ op = \"sessions\" }}\nfixed_concurrency = {n}"
    ));
    let cfg = RunConfig::from_toml_str(&text).unwrap();
    assert_eq!(cfg.workload.fixed_concurrency, Some(n));
    assert!(cfg.workload.composition.rate.is_none() && cfg.workload.composition.horizon_s.is_none());
    let t_end = cfg.windows.t_end_s;
    let recs = run(&text);
    assert!(recs.iter().any(|r| r.start >= t_end), "starts continue past t_end");
    for i in 0..(t_end * 10.0) as usize {
        let t = i as f64 * 0.1;
        let live = recs
            .iter()
            .filter(|r| r.start <= t && end(r).is_none_or(|e| t < e))
            .count();
        assert_eq!(live, n as usize, "t = {t}");
    }
}

#[test]
fn fixed_concurrency_config_errors() {
    let err = |comp: &str| RunConfig::from_toml_str(&fixture_with(comp)).unwrap_err();
    let e = err("composition = { op = \"sessions\", rate = 0.5 }\nfixed_concurrency = 4");
    assert!(e.contains("mutually exclusive") && e.contains("rate"), "{e}");
    let e = err("composition = { op = \"replay\" }\nfixed_concurrency = 4");
    assert!(e.contains("mutually exclusive") && e.contains("replay"), "{e}");
    // A zero abandonment deadline would time every session out at its own release and refill
    // at the same instant forever.
    let text = fixture_with("composition = { op = \"sessions\" }\nfixed_concurrency = 4")
        .replace("t_abandon_s = 600", "t_abandon_s = 0");
    let e = RunConfig::from_toml_str(&text).unwrap_err();
    assert!(e.contains("t_abandon_s"), "{e}");
    let e = err("composition = { op = \"sessions\" }\nfixed_concurrency = 0");
    assert!(e.contains(">= 1"), "{e}");
    let text = fixture_with("composition = { op = \"sessions\" }\nfixed_concurrency = 4")
        .replace("form = \"session\"", "form = \"request\"");
    let e = RunConfig::from_toml_str(&text).unwrap_err();
    assert!(e.contains("needs form"), "{e}");
    // Absent key: the fixture parses as before.
    assert!(RunConfig::from_toml_str(&fixture_with(REPLAY))
        .unwrap()
        .workload
        .fixed_concurrency
        .is_none());
}
