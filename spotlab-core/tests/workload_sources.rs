//! Tests for `spotlab_core::workload::sources` (schemas §1, §5 `[workload]`, §7).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use spotlab_core::workload::sources::{
    meta_path, namespace, read_meta, NsMode, RequestComposition, RequestFile, RequestSource,
    SessionComposition, SessionFile, SessionFormSource, SessionRecord, SessionStatus, Window,
    REQUEST_SCHEMA,
};
use spotlab_core::{
    key_hash, keyed_uniform, EventStream, FailKind, KeyPart, Outcome, Peek, Release, RequestId,
    SessionSource,
};

#[path = "support/paths.rs"]
mod paths;

const FIX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");

fn workload_path(name: &str) -> Option<PathBuf> {
    let repo = paths::repo_root(env!("CARGO_MANIFEST_DIR"));
    let path = paths::data_dir(&repo).join("workloads").join(name);
    for required in [&path, &meta_path(&path)] {
        if !required.is_file() {
            eprintln!("skipping: {} not present", required.display());
            return None;
        }
    }
    Some(path)
}

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("spotlab-src-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn sidecar_source_version_uses_last_value_if_string() {
    let dir = tmpdir("source-version");
    let path = dir.join("w.jsonl");
    for (last_value, expected) in [(r#""current""#, Some("current")), ("[1, 2]", None)] {
        std::fs::write(
            meta_path(&path),
            format!(
                r#"{{"schema":"workload.request.v2","source":"synthetic","block_size":4,
                     "max_context":1000,"source_version":"old","extra":{{"unused":[1,2,3]}},
                     "source_version":{last_value}}}"#
            ),
        )
        .unwrap();
        let meta = read_meta(&path, REQUEST_SCHEMA).unwrap();
        assert_eq!(meta.source_version.as_deref(), expected);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// Writes a request-form file: (arrival, input tokens) per line, block size 4, ids = line index.
fn write_requests(
    dir: &Path,
    name: &str,
    rows: &[(f64, u32)],
    duration: f64,
    zst: bool,
) -> PathBuf {
    let mut text = String::new();
    let mut next_block = 0u64;
    for (i, &(a, inp)) in rows.iter().enumerate() {
        let nb = inp.div_ceil(4) as usize;
        let blocks: Vec<u64> = (0..nb)
            .map(|_| {
                next_block += 1;
                next_block
            })
            .collect();
        text += &format!(
            "{{\"id\":\"{i:08}\",\"arrival_s\":{a:?},\"input_tokens\":{inp},\"output_tokens\":3,\"blocks\":{blocks:?}}}\n"
        );
    }
    std::fs::write(
        dir.join(format!("{name}.meta.json")),
        format!(
            r#"{{"schema":"workload.request.v2","source":"synthetic","block_size":4,"hash_scope":"global",
               "max_context":1000,"context_policy":"filter_requests","duration_s":{duration:?},"extra":1}}"#
        ),
    )
    .unwrap();
    if zst {
        let p = dir.join(format!("{name}.jsonl.zst"));
        let bytes = text.as_bytes();
        // Two concatenated frames exercise the multi-frame reader.
        let cut = text[..text.len() / 2].rfind('\n').map_or(0, |i| i + 1);
        let mut z = ruzstd::encoding::compress_to_vec(
            &bytes[..cut],
            ruzstd::encoding::CompressionLevel::Fastest,
        );
        z.extend(ruzstd::encoding::compress_to_vec(
            &bytes[cut..],
            ruzstd::encoding::CompressionLevel::Fastest,
        ));
        std::fs::write(&p, z).unwrap();
        p
    } else {
        let p = dir.join(format!("{name}.jsonl"));
        std::fs::write(&p, text).unwrap();
        p
    }
}

fn drain(src: &mut RequestSource) -> Vec<Release> {
    let mut out = Vec::new();
    while let Some(t) = src.peek_time() {
        let r = src.next().unwrap();
        assert_eq!(r.t, t);
        out.push(r);
    }
    assert!(src.next().is_none());
    out
}

fn summary(rs: &[Release]) -> Vec<(String, f64, u64, bool)> {
    rs.iter()
        .map(|r| (r.id.0.clone(), r.t, r.ns, r.counted))
        .collect()
}

const ROWS: &[(f64, u32)] = &[
    (0.0, 5),
    (0.0, 4),
    (1.5, 9),
    (4.0, 1),
    (4.0, 0),
    (7.25, 8),
    (10.0, 3),
];

#[test]
fn replay_ids_window_and_ties() {
    let dir = tmpdir("replay");
    let p = write_requests(&dir, "w", ROWS, 10.0, false);
    let f = RequestFile::open(&p).unwrap();
    assert_eq!(f.n_requests(), 7);
    let mut src =
        RequestSource::new(&f, &RequestComposition::Replay, 1, Window::new(1.5, 7.25)).unwrap();
    let rs = drain(&mut src);
    let ns = namespace("synthetic", 0, "");
    let ids: Vec<_> = rs.iter().map(|r| r.id.0.as_str()).collect();
    assert_eq!(
        ids,
        [
            "0/00000000",
            "0/00000001",
            "0/00000002",
            "0/00000003",
            "0/00000004",
            "0/00000005",
            "0/00000006"
        ]
    );
    assert!(rs
        .iter()
        .all(|r| r.ns == ns && r.unit.0 == r.id.0 && r.streaming && r.thread.is_none()));
    let counted: Vec<_> = rs.iter().map(|r| r.counted).collect();
    assert_eq!(counted, [false, false, true, true, true, false, false]);
    assert_eq!(rs[2].blocks.input_ids().len(), 3);
    assert_eq!(rs[4].blocks.input_ids().len(), 0);
    assert_eq!(rs[2].blocks.b_in(), 4);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn request_file_validation() {
    let dir = tmpdir("valid");
    let p = write_requests(&dir, "unsorted", &[(2.0, 4), (1.0, 4)], 10.0, false);
    assert!(RequestFile::open(&p)
        .unwrap_err()
        .to_string()
        .contains("sorted"));
    let p = dir.join("w.jsonl");
    std::fs::copy(dir.join("unsorted.meta.json"), dir.join("w.meta.json")).unwrap();
    std::fs::write(
        &p,
        "{\"id\":\"0\",\"arrival_s\":0.0,\"input_tokens\":9,\"output_tokens\":1,\"blocks\":[1]}\n",
    )
    .unwrap();
    assert!(RequestFile::open(&p)
        .unwrap_err()
        .to_string()
        .contains("blocks"));
    std::fs::write(
        dir.join("w.meta.json"),
        r#"{"schema":"workload.request.v3","source":"s","block_size":4,"max_context":1}"#,
    )
    .unwrap();
    assert!(RequestFile::open(&p).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Reference splice by brute force: all (t, copy, line) sorted.
fn splice_reference(rows: &[(f64, u32)], d: f64, offsets: &[f64]) -> Vec<(String, f64)> {
    let mut v = Vec::new();
    for (c, &o) in offsets.iter().enumerate() {
        for (i, &(a, _)) in rows.iter().enumerate() {
            let t = c as f64 * d + if a >= o { a - o } else { a - o + d };
            v.push((t, c, i));
        }
    }
    v.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
    v.into_iter()
        .map(|(t, c, i)| (format!("{c}/{i:08}"), t))
        .collect()
}

#[test]
fn splice_offsets_ids_namespaces_and_order() {
    let dir = tmpdir("splice");
    for zst in [false, true] {
        let p = write_requests(&dir, if zst { "z" } else { "w" }, ROWS, 10.0, zst);
        let f = RequestFile::open(&p).unwrap();
        let comp = RequestComposition::Splice {
            copies: 4,
            random_offset: true,
            ns_mode: NsMode::PerCopy,
        };
        let seed = 0xfeed;
        let mut src = RequestSource::new(&f, &comp, seed, Window::new(10.0, 30.0)).unwrap();
        let want_off: Vec<f64> = (0..4)
            .map(|c| keyed_uniform(seed, &[KeyPart::S("splice"), KeyPart::U(c)]) * 10.0)
            .collect();
        assert_eq!(src.offsets(), &want_off[..]);
        let rs = drain(&mut src);
        assert_eq!(rs.len(), 4 * ROWS.len());
        let got: Vec<_> = rs.iter().map(|r| (r.id.0.clone(), r.t)).collect();
        assert_eq!(got, splice_reference(ROWS, 10.0, &want_off));
        for r in &rs {
            let c: u64 = r.id.0.split('/').next().unwrap().parse().unwrap();
            assert_eq!(r.ns, namespace("synthetic", c, ""));
            assert!(
                r.t >= c as f64 * 10.0 && r.t < (c + 1) as f64 * 10.0,
                "{} {}",
                r.id,
                r.t
            );
            assert_eq!(r.counted, (10.0..30.0).contains(&r.t));
            assert_eq!(r.blocks.ns_for(r.ns, 1), r.ns);
        }
        // Deterministic; a different seed moves the offsets.
        let again =
            drain(&mut RequestSource::new(&f, &comp, seed, Window::new(10.0, 30.0)).unwrap());
        assert_eq!(summary(&rs), summary(&again));
        let other = RequestSource::new(&f, &comp, seed + 1, Window::all()).unwrap();
        assert_ne!(other.offsets(), &want_off[..]);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn splice_without_offset_ties_across_copies_and_shared_ids() {
    let dir = tmpdir("splice0");
    let p = write_requests(&dir, "w", ROWS, 10.0, false);
    let f = RequestFile::open(&p).unwrap();
    let shared: std::collections::BTreeSet<u64> = [1, 2].into();
    let comp = RequestComposition::Splice {
        copies: 2,
        random_offset: false,
        ns_mode: "shared_prefix_ids:1,2".parse().unwrap(),
    };
    let rs = drain(&mut RequestSource::new(&f, &comp, 9, Window::all()).unwrap());
    let got: Vec<_> = rs.iter().map(|r| (r.id.0.clone(), r.t)).collect();
    assert_eq!(got, splice_reference(ROWS, 10.0, &[0.0, 0.0]));
    // Copy 0's a = D line ties with copy 1's a = 0 lines at t = 10: copy 0 first.
    let at10: Vec<_> = got
        .iter()
        .filter(|x| x.1 == 10.0)
        .map(|x| x.0.as_str())
        .collect();
    assert_eq!(at10, ["0/00000006", "1/00000000", "1/00000001"]);
    let ns0 = namespace("synthetic", 0, "");
    let r1 = rs.iter().find(|r| r.id.0 == "1/00000000").unwrap();
    assert_eq!(r1.blocks.input_ids(), vec![1, 2]);
    assert_eq!(r1.blocks.ns_for(r1.ns, 1), ns0);
    assert_eq!(r1.blocks.ns_for(r1.ns, 2), ns0);
    assert_eq!(r1.blocks.ns_for(r1.ns, 3), r1.ns);
    assert_ne!(r1.ns, ns0);
    assert_eq!(
        NsMode::SharedPrefixIds(shared),
        "shared_prefix_ids: 2,1".parse().unwrap()
    );
    assert_eq!("per_copy".parse::<NsMode>().unwrap(), NsMode::PerCopy);
    assert!("shared_prefix_ids:".parse::<NsMode>().is_err());
    assert!("x".parse::<NsMode>().is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn mooncake_splice_streams_lazily() {
    let Some(p) = workload_path("mooncake-conversation.c131072.jsonl") else {
        return;
    };
    let f = RequestFile::open(&p).unwrap();
    let d = f.duration_s();
    let comp = RequestComposition::Splice {
        copies: 3,
        random_offset: true,
        ns_mode: NsMode::PerCopy,
    };
    let mut src = RequestSource::new(&f, &comp, 20261201, Window::new(d, 2.0 * d)).unwrap();
    let mut n = 0u64;
    let mut counted = 0u64;
    let mut last = (f64::NEG_INFINITY, 0u64);
    while let Some(r) = src.next() {
        let c: u64 = r.id.0.split('/').next().unwrap().parse().unwrap();
        assert!((r.t, c) >= last || r.t > last.0);
        last = (r.t, c);
        n += 1;
        counted += r.counted as u64;
    }
    assert_eq!(n, 3 * f.n_requests());
    assert_eq!(counted, f.n_requests());
}

// ---- session form ----------------------------------------------------------------------------

fn fixture_file() -> Arc<SessionFile> {
    Arc::new(SessionFile::open(&Path::new(FIX).join("agentx_3sessions.session.jsonl")).unwrap())
}

/// Simple fixed-service-time driver: unlimited capacity, service time per request id.
/// Completions at time t are delivered before releases at t. Returns id → (release, completion).
fn drive(
    src: &mut SessionFormSource,
    service: impl Fn(&Release) -> f64,
    fail: impl Fn(&Release) -> bool,
) -> BTreeMap<String, (f64, f64)> {
    let mut out = BTreeMap::new();
    // (completion t, seq) -> (id, failed)
    let mut pending: BTreeMap<(u64, u64), (RequestId, f64, bool)> = BTreeMap::new();
    let mut seq = 0u64;
    loop {
        let next_c = pending.first_key_value().map(|(_, v)| v.1);
        let next_r = match src.peek() {
            Peek::At(t) => Some(t),
            Peek::Blocked => None,
            Peek::Exhausted => None,
        };
        match (next_c, next_r) {
            (Some(c), r) if r.is_none_or(|r| c <= r) => {
                let (_, (id, t, failed)) = pending.pop_first().unwrap();
                let o = if failed {
                    Outcome::TimedOut { t }
                } else {
                    Outcome::Completed {
                        t,
                        output_tokens: 0,
                    }
                };
                src.notify(&id, &o);
            }
            (_, Some(t)) => {
                let r = src.next_release().unwrap();
                assert_eq!(r.t, t, "peek time");
                let done = r.t + service(&r);
                out.insert(r.id.0.clone(), (r.t, done));
                pending.insert((done.to_bits(), seq), (r.id.clone(), done, fail(&r)));
                seq += 1;
            }
            (None, None) => break,
            _ => unreachable!(),
        }
    }
    assert_eq!(src.peek(), Peek::Exhausted);
    out
}

#[derive(serde::Deserialize)]
struct RefTimes {
    aisim: (f64, f64),
    py_const7: (f64, f64),
}

fn reference() -> BTreeMap<String, RefTimes> {
    serde_json::from_str(
        &std::fs::read_to_string(Path::new(FIX).join("agentx_3sessions.release_ref.json")).unwrap(),
    )
    .unwrap()
}

fn file_id(runtime: &str) -> &str {
    runtime.split_once('/').unwrap().1
}

#[test]
fn release_rule_reproduces_aisim_dispatch_times() {
    let file = fixture_file();
    assert_eq!(file.n_sessions(), 3);
    assert_eq!(file.n_requests(), 78);
    let rf = reference();
    let mut src =
        SessionFormSource::new(file, SessionComposition::Replay, 0, Window::all()).unwrap();
    let svc = |r: &Release| {
        let x = &rf[file_id(&r.id.0)].aisim;
        x.1 - x.0
    };
    let got = drive(&mut src, svc, |_| false);
    assert_eq!(got.len(), 78);
    let mut max_err = 0.0f64;
    for (id, (rel, done)) in &got {
        let x = &rf[file_id(id)].aisim;
        max_err = max_err.max((rel - x.0).abs()).max((done - x.1).abs());
    }
    eprintln!("AISim fixture: 78 requests, max |release - dispatch| = {max_err:e} s");
    assert!(max_err < 1e-6, "{max_err}");
    let recs = src.session_records();
    assert!(recs
        .iter()
        .all(|r| r.status == SessionStatus::Completed && r.completed == r.n_turns));
}

#[test]
fn release_rule_matches_python_constant_service() {
    let rf = reference();
    let mut src =
        SessionFormSource::new(fixture_file(), SessionComposition::Replay, 0, Window::all())
            .unwrap();
    let got = drive(&mut src, |_| 7.0, |_| false);
    for (id, (rel, done)) in &got {
        let x = &rf[file_id(id)].py_const7;
        assert!(
            (rel - x.0).abs() < 1e-9 && (done - x.1).abs() < 1e-9,
            "{id}: {rel} vs {}",
            x.0
        );
    }
}

#[test]
fn replay_ids_namespaces_and_releases() {
    let file = fixture_file();
    let mut src = SessionFormSource::new(
        file.clone(),
        SessionComposition::Replay,
        0,
        Window::new(0.0, 1.0),
    )
    .unwrap();
    let r = src.next_release().unwrap();
    assert!(r.id.0.starts_with("0/") && r.unit.0.starts_with("0/"));
    assert_eq!(r.thread.as_deref(), Some("main"));
    assert!(r.model.is_some());
    assert!(r.counted);
    // hash_scope = session: ns uses the session's hash_ns_key.
    let key = file.session_id(0).rsplit_once(':').unwrap().0.to_string();
    assert_eq!(r.ns, namespace("agentx", 0, &key));
    assert_eq!(
        r.blocks.input_ids().len(),
        r.input_tokens.div_ceil(64) as usize
    );
    assert_eq!(r.blocks.b_in(), 64);
}

/// A small session file with a fork: 0 → (1 after gap 2, 2 anchored on 0 + 1) → 3 after both.
fn write_sessions(dir: &Path, sessions: usize) -> PathBuf {
    let mut text = String::new();
    for s in 0..sessions {
        let sid = format!("s{s}");
        text += &format!(
            r#"{{"session":"{sid}","hash_ns_key":"k{s}","rec_start_offset_s":{off:?},
"block_parents":[-1,0,1],"block_ids":[10,11,12],"requests":[
{{"id":"{sid}:0","thread":"main","group":null,"model":"m","streaming":true,"input_tokens":8,"output_tokens":4,"leaf_block":1,"ext_leaf_block":2,"rec_arrival_s":0.0,"rec_service_s":1.0,"rec_ttft_s":null,"preds":[],"anchor":null}},
{{"id":"{sid}:1","thread":"main","group":null,"model":"m","streaming":true,"input_tokens":12,"output_tokens":10,"leaf_block":2,"ext_leaf_block":null,"rec_arrival_s":3.0,"rec_service_s":1.0,"rec_ttft_s":null,"preds":[{{"id":"{sid}:0","gap_s":2.0}}],"anchor":null}},
{{"id":"{sid}:2","thread":"sub:a","group":["{sid}:0",null],"model":"h","streaming":false,"input_tokens":3,"output_tokens":1,"leaf_block":0,"ext_leaf_block":null,"rec_arrival_s":1.0,"rec_service_s":1.0,"rec_ttft_s":null,"preds":[],"anchor":{{"id":"{sid}:0","offset_s":1.0}}}},
{{"id":"{sid}:3","thread":"main","group":null,"model":"m","streaming":true,"input_tokens":4,"output_tokens":6,"leaf_block":0,"ext_leaf_block":null,"rec_arrival_s":9.0,"rec_service_s":2.0,"rec_ttft_s":null,"preds":[{{"id":"{sid}:1","gap_s":0.5}},{{"id":"{sid}:2","gap_s":0.0}}],"anchor":null}}]}}"#,
            off = 5.0 * s as f64
        )
        .replace('\n', "");
        text.push('\n');
    }
    std::fs::write(
        dir.join("s.meta.json"),
        r#"{"schema":"workload.session.v2","source":"syn","block_size":4,"hash_scope":"session","max_context":100}"#,
    )
    .unwrap();
    let p = dir.join("s.jsonl");
    std::fs::write(&p, text).unwrap();
    p
}

#[test]
fn release_rule_on_synthetic_session() {
    let dir = tmpdir("syn");
    let file = Arc::new(SessionFile::open(&write_sessions(&dir, 1)).unwrap());
    let mut src =
        SessionFormSource::new(file, SessionComposition::Replay, 0, Window::all()).unwrap();
    assert_eq!(src.peek(), Peek::At(0.0));
    let got = drive(
        &mut src,
        |r| if r.id.0.ends_with(":0") { 4.0 } else { 1.5 },
        |_| false,
    );
    // 0: [0,4]; 2 anchored: 0+1 = 1 -> [1,2.5]; 1: 4+2 = 6 -> [6,7.5]; 3: max(7.5+0.5, 2.5) = 8.
    assert_eq!(got["0/s0:0"], (0.0, 4.0));
    assert_eq!(got["0/s0:2"], (1.0, 2.5));
    assert_eq!(got["0/s0:1"], (6.0, 7.5));
    assert_eq!(got["0/s0:3"], (8.0, 9.5));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn peek_blocked_and_extension_blocks() {
    let dir = tmpdir("blk");
    let file = Arc::new(SessionFile::open(&write_sessions(&dir, 1)).unwrap());
    let mut src =
        SessionFormSource::new(file, SessionComposition::Replay, 0, Window::all()).unwrap();
    let r0 = src.next_release().unwrap();
    assert_eq!(r0.blocks.input_ids(), vec![10, 11]);
    assert_eq!(r0.blocks.extension_ids(), vec![12]);
    let r2 = src.next_release().unwrap();
    assert_eq!(r2.id.0, "0/s0:2");
    assert_eq!(r2.thread.as_deref(), Some("sub:a"));
    assert!(!r2.streaming);
    assert_eq!(src.peek(), Peek::Blocked);
    assert!(src.next_release().is_none());
    src.notify(
        &r0.id,
        &Outcome::Completed {
            t: 1.0,
            output_tokens: 4,
        },
    );
    assert_eq!(src.peek(), Peek::At(3.0));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn abandonment_stops_session_and_lists_unreleased() {
    let dir = tmpdir("abandon");
    let file = Arc::new(SessionFile::open(&write_sessions(&dir, 2)).unwrap());
    let mut src =
        SessionFormSource::new(file, SessionComposition::Replay, 0, Window::all()).unwrap();
    // Session s0's anchored turn 2 times out; turn 0 completes later (in flight at abandonment).
    let got = drive(
        &mut src,
        |r| if r.id.0.ends_with(":0") { 4.0 } else { 1.5 },
        |r| r.id.0 == "0/s0:2",
    );
    assert!(got.contains_key("0/s0:0") && got.contains_key("0/s0:2"));
    assert!(!got.contains_key("0/s0:1") && !got.contains_key("0/s0:3"));
    assert_eq!(got.keys().filter(|k| k.contains("s1:")).count(), 4);
    let recs = src.session_records();
    assert_eq!(recs.len(), 2);
    assert_eq!(recs[0].status, SessionStatus::Abandoned);
    assert_eq!(recs[0].abandoned_at, Some(2.5));
    assert_eq!(
        (recs[0].released, recs[0].completed, recs[0].failed),
        (2, 1, 1)
    );
    assert_eq!(
        recs[0].unreleased,
        vec![RequestId("0/s0:1".into()), RequestId("0/s0:3".into())]
    );
    assert_eq!(recs[1].status, SessionStatus::Completed);
    assert_eq!(src.abandoned_unreleased(), recs[0].unreleased);
    assert_eq!(src.drain_finished().len(), 2);
    assert!(src.session_records().is_empty());

    // Failure while a sibling is queued (ready, not yet released) withdraws it.
    let file = Arc::new(SessionFile::open(&write_sessions(&dir, 1)).unwrap());
    let mut src =
        SessionFormSource::new(file, SessionComposition::Replay, 0, Window::all()).unwrap();
    let r0 = src.next_release().unwrap(); // turn 2 is now queued at t = 1
    src.notify(
        &r0.id,
        &Outcome::Failed {
            t: 0.5,
            reason: FailKind::WorkerKilled,
        },
    );
    assert_eq!(src.peek(), Peek::Exhausted);
    let rec = &src.session_records()[0];
    assert_eq!(rec.unreleased.len(), 3);
    assert_eq!(rec.status, SessionStatus::Abandoned);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn session_composition_starts_picks_ids_and_window() {
    let file = fixture_file();
    let seed = key_hash(20261201, &[KeyPart::S("rep"), KeyPart::U(0)]);
    let rate = 1.0 / 600.0;
    let comp = SessionComposition::Sessions {
        rate_per_s: rate,
        horizon_s: Some(20_000.0),
    };
    let window = Window::new(3000.0, 15_000.0);
    let run = || {
        let mut src = SessionFormSource::new(file.clone(), comp, seed, window).unwrap();
        let got = drive(&mut src, |_| 2.0, |_| false);
        (got, src.session_records())
    };
    let (got, recs) = run();
    // Expected starts and picks from the keyed families.
    let mut t = 0.0;
    let mut want = Vec::new();
    for d in 0u64.. {
        let u = keyed_uniform(seed, &[KeyPart::S("session_gap"), KeyPart::U(d)]);
        t += -(1.0 - u).ln() / rate;
        if t >= 20_000.0 {
            break;
        }
        let pick = key_hash(seed, &[KeyPart::S("session_pick"), KeyPart::U(d)]) % 3;
        want.push((d, t, pick as usize));
    }
    assert!(want.len() > 10);
    assert_eq!(recs.len(), want.len());
    for (r, &(d, t, pick)) in recs.iter().zip(&want) {
        assert_eq!((r.draw, r.start, r.file_index), (d, t, pick));
        assert_eq!(r.unit.0, format!("{d}/{}", file.session_id(pick)));
        assert_eq!(r.counted, window.contains(t));
        assert_eq!(r.status, SessionStatus::Completed);
    }
    let n_turns: u32 = recs.iter().map(|r| r.n_turns).sum();
    assert_eq!(got.len(), n_turns as usize);
    // Ids carry the draw index; each draw's first turn starts at the draw's start.
    for r in &recs {
        let first = format!("{}/{}:0", r.draw, file.session_id(r.file_index));
        assert_eq!(got[&first].0, r.start);
    }
    // Deterministic.
    let (got2, recs2) = run();
    assert_eq!(got, got2);
    assert_eq!(recs, recs2);
}

#[test]
fn session_composition_namespaces_and_tie_order() {
    let dir = tmpdir("ties");
    let file = Arc::new(SessionFile::open(&write_sessions(&dir, 1)).unwrap());
    // Very high rate: many sessions overlap; releases must come out in (t, draw, position) order.
    let comp = SessionComposition::Sessions {
        rate_per_s: 10.0,
        horizon_s: Some(5.0),
    };
    let mut src = SessionFormSource::new(file, comp, 7, Window::new(1.0, 3.0)).unwrap();
    let mut order = Vec::new();
    let mut inflight = Vec::new();
    loop {
        match src.peek() {
            Peek::At(_) => {
                let r = src.next_release().unwrap();
                let d: u64 = r.id.0.split('/').next().unwrap().parse().unwrap();
                assert_eq!(r.ns, namespace("syn", d, "k0"));
                assert_eq!(
                    r.counted,
                    (1.0..3.0).contains(
                        &src.session_records()
                            .iter()
                            .find(|s| s.draw == d)
                            .unwrap()
                            .start
                    )
                );
                order.push((r.t, d, r.id.0.clone()));
                inflight.push(r);
            }
            Peek::Blocked => {
                // Complete everything at a common later time (100, then 200) so that dependents tie.
                for r in inflight.drain(..) {
                    let t = if r.t < 100.0 { 100.0 } else { 200.0 };
                    src.notify(
                        &r.id,
                        &Outcome::Completed {
                            t,
                            output_tokens: 1,
                        },
                    );
                }
            }
            Peek::Exhausted => break,
        }
    }
    let mut sorted = order.clone();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let o: Vec<_> = order.iter().map(|x| (x.0, x.1)).collect();
    let s: Vec<_> = sorted.iter().map(|x| (x.0, x.1)).collect();
    assert_eq!(o, s);
    // At t = 102.0 (completion 100 + gap 2) every draw's turn 1 ties: draw order.
    let at102: Vec<_> = order.iter().filter(|x| x.0 == 102.0).map(|x| x.1).collect();
    assert!(at102.len() > 5 && at102.windows(2).all(|w| w[0] < w[1]));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn calibration_mean_offered_tokens() {
    let dir = tmpdir("calib");
    let file = SessionFile::open(&write_sessions(&dir, 3)).unwrap();
    let o = file.offered_tokens_per_session();
    assert_eq!((o.input, o.output, o.total), (27.0, 21.0, 48.0));
    let lam = spotlab_core::workload::sources::calibrated_session_rate(0.7, 4800.0, o.total);
    assert!((lam - 70.0).abs() < 1e-12);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn session_file_validation() {
    let dir = tmpdir("sval");
    let p = write_sessions(&dir, 1);
    let good = std::fs::read_to_string(&p).unwrap();
    for (from, to, what) in [
        (
            r#""leaf_block":1,"ext"#,
            r#""leaf_block":2,"ext"#,
            "path length",
        ),
        (
            r#""preds":[{"id":"s0:0","gap_s":2.0}]"#,
            r#""preds":[{"id":"s0:9","gap_s":2.0}]"#,
            "earlier",
        ),
        (r#""gap_s":2.0"#, r#""gap_s":-2.0"#, "gap_s"),
        (
            r#""block_parents":[-1,0,1]"#,
            r#""block_parents":[-1,2,1]"#,
            "parents",
        ),
        (r#""ext_leaf_block":2"#, r#""ext_leaf_block":0"#, "extend"),
    ] {
        assert!(good.contains(from), "{from}");
        std::fs::write(&p, good.replacen(from, to, 1)).unwrap();
        let e = SessionFile::open(&p).unwrap_err().to_string();
        assert!(e.contains(what), "{what}: {e}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

fn rss_kb(field: &str) -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines()
        .find(|l| l.starts_with(field))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|x| x.parse().ok())
        .unwrap_or(0)
}

/// Loads the 262k AgentX file and runs one session composition hour; reports RSS.
/// `cargo test --profile sim -p spotlab-core --test workload_sources -- --ignored --nocapture agentx_262k`
#[test]
#[ignore]
fn agentx_262k_load_memory() {
    let Some(p) = workload_path("agentx/agentx_mc262144_trunc_split1800_allmodels.jsonl.zst") else {
        return;
    };
    let before = rss_kb("VmRSS:");
    let t0 = std::time::Instant::now();
    let file = Arc::new(SessionFile::open(&p).unwrap());
    let load_s = t0.elapsed().as_secs_f64();
    let after = rss_kb("VmRSS:");
    let o = file.offered_tokens_per_session();
    eprintln!(
        "agentx 262k: {} sessions, {} requests, {} trie nodes; load {load_s:.2}s; RSS {} -> {} MB (peak {} MB); E[tokens/session] in {:.0} out {:.0}",
        file.n_sessions(),
        file.n_requests(),
        file.n_trie_nodes(),
        before / 1024,
        after / 1024,
        rss_kb("VmHWM:") / 1024,
        o.input,
        o.output
    );
    assert_eq!(file.n_sessions(), 784);
    assert_eq!(file.n_requests(), 44242);
    let comp = SessionComposition::Sessions {
        rate_per_s: 1.0 / 60.0,
        horizon_s: Some(6.0 * 3600.0),
    };
    let mut src =
        SessionFormSource::new(file.clone(), comp, 3, Window::new(3600.0, 5.0 * 3600.0)).unwrap();
    let got = drive(&mut src, |r| 0.5 + r.output_tokens as f64 * 0.01, |_| false);
    eprintln!(
        "6 h composition: {} releases, {} sessions; RSS {} MB (peak {} MB)",
        got.len(),
        src.session_records().len(),
        rss_kb("VmRSS:") / 1024,
        rss_kb("VmHWM:") / 1024
    );
}

// ---- fixed_concurrency -----------------------------------------------------------------------

/// As [`drive`], asserting after every step whose time is before `horizon` that exactly `n`
/// sessions are live (activated, neither finished nor abandoned).
fn drive_fc(
    src: &mut SessionFormSource,
    n: usize,
    horizon: f64,
    service: impl Fn(&Release) -> f64,
    fail: impl Fn(&Release) -> bool,
) -> BTreeMap<String, (f64, f64)> {
    assert_eq!(src.n_live(), n, "t = 0");
    let mut out = BTreeMap::new();
    let mut pending: BTreeMap<(u64, u64), (RequestId, f64, bool)> = BTreeMap::new();
    let mut seq = 0u64;
    loop {
        let next_c = pending.first_key_value().map(|(_, v)| v.1);
        let next_r = match src.peek() {
            Peek::At(t) => Some(t),
            Peek::Blocked | Peek::Exhausted => None,
        };
        let now = match (next_c, next_r) {
            (Some(c), r) if r.is_none_or(|r| c <= r) => {
                let (_, (id, t, failed)) = pending.pop_first().unwrap();
                let o = if failed {
                    Outcome::TimedOut { t }
                } else {
                    Outcome::Completed {
                        t,
                        output_tokens: 0,
                    }
                };
                src.notify(&id, &o);
                t
            }
            (_, Some(t)) => {
                let r = src.next_release().unwrap();
                assert_eq!(r.t, t, "peek time");
                let done = r.t + service(&r);
                out.insert(r.id.0.clone(), (r.t, done));
                pending.insert((done.to_bits(), seq), (r.id.clone(), done, fail(&r)));
                seq += 1;
                t
            }
            (None, None) => break,
            _ => unreachable!(),
        };
        if now < horizon {
            assert_eq!(src.n_live(), n, "live sessions at t = {now}");
        }
    }
    assert_eq!(src.peek(), Peek::Exhausted);
    out
}

/// Session end as the slot sees it: the abandoning outcome, else the last outcome.
fn fc_end(r: &SessionRecord) -> f64 {
    r.abandoned_at.or(r.last_outcome_t).unwrap()
}

/// Checks the slot structure of a finished fixed-concurrency run: draws 0..n start at 0 in
/// slots 0..n; each slot's sessions are back to back (next start = previous end); each slot's
/// i-th pick follows the keyed family; no start at or after the horizon, and the last session
/// of every slot ends at or after it. Returns the per-slot pick sequences.
fn check_fc_slots(
    recs: &[SessionRecord],
    file: &SessionFile,
    seed: u64,
    n: u32,
    horizon: f64,
) -> Vec<Vec<usize>> {
    let mut by_slot: BTreeMap<u32, Vec<&SessionRecord>> = BTreeMap::new();
    for r in recs {
        by_slot.entry(r.slot.expect("slot")).or_default().push(r);
    }
    assert_eq!(by_slot.len(), n as usize);
    let mut draws: Vec<u64> = recs.iter().map(|r| r.draw).collect();
    draws.sort_unstable();
    assert_eq!(draws, (0..recs.len() as u64).collect::<Vec<_>>(), "draws are 0..len");
    let mut picks = Vec::new();
    for (k, mut v) in by_slot {
        v.sort_by(|a, b| a.start.total_cmp(&b.start).then(a.draw.cmp(&b.draw)));
        assert_eq!((v[0].start, v[0].draw), (0.0, k as u64), "slot {k} first session");
        for (i, r) in v.iter().enumerate() {
            assert!(r.start < horizon);
            assert_ne!(r.status, SessionStatus::Active);
            let h = key_hash(
                seed,
                &[KeyPart::S("fc_session_pick"), KeyPart::U(k as u64), KeyPart::U(i as u64)],
            );
            assert_eq!(r.file_index, (h % file.n_sessions() as u64) as usize);
            assert_eq!(r.unit.0, format!("{}/{}", r.draw, file.session_id(r.file_index)));
            if i > 0 {
                assert_eq!(r.start, fc_end(v[i - 1]), "slot {k} session {i} refill");
            }
        }
        assert!(fc_end(v.last().unwrap()) >= horizon, "slot {k} refilled up to the horizon");
        picks.push(v.iter().map(|r| r.file_index).collect());
    }
    picks
}

fn draw_of(r: &Release) -> u64 {
    r.id.0.split('/').next().unwrap().parse().unwrap()
}

#[test]
fn fixed_concurrency_keeps_n_live_and_refills_on_completion() {
    let dir = tmpdir("fc");
    let file = Arc::new(SessionFile::open(&write_sessions(&dir, 3)).unwrap());
    let seed = key_hash(5, &[KeyPart::S("rep"), KeyPart::U(0)]);
    let horizon = 60.0;
    let window = Window::new(10.0, 50.0);
    let run = |n: u32| {
        let comp = SessionComposition::FixedConcurrency {
            n,
            horizon_s: Some(horizon),
        };
        let mut src = SessionFormSource::new(file.clone(), comp, seed, window).unwrap();
        // Service varies with the draw index so slots desynchronize.
        let got = drive_fc(
            &mut src,
            n as usize,
            horizon,
            |r| 1.0 + 0.1 * (draw_of(r) % 7) as f64,
            |_| false,
        );
        (got, src.session_records())
    };
    let (got, recs) = run(4);
    assert!(recs.len() > 4 * 3, "several sessions per slot: {}", recs.len());
    assert!(recs.iter().all(|r| r.status == SessionStatus::Completed));
    let picks4 = check_fc_slots(&recs, &file, seed, 4, horizon);
    for r in &recs {
        assert_eq!(r.counted, window.contains(r.start));
        // The session's first turn is released at its start (rec_arrival_s = 0).
        let first = format!("{}/{}:0", r.draw, file.session_id(r.file_index));
        assert_eq!(got[&first].0, r.start);
    }
    // Deterministic.
    let (got2, recs2) = run(4);
    assert_eq!(got, got2);
    assert_eq!(recs, recs2);
    // Comparable across N: slot k's pick sequence is the same keyed stream for any N.
    let (_, recs2) = run(2);
    let picks2 = check_fc_slots(&recs2, &file, seed, 2, horizon);
    for k in 0..2 {
        let m = picks2[k].len().min(picks4[k].len());
        assert!(m > 1);
        assert_eq!(picks2[k][..m], picks4[k][..m], "slot {k}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn fixed_concurrency_refills_on_abandonment() {
    let dir = tmpdir("fcab");
    let file = Arc::new(SessionFile::open(&write_sessions(&dir, 2)).unwrap());
    let horizon = 40.0;
    let comp = SessionComposition::FixedConcurrency {
        n: 3,
        horizon_s: Some(horizon),
    };
    let mut src = SessionFormSource::new(file.clone(), comp, 11, Window::all()).unwrap();
    // Every third draw's anchored turn 2 times out while turn 0 is still in flight: the
    // session is abandoned at the timeout and its slot restarts then, not when turn 0 drains.
    let fail = |r: &Release| draw_of(r) % 3 == 1 && r.id.0.ends_with(":2");
    drive_fc(&mut src, 3, horizon, |r| if r.id.0.ends_with(":0") { 4.0 } else { 1.5 }, fail);
    let recs = src.session_records();
    let abandoned: Vec<_> = recs
        .iter()
        .filter(|r| r.status == SessionStatus::Abandoned)
        .collect();
    assert!(abandoned.len() >= 2, "{}", abandoned.len());
    for a in &abandoned {
        let t = a.abandoned_at.unwrap();
        // Turn 0 was still in flight and completed after the abandonment.
        assert!(a.last_outcome_t.unwrap() > t);
        if t < horizon {
            let next = recs
                .iter()
                .find(|r| r.slot == a.slot && r.start == t)
                .expect("refill at the abandonment");
            assert!(next.draw > a.draw);
        }
    }
    check_fc_slots(&recs, &file, 11, 3, horizon);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn fixed_concurrency_validation_and_unbounded_horizon() {
    let dir = tmpdir("fcval");
    let file = Arc::new(SessionFile::open(&write_sessions(&dir, 1)).unwrap());
    let zero = SessionComposition::FixedConcurrency {
        n: 0,
        horizon_s: None,
    };
    assert!(SessionFormSource::new(file.clone(), zero, 0, Window::all()).is_err());
    // Horizon at 0: nothing starts.
    let none = SessionComposition::FixedConcurrency {
        n: 2,
        horizon_s: Some(0.0),
    };
    let src = SessionFormSource::new(file.clone(), none, 0, Window::all()).unwrap();
    assert_eq!(src.peek(), Peek::Exhausted);
    // Unbounded: always N live, never exhausted; Blocked while every slot waits on a turn.
    let comp = SessionComposition::FixedConcurrency {
        n: 2,
        horizon_s: None,
    };
    let mut src = SessionFormSource::new(file, comp, 0, Window::all()).unwrap();
    let mut inflight: Vec<Release> = Vec::new();
    for _ in 0..200 {
        while let Peek::At(_) = src.peek() {
            inflight.push(src.next_release().unwrap());
        }
        assert_eq!(src.peek(), Peek::Blocked);
        let r = inflight.remove(0);
        src.notify(
            &r.id,
            &Outcome::Completed {
                t: r.t + 1.0,
                output_tokens: 0,
            },
        );
        assert_eq!(src.n_live(), 2);
    }
    assert!(src.session_records().len() > 10);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Simultaneous outcomes: two slots play the same one-session file with constant service, so
/// both sessions end at the same instant. Outcomes are notified in the order the turns were
/// released ((t, draw, position) tie order), so slot 0 refills first and takes the lower draw,
/// and the new sessions' first turns release in draw order at that instant.
#[test]
fn fixed_concurrency_simultaneous_ends_pin_draw_and_release_order() {
    let dir = tmpdir("fcsim");
    let file = Arc::new(SessionFile::open(&write_sessions(&dir, 1)).unwrap());
    let comp = SessionComposition::FixedConcurrency {
        n: 2,
        horizon_s: Some(12.0),
    };
    let mut src = SessionFormSource::new(file, comp, 3, Window::all()).unwrap();
    // Each session: 0 [0,1]; 2 anchored at 1 → [1,2]; 1 at 1+2 = 3 → [3,4]; 3 at max(4.5, 2)
    // → [4.5,5.5]. Sessions end at 5.5 and 11.0.
    let mut order: Vec<(String, f64)> = Vec::new();
    let mut pending: BTreeMap<(u64, u64), RequestId> = BTreeMap::new();
    let mut seq = 0u64;
    loop {
        let next_c = pending.first_key_value().map(|(k, _)| f64::from_bits(k.0));
        let next_r = match src.peek() {
            Peek::At(t) => Some(t),
            _ => None,
        };
        match (next_c, next_r) {
            (Some(c), r) if r.is_none_or(|r| c <= r) => {
                let (_, id) = pending.pop_first().unwrap();
                src.notify(&id, &Outcome::Completed { t: c, output_tokens: 0 });
            }
            (_, Some(_)) => {
                let r = src.next_release().unwrap();
                order.push((r.id.0.clone(), r.t));
                pending.insert(((r.t + 1.0).to_bits(), seq), r.id.clone());
                seq += 1;
            }
            (None, None) => break,
            _ => unreachable!(),
        }
    }
    let firsts: Vec<(String, f64)> = order
        .iter()
        .filter(|(id, _)| id.ends_with(":0"))
        .cloned()
        .collect();
    let want: Vec<(String, f64)> = [(0, 0.0), (1, 0.0), (2, 5.5), (3, 5.5), (4, 11.0), (5, 11.0)]
        .iter()
        .map(|&(d, t)| (format!("{d}/s0:0"), t))
        .collect();
    assert_eq!(firsts, want);
    let recs = src.session_records();
    assert_eq!(recs.len(), 6);
    for r in &recs {
        assert_eq!(r.slot, Some((r.draw % 2) as u32), "draw {}", r.draw);
        assert_eq!(r.start, [0.0, 5.5, 11.0][(r.draw / 2) as usize]);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
