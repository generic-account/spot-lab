use serde_json::{json, Value as Json};
use spotlab::driver::config::{identify, ContentCache};
use spotlab_core::input_id::{content_id, InputKind};
use spotlab_core::{key_hash, KeyPart};
use std::fmt::Write as _;
use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};
use toml::Value;

fn fixture() -> Json {
    serde_json::from_str(include_str!("fixtures/ids_v3.json")).unwrap()
}

fn repo() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap()
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("spotlab-ids-v3-{}-{name}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write(path: &Path, content: impl AsRef<[u8]>) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, content).unwrap();
}

fn kind(name: &str) -> InputKind {
    match name {
        "file" => InputKind::File,
        "file+sidecar" => InputKind::FileSidecar,
        "dir" => InputKind::Dir,
        _ => panic!("unknown input kind {name}"),
    }
}

#[test]
fn framing_and_canonical_vectors() {
    let f = fixture();
    for vector in f["framing_vectors"].as_array().unwrap() {
        let dir = Scratch::new(vector["id"].as_str().unwrap());
        let input = dir.0.join("input.jsonl");
        if let Some(files) = vector["files"].as_object() {
            for (name, bytes) in files {
                write(&input.join(name), bytes.as_str().unwrap());
            }
            if let Some(empty) = vector["empty_dirs"].as_array() {
                for name in empty {
                    fs::create_dir_all(input.join(name.as_str().unwrap())).unwrap();
                }
            }
        } else {
            write(&input, vector["file"].as_str().unwrap());
            if let Some(sidecar) = vector["sidecar"].as_str() {
                write(&input.with_extension("meta.json"), sidecar);
            }
        }
        assert_eq!(
            content_id(&input, kind(vector["kind"].as_str().unwrap())).unwrap(),
            vector["sha256"].as_str().unwrap(),
            "{}",
            vector["id"]
        );
    }
    for vector in f["canonical_vectors"].as_array().unwrap() {
        let canonical = vector["r_fragment"].to_string();
        assert_eq!(canonical, vector["canonical"].as_str().unwrap());
        assert_eq!(
            format!("{:016x}", key_hash(0, &[KeyPart::S(&canonical)])),
            vector["id_of"].as_str().unwrap()
        );
    }
}

fn input_ref(path: &str) -> Value {
    Value::Table(toml::Table::from_iter([
        ("path".into(), Value::String(path.into())),
        ("sha256".into(), Value::String("{{content_id}}".into())),
    ]))
}

fn from_json(value: &Json) -> Value {
    if let Some(path) = value["input_ref"].as_str() {
        return input_ref(path);
    }
    match value {
        Json::Object(map) => Value::Table(
            map.iter()
                .map(|(key, value)| (key.clone(), from_json(value)))
                .collect(),
        ),
        Json::Array(array) => Value::Array(array.iter().map(from_json).collect()),
        other => Value::try_from(other).unwrap(),
    }
}

fn edit(cfg: &mut Value, path: &[Json], value: Option<Value>) {
    let (key, prefix) = path.split_last().unwrap();
    let mut node = cfg;
    for step in prefix {
        node = match step.as_str() {
            Some(key) => node
                .as_table_mut()
                .unwrap()
                .entry(key.to_string())
                .or_insert_with(|| Value::Table(toml::Table::new())),
            None => &mut node.as_array_mut().unwrap()[step.as_u64().unwrap() as usize],
        };
    }
    let table = node.as_table_mut().unwrap();
    let key = key.as_str().unwrap();
    if let Some(value) = value {
        table.insert(key.into(), value);
    } else {
        assert!(table.remove(key).is_some());
    }
}

fn fill_refs(value: &mut Value, root: &Path, f: &Json, prefix: &str) {
    match value {
        Value::Table(table)
            if table.get("sha256").and_then(Value::as_str) == Some("{{content_id}}") =>
        {
            let path = table["path"].as_str().unwrap();
            let kind =
                f["inputs"]["repo"][path]
                    .as_str()
                    .unwrap_or(if path.ends_with("/systems") {
                        "dir"
                    } else {
                        "file"
                    });
            let relocated = format!("{prefix}{path}");
            let hash = match content_id(&root.join(&relocated), self::kind(kind)) {
                Ok(hash) => hash,
                Err(error) if error.contains("input_not_regular") => "0".repeat(64),
                Err(error) => panic!("{error}"),
            };
            table.insert("path".into(), Value::String(relocated));
            table.insert("sha256".into(), Value::String(hash));
        }
        Value::Table(table) => {
            for (_, entry) in table.iter_mut() {
                fill_refs(entry, root, f, prefix);
            }
        }
        Value::Array(array) => {
            for entry in array {
                fill_refs(entry, root, f, prefix);
            }
        }
        _ => {}
    }
}

fn materialize(f: &Json, base: &str, ops: &[Json], root: &Path) -> String {
    for (path, kind) in f["inputs"]["repo"].as_object().unwrap() {
        let path = Path::new(path);
        write(&root.join(path), fs::read(repo().join(path)).unwrap());
        if kind == "file+sidecar" {
            let sidecar = spotlab_core::env::trace::meta_path_for(path);
            write(
                &root.join(&sidecar),
                fs::read(repo().join(&sidecar)).unwrap(),
            );
        }
    }
    for (path, content) in f["inputs"]["synthetic"].as_object().unwrap() {
        write(&root.join(path), content.as_str().unwrap());
    }
    let variant = &f["variants"][base];
    let source = variant["base"].as_str().unwrap_or(base);
    let mut cfg: Value = toml::from_str(f["bases"][source]["v3_toml"].as_str().unwrap()).unwrap();
    let mut prefix = "";
    let mut reformat = false;
    for op in variant["ops"].as_array().into_iter().flatten().chain(ops) {
        let path = || op["path"].as_array().unwrap();
        match op["op"].as_str().unwrap() {
            "set" => edit(&mut cfg, path(), Some(from_json(&op["value"]))),
            "delete" => edit(&mut cfg, path(), None),
            "set_toml_literal" => {
                let literal: Value =
                    toml::from_str(&format!("value = {}", op["literal"].as_str().unwrap()))
                        .unwrap();
                edit(&mut cfg, path(), Some(literal["value"].clone()));
            }
            "set_input_ref" => edit(
                &mut cfg,
                path(),
                Some(input_ref(op["input"].as_str().unwrap())),
            ),
            "set_input_ref_sha256" => {
                let mut path = path().clone();
                path.push(json!("sha256"));
                edit(&mut cfg, &path, Some(from_json(&op["sha256"])));
            }
            "replace_input_text" => {
                let path = root.join(op["input"].as_str().unwrap());
                let text = fs::read_to_string(&path).unwrap();
                let old = op["old"].as_str().unwrap();
                assert_eq!(text.matches(old).count(), 1, "{}", path.display());
                write(&path, text.replace(old, op["new"].as_str().unwrap()));
            }
            "add_input_file" => write(
                &root.join(op["input"].as_str().unwrap()),
                op["content"].as_str().unwrap(),
            ),
            "add_input_symlink" => {
                #[cfg(unix)]
                std::os::unix::fs::symlink(
                    op["target"].as_str().unwrap(),
                    root.join(op["input"].as_str().unwrap()),
                )
                .unwrap();
            }
            "relocate_all_inputs" => {
                prefix = op["prefix"].as_str().unwrap();
                let directories: Vec<_> = fs::read_dir(root).unwrap().map(|e| e.unwrap()).collect();
                fs::create_dir(root.join(prefix)).unwrap();
                for entry in directories {
                    fs::rename(entry.path(), root.join(prefix).join(entry.file_name())).unwrap();
                }
            }
            "reformat" => reformat = true,
            other => panic!("unexpected test operation {other}"),
        }
    }
    fill_refs(&mut cfg, root, f, prefix);
    let text = toml::to_string(&cfg).unwrap();
    if reformat {
        let mut top = String::new();
        let mut sections = Vec::<String>::new();
        let mut previous = "";
        for line in text.lines() {
            if line.starts_with('[') {
                let group = line
                    .trim_start_matches('[')
                    .split(['.', ']'])
                    .next()
                    .unwrap();
                if group != previous {
                    sections.push(String::from("# reordered\n"));
                    previous = group;
                }
            }
            let output = sections.last_mut().unwrap_or(&mut top);
            writeln!(output, "{line}").unwrap();
        }
        return top + &sections.into_iter().rev().collect::<String>();
    }
    text
}

#[test]
fn id0_vectors_and_batch_equals_single() {
    let f = fixture();
    let scratch = Scratch::new("id0");
    let mut results = BTreeMap::new();
    let mut requests = Vec::new();
    let mut expected = Vec::new();
    for name in ["pd", "ec", "trace", "aisim"] {
        let base = scratch.0.join(name);
        let text = materialize(&f, name, &[], &base);
        let result = json!(identify(&text, &base, &mut ContentCache::default()).unwrap());
        let expected_base = f["bases"].get(name).unwrap_or(&f["variants"][name]);
        for key in ["run_id", "env_id", "candidate_id"] {
            assert_eq!(
                result[key], expected_base["expected_ids"][key],
                "{name}: {key}; r={}",
                result["r"]
            );
        }
        requests.push(json!({"text": text, "base": base}));
        expected.push(result.clone());
        results.insert(name, result);
    }
    for section in ["mutations", "non_mutations", "errors"] {
        for vector in f["id0_vectors"][section].as_array().unwrap() {
            let name = vector["id"].as_str().unwrap();
            let base = vector["base"].as_str().unwrap();
            let root = scratch.0.join(name);
            let text = materialize(&f, base, vector["ops"].as_array().unwrap(), &root);
            if let Some(field) = vector["expect_input_error"].as_str() {
                let config: Value = toml::from_str(&text).unwrap();
                let reference = field.split('.').fold(&config, |table, key| &table[key]);
                let path = reference["path"].as_str().unwrap();
                let error = content_id(&root.join(path), InputKind::Dir).unwrap_err();
                assert!(error.contains("input_not_regular"), "{name}: {error}");
            }
            let observed = identify(&text, &root, &mut ContentCache::default());
            let result = if let Some(error) = vector["expect_error"].as_str() {
                let actual = observed.unwrap_err();
                assert!(actual.contains(error), "{name}: {actual}");
                json!({"error": actual})
            } else {
                let actual = json!(observed.unwrap_or_else(|e| panic!("{name}: {e}")));
                let comparison;
                let reference = if let Some(ops) = vector["compare_ops"].as_array() {
                    let comparison_root = scratch.0.join(format!("{name}-comparison"));
                    let text = materialize(&f, base, ops, &comparison_root);
                    comparison = json!(identify(&text, &comparison_root, &mut ContentCache::default()).unwrap());
                    &comparison
                } else {
                    &results[vector["compare_to"].as_str().unwrap_or(base)]
                };
                for (key, relation) in vector["expect"].as_object().unwrap() {
                    assert_eq!(
                        actual[key] == reference[key],
                        relation == "same",
                        "{name}: {key}"
                    );
                    if vector.get("compare_ops").is_none() {
                        assert_eq!(actual[key], vector["expected_ids"][key], "{name}: {key}");
                    }
                }
                results.insert(name, actual.clone());
                actual
            };
            requests.push(json!({"text": text, "base": root}));
            expected.push(result);
        }
    }
    let cli = env!("CARGO_BIN_EXE_spotlab-run");
    let mut child = Command::new(cli)
        .arg("identity")
        .arg("--batch")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || {
        for request in requests {
            writeln!(stdin, "{request}").unwrap();
        }
    });
    let output = child.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(output.status.success());
    let actual: Vec<Json> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(actual, expected);
    assert!(f["planner_vectors"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v["id"] == "identity_batch_equals_single"));
}

#[test]
fn batch_path_and_malformed_line() {
    let f = fixture();
    let root = Scratch::new("batch-path");
    let text = materialize(&f, "pd", &[], &root.0);
    write(&root.0.join("configs/run.toml"), &text);
    let expected = json!(identify(&text, &root.0, &mut ContentCache::default()).unwrap());
    let mut child = Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
        .args(["identity", "--batch"])
        .current_dir(&root.0)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    writeln!(stdin, "{}", json!({"path": "configs/run.toml"})).unwrap();
    writeln!(stdin, "{{").unwrap();
    writeln!(stdin, "{}", json!({"text": text, "base": "."})).unwrap();
    drop(stdin);
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let records: Vec<Json> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(records.len(), 3);
    assert_eq!(records[0], expected);
    assert!(records[1]["error"].as_str().unwrap().starts_with("config_error:"));
    assert_eq!(records[2], expected);
}

#[test]
fn legacy_vectors() {
    let f = fixture();
    assert_eq!(f["legacy_vectors"][0]["id"], "goldens_v2_ids");
    let goldens = repo().join("spotlab/tests/golden");
    let mut count = 0;
    let mut cache = ContentCache::default();
    for entry in fs::read_dir(&goldens).unwrap() {
        let entry = entry.unwrap();
        let manifest = entry.path().join("manifest.json");
        if !manifest.is_file() {
            continue;
        }
        let expected: Json = serde_json::from_slice(&fs::read(manifest).unwrap()).unwrap();
        let config = goldens
            .join("fixtures")
            .join(entry.file_name())
            .with_extension("toml");
        let actual =
            json!(identify(&fs::read_to_string(config).unwrap(), repo(), &mut cache).unwrap());
        for key in ["run_id", "env_id", "candidate_id"] {
            assert_eq!(actual[key], expected[key], "{:?}: {key}", entry.file_name());
        }
        count += 1;
    }
    assert_eq!(count, 14);

    let vector = f["legacy_vectors"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["id"] == "v2_nonfinite_projection")
        .unwrap();
    let mut raw: Value = toml::from_str(
        f["bases"][vector["base"].as_str().unwrap()]["v2_toml"].as_str().unwrap(),
    ).unwrap();
    let patch: toml::Table = toml::from_str(&format!(
        "{} = {}", vector["field"].as_str().unwrap(), vector["literal"].as_str().unwrap(),
    )).unwrap();
    raw["timeouts"].as_table_mut().unwrap().extend(patch);
    let actual = identify(&toml::to_string(&raw).unwrap(), repo(), &mut cache).unwrap();
    assert_eq!(actual.run_id, vector["run_id"].as_str().unwrap());
    assert_eq!(
        actual.r["timeouts"].get(vector["field"].as_str().unwrap()),
        Some(&Json::Null),
    );
}

/// Planner reuse is implemented in Python. Run its shared-vector harness with the
/// newly compiled binary from the Cargo gate as well as from the Python suite.
#[test]
fn planner_vectors() {
    let python = std::env::var_os("SPOTLAB_PYTHON")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("BURST_ENV").map(|base| PathBuf::from(base).join("venv/bin/python"))
        })
        .or_else(|| {
            let local = repo().join(".venvs/tools/bin/python");
            local.is_file().then_some(local)
        })
        .unwrap_or_else(|| PathBuf::from("python3"));
    let output = Command::new(python)
        .env("SPOTLAB_RUN", env!("CARGO_BIN_EXE_spotlab-run"))
        .current_dir(repo())
        .args([
            "-m",
            "pytest",
            "-q",
            "tools/tests/test_ids_v3.py",
            "-k",
            "test_planner_vectors or test_dedup_identical_cells or test_relocated_merge",
        ])
        .output()
        .expect("launch the planner tools virtualenv");
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn speculation_acceptance_is_execution_identity() {
    let f = fixture();
    let root = Scratch::new("role-spec");
    let text = materialize(&f, "pd", &[], &root.0);
    let with_spec =
        format!("{text}\n[roles.decode.spec]\nmethod = \"ngram\"\nnextn = 2\nacceptance = [0.6]\n");
    let mut cache = ContentCache::default();
    let first = identify(&with_spec, &root.0, &mut cache).unwrap();
    let second = identify(&with_spec.replace("[0.6]", "[0.5]"), &root.0, &mut cache).unwrap();
    assert_eq!(
        first.r["roles"]["decode"]["spec"]["acceptance"],
        json!([0.6, 0.0])
    );
    assert_eq!(first.r["roles"]["decode"]["spec"]["drafter_kv"], "counted");
    assert_eq!(first.candidate_id, second.candidate_id);
    assert_ne!(first.run_id, second.run_id);
}

#[test]
fn pricing_input_mutations_and_start_grouping() {
    let f = fixture();
    let scratch = Scratch::new("pricing-identity");
    let root = &scratch.0;
    let op = |path: Json, value: Json| json!({"op": "set", "path": path, "value": value});
    let pricing = json!({
        "model": "trace", "quantize": "utc_hour",
        "rows": {"input_ref": "price/spot.jsonl"},
        "meta": {"input_ref": "price/spot.meta.json"},
        "coverage": {"input_ref": "price/spot.coverage.json"},
    });
    let mut ops = vec![
        op(json!(["pricing"]), pricing),
        op(json!(["t0_utc"]), json!("2026-12-04T09:59:40Z")),
    ];
    for path in ["spot.jsonl", "spot.meta.json", "spot.coverage.json"] {
        write(&root.join("price").join(path), "original");
    }
    let resolve = |text: &str| identify(text, root, &mut ContentCache::default());
    let text = materialize(&f, "pd", &ops, root);
    let baseline = resolve(&text).unwrap();
    for (id, field, file) in [
        ("price_rows_edit", "rows", "spot.jsonl"),
        ("price_meta_sidecar_edit", "meta", "spot.meta.json"),
        ("price_coverage_edit", "coverage", "spot.coverage.json"),
    ] {
        let path = root.join("price").join(file);
        let key = format!("pricing.{field}");
        assert_eq!(baseline.inputs[&key]["kind"], "file", "{id}");
        assert_eq!(baseline.r["pricing"][field], baseline.inputs[&key], "{id}");
        write(&path, "updated");
        assert_eq!(resolve(&text).unwrap_err(), format!("input_digest_mismatch: {key}"), "{id}");
        let updated = resolve(&materialize(&f, "pd", &ops, root)).unwrap();
        assert_ne!(updated.run_id, baseline.run_id, "{id}");
        assert_ne!(updated.env_id, baseline.env_id, "{id}");
        assert_eq!(updated.candidate_id, baseline.candidate_id, "{id}");
        write(&path, "original");
    }
    ops[1] = op(json!(["t0_utc"]), json!("2026-12-04T05:00:40-05:00"));
    let shifted = resolve(&materialize(&f, "pd", &ops, root)).unwrap();
    assert_eq!(shifted.r["t0_utc"], "2026-12-04T10:00:40Z");
    assert_ne!(shifted.run_id, baseline.run_id);
    assert_eq!(shifted.env_id, baseline.env_id);
    assert_eq!(shifted.candidate_id, baseline.candidate_id);
    ops.push(json!({"op": "relocate_all_inputs", "prefix": "relocated/"}));
    let relocated = resolve(&materialize(&f, "pd", &ops, root)).unwrap();
    assert_eq!(relocated.run_id, shifted.run_id);
    assert_eq!(relocated.env_id, shifted.env_id);
    assert_eq!(relocated.r, shifted.r);
}

#[test]
fn spotweave_router_and_effective_memory_are_run_identity() {
    let f = fixture();
    let root = Scratch::new("spotweave-identity");
    let base = materialize(&f, "pd", &[], &root.0);
    let mut cache = ContentCache::default();
    let resolve = |text: &str, cache: &mut ContentCache| identify(text, &root.0, cache).unwrap();
    let original = resolve(&base, &mut cache);
    let empty = resolve(
        &format!("{base}\n[engine.memory]\nsource = {{ policy = \"promote\" }}\n"),
        &mut cache,
    );
    assert_eq!(original.run_id, empty.run_id);

    let selected = resolve(
        &format!(
            "{base}\n[engine.router]\npolicy = \"spotweave\"\n\
             [engine.memory]\ntiers = [\"host_dram\"]\n[engine.decode.memory]\n"
        ),
        &mut cache,
    );
    let explicit = format!(
        "{base}\n[engine.router]\npolicy = \"spotweave\"\n\
         [engine.decode_router]\npolicy = \"spotweave\"\n\
         [engine.prefill.memory]\ntiers = [\"host_dram\"]\n"
    );
    assert_eq!(selected.run_id, resolve(&explicit, &mut cache).run_id);
    assert_ne!(original.run_id, selected.run_id);
    assert_eq!(original.candidate_id, selected.candidate_id);
    assert_eq!(original.env_id, selected.env_id);
    let engine = &selected.r["engine"];
    assert_eq!(engine["router"]["policy"], "spotweave");
    assert_eq!(engine["decode_router"]["policy"], "spotweave");
    assert_eq!(engine["roles"]["prefill"]["memory"]["tiers"], json!(["host_dram"]));
    assert_eq!(engine["roles"]["prefill"]["memory"]["policies"]["write"]["policy"], "write_back");
    assert!(engine["roles"]["decode"].get("memory").is_none());

    let write_through = resolve(
        &format!("{explicit}write = {{ policy = \"write_through\" }}\n"),
        &mut cache,
    );
    assert_ne!(selected.run_id, write_through.run_id);
    let explicit_decode = resolve(
        &explicit.replace(
            "[engine.decode_router]\npolicy = \"spotweave\"",
            "[engine.decode_router]\npolicy = \"least_loaded\"",
        ),
        &mut cache,
    );
    assert_eq!(explicit_decode.r["engine"]["decode_router"]["policy"], "least_loaded");
    assert_ne!(selected.run_id, explicit_decode.run_id);
}

#[test]
fn run_v3_spotweave_reuses_shared_prefill_kv_after_an_eviction() {
    let f = fixture();
    let root = Scratch::new("spotweave-prefill-kv");
    let hardware = format!(
        "{}\n{}",
        include_str!("../../catalog/hardware/h100.toml"),
        r#"
[[memory.stores]]
name = "shared_kv"
per = "cluster"
capacity = 1e12
aggregate_bandwidth = 1e12

[[memory.links]]
name = "shared-kv"
from = "network"
to = "shared_kv"
bandwidth = 1e12
"#,
    );
    let workload = concat!(
        "{\"id\":\"prime\",\"arrival_s\":1.0,\"input_tokens\":2048,\"output_tokens\":8,\"blocks\":[10,20,30,40]}\n",
        "{\"id\":\"retry\",\"arrival_s\":19.999999,\"input_tokens\":2048,\"output_tokens\":8,\"blocks\":[100,200,300,400]}\n",
        "{\"id\":\"probe\",\"arrival_s\":70.0,\"input_tokens\":2048,\"output_tokens\":8,\"blocks\":[10,20,30,99]}\n",
    );
    let text = materialize(&f, "pd", &[
        json!({"op":"add_input_file", "input":"shared-h100.toml", "content": hardware}),
        json!({"op":"add_input_file", "input":"spotlab/tests/golden/fixtures/w.jsonl", "content": workload}),
        json!({"op":"replace_input_text", "input":"spotlab/tests/golden/fixtures/w.meta.json",
            "old": "\"duration_s\":60.0", "new": "\"duration_s\":90.0"}),
        json!({"op":"set_input_ref", "path":["engine","prefill","hardware_file"], "input":"shared-h100.toml"}),
        json!({"op":"set", "path":["engine","router"], "value": {"policy":"spotweave"}}),
        json!({"op":"set", "path":["engine","prefill","memory"], "value": {
            "tiers":["shared_kv"], "write":{"policy":"write_through"}, "source":{"policy":"min_time"}
        }}),
        json!({"op":"set", "path":["candidate","prefill","tp"], "value":8}),
        json!({"op":"set", "path":["environment","notice","lead_s"], "value":0.0}),
    ], &root.0);
    let identified = identify(&text, &root.0, &mut ContentCache::default()).unwrap();
    write(&root.0.join("run.toml"), text);
    let result = Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
        .current_dir(&root.0)
        .args(["--outputs", "full", "run.toml", "output"])
        .output()
        .unwrap();
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let out = root.0.join("output");
    let manifest: Json = serde_json::from_slice(&fs::read(out.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["run_id"], identified.run_id);
    assert_eq!(manifest["components"]["engine"][0]["memory"], identified.r["engine"]["roles"]["prefill"]["memory"]);
    for role in ["entry", "decode"] {
        assert!(manifest["router"][role].as_str().unwrap().starts_with("SpotWeave"));
    }

    let instances = fs::read_to_string(out.join("instances.jsonl")).unwrap();
    assert_eq!(
        instances.lines().map(|line| serde_json::from_str::<Json>(line).unwrap())
            .filter(|row| row["role"] == "prefill" && row["end_kind"] == "provider_kill").count(),
        2,
        "both original Prefill replicas lost their HBM"
    );
    let requests = fs::read(out.join("requests.jsonl.zst")).unwrap();
    let requests = String::from_utf8(zstd::decode_all(requests.as_slice()).unwrap()).unwrap();
    let requests: Vec<Json> = requests.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
    let req = |release| requests.iter().find(|row| row["release_s"] == json!(release)).unwrap();
    assert_eq!(requests.len(), 3);
    assert!(requests.iter().all(|row| row["output_tokens_delivered"] == 8));
    assert!(req(19.999999)["attempts"].as_u64().unwrap() > 1);
    assert_eq!(req(70.0)["cached_tokens_per_attempt"], json!([1536]));
}

#[test]
fn run_v3_pricing_reaches_bill_and_manifest() {
    let f = fixture();
    let scratch = Scratch::new("pricing-execution");
    let root = &scratch.0;
    write(&root.join("spot.jsonl"), concat!(
        "{\"pool_type\":\"p5.48xlarge\",\"zone\":\"use1-az1\",\"t_s\":-3600,\"usd_per_hour\":3600}\n",
        "{\"pool_type\":\"p5.48xlarge\",\"zone\":\"use1-az1\",\"t_s\":-60,\"usd_per_hour\":7200}\n"
    ));
    write(&root.join("spot.meta.json"), json!({
        "schema": "prices.spot.v1", "provider": "aws", "t0_utc": "2026-12-04T10:00:00Z", "clock": "utc_hour",
        "currency": "USD", "unit": "per_instance_hour", "az_map": {"us-east-1a": "use1-az1"},
    }).to_string());
    write(&root.join("spot.coverage.json"), json!({
        "schema": "prices.coverage.v1", "coverage": [{
            "pool_type": "p5.48xlarge", "zone": "use1-az1",
            "intervals": [{"start_s": -3600, "end_s": 86400, "end_inclusive": false}],
        }],
    }).to_string());
    let pricing = [
        json!({"model": "trace", "quantize": "utc_hour",
            "rows": {"input_ref": "spot.jsonl"}, "meta": {"input_ref": "spot.meta.json"},
            "coverage": {"input_ref": "spot.coverage.json"}}),
        json!({"model": "pool_constant", "spot_usd_per_hour": {"p5.48xlarge|use1-az1": 10800.0},
            "rows": {"input_ref": "spot.jsonl"}, "meta": {"input_ref": "spot.meta.json"},
            "coverage": {"input_ref": "spot.coverage.json"}}),
    ];
    for (pricing, expected_gross) in pricing.into_iter().zip([80.0, 150.0]) {
        let model = pricing["model"].as_str().unwrap().to_owned();
        let text = materialize(&f, "pd", &[
            json!({"op": "set", "path": ["pricing"], "value": pricing}),
            json!({"op": "set", "path": ["t0_utc"], "value": "2026-12-04T09:59:40Z"}),
        ], root);
        let id = identify(&text, root, &mut ContentCache::default()).unwrap();
        write(&root.join("run.toml"), text);
        let out = root.join(&model);
        let result = Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
            .current_dir(root)
            .args(["--outputs", "standard", "run.toml", &model])
            .output().unwrap();
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        let manifest: Json = serde_json::from_slice(&fs::read(out.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(manifest["run_id"], id.run_id);
        assert_eq!(manifest["components"]["provider"]["pricing"], id.r["pricing"]);
        assert_eq!(manifest["components"]["provider"]["input_digests"]["pricing.meta"], id.inputs["pricing.meta"]["sha256"]);
        let instances = fs::read_to_string(out.join("instances.jsonl")).unwrap();
        let victim = instances.lines().map(|line| serde_json::from_str::<Json>(line).unwrap())
            .find(|row| row["kill_cause"] == "capacity").unwrap();
        assert_eq!(victim["ended_s"], 50.0);
        assert_eq!(victim["bill"]["total"], expected_gross);
    }
}

fn pricing_manifest(root: &Path, name: &str, text: &str) -> Json {
    write(&root.join("run.toml"), text);
    let result = Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
        .current_dir(root)
        .args(["--outputs", "minimal", "run.toml", name])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    serde_json::from_slice(&fs::read(root.join(name).join("manifest.json")).unwrap()).unwrap()
}

#[test]
fn on_demand_only_universe_needs_no_spot_rates() {
    let f = fixture();
    let scratch = Scratch::new("pricing-on-demand");
    let root = &scratch.0;
    let text = materialize(
        &f,
        "pd",
        &[
            json!({"op": "set", "path": ["candidate", "prefill", "spot_fraction"], "value": 0.0}),
            json!({"op": "set", "path": ["pool_universe"], "value": ["p5.48xlarge|us-east-1a|on_demand"]}),
            json!({"op": "set", "path": ["environment", "process"], "value": {"name": "scripted", "events": []}}),
            json!({"op": "set", "path": ["pricing"], "value": {"model": "pool_constant", "spot_usd_per_hour": {}}}),
        ],
        root,
    );
    let manifest = pricing_manifest(root, "on-demand", &text);
    assert_eq!(manifest["components"]["provider"]["pricing"]["model"], "pool_constant");
}

#[test]
fn identity_rejects_invalid_pool_constant_entries() {
    let f = fixture();
    let scratch = Scratch::new("pricing-invalid");
    let root = &scratch.0;
    let base = materialize(&f, "pd", &[], root);
    for (key, rate, expected) in [
        ("bad_key", "1.0", "invalid spot price pool key"),
        ("p5.48xlarge|use1-az1", "-5.0", "invalid spot rate"),
        ("p5.48xlarge|use1-az1", "inf", "invalid spot rate"),
    ] {
        let text = format!(
            "{base}\n[pricing]\nmodel = \"pool_constant\"\nspot_usd_per_hour = {{ \"{key}\" = {rate} }}\n"
        );
        let error = identify(&text, root, &mut ContentCache::default()).unwrap_err();
        assert!(error.contains(expected), "{key} = {rate}: {error}");
    }
}

#[test]
fn cli_identifies_run_v3_aggregated_pp1_vllm_restart() {
    let root = Scratch::new("aggregated-pp1");
    let text = materialize(&fixture(), "pd", &[], &root.0);
    let mut cfg: Value = toml::from_str(&text).unwrap();
    let candidate = cfg["candidate"].as_table_mut().unwrap();
    let mut role = candidate.remove("prefill").unwrap();
    candidate.remove("decode");
    candidate.remove("pd_ratio");
    role.as_table_mut().unwrap().insert("multi_instance".into(), "pp".into());
    candidate.insert("aggregated".into(), role);
    candidate.insert("policy".into(), "vllm_restart".into());
    cfg.as_table_mut().unwrap().insert(
        "policy".into(),
        toml::from_str(
            "pp_detect_s = 2.5\npp_restart_s = 45.5\npp_reload = \"local_survivors\"\npp_local_reload_gbps = 12.5",
        )
        .unwrap(),
    );
    let path = root.0.join("run.toml");
    write(&path, toml::to_string(&cfg).unwrap());
    let output = Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
        .arg("identity")
        .arg(&path)
        .current_dir(&root.0)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let id: Json = serde_json::from_slice(&output.stdout).unwrap();
    let candidate = &id["r"]["candidate"];
    assert_eq!(candidate["policy"], "vllm_restart");
    assert_eq!(candidate["replace_at"], "kill");
    assert_eq!(candidate["roles"]["aggregated"]["multi_instance"], "pp");
    assert_eq!(candidate["roles"]["aggregated"]["pp"], 1);
    assert_eq!(
        candidate["pp_restart"],
        json!({
            "pp_detect_s": 2.5,
            "pp_restart_s": 45.5,
            "pp_reload": "local_survivors",
            "pp_local_reload_gbps": 12.5,
        })
    );
    assert!(id["run_id"].is_string());
}

/// The run.v3 `pd` fixture as an aggregated configured PP role of width `pp`.
fn aggregated_pp(root: &Path, pp: i64, table: Option<&str>) -> String {
    let text = materialize(&fixture(), "pd", &[], root);
    let mut cfg: Value = toml::from_str(&text).unwrap();
    let candidate = cfg["candidate"].as_table_mut().unwrap();
    let mut role = candidate.remove("prefill").unwrap();
    candidate.remove("decode");
    candidate.remove("pd_ratio");
    let r = role.as_table_mut().unwrap();
    r.insert("multi_instance".into(), "pp".into());
    r.insert("pp".into(), Value::Integer(pp));
    if pp > 1 {
        // One stage per p5.48xlarge.
        r.insert("tp".into(), Value::Integer(8));
    }
    candidate.insert("aggregated".into(), role);
    candidate.insert("policy".into(), "vllm_restart".into());
    let mut text = toml::to_string(&cfg).unwrap();
    if let Some(table) = table {
        text.push_str(table);
    }
    text
}

#[test]
fn configured_pp_layout_table_is_run_identity() {
    // pp3 review: `[roles.<role>.pp]` changes (embedding ties, workspace, HBM) that keep the
    // block count must still change the run ID; PP1 carries no such key.
    let root = Scratch::new("pp-table");
    let pp1 = aggregated_pp(&root.0, 1, None);
    let mut cache = ContentCache::default();
    let id1 = identify(&pp1, &root.0, &mut cache).unwrap();
    assert!(id1.r.get("roles").and_then(|r| r.get("aggregated")).is_none(), "{}", id1.r);
    // PP1: the candidate projection is r.candidate alone, as before.
    let v3_id = |j: &Json| format!("{:016x}", key_hash(0, &[KeyPart::S(&j.to_string())]));
    assert_eq!(id1.candidate_id, v3_id(&id1.r["candidate"]));

    let blocks = toml::from_str::<Value>(&pp1).unwrap()["engine"]["kv_blocks"].as_integer().unwrap();
    let table = format!(
        "\n[roles.aggregated.pp]\nstage_layers = [16, 16]\nvocab_size = 128256\n\
         tie_word_embeddings = false\nembedding_precision = \"bf16\"\nhbm_bytes = 85899345920\n\
         gpu_memory_utilization = 0.9\nworkspace_bytes = 2000000000\n[roles.aggregated.pp.expect]\n\
         kv_heads_per_rank = 1\nkv_head_copies = 1\nweight_bytes_per_rank = [10, 10]\n\
         kv_bytes_per_block_per_rank = [4, 4]\nkv_blocks = {blocks}\n"
    );
    let base = aggregated_pp(&root.0, 2, Some(&table));
    let id = identify(&base, &root.0, &mut cache).unwrap();
    let pp = &id.r["roles"]["aggregated"]["pp"];
    assert_eq!(pp["stage_layers"], json!([16, 16]));
    assert_eq!(pp["hbm_bytes"], json!(85899345920u64));
    assert_eq!(pp["workspace_bytes"], json!(2000000000u64));
    assert_eq!(pp["expect"]["kv_blocks"], json!(blocks));
    assert_eq!(
        id.candidate_id,
        v3_id(&json!({"candidate": id.r["candidate"], "roles": {"aggregated": {"pp": pp}}}))
    );
    for (from, to) in [
        ("tie_word_embeddings = false", "tie_word_embeddings = true"),
        ("workspace_bytes = 2000000000", "workspace_bytes = 2000000001"),
        ("hbm_bytes = 85899345920", "hbm_bytes = 85899345921"),
        ("weight_bytes_per_rank = [10, 10]", "weight_bytes_per_rank = [10, 11]"),
    ] {
        let other = identify(&base.replace(from, to), &root.0, &mut cache).unwrap();
        assert_ne!(other.run_id, id.run_id, "{to}");
        assert_ne!(other.candidate_id, id.candidate_id, "{to}");
    }
}

#[test]
fn pricing_manifest_uses_canonical_identity_and_omits_empty_digests() {
    let f = fixture();
    let scratch = Scratch::new("pricing-manifest");
    let root = &scratch.0;
    let base = materialize(&f, "pd", &[], root);
    let omitted = pricing_manifest(root, "omitted", &base);
    let discount_text = format!("{base}\n[pricing]\nmodel = \"discount\"\n");
    let discount = pricing_manifest(root, "discount", &discount_text);
    assert_eq!(omitted["run_id"], discount["run_id"]);
    assert_eq!(omitted["env_id"], discount["env_id"]);
    assert_eq!(omitted["components"]["provider"], discount["components"]["provider"]);
    assert!(discount["components"]["provider"].get("pricing").is_none());

    let constant_text = format!(
        "{base}\n[pricing]\nmodel = \"pool_constant\"\nspot_usd_per_hour = {{ \"p5.48xlarge|us-east-1a\" = 100.0 }}\n"
    );
    let id = identify(&constant_text, root, &mut ContentCache::default()).unwrap();
    let constant = pricing_manifest(root, "constant", &constant_text);
    let provider = &constant["components"]["provider"];
    assert_eq!(provider.get("pricing"), id.r.get("pricing"));
    assert!(provider.get("input_digests").is_none());
}

/// arch §8.9: `spotlab-run identity` (single and `--batch`) normalizes a run.v2 `[policy]
/// detect_s = 0` away, as the manifest does: an explicit zero reports the same ids as no key; a
/// non-zero value changes the run and candidate ids (not the environment id).
#[test]
fn identity_cli_ignores_explicit_zero_detect_s() {
    let fixture = repo().join("tools/recovery_reference/fixtures/s3_kill0_drain.toml");
    let dir = Scratch::new("detect-zero");
    // The fixture's workload (rg.jsonl) is generated, not committed: use a small one here.
    let wl = dir.0.join("wl.jsonl");
    write(
        &wl,
        "{\"id\":\"000000\",\"arrival_s\":0.37,\"input_tokens\":2000,\"output_tokens\":2000,\"blocks\":[1,2]}\n",
    );
    write(
        &dir.0.join("wl.meta.json"),
        r#"{"schema":"workload.request.v2","source":"synthetic","block_size":512,"hash_scope":"global","max_context":131072,"context_policy":"filter_requests","duration_s":500.0}"#,
    );
    let plain = fs::read_to_string(&fixture).unwrap().replace(
        "\"tools/recovery_reference/fixtures/rg.jsonl\"",
        &format!("{:?}", wl.to_str().unwrap()),
    );
    assert!(plain.contains("wl.jsonl") && !plain.contains("[policy]"));
    let zero = format!("{plain}\n[policy]\ndetect_s = 0.0\n");
    let five = format!("{plain}\n[policy]\ndetect_s = 5.0\n");
    let paths: Vec<PathBuf> = [("plain", &plain), ("zero", &zero), ("five", &five)]
        .iter()
        .map(|(n, t)| {
            let p = dir.0.join(format!("{n}.toml"));
            write(&p, t.as_bytes());
            p
        })
        .collect();
    let single = |p: &Path| -> Json {
        let out = Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
            .arg("identity")
            .arg(p)
            .current_dir(repo())
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        serde_json::from_slice(&out.stdout).unwrap()
    };
    let ids: Vec<Json> = paths.iter().map(|p| single(p)).collect();
    let key = |j: &Json| (j["run_id"].clone(), j["env_id"].clone(), j["candidate_id"].clone());
    assert_eq!(key(&ids[1]), key(&ids[0]));
    assert_eq!(ids[1], ids[0]);
    assert_ne!(ids[2]["run_id"], ids[0]["run_id"]);
    assert_ne!(ids[2]["candidate_id"], ids[0]["candidate_id"]);
    assert_eq!(ids[2]["env_id"], ids[0]["env_id"]);

    let mut child = Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
        .args(["identity", "--batch"])
        .current_dir(repo())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    for t in [&plain, &zero, &five] {
        writeln!(stdin, "{}", json!({"text": t, "base": "."})).unwrap();
    }
    drop(stdin);
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let batch: Vec<Json> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(batch, ids);
}

#[test]
fn multizone_a0_fixture_and_c1_invariants() {
    use spotlab::driver::config::{calib_key, matched_fleet_key, AssignPolicy, CalibProtocol, LaunchPolicy};

    let f = fixture();
    let a0 = &f["multizone_c1_vectors"]["a0_fixture"];
    let a0_path = repo().join(a0["path"].as_str().unwrap());
    let a0_text = fs::read_to_string(&a0_path).unwrap();
    let mut cache = ContentCache::default();
    let id = identify(&a0_text, repo(), &mut cache).unwrap();

    assert_eq!(id.run_id, a0["expected_ids"]["run_id"].as_str().unwrap());
    assert_eq!(id.env_id, a0["expected_ids"]["env_id"].as_str().unwrap());
    assert_eq!(
        id.candidate_id,
        a0["expected_ids"]["candidate_id"].as_str().unwrap()
    );
    assert_eq!(
        id.calib_key.as_deref(),
        Some(a0["expected_ids"]["calib_key"].as_str().unwrap())
    );
    assert_eq!(
        calib_key(&id.r, &CalibProtocol::default()).unwrap(),
        id.calib_key.clone().unwrap()
    );
    assert_eq!(
        id.inputs["environment.regional_outage.params"]["kind"],
        "file"
    );
    assert_eq!(
        id.inputs["environment.regional_outage.calib"]["kind"],
        "file"
    );

    // calib_key invariance: region_coupling, region_coupling_reuse_az, and regional_outage.calib
    // all change env_id/run_id but leave calib_key identical.
    let indep_text = a0_text.replace(
        "region_coupling = \"regional\"",
        "region_coupling = \"independent_az\"\nregion_coupling_reuse_az = { \"us-east-1\" = \"us-east-1a\" }",
    );
    let indep = identify(&indep_text, repo(), &mut cache).unwrap();
    assert_eq!(indep.calib_key, id.calib_key);
    assert_ne!(indep.env_id, id.env_id);
    assert_ne!(indep.run_id, id.run_id);
    assert_eq!(indep.candidate_id, id.candidate_id);

    let calib_none_text = a0_text.replace(
        &format!(
            "calib = {{ path = \"spotlab/tests/fixtures/env/regional_calib_v1.json\", sha256 = \"{}\" }}",
            a0["expected_inputs"]["environment.regional_outage.calib"]["sha256"]
                .as_str()
                .unwrap()
        ),
        "calib = \"none\"",
    );
    let calib_none = identify(&calib_none_text, repo(), &mut cache).unwrap();
    assert_eq!(calib_none.calib_key, id.calib_key);
    assert_ne!(calib_none.env_id, id.env_id);
    assert_eq!(calib_none.r["environment"]["regional_outage"]["calib"], "none");
    assert!(!calib_none.inputs.contains_key("environment.regional_outage.calib"));

    // Normalization: regional_outage.scale = 0 verifies InputRefs FIRST, then drops block.
    let tampered_scale0 = a0_text
        .replace("scale = 1.0", "scale = 0.0")
        .replace(
            a0["expected_inputs"]["environment.regional_outage.params"]["sha256"]
                .as_str()
                .unwrap(),
            &"0".repeat(64),
        );
    let err = identify(&tampered_scale0, repo(), &mut cache).unwrap_err();
    assert!(err.contains("input_digest_mismatch: environment.regional_outage.params"), "{err}");

    let tampered_calib_scale0 = a0_text
        .replace("scale = 1.0", "scale = 0.0")
        .replace(
            a0["expected_inputs"]["environment.regional_outage.calib"]["sha256"]
                .as_str()
                .unwrap(),
            &"0".repeat(64),
        );
    let err = identify(&tampered_calib_scale0, repo(), &mut cache).unwrap_err();
    assert!(err.contains("input_digest_mismatch: environment.regional_outage.calib"), "{err}");

    let scale0_text = a0_text.replace("scale = 1.0", "scale = 0.0");
    let scale0 = identify(&scale0_text, repo(), &mut cache).unwrap();
    assert!(scale0.r["environment"].get("regional_outage").is_none());
    assert!(scale0.calib_key.is_none());
    let mut no_ro_val: Value = toml::from_str(&a0_text).unwrap();
    no_ro_val["environment"]
        .as_table_mut()
        .unwrap()
        .remove("regional_outage");
    let no_ro = identify(&toml::to_string(&no_ro_val).unwrap(), repo(), &mut cache).unwrap();
    assert_eq!(scale0.run_id, no_ro.run_id);
    assert_eq!(scale0.env_id, no_ro.env_id);
    assert_eq!(scale0.r, no_ro.r);

    // Normalization: rho_region = { frac_of_max = 0 } (with independent) + scale = 0 drops
    // rho_region, regional_outage, AND region_coupling.
    let mut b1b2_off: Value = toml::from_str(&scale0_text).unwrap();
    b1b2_off["environment"]["rho_region"] = toml::from_str("frac_of_max = 0.0").unwrap();
    let b1b2_off_id = identify(&toml::to_string(&b1b2_off).unwrap(), repo(), &mut cache).unwrap();
    assert!(b1b2_off_id.r["environment"].get("rho_region").is_none());
    assert!(b1b2_off_id.r["environment"].get("region_coupling").is_none());
    let mut b1b2_absent: Value = toml::from_str(&toml::to_string(&no_ro_val).unwrap()).unwrap();
    let env_t = b1b2_absent["environment"].as_table_mut().unwrap();
    env_t.remove("rho_region");
    env_t.remove("region_coupling");
    let b1b2_absent_id =
        identify(&toml::to_string(&b1b2_absent).unwrap(), repo(), &mut cache).unwrap();
    assert_eq!(b1b2_off_id.run_id, b1b2_absent_id.run_id);
    assert_eq!(b1b2_off_id.env_id, b1b2_absent_id.env_id);
    assert_eq!(b1b2_off_id.r, b1b2_absent_id.r);

    // Non-normalization: rho_region = { frac_of_max = 0 } with regime_chain = "per_region" stays.
    let mut per_reg = b1b2_off.clone();
    per_reg["environment"]["regime_chain"] = Value::String("per_region".into());
    let per_reg_id = identify(&toml::to_string(&per_reg).unwrap(), repo(), &mut cache).unwrap();
    assert_eq!(
        per_reg_id.r["environment"]["rho_region"],
        json!({"frac_of_max": 0.0})
    );
    assert_eq!(per_reg_id.r["environment"]["region_coupling"], "regional");

    // Non-normalization: rho = { frac_of_max = 0.0 } != scalar rho = 0.0.
    let mut scalar_rho: Value = toml::from_str(&a0_text).unwrap();
    scalar_rho["environment"]["rho"] = Value::Float(0.0);
    let scalar_rho_id =
        identify(&toml::to_string(&scalar_rho).unwrap(), repo(), &mut cache).unwrap();
    assert_eq!(id.r["environment"]["rho"], json!({"frac_of_max": 0.0}));
    assert_eq!(scalar_rho_id.r["environment"]["rho"], json!(0.0));
    assert_ne!(id.run_id, scalar_rho_id.run_id);

    // sev_wipe normalization: {C: 0, T: 0} stays on non-zero env.fit.v3, normalizes away on env.fit.v2.
    let mut zero_wipe_v3: Value = toml::from_str(&a0_text).unwrap();
    zero_wipe_v3["environment"]["shape"] =
        toml::from_str("sev_wipe = { C = 0.0, T = 0.0 }").unwrap();
    let zw_v3 = identify(&toml::to_string(&zero_wipe_v3).unwrap(), repo(), &mut cache).unwrap();
    assert_eq!(
        zw_v3.r["environment"]["shape"]["sev_wipe"],
        json!({"C": 0.0, "T": 0.0})
    );

    let v2_fit_path = "spotlab-core/tests/fixtures/env/fit_us-east-2a.json";
    let v2_sha = content_id(&repo().join(v2_fit_path), InputKind::File).unwrap();
    let mut zero_wipe_v2: Value = toml::from_str(&a0_text).unwrap();
    zero_wipe_v2["environment"]["process"]["fit"] = Value::Table(toml::Table::from_iter([
        ("path".into(), Value::String(v2_fit_path.into())),
        ("sha256".into(), Value::String(v2_sha.clone())),
    ]));
    zero_wipe_v2["environment"]["shape"] =
        toml::from_str("sev_wipe = { C = 0.0, T = 0.0 }").unwrap();
    let zw_v2 = identify(&toml::to_string(&zero_wipe_v2).unwrap(), repo(), &mut cache).unwrap();
    assert!(zw_v2.r["environment"].get("shape").is_none());
    let mut no_shape_v2 = zero_wipe_v2.clone();
    no_shape_v2["environment"]
        .as_table_mut()
        .unwrap()
        .remove("shape");
    let ns_v2 = identify(&toml::to_string(&no_shape_v2).unwrap(), repo(), &mut cache).unwrap();
    assert_eq!(zw_v2.run_id, ns_v2.run_id);
    assert_eq!(zw_v2.env_id, ns_v2.env_id);

    // Placement normal form: 1-zone [cfg.zone] normalizes to absent.
    let root = Scratch::new("mz-norm");
    let pd_text = materialize(&f, "pd", &[], &root.0);
    let pd_base = identify(&pd_text, &root.0, &mut ContentCache::default()).unwrap();
    let pd_one_zone = format!("{pd_text}\n[placement]\nzones = [\"us-east-1a\"]\nlaunch = \"same_zone\"\nassign = \"round_robin\"\n");
    let pd_norm = identify(&pd_one_zone, &root.0, &mut ContentCache::default()).unwrap();
    assert_eq!(pd_norm.run_id, pd_base.run_id);
    assert_eq!(pd_norm.candidate_id, pd_base.candidate_id);
    assert_eq!(pd_norm.r, pd_base.r);

    // Validation BEFORE normalization: P/D launch != same_zone on 1-zone placement MUST be refused.
    let pd_bad_launch = format!(
        "{pd_text}\n[placement]\nzones = [\"us-east-1a\"]\nlaunch = \"preferred_fallback\"\n"
    );
    let err = identify(&pd_bad_launch, &root.0, &mut ContentCache::default()).unwrap_err();
    assert!(err.contains("same_zone"), "{err}");

    // matched_fleet_key stability across single-AZ rotations while physical candidate_id differs.
    let mut rot_ids = Vec::new();
    let mut rot_matched = Vec::new();
    for az in ["us-east-1a", "us-east-1b", "us-east-1c"] {
        let mut cfg: Value = toml::from_str(&a0_text).unwrap();
        cfg["placement"]["zones"] = Value::Array(vec![Value::String(az.into())]);
        let r = identify(&toml::to_string(&cfg).unwrap(), repo(), &mut cache).unwrap();
        rot_ids.push(r.candidate_id.clone());
        rot_matched.push(matched_fleet_key(
            &r.r,
            "single",
            1,
            LaunchPolicy::SameZone,
            AssignPolicy::RoundRobin,
        ));
    }
    assert_eq!(rot_matched[0], rot_matched[1]);
    assert_eq!(rot_matched[1], rot_matched[2]);
    assert_ne!(rot_ids[0], rot_ids[1]);
    assert_ne!(rot_ids[1], rot_ids[2]);

    // Validation errors (A.1).
    // 1. shared regime_chain with regions refused.
    let err = identify(
        &a0_text.replace("regime_chain = \"independent\"", "regime_chain = \"shared\""),
        repo(),
        &mut cache,
    )
    .unwrap_err();
    assert!(err.contains("shared"), "{err}");

    // 2. region_coupling_reuse_az with regional refused.
    let err = identify(
        &a0_text.replace(
            "region_coupling = \"regional\"",
            "region_coupling = \"regional\"\nregion_coupling_reuse_az = { \"us-east-1\" = \"us-east-1a\" }",
        ),
        repo(),
        &mut cache,
    )
    .unwrap_err();
    assert!(err.contains("independent_az"), "{err}");

    // 3. region_coupling_reuse_az wrong region refused.
    let err = identify(
        &a0_text.replace(
            "region_coupling = \"regional\"",
            "region_coupling = \"independent_az\"\nregion_coupling_reuse_az = { \"us-east-2\" = \"us-east-1a\" }",
        ),
        repo(),
        &mut cache,
    )
    .unwrap_err();
    assert!(err.contains("region_coupling_reuse_az"), "{err}");

    // 4. rho_g * h_M + rho_r * h_R > h_p refused.
    let err = identify(
        &a0_text.replace("rho = { frac_of_max = 0.0 }", "rho = { frac_of_max = 0.6 }"),
        repo(),
        &mut cache,
    )
    .unwrap_err();
    assert!(err.contains("exceeds h_p"), "{err}");

    // 5. sev_wipe > 1 refused.
    let err = identify(
        &a0_text.replace("sev_wipe = { C = 0.0, T = 0.2 }", "sev_wipe = { C = 0.0, T = 1.5 }"),
        repo(),
        &mut cache,
    )
    .unwrap_err();
    assert!(err.contains("sev_wipe"), "{err}");

    // 6. Spread-3 with 2 replicas refused.
    let err = identify(&a0_text.replace("replicas = 3", "replicas = 2"), repo(), &mut cache)
        .unwrap_err();
    assert!(err.contains("spread-3"), "{err}");

    // 7. Missing cross-region price refused when cross-region path is reachable.
    let mut bad_xreg: Value = toml::from_str(&a0_text).unwrap();
    bad_xreg["environment"]["az_map"] = toml::from_str(
        "\"us-east-1a\" = \"use1-az4\"\n\"eu-west-1a\" = \"euw1-az1\"\n\"us-east-1c\" = \"use1-az1\"",
    )
    .unwrap();
    bad_xreg["environment"]["regions"] = toml::from_str(
        "\"us-east-1a\" = \"us-east-1\"\n\"eu-west-1a\" = \"eu-west-1\"\n\"us-east-1c\" = \"us-east-1\"",
    )
    .unwrap();
    bad_xreg["placement"]["zones"] = Value::Array(vec![
        Value::String("us-east-1a".into()),
        Value::String("eu-west-1a".into()),
        Value::String("us-east-1c".into()),
    ]);
    bad_xreg["network"]["inter_zone"]["weight_store"] = Value::String("home_region".into());
    // Also fails offering check because p5.48xlarge offered_regions = [us-east-1, us-east-2, us-west-2].
    let err = identify(&toml::to_string(&bad_xreg).unwrap(), repo(), &mut cache).unwrap_err();
    assert!(err.contains("not offered"), "{err}");

    // Offering passes with custom provider without offered_regions / default store_cross_region_per_gb,
    // then hits missing cross-region store price for unpriced pair us-east-1 -> eu-west-1.
    let custom_prov = root.0.join("prov_no_xreg.toml");
    let aws_stripped = fs::read_to_string(repo().join("providers/aws.toml"))
        .unwrap()
        .lines()
        .filter(|l| {
            !l.starts_with("offered_regions") && !l.starts_with("store_cross_region_per_gb")
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    write(&custom_prov, &aws_stripped);
    let custom_sha = content_id(&custom_prov, InputKind::File).unwrap();
    bad_xreg["provider"] = Value::Table(toml::Table::from_iter([
        (
            "path".into(),
            Value::String(custom_prov.to_str().unwrap().into()),
        ),
        ("sha256".into(), Value::String(custom_sha)),
    ]));
    // Rebase relative paths for repo().
    let err = identify(&toml::to_string(&bad_xreg).unwrap(), repo(), &mut cache).unwrap_err();
    assert!(err.contains("missing cross-region store transfer price"), "{err}");

    // EC2 corridors: with per-region weight stores but cross-region migration allowed, the
    // us-east-1 <-> eu-west-1 corridor is unpriced (aws.toml lists study-region corridors only and
    // declares no "<src>->*" default), so the run is refused rather than billed at a fallback.
    bad_xreg["network"]["inter_zone"]["weight_store"] = Value::String("per_region".into());
    bad_xreg["network"]["inter_zone"]["migration_scope"] = Value::String("allow".into());
    let err = identify(&toml::to_string(&bad_xreg).unwrap(), repo(), &mut cache).unwrap_err();
    assert!(err.contains("missing cross-region EC2 transfer price"), "{err}");
}

#[test]
fn run_v2_refuses_fit_v3_and_placement_at_identify() {
    let text =
        fs::read_to_string(repo().join("spotlab/tests/golden/fixtures/drain.toml")).unwrap();
    let process = text
        .lines()
        .find(|l| l.starts_with("process = "))
        .unwrap()
        .to_owned();
    let mut cache = ContentCache::default();
    let with_fit = |fit: &str| {
        text.replace(
            &process,
            &format!("process = {{ name = \"regime_compound_k2\", fit = \"{fit}\" }}"),
        )
    };
    identify(
        &with_fit("spotlab-core/tests/fixtures/env/fit_us-east-2a.json"),
        repo(),
        &mut cache,
    )
    .unwrap();
    let err = identify(
        &with_fit("spotlab/tests/fixtures/env/fit_v3_wipe.json"),
        repo(),
        &mut cache,
    )
    .unwrap_err();
    assert!(err.starts_with("config_error:"), "{err}");
    assert!(err.contains("env.fit.v3 fit requires run.v3"), "{err}");

    // Planner/Rust parity rule: run.v2 carries no [placement], even one that normalizes away
    // (the planner drops it before emitting run.v2; see test_multizone_identity_and_run_config).
    let norm = format!("{text}\n[placement]\nzones = [\"us-east-1a\"]\n");
    let err = identify(&norm, repo(), &mut cache).unwrap_err();
    assert!(err.contains("require run.v3"), "{err}");
}

/// ttft-async-scheduling.md §2: v3 ids hash the parsed scheduler in normal form, so an explicit
/// `async_scheduling = false` is the default and `true` equals `true` with `async_stop = "eos"`;
/// `max_tokens` is a different run, and async on a P/D candidate is refused.
#[test]
fn async_scheduling_spellings_share_v3_ids() {
    let f = fixture();
    let root = Scratch::new("async-sched");
    let text = materialize(&f, "ec", &[], &root.0);
    let with = |extra: &str| {
        let mut cfg: Value = toml::from_str(&text).unwrap();
        let sched = cfg["engine"]["scheduler"].as_table_mut().unwrap();
        for (k, v) in toml::from_str::<toml::Table>(extra).unwrap() {
            sched.insert(k, v);
        }
        identify(&toml::to_string(&cfg).unwrap(), &root.0, &mut ContentCache::default())
    };
    let ids = |extra: &str| {
        let r = with(extra).unwrap();
        (r.run_id, r.candidate_id, r.env_id)
    };
    let plain = ids("");
    assert_eq!(ids("async_scheduling = false"), plain);
    let on = ids("async_scheduling = true");
    assert_ne!(on.0, plain.0);
    assert_eq!(on, ids("async_scheduling = true\nasync_stop = \"eos\""));
    assert_ne!(ids("async_scheduling = true\nasync_stop = \"max_tokens\"").0, on.0);
    assert!(with("async_stop = \"eos\"").is_err());
    let pd = materialize(&f, "pd", &[], &root.0.join("pd"));
    let pd = pd.replacen("[engine.scheduler]\n", "[engine.scheduler]\nasync_scheduling = true\n", 1);
    assert!(pd.contains("async_scheduling = true"));
    let err = identify(&pd, &root.0.join("pd"), &mut ContentCache::default()).unwrap_err();
    assert!(err.contains("P/D"), "{err}");
}
