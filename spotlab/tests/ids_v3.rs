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
    assert_eq!(count, 13);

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
