//! Registry validation for the CP run-config gate.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::LazyLock;

use serde_json::Value as Json;
use sha2::{Digest, Sha256};
use toml::{Table, Value};

const REGISTRY: &str = include_str!("../../../tools/planner/cp_support.toml");
static FIELDS: LazyLock<Table> = LazyLock::new(|| {
    toml::from_str(include_str!(
        "../../../tools/planner/cp_support_fields.toml"
    ))
    .expect("checked-in CP field definitions")
});

fn fields(group: &str) -> &Table {
    FIELDS[group].as_table().expect("CP field group")
}

fn require(condition: bool, field: &str, reason: &str) -> Result<(), String> {
    if condition {
        Ok(())
    } else {
        Err(format!("{field}: {reason}"))
    }
}

fn validate(table: &Table, required: &Table, optional: &Table, label: &str) -> Result<(), String> {
    for (key, value) in table {
        let field = format!("{label}.{key}");
        let kind = required
            .get(key)
            .or_else(|| optional.get(key))
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{field}: unknown key"))?;
        let valid = match kind {
            "string" => value.is_str(),
            "bool" => value.is_bool(),
            "table" => value.is_table(),
            "rows" => value.is_array(),
            "positive" => value
                .as_integer()
                .is_some_and(|n| (1..=i64::from(u32::MAX)).contains(&n)),
            "strings" => value
                .as_array()
                .is_some_and(|items| items.iter().all(Value::is_str)),
            _ => unreachable!("unknown schema type {kind}"),
        };
        require(valid, &field, &format!("expected {kind}"))?;
    }
    for key in required.keys() {
        require(
            table.contains_key(key),
            &format!("{label}.{key}"),
            "missing key",
        )?;
    }
    Ok(())
}

fn sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn validate_digest_value(value: &Value) -> Result<(), String> {
    match value {
        Value::String(_) | Value::Boolean(_) | Value::Integer(_) => Ok(()),
        Value::Array(items) => items.iter().try_for_each(validate_digest_value),
        Value::Table(table) => table.values().try_for_each(validate_digest_value),
        Value::Float(_) | Value::Datetime(_) => {
            Err("row_digest: unsupported canonical JSON value".to_owned())
        }
    }
}

/// SHA-256 of the canonical tuple JSON. Sort even if serde_json's preserve_order is enabled.
pub fn row_digest(row: &Table) -> Result<String, String> {
    let payload: BTreeMap<_, _> = row
        .iter()
        .filter(|(key, _)| {
            !matches!(
                key.as_str(),
                "row_digest" | "launch" | "status" | "evidence"
            )
        })
        .collect();
    for value in payload.values() {
        validate_digest_value(value)?;
    }
    let mut json = serde_json::to_value(payload).map_err(|e| e.to_string())?;
    if let Some(artifact) = json
        .get_mut("artifact")
        .and_then(serde_json::Value::as_object_mut)
    {
        // Preserve the pre-artifact row hash while binding the digests separately.
        for field in ["bin_sha256", "systems_digest"] {
            if let Some(value) = artifact.get_mut(field) {
                *value = serde_json::Value::String(String::new());
            }
        }
    }
    json.sort_all_objects();
    let bytes = serde_json::to_vec(&json).map_err(|e| e.to_string())?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

fn validate_row(row: &Table, label: &str) -> Result<(), String> {
    let required = ["artifact", "run", "launch", "metadata"]
        .into_iter()
        .flat_map(|class| fields(class).clone())
        .collect();
    let optional = fields("optional_artifact")
        .clone()
        .into_iter()
        .chain(fields("optional_launch").clone())
        .collect();
    validate(row, &required, &optional, label)?;
    let empty = Table::new();
    let artifact = row["artifact"].as_table().unwrap();
    let launch = row["launch"].as_table().unwrap();
    validate(
        artifact,
        fields("artifact_fields"),
        &empty,
        &format!("{label}.artifact"),
    )?;
    validate(
        launch,
        fields("launch_fields"),
        &empty,
        &format!("{label}.launch"),
    )?;

    let field = |key: &str, condition: bool, reason: &str| {
        require(condition, &format!("{label}.{key}"), reason)
    };
    let backend = row["backend"].as_str().unwrap();
    let status = row["status"].as_str().unwrap();
    let mla = backend == "FLASH_ATTN_MLA";
    let gqa = backend == "FLASH_ATTN";
    let env = row["launch_env"].as_table().unwrap();
    validate(
        env,
        if mla {
            fields("launch_env_fields")
        } else {
            &empty
        },
        &empty,
        &format!("{label}.launch_env"),
    )?;
    for (key, value) in env {
        field(
            &format!("launch_env.{key}"),
            value.as_str() == Some("0"),
            "expected \"0\"",
        )?;
    }
    field(
        "mla_prefill_backend",
        row.get("mla_prefill_backend").and_then(Value::as_str) == mla.then_some("FLASH_ATTN"),
        "invalid prefill backend",
    )?;
    field(
        "fa_version",
        if gqa {
            matches!(
                row.get("fa_version").and_then(Value::as_integer),
                Some(2 | 3)
            )
        } else {
            !row.contains_key("fa_version")
        },
        "invalid FlashAttention version",
    )?;
    field(
        "dcp_skip_rule",
        row.get("dcp_skip_rule").and_then(Value::as_str) == gqa.then_some("max_context_zero"),
        "invalid skip rule",
    )?;
    for (key, expected) in [
        ("runner", "v1"),
        ("connector", "none"),
        ("role", "aggregated"),
        ("dcp_comm", "ag_rs"),
    ] {
        field(
            key,
            row[key].as_str() == Some(expected),
            &format!("expected {expected}"),
        )?;
    }
    for key in ["pcp", "interleave"] {
        field(key, row[key].as_integer() == Some(1), "expected 1")?;
    }
    field(
        "dcp",
        row["tp"].as_integer().unwrap() % row["dcp"].as_integer().unwrap() == 0,
        "must divide tp",
    )?;
    field(
        "b_phys",
        !mla || row["b_phys"].as_integer() == Some(16),
        "expected 16",
    )?;
    if mla {
        field(
            "kv_dtype",
            row["kv_dtype"].as_str() == Some("bfloat16"),
            "expected bfloat16",
        )?;
        field(
            "patches",
            row["patches"]
                .as_array()
                .unwrap()
                .iter()
                .map(Value::as_str)
                .eq([Some("A1"), Some("A4")]),
            "expected A1 and A4",
        )?;
    }
    field(
        "status",
        matches!(status, "source_checked" | "launch_verified" | "excluded"),
        "unknown status",
    )?;
    field(
        "backend",
        mla || gqa || (backend == "B12X" && status == "excluded"),
        "unsupported backend",
    )?;

    let launch_status = launch["status"].as_str().unwrap();
    field(
        "launch.status",
        matches!(launch_status, "none" | "launch_verified"),
        "unknown launch status",
    )?;
    for (name, table, keys) in [
        ("launch", launch, ["log_sha256", "config_dump_sha256"]),
        ("artifact", artifact, ["bin_sha256", "systems_digest"]),
    ] {
        for key in keys {
            let value = table[key].as_str().unwrap();
            field(
                &format!("{name}.{key}"),
                value.is_empty() || sha256(value),
                "expected empty or lowercase SHA-256",
            )?;
        }
    }
    let records = launch["m1_records"].as_array().unwrap();
    field(
        "launch.m1_records",
        records
            .iter()
            .all(|record| sha256(record.as_str().unwrap())),
        "expected lowercase SHA-256 records",
    )?;
    let promoted = status == "launch_verified";
    if promoted || launch_status == "launch_verified" {
        field(
            "launch",
            launch_status == "launch_verified"
                && ["log_sha256", "config_dump_sha256", "date"]
                    .iter()
                    .all(|key| launch[*key].as_str() != Some(""))
                && !records.is_empty(),
            "launch_verified needs promotion evidence",
        )?;
    }
    for (key, value) in artifact {
        if promoted || !matches!(key.as_str(), "bin_sha256" | "systems_digest") {
            field(
                &format!("artifact.{key}"),
                value.as_str() != Some(""),
                "must be non-empty",
            )?;
        }
    }
    for key in [
        "checkpoint",
        "checkpoint_revision",
        "precision",
        "gpu",
        "kv_dtype",
    ] {
        field(key, row[key].as_str() != Some(""), "must be non-empty")?;
    }
    for key in ["instance_types", "evidence"] {
        let items = row[key].as_array().unwrap();
        field(
            key,
            !items.is_empty() && items.iter().all(|item| item.as_str() != Some("")),
            "expected a non-empty array of non-empty strings",
        )?;
    }
    field(
        "id",
        !row["id"].as_str().unwrap().is_empty(),
        "empty tuple ID",
    )?;
    field(
        "row_digest",
        row["row_digest"].as_str() == Some(row_digest(row)?.as_str()),
        "digest mismatch",
    )
}

pub struct Registry {
    engine_version: String,
    rows: BTreeMap<String, Table>,
}

impl Registry {
    /// The expected identity comes from source control, independent of the run and sidecar.
    pub fn reviewed() -> Result<Self, String> {
        Self::parse(REGISTRY)
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let data: Table = toml::from_str(text).map_err(|e| e.to_string())?;
        validate(&data, fields("header"), &Table::new(), "registry")?;
        for (key, expected) in [
            ("schema", "cp_support.v1"),
            ("engine", "vllm"),
            ("engine_version", "0.32.0"),
        ] {
            require(
                data[key].as_str() == Some(expected),
                &format!("registry.{key}"),
                &format!("expected {expected}"),
            )?;
        }
        let mut rows = BTreeMap::new();
        for (index, value) in data["tuple"].as_array().unwrap().iter().enumerate() {
            let label = format!("tuple[{index}]");
            let row = value
                .as_table()
                .ok_or_else(|| format!("{label}: expected table"))?;
            validate_row(row, &label)?;
            let id = row["id"].as_str().unwrap();
            require(
                rows.insert(id.to_owned(), row.clone()).is_none(),
                &format!("{label}.id"),
                "duplicate tuple ID",
            )?;
        }
        Ok(Self {
            engine_version: data["engine_version"].as_str().unwrap().to_owned(),
            rows,
        })
    }

    pub fn digests(&self) -> Result<BTreeMap<&str, String>, String> {
        self.rows
            .iter()
            .map(|(id, row)| Ok((id.as_str(), row_digest(row)?)))
            .collect()
    }

    /// Look up the reviewed row before resolving and checking artifact inputs.
    pub fn row(&self, id: &str) -> Option<&Table> {
        self.rows.get(id)
    }

    /// Compare independently resolved run and artifact identities with a reviewed row.
    pub fn match_row(&self, observed: &Table) -> Result<&Table, String> {
        let mut run = fields("run").clone();
        run.remove("instance_types");
        let required = fields("match")
            .clone()
            .into_iter()
            .chain(fields("artifact").clone())
            .chain(run)
            .collect();
        let empty = Table::new();
        validate(observed, &required, &empty, "match")?;
        let mut artifact_fields = fields("artifact_fields").clone();
        artifact_fields.remove("aisim_data_rev");
        let actual_artifact = observed["artifact"].as_table().unwrap();
        validate(actual_artifact, &artifact_fields, &empty, "match.artifact")?;
        require(
            observed["engine_version"].as_str() == Some(self.engine_version.as_str()),
            "launch.engine_version",
            "version mismatch",
        )?;
        require(
            observed["dp_attention"].as_bool() == Some(false),
            "run.dp_attention",
            "must be false",
        )?;
        if observed["dcp"].as_integer().unwrap() > 1 {
            require(
                observed["speculative"].as_bool() == Some(false),
                "run.speculative",
                "unsupported with active DCP",
            )?;
            let policy = observed["policy"].as_str().unwrap();
            require(
                !policy.starts_with("migrate_") && !crate::policy::migrates(policy),
                "run.policy",
                "migration is unsupported with active DCP",
            )?;
        }
        let row = self
            .rows
            .get(observed["id"].as_str().unwrap())
            .ok_or_else(|| "metadata.id: unknown tuple".to_owned())?;
        let status = row["status"].as_str().unwrap();
        require(status != "excluded", "metadata.status", "excluded tuple")?;
        require(
            row["backend"].as_str() == Some("FLASH_ATTN_MLA"),
            "launch.backend",
            "outside slice 1",
        )?;
        require(
            observed["headline"].as_bool() == Some(false) || status == "launch_verified",
            "metadata.status",
            "headline requires launch_verified",
        )?;
        for class in ["artifact", "run"] {
            for key in fields(class).keys() {
                match key.as_str() {
                    "instance_types" => require(
                        row[key]
                            .as_array()
                            .unwrap()
                            .contains(&observed["instance_type"]),
                        "run.instance_types",
                        "instance type mismatch",
                    )?,
                    "artifact" => {
                        let expected = row[key].as_table().unwrap();
                        for (field, actual) in actual_artifact {
                            require(
                                expected[field].as_str() != Some("") && actual == &expected[field],
                                &format!("artifact.{field}"),
                                "empty binding or mismatch",
                            )?;
                        }
                    }
                    _ => require(
                        observed[key] == row[key],
                        &format!("{class}.{key}"),
                        "mismatch",
                    )?,
                }
            }
        }
        Ok(row)
    }
}

/// Diagnostic CLI. Its registry override is deliberately separate from reviewed run binding.
pub fn check_files(registry_path: &Path, match_path: Option<&Path>) -> Result<Json, String> {
    let read =
        |path: &Path| std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()));
    let registry = Registry::parse(&read(registry_path)?)?;
    let output = if let Some(path) = match_path {
        let observed = toml::from_str(&read(path)?).map_err(|e| e.to_string())?;
        serde_json::to_value(registry.match_row(&observed)?)
    } else {
        serde_json::to_value(registry.digests()?)
    };
    output.map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const DCP1: &str = "kimi-k2.5.h200_sxm.tp8.dcp1";
    const DCP2: &str = "kimi-k2.5.h200_sxm.tp8.dcp2";

    fn observed(row: &Table) -> Table {
        let mut observed: Table = fields("artifact")
            .keys()
            .chain(fields("run").keys())
            .filter(|key| key.as_str() != "instance_types")
            .map(|key| (key.clone(), row[key].clone()))
            .collect();
        observed
            .get_mut("artifact")
            .unwrap()
            .as_table_mut()
            .unwrap()
            .remove("aisim_data_rev");
        observed.extend([
            ("id".into(), row["id"].clone()),
            ("instance_type".into(), row["instance_types"][0].clone()),
            ("engine_version".into(), Value::String("0.32.0".into())),
            ("headline".into(), Value::Boolean(false)),
            ("dp_attention".into(), Value::Boolean(false)),
            ("speculative".into(), Value::Boolean(false)),
            ("policy".into(), Value::String("drain".into())),
        ]);
        observed
    }

    #[test]
    fn canonical_digest() {
        let table: Table = toml::from_str(
            r#"
status = "ignored"
[z]
"𐀀" = [-9223372036854775808, true, 9223372036854775807]
"\ue000" = "\"\\/\b\f\n\r\t\u0000\u001f\u2028e\u0301"
"#,
        )
        .unwrap();
        assert_eq!(
            row_digest(&table).unwrap(),
            "374bc513642ce2225599701274c15b98dd506f0d38b58a2d71174e6ec0b8ba1f"
        );
        for input in [
            "1.0",
            "-0.0",
            "1e-5",
            "1e20",
            "nan",
            "inf",
            "-inf",
            "2026-12-04",
            "01:00:00",
            "2026-12-04T01:00:00Z",
        ] {
            let table: Table = toml::from_str(&format!("nested = [{{ x = {input} }}]")).unwrap();
            assert_eq!(
                row_digest(&table).unwrap_err(),
                "row_digest: unsupported canonical JSON value",
                "{input}"
            );
        }
    }

    #[test]
    fn reviewed_registry_rejects_known_ineligible_rows() {
        let registry = Registry::reviewed().unwrap();
        assert_eq!(registry.digests().unwrap().len(), 13);
        assert!(registry.row("unknown").is_none());
        for (id, digest) in registry.digests().unwrap() {
            let row = registry.row(id).unwrap();
            assert_eq!(row["row_digest"].as_str(), Some(digest.as_str()));
        }
        for (id, reason) in [
            (
                "deepseek-v3.h200_sxm.tp8.dcp1",
                "metadata.status: excluded tuple",
            ),
            (
                "deepseek-v3.h200_sxm.tp8.dcp2",
                "metadata.status: excluded tuple",
            ),
            (
                "qwen3-235b-2507-fp8.rtx_pro_6000_server.tp8.dcp2",
                "metadata.status: excluded tuple",
            ),
            (
                "qwen3-235b-2507-fp8.h100_sxm.tp8.dcp2",
                "launch.backend: outside slice 1",
            ),
        ] {
            let row = registry.row(id).unwrap();
            assert_eq!(registry.match_row(&observed(row)).unwrap_err(), reason);
        }
    }

    #[test]
    fn match_row_requires_bindings_and_gates_active_dcp() {
        let registry = Registry::reviewed().unwrap();
        for id in [DCP1, DCP2] {
            let row = registry.row(id).unwrap();
            let mut pending = Registry::reviewed().unwrap();
            let pending_row = pending.rows.get_mut(id).unwrap();
            let artifact = pending_row
                .get_mut("artifact")
                .unwrap()
                .as_table_mut()
                .unwrap();
            for key in ["bin_sha256", "systems_digest"] {
                artifact.insert(key.into(), Value::String(String::new()));
            }
            validate_row(pending_row, "test").unwrap();
            assert!(
                pending
                    .match_row(&observed(row))
                    .unwrap_err()
                    .starts_with("artifact.bin_sha256:")
            );

            let mut actual = observed(row);
            assert_eq!(registry.match_row(&actual).unwrap(), row);
            for policy in [
                "migrate_all",
                "jit_hybrid",
                "admission_hybrid",
                "oracle_admission",
            ] {
                actual.insert("policy".into(), Value::String(policy.into()));
                let result = registry.match_row(&actual);
                if id == DCP1 {
                    assert_eq!(result.unwrap(), row);
                } else {
                    assert!(result.unwrap_err().starts_with("run.policy:"));
                }
            }
            actual.insert("policy".into(), Value::String("drain".into()));
            actual.insert("speculative".into(), Value::Boolean(true));
            let result = registry.match_row(&actual);
            if id == DCP1 {
                assert_eq!(result.unwrap(), row);
            } else {
                assert!(result.unwrap_err().starts_with("run.speculative:"));
            }
        }
    }
}
