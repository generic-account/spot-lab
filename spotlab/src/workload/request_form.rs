//! Reader for the open-loop request form `workload.request.v2`
//! (docs/schemas.md §1.1–1.2): a JSONL file sorted by `arrival_s`, with a
//! `<name>.meta.json` sidecar (`<name>` = the file name without `.jsonl`).

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use serde::Deserialize;

use super::blocks;

pub const SCHEMA: &str = "workload.request.v2";

/// The sidecar fields the runtime uses; unknown fields are ignored.
#[derive(Debug, Clone, Deserialize)]
pub struct Meta {
    pub schema: String,
    pub source: String,
    #[serde(default)]
    pub source_version: Option<String>,
    pub block_size: u32,
    #[serde(default = "default_hash_scope")]
    pub hash_scope: String,
    pub max_context: u32,
    pub context_policy: String,
    #[serde(default)]
    pub duration_s: f64,
}

fn default_hash_scope() -> String {
    "global".into()
}

/// One request line.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct RequestRecord {
    /// Zero-padded file line index (`"00000123"`).
    pub id: String,
    pub arrival_s: f64,
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub blocks: Vec<u64>,
}

impl RequestRecord {
    /// Runtime id (schemas §0.4): `"<copy_or_draw_index>/<id>"`.
    pub fn runtime_id(&self, copy_or_draw_index: u64) -> String {
        format!("{copy_or_draw_index}/{}", self.id)
    }

    /// The IL request for this record (copy `copy`, namespace `ns`) at
    /// engine KV block size `b_kv`. Local hashes stay empty (§1.4).
    pub fn to_il_request(
        &self,
        copy: u64,
        ns: u64,
        b_in: u32,
        b_kv: u32,
    ) -> Result<inference_lab::request::Request, String> {
        let id = self.runtime_id(copy);
        let hashes = blocks::il_block_hashes(
            ns,
            &self.blocks,
            b_in,
            blocks::hashing_block_size(b_kv),
            self.input_tokens,
            &id,
        )?;
        let mut r = inference_lab::request::Request::new(
            id,
            0,
            self.arrival_s,
            self.input_tokens,
            self.output_tokens,
        );
        r.prompt_block_hashes = hashes;
        Ok(r)
    }
}

/// The sidecar path of a data file: `x.jsonl` -> `x.meta.json`.
pub fn meta_path(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    let stem = name
        .strip_suffix(".jsonl.zst")
        .or_else(|| name.strip_suffix(".jsonl"))
        .unwrap_or(name);
    path.with_file_name(format!("{stem}.meta.json"))
}

pub fn read_meta(path: &Path) -> Result<Meta, String> {
    let mp = meta_path(path);
    let text = std::fs::read_to_string(&mp).map_err(|e| format!("read {}: {e}", mp.display()))?;
    let meta: Meta =
        serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", mp.display()))?;
    check_schema(&meta.schema)?;
    Ok(meta)
}

/// Accepts `workload.request.v<N>` with the supported major version only.
fn check_schema(schema: &str) -> Result<(), String> {
    if schema == SCHEMA {
        Ok(())
    } else {
        Err(format!(
            "unsupported workload schema {schema:?} (want {SCHEMA})"
        ))
    }
}

/// Reads the sidecar and every request, validating sort order and block
/// counts (`len(blocks) == ceil(input_tokens / block_size)`).
pub fn read(path: &Path) -> Result<(Meta, Vec<RequestRecord>), String> {
    let meta = read_meta(path)?;
    if path.extension().and_then(|e| e.to_str()) == Some("zst") {
        return Err("compressed request files are not supported yet; decompress first".into());
    }
    let file = std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut out = Vec::new();
    for (n, line) in BufReader::new(file).lines().enumerate() {
        let line = line.map_err(|e| format!("{}:{}: {e}", path.display(), n + 1))?;
        if line.trim().is_empty() {
            continue;
        }
        let r: RequestRecord = serde_json::from_str(&line)
            .map_err(|e| format!("{}:{}: {e}", path.display(), n + 1))?;
        if r.blocks.len() != r.input_tokens.div_ceil(meta.block_size) as usize {
            return Err(format!(
                "{}:{}: {} blocks for {} tokens at block size {}",
                path.display(),
                n + 1,
                r.blocks.len(),
                r.input_tokens,
                meta.block_size
            ));
        }
        if let Some(prev) = out.last() {
            let prev: &RequestRecord = prev;
            if r.arrival_s < prev.arrival_s {
                return Err(format!(
                    "{}:{}: not sorted by arrival_s",
                    path.display(),
                    n + 1
                ));
            }
        }
        out.push(r);
    }
    Ok((meta, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_requests_and_sidecar() {
        let dir = std::env::temp_dir().join(format!("spotlab-rf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let data = dir.join("w.jsonl");
        std::fs::write(
            &data,
            "{\"id\":\"00000000\",\"arrival_s\":0.0,\"input_tokens\":600,\"output_tokens\":3,\"blocks\":[1,2]}\n\
             {\"id\":\"00000001\",\"arrival_s\":0.0,\"input_tokens\":512,\"output_tokens\":1,\"blocks\":[1],\"extra\":1}\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("w.meta.json"),
            r#"{"schema":"workload.request.v2","source":"t","block_size":512,"max_context":40960,
                "context_policy":"filter_requests","unknown":true}"#,
        )
        .unwrap();
        let (meta, reqs) = read(&data).unwrap();
        assert_eq!(meta.block_size, 512);
        assert_eq!(reqs.len(), 2);
        let ns = blocks::namespace(&meta.source, 0, "");
        let a = reqs[0].to_il_request(0, ns, 512, 64).unwrap();
        let b = reqs[1].to_il_request(0, ns, 512, 64).unwrap();
        assert_eq!(a.request_id, "0/00000000");
        assert_eq!(a.prompt_block_hashes.len(), 10);
        assert_eq!(&a.prompt_block_hashes[..8], &b.prompt_block_hashes[..]);

        std::fs::write(&data, "{\"id\":\"0\",\"arrival_s\":0.0,\"input_tokens\":600,\"output_tokens\":3,\"blocks\":[1]}\n").unwrap();
        assert!(read(&data).unwrap_err().contains("blocks"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn sidecar_path_and_schema_major() {
        assert_eq!(
            meta_path(Path::new("/a/x.jsonl")),
            Path::new("/a/x.meta.json")
        );
        assert_eq!(
            meta_path(Path::new("x.jsonl.zst")),
            Path::new("x.meta.json")
        );
        assert!(check_schema("workload.request.v3").is_err());
    }
}
