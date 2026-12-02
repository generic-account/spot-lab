//! Dump AISim's native Weka lowering (`format: weka`, `client: agentx`) as JSONL.
//!
//!     aisim-weka-lower <weka.jsonl> <out.jsonl> [agentx|recorded]
//!
//! Line 1 is the agentic-mooncake header, then one `AgenticMooncakeRow` per request
//! (`request_id`, `session_id` = AISim stream, `hash_ids` = AISim's 64-token block identities
//! including the private partial tail). `tools/validation/agentx_lowering.py` uses it to audit
//! AISim's lowering against the trace and to feed IL the exact AISim lowering. Validation only.
use std::error::Error;
use std::io::{BufWriter, Write};

use aisim_core::replay::loadgen::{WekaClient, WekaImportOptions, WekaImporter};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        return Err("usage: aisim-weka-lower <weka.jsonl> <out.jsonl> [agentx|recorded]".into());
    }
    let client = match args.get(3).map(String::as_str) {
        None | Some("agentx") => WekaClient::Agentx,
        Some("recorded") => WekaClient::Recorded,
        Some(other) => return Err(format!("unknown client {other}").into()),
    };
    let options = WekaImportOptions {
        client,
        ..Default::default()
    };
    let importer = WekaImporter::open_with_options(&args[1], options)?;
    let mut out = BufWriter::new(std::fs::File::create(&args[2])?);
    serde_json::to_writer(&mut out, importer.header())?;
    writeln!(out)?;
    let summary = importer.for_each_row(|row| {
        serde_json::to_writer(&mut out, &row)?;
        writeln!(out)?;
        Ok(())
    })?;
    out.flush()?;
    eprintln!("{summary:?}");
    Ok(())
}
