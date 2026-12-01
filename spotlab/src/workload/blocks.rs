//! Runtime block hashing (docs/schemas.md §1.4) and `to_il_request` (§7): source prefix-block
//! identities at the file's block size `b_in` become IL `prompt_block_hashes` at the engine KV
//! block size `b_kv`.
//!
//! Keyed hashing and the namespace formula come from `spotlab_core` (single implementation).
//! Every block is hashed in `BlockPath::ns_for(release.ns, source_id)`, so splice
//! `shared_prefix_ids` sharing takes effect; the partial final block is hashed in the release's
//! own namespace and keyed by the runtime request id, so it is never shared.

use inference_lab::request::Request;
use spotlab_core::{key_hash, KeyPart, Release};

pub use spotlab_core::workload::sources::namespace;

/// The KV block size hashing runs at: `b_kv`, or 16 when it is smaller
/// (§1.4; the run then sets IL's block size to 16 and records it).
pub fn hashing_block_size(b_kv: u32) -> u32 {
    b_kv.max(16)
}

/// IL `prompt_block_hashes` for a prompt of `input_tokens` tokens whose source identities at
/// `b_in` are `blocks`, at engine block size `b_kv`; source id `x` hashes in namespace
/// `ns_of(x)`, the partial block in `ns`.
///
/// One hash per KV block (`div_ceil`). `b_in` and `b_kv` must be integer multiples of one
/// another.
pub fn il_block_hashes(
    ns: u64,
    ns_of: impl Fn(u64) -> u64,
    blocks: &[u64],
    b_in: u32,
    b_kv: u32,
    input_tokens: u32,
    runtime_id: &str,
) -> Result<Vec<u64>, String> {
    if b_in == 0 || b_kv == 0 {
        return Err("block sizes must be positive".into());
    }
    let need = input_tokens.div_ceil(b_in) as usize;
    if blocks.len() != need {
        return Err(format!(
            "{runtime_id}: {} source blocks for {input_tokens} tokens at {b_in} (want {need})",
            blocks.len()
        ));
    }
    let mut out = Vec::with_capacity(input_tokens.div_ceil(b_kv) as usize);
    full_block_hashes(&ns_of, blocks, 0, b_in, b_kv, input_tokens, &mut out)?;
    if input_tokens % b_kv != 0 {
        out.push(key_hash(
            ns,
            &[KeyPart::S("partial"), KeyPart::S(runtime_id)],
        ));
    }
    debug_assert_eq!(out.len(), input_tokens.div_ceil(b_kv) as usize);
    Ok(out)
}

/// Appends the hashes of the full KV blocks of `path` (source ids at `b_in`) whose index is at
/// least `skip_kv` and whose end lies within `tokens`.
fn full_block_hashes(
    ns_of: &impl Fn(u64) -> u64,
    path: &[u64],
    skip_kv: usize,
    b_in: u32,
    b_kv: u32,
    tokens: u32,
    out: &mut Vec<u64>,
) -> Result<(), String> {
    let full = (tokens / b_kv) as usize;
    if b_in % b_kv == 0 {
        let k = (b_in / b_kv) as usize;
        'outer: for (i, &x) in path.iter().enumerate() {
            for j in 0..k {
                let m = i * k + j;
                if m >= full {
                    break 'outer;
                }
                if m >= skip_kv {
                    out.push(key_hash(
                        ns_of(x),
                        &[KeyPart::S("b"), KeyPart::U(x), KeyPart::U(j as u64)],
                    ));
                }
            }
        }
    } else if b_kv % b_in == 0 {
        let k = (b_kv / b_in) as usize;
        for m in skip_kv..full.min(path.len() / k) {
            let last = path[(m + 1) * k - 1];
            out.push(key_hash(ns_of(last), &[KeyPart::S("m"), KeyPart::U(last)]));
        }
    } else {
        return Err(format!(
            "block sizes {b_in} (source) and {b_kv} (KV) are not multiples of one another"
        ));
    }
    Ok(())
}

/// Converts a release into an IL request (schemas §7 `to_il_request`) at engine KV block size
/// `b_kv` (raised to 16 for hashing). `max_output_tokens` bounds the scheduler's plan (at least
/// the release's hidden output length, which is the target).
///
/// Session-form `ext_leaf_block` extension blocks are appended after the input blocks (full KV
/// blocks within input + output tokens), and ignored when `input_tokens % b_kv != 0` (§1.3).
pub fn to_il_request(r: &Release, b_kv: u32, max_output_tokens: u32) -> Result<Request, String> {
    let b_kv = hashing_block_size(b_kv);
    let b_in = r.blocks.b_in();
    let ns_of = |x: u64| r.blocks.ns_for(r.ns, x);
    let input_ids = r.blocks.input_ids();
    let mut hashes = il_block_hashes(r.ns, ns_of, &input_ids, b_in, b_kv, r.input_tokens, &r.id.0)?;
    let ext = r.blocks.extension_ids();
    if !ext.is_empty() && r.input_tokens % b_kv == 0 {
        let path: Vec<u64> = input_ids.iter().chain(&ext).copied().collect();
        let skip = (r.input_tokens / b_kv) as usize;
        full_block_hashes(
            &ns_of,
            &path,
            skip,
            b_in,
            b_kv,
            r.input_tokens + r.output_tokens,
            &mut hashes,
        )?;
    }
    let mut req = Request::new_with_target(
        r.id.0.clone(),
        0,
        r.t,
        r.input_tokens,
        max_output_tokens.max(r.output_tokens),
        r.output_tokens,
    );
    req.prompt_block_hashes = hashes;
    Ok(req)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spotlab_core::workload::SharedNs;
    use spotlab_core::{BlockPath, RequestId, SessionTrie, UnitId};
    use std::sync::Arc;
    use KeyPart::{S, U};

    fn same(ns: u64) -> impl Fn(u64) -> u64 {
        move |_| ns
    }

    #[test]
    fn splits_source_blocks_into_kv_blocks() {
        let ns = namespace("mooncake-conversation", 0, "");
        // 1100 tokens at b_in 512 = 3 source blocks (last partial, 76
        // tokens); at b_kv 64: 17 full blocks + one partial.
        let h = il_block_hashes(ns, same(ns), &[7, 8, 9], 512, 64, 1100, "0/00000001").unwrap();
        assert_eq!(h.len(), 18);
        assert_eq!(h[0], key_hash(ns, &[S("b"), U(7), U(0)]));
        assert_eq!(h[8], key_hash(ns, &[S("b"), U(8), U(0)]));
        assert_eq!(h[16], key_hash(ns, &[S("b"), U(9), U(0)]));
        assert_eq!(h[17], key_hash(ns, &[S("partial"), S("0/00000001")]));
        // A longer prompt sharing the first two ids shares their 16 blocks
        // and the full sub-block of the third.
        let g =
            il_block_hashes(ns, same(ns), &[7, 8, 9, 10], 512, 64, 1600, "0/00000002").unwrap();
        assert_eq!(g.len(), 25);
        assert_eq!(&g[..17], &h[..17]);
        // Exact multiple: no partial block.
        assert_eq!(
            il_block_hashes(ns, same(ns), &[7], 512, 64, 512, "x").unwrap().len(),
            8
        );
        // Other namespaces never collide.
        let other = namespace("mooncake-conversation", 1, "");
        assert_ne!(
            il_block_hashes(other, same(other), &[7], 512, 64, 512, "x").unwrap()[0],
            h[0]
        );
    }

    #[test]
    fn merges_source_blocks_and_rejects_other_ratios() {
        let ns = 5;
        let h = il_block_hashes(ns, same(ns), &[1, 2, 3, 4, 5], 16, 64, 80, "r").unwrap();
        assert_eq!(
            h,
            vec![
                key_hash(ns, &[S("m"), U(4)]),
                key_hash(ns, &[S("partial"), S("r")])
            ]
        );
        assert!(il_block_hashes(ns, same(ns), &[1, 2], 48, 64, 96, "r").is_err());
        assert!(
            il_block_hashes(ns, same(ns), &[1], 512, 64, 1100, "r").is_err(),
            "wrong block count"
        );
        assert_eq!(hashing_block_size(8), 16);
        assert_eq!(hashing_block_size(64), 64);
    }

    fn release(blocks: BlockPath, input: u32, output: u32, ns: u64) -> Release {
        Release {
            id: RequestId("1/00000001".into()),
            unit: UnitId("1/00000001".into()),
            thread: None,
            t: 1.5,
            input_tokens: input,
            output_tokens: output,
            model: None,
            streaming: true,
            blocks,
            ns,
            counted: true,
        }
    }

    #[test]
    fn shared_prefix_ids_hash_in_the_shared_namespace() {
        let ns0 = namespace("src", 0, "");
        let ns1 = namespace("src", 1, "");
        let shared = Arc::new(SharedNs {
            ns: ns0,
            ids: [3u64].into_iter().collect(),
        });
        let bp = BlockPath::request(Arc::from(vec![3u64, 4]), 64).with_shared_ns(shared);
        let q = to_il_request(&release(bp, 100, 5, ns1), 64, 5).unwrap();
        assert_eq!(q.prompt_block_hashes[0], key_hash(ns0, &[S("b"), U(3), U(0)]));
        assert_eq!(
            q.prompt_block_hashes[1],
            key_hash(ns1, &[S("partial"), S("1/00000001")])
        );
        assert_eq!(q.target_output_tokens, 5);
        assert_eq!(q.arrival_time, 1.5);
    }

    #[test]
    fn session_extension_blocks_appended() {
        // input 32 tokens = 2 blocks at b_in = 16 (= b_kv); output 20 → one more full block.
        let trie = Arc::new(SessionTrie::new(vec![-1, 0, 1, 2], vec![10, 11, 12, 13]).unwrap());
        let bp = BlockPath::session(trie, Some(1), Some(3), 16).unwrap();
        let q = to_il_request(&release(bp, 32, 20, 77), 16, 20).unwrap();
        assert_eq!(q.prompt_block_hashes.len(), 3);
        assert_eq!(
            q.prompt_block_hashes[2],
            key_hash(77, &[S("b"), U(12), U(0)])
        );
    }
}
