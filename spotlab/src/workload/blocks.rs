//! Keyed randomness (docs/schemas.md §0.5) and runtime block hashing
//! (§1.4): source prefix-block identities at the file's block size `b_in`
//! become IL `prompt_block_hashes` at the engine KV block size `b_kv`.

/// One part of a hashing key: an integer or a string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyPart<'a> {
    U(u64),
    S(&'a str),
}

/// SplitMix64 finalizer.
pub fn mix(mut z: u64) -> u64 {
    z ^= z >> 30;
    z = z.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z ^= z >> 27;
    z = z.wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// FNV-1a, 64-bit.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn tagged(p: &KeyPart) -> u64 {
    match *p {
        KeyPart::U(v) => (0x55u64 << 56) ^ v,
        KeyPart::S(s) => (0x53u64 << 56) ^ fnv1a64(s.as_bytes()),
    }
}

/// Keyed hash, identical in Rust and Python (schemas §0.5).
pub fn key_hash(seed: u64, parts: &[KeyPart]) -> u64 {
    let mut s = mix(seed ^ 0x9E37_79B9_7F4A_7C15);
    for p in parts {
        s = mix(s ^ mix(tagged(p)));
    }
    mix(s ^ parts.len() as u64)
}

/// A uniform draw in [0, 1) keyed by `(seed, parts)`.
pub fn keyed_uniform(seed: u64, parts: &[KeyPart]) -> f64 {
    (key_hash(seed, parts) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// The block-hash namespace of one unit (§1.4): `hash_ns_key` is `""` for
/// `hash_scope = global`, the session's `hash_ns_key` otherwise.
pub fn namespace(source: &str, copy_or_draw_index: u64, hash_ns_key: &str) -> u64 {
    key_hash(
        0,
        &[
            KeyPart::S("ns"),
            KeyPart::S(source),
            KeyPart::U(copy_or_draw_index),
            KeyPart::S(hash_ns_key),
        ],
    )
}

/// The KV block size hashing runs at: `b_kv`, or 16 when it is smaller
/// (§1.4; the run then sets IL's block size to 16 and records it).
pub fn hashing_block_size(b_kv: u32) -> u32 {
    b_kv.max(16)
}

/// IL `prompt_block_hashes` for a prompt of `input_tokens` tokens whose
/// source identities at `b_in` are `blocks`, at engine block size `b_kv`.
///
/// One hash per KV block (`div_ceil`); full blocks derive from the source
/// identities, a partial final block from the runtime request id, so it is
/// never shared. `b_in` and `b_kv` must be integer multiples of one another.
pub fn il_block_hashes(
    ns: u64,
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
    let full = (input_tokens / b_kv) as usize;
    let mut out = Vec::with_capacity(input_tokens.div_ceil(b_kv) as usize);
    if b_in % b_kv == 0 {
        let k = (b_in / b_kv) as usize;
        'outer: for (i, &x) in blocks.iter().enumerate() {
            for j in 0..k {
                if i * k + j >= full {
                    break 'outer;
                }
                out.push(key_hash(
                    ns,
                    &[KeyPart::S("b"), KeyPart::U(x), KeyPart::U(j as u64)],
                ));
            }
        }
    } else if b_kv % b_in == 0 {
        let k = (b_kv / b_in) as usize;
        for m in 0..full {
            let last = blocks[(m + 1) * k - 1];
            out.push(key_hash(ns, &[KeyPart::S("m"), KeyPart::U(last)]));
        }
    } else {
        return Err(format!(
            "block sizes {b_in} (source) and {b_kv} (KV) are not multiples of one another"
        ));
    }
    if input_tokens % b_kv != 0 {
        out.push(key_hash(
            ns,
            &[KeyPart::S("partial"), KeyPart::S(runtime_id)],
        ));
    }
    debug_assert_eq!(out.len(), input_tokens.div_ceil(b_kv) as usize);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::KeyPart::{S, U};
    use super::*;

    #[test]
    fn schema_test_vectors() {
        let cases: [(u64, Vec<KeyPart>, u64, f64); 5] = [
            (0, vec![], 0x4821_8226_ff3c_d4bf, 0.28176129772258496),
            (1, vec![U(0)], 0xc4d9_6576_a90d_8f88, 0.7689422049234534),
            (1, vec![S("a")], 0xe62b_39fa_b7db_2838, 0.8990970837693167),
            (
                42,
                vec![
                    S("victim"),
                    S("p5.48xlarge|use1-az1|spot"),
                    S("active:aggregated"),
                    U(3),
                    U(17),
                ],
                0x2c36_5b87_ed28_d73b,
                0.1727044302798817,
            ),
            (
                7,
                vec![S("ns"), S("agentx"), U(2), S("sess-9")],
                0xd0aa_8d6a_b7bb_f194,
                0.8151024232426918,
            ),
        ];
        for (seed, parts, hash, uniform) in cases {
            assert_eq!(key_hash(seed, &parts), hash, "{seed} {parts:?}");
            assert_eq!(keyed_uniform(seed, &parts), uniform, "{seed} {parts:?}");
        }
    }

    #[test]
    fn splits_source_blocks_into_kv_blocks() {
        let ns = namespace("mooncake-conversation", 0, "");
        // 1100 tokens at b_in 512 = 3 source blocks (last partial, 76
        // tokens); at b_kv 64: 17 full blocks + one partial.
        let h = il_block_hashes(ns, &[7, 8, 9], 512, 64, 1100, "0/00000001").unwrap();
        assert_eq!(h.len(), 18);
        assert_eq!(h[0], key_hash(ns, &[S("b"), U(7), U(0)]));
        assert_eq!(h[8], key_hash(ns, &[S("b"), U(8), U(0)]));
        assert_eq!(h[16], key_hash(ns, &[S("b"), U(9), U(0)]));
        assert_eq!(h[17], key_hash(ns, &[S("partial"), S("0/00000001")]));
        // A longer prompt sharing the first two ids shares their 16 blocks
        // and the full sub-block of the third.
        let g = il_block_hashes(ns, &[7, 8, 9, 10], 512, 64, 1600, "0/00000002").unwrap();
        assert_eq!(g.len(), 25);
        assert_eq!(&g[..17], &h[..17]);
        // Exact multiple: no partial block.
        assert_eq!(
            il_block_hashes(ns, &[7], 512, 64, 512, "x").unwrap().len(),
            8
        );
        // Other namespaces never collide.
        let other = namespace("mooncake-conversation", 1, "");
        assert_ne!(
            il_block_hashes(other, &[7], 512, 64, 512, "x").unwrap()[0],
            h[0]
        );
    }

    #[test]
    fn merges_source_blocks_and_rejects_other_ratios() {
        let ns = 5;
        let h = il_block_hashes(ns, &[1, 2, 3, 4, 5], 16, 64, 80, "r").unwrap();
        assert_eq!(
            h,
            vec![
                key_hash(ns, &[S("m"), U(4)]),
                key_hash(ns, &[S("partial"), S("r")])
            ]
        );
        assert!(il_block_hashes(ns, &[1, 2], 48, 64, 96, "r").is_err());
        assert!(
            il_block_hashes(ns, &[1], 512, 64, 1100, "r").is_err(),
            "wrong block count"
        );
        assert_eq!(hashing_block_size(8), 16);
        assert_eq!(hashing_block_size(64), 64);
    }
}
