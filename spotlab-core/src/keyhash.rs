//! Keyed randomness (schemas §0.5).
//!
//! Every stochastic draw that must be identical across compared candidates goes through
//! [`key_hash`] / [`keyed_uniform`]. The functions are bit-identical to the Python reference
//! `tools/common/keyhash.py`; both ship the §0.5 test vectors, and this crate additionally checks
//! a fixture generated from the Python module (`tests/fixtures/keyhash_vectors.json`).

/// One component of a key: an unsigned integer `U(n)` or a UTF-8 string `"s"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyPart<'a> {
    U(u64),
    S(&'a str),
}

impl From<u64> for KeyPart<'_> {
    fn from(v: u64) -> Self {
        KeyPart::U(v)
    }
}

impl From<u32> for KeyPart<'_> {
    fn from(v: u32) -> Self {
        KeyPart::U(u64::from(v))
    }
}

impl<'a> From<&'a str> for KeyPart<'a> {
    fn from(s: &'a str) -> Self {
        KeyPart::S(s)
    }
}

impl<'a> From<&'a String> for KeyPart<'a> {
    fn from(s: &'a String) -> Self {
        KeyPart::S(s.as_str())
    }
}

const TAG_U: u64 = 0x55 << 56;
const TAG_S: u64 = 0x53 << 56;
const SEED_XOR: u64 = 0x9E37_79B9_7F4A_7C15;

/// SplitMix64 finalizer (wrapping u64 arithmetic).
#[inline]
pub fn mix(mut z: u64) -> u64 {
    z ^= z >> 30;
    z = z.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z ^= z >> 27;
    z = z.wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// FNV-1a 64-bit hash of a byte string.
#[inline]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn tag_val(p: KeyPart<'_>) -> u64 {
    match p {
        KeyPart::U(v) => TAG_U ^ v,
        KeyPart::S(s) => TAG_S ^ fnv1a64(s.as_bytes()),
    }
}

/// `key_hash(seed, parts)` per schemas §0.5.
pub fn key_hash(seed: u64, parts: &[KeyPart<'_>]) -> u64 {
    let mut s = mix(seed ^ SEED_XOR);
    for &p in parts {
        s = mix(s ^ mix(tag_val(p)));
    }
    mix(s ^ parts.len() as u64)
}

/// Uniform draw in `[0, 1)`: the top 53 bits of [`key_hash`] times 2⁻⁵³.
pub fn keyed_uniform(seed: u64, parts: &[KeyPart<'_>]) -> f64 {
    const TWO_POW_NEG_53: f64 = 1.0 / (1u64 << 53) as f64;
    (key_hash(seed, parts) >> 11) as f64 * TWO_POW_NEG_53
}

#[cfg(test)]
mod tests {
    use super::KeyPart::{S, U};
    use super::*;

    /// The five normative vectors of schemas §0.5.
    #[test]
    fn schema_test_vectors() {
        let cases: [(u64, Vec<KeyPart<'_>>, u64, f64); 5] = [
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
        for (seed, parts, h, u) in cases {
            assert_eq!(key_hash(seed, &parts), h, "key_hash({seed}, {parts:?})");
            assert_eq!(
                keyed_uniform(seed, &parts).to_bits(),
                u.to_bits(),
                "keyed_uniform({seed}, {parts:?})"
            );
        }
    }

    #[test]
    fn uniform_in_unit_interval() {
        // All-ones hash maps to the largest double below 1.
        let max = ((u64::MAX >> 11) as f64) / (1u64 << 53) as f64;
        assert!(max < 1.0);
        for i in 0..1000u64 {
            let u = keyed_uniform(i, &[U(i)]);
            assert!((0.0..1.0).contains(&u));
        }
    }
}
