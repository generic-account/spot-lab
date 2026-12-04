//! Keyed randomness (`docs/schemas.md` §0.5).
//! The Python cross-check is in `tests/keyhash_fixture.rs`.

// Compile the shared implementation and schema vectors without linking Inference Lab.
#[path = "../../src/simulation/keyed.rs"]
mod keyed;

pub use keyed::{fnv1a64, key_hash, keyed_uniform, mix, KeyPart};

#[cfg(test)]
mod tests {
    use super::{keyed_uniform, KeyPart::U};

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
