//! Contract types of the unified KV transport (docs/design/convergence.md §2c).
//!
//! Not wired in yet: the engine still uses the connector enum in `simulation/engine/pd.rs`,
//! which this one replaces when the connector becomes configuration.
//!
//! The transfer contract itself is [`super::KvTransferKind`], [`super::KvTransferSpec`] and
//! [`super::KvLeg`] (`graph.rs`): a single-flow transfer is the one-leg case.

use serde::{Deserialize, Serialize};

/// The prefill → decode KV connector's semantics: an explicit per-engine setting
/// (`[engine] handoff_connector`), not a function of the pipeline width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandoffConnector {
    /// vLLM 0.32 NIXL (the default at every width): the prefill-side token is internal, the KV
    /// is pulled per stage, and the decoder recomputes the last input position and samples the
    /// client's first token.
    #[default]
    Nixl,
    /// SGLang / Dynamo: the prefill pass's first token travels with the KV and reaches the
    /// client on delivery.
    FirstTokenWithKv,
}

impl HandoffConnector {
    pub fn name(self) -> &'static str {
        match self {
            Self::FirstTokenWithKv => "first_token_with_kv",
            Self::Nixl => "nixl",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serde_names_match_name() {
        for c in [HandoffConnector::Nixl, HandoffConnector::FirstTokenWithKv] {
            let s = serde_json::to_string(&c).unwrap();
            assert_eq!(s, format!("\"{}\"", c.name()));
            assert_eq!(serde_json::from_str::<HandoffConnector>(&s).unwrap(), c);
        }
        assert_eq!(HandoffConnector::default(), HandoffConnector::Nixl);
    }
}
