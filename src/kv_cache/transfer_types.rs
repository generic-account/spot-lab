//! Shared KV transfer and P/D hand-off connector types.

use serde::{Deserialize, Serialize};

/// The prefill → decode KV connector's semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandoffConnector {
    /// vLLM 0.32 default at every `P`: the prefill-side token is internal; KV
    /// pulls per-stage layers; the decoder recomputes the last known input
    /// position and emits the client's first token.
    #[default]
    Nixl,
    /// SGLang / Dynamo opt-in: the prefill pass's first token travels with the
    /// KV and commits to the client on delivery.
    FirstTokenWithKv,
}

impl HandoffConnector {
    pub fn name(self) -> &'static str {
        match self {
            Self::Nixl => "nixl",
            Self::FirstTokenWithKv => "first_token_with_kv",
        }
    }
}

impl std::str::FromStr for HandoffConnector {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "nixl" => Ok(Self::Nixl),
            "first_token_with_kv" => Ok(Self::FirstTokenWithKv),
            _ => Err(format!(
                "handoff_connector {s:?}: expected \"nixl\" or \"first_token_with_kv\""
            )),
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
            assert_eq!(c.name().parse::<HandoffConnector>().unwrap(), c);
        }
        assert_eq!(HandoffConnector::default(), HandoffConnector::Nixl);
    }
}
