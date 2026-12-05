//! Error type for spotlab-core.

use std::path::PathBuf;

use crate::types::PoolKey;

/// Errors raised by parsing, loading and validation in spotlab-core.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CoreError {
    /// A canonical string form (§0.4) failed to parse.
    #[error("invalid {what} {input:?}: {reason}")]
    Parse {
        what: &'static str,
        input: String,
        reason: String,
    },

    #[error("reading {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },

    #[error("parsing provider TOML: {0}")]
    Toml(#[from] toml::de::Error),

    /// The file's `schema` is not one this reader understands (§0.3).
    #[error("unsupported schema {found:?} (expected {expected:?})")]
    Schema {
        expected: &'static str,
        found: String,
    },

    /// An implementation id (e.g. `billing.rules`, `notice.model`) is unknown.
    #[error("unknown {component} implementation {name:?}")]
    UnknownImpl {
        component: &'static str,
        name: String,
    },

    /// A semantically invalid value.
    #[error("invalid {field}: {reason}")]
    Invalid { field: String, reason: String },

    #[error("price_pool_missing: {pool}")]
    PricePoolMissing { pool: PoolKey },

    /// The function exists for signature stability but is implemented elsewhere.
    #[error("not implemented in spotlab-core: {0}")]
    Unimplemented(&'static str),
}

impl CoreError {
    pub(crate) fn invalid(field: impl Into<String>, reason: impl Into<String>) -> Self {
        CoreError::Invalid {
            field: field.into(),
            reason: reason.into(),
        }
    }

    pub(crate) fn parse(what: &'static str, input: &str, reason: impl Into<String>) -> Self {
        CoreError::Parse {
            what,
            input: input.to_owned(),
            reason: reason.into(),
        }
    }
}
