//! SpotLab: spot-instance LLM serving economics on Inference Lab (IL), with
//! step times from NVIDIA AISim's compiled engine (arch.md, docs/schemas.md).
//!
//! Modules here are self-contained; the shared core types (`spotlab::core`,
//! schemas §7) live in their own module.

#[cfg(feature = "aisim")]
pub mod pricer;
pub mod driver;
#[cfg(feature = "aisim")]
pub mod ff;
pub mod policy;
pub mod stats;
pub mod workload;
