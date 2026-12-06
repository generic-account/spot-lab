#![allow(clippy::module_inception)]

pub mod batch_types;
pub(crate) mod compat_shim; // CONV-SHIM (conv-pipe): deleted at the conv-sched merge
pub mod decision;
pub mod policy;
pub mod scheduler;

pub use batch_types::{
    BatchEntry, EntryOutcome, EntrySpec, FormOptions, FormedBatch, InflightState, ReqKey, RetiredBatch,
    SpecCommit,
};
pub use decision::{ScheduleDecision, ScheduledSeq};
pub use policy::SchedulingPolicy;
pub use scheduler::{RecomputeFn, Scheduler, StepPlan};
// CONV-DELETE (this line): the old engine's PP batch types.
pub use scheduler::{PpEntry, PpEntryOutcome, PpFormed, PpRetired};
