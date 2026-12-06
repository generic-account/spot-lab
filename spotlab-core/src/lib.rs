//! SpotLab core: the IL-independent types and traits of `docs/schemas.md` §7, keyed randomness
//! (§0.5), the provider model (§3, arch §5.3/§6.2/§12.4) and the environment (§2, arch §5.2/§12.3).
//!
//! Pure Rust, no dependency on Inference Lab or AISim. IL-dependent items (`to_il_request`,
//! `StepPricer`, `RankBatch`) live in IL / the `spotlab` crate.
//!
//! Determinism (§0.6): no `HashMap`/`HashSet` iteration; maps are `BTreeMap`.

pub mod env;
pub mod input_id;
pub mod error;
pub mod keyhash;
pub mod legacy;
pub mod provider;
pub mod traits;
pub mod types;
pub mod workload;

pub use error::CoreError;
pub use keyhash::{key_hash, keyed_uniform, KeyPart};
pub use provider::{
    AwsLinuxV1, BillingSpec, BurstTerms, CapacityTerms, Catalog, CatalogPricing, InstanceTypeSpec,
    IntraNode, LeadMixture, NoticeSpec, ProtocolCaps, ProviderModel, ProviderSpec, RefundSpec,
    SingleFlowLimits, TransferPricing,
};
pub use traits::{
    reference_stats, Availability, BillingRules, Ctx, EnvironmentProcess, EventStream, NoticeModel,
    OpenLoopSource, Pricing, RecoveryPolicy, ReferenceStats, ClusterComposition, ReferenceStatsFn, SessionSource,
    VictimModel,
};
pub use types::*;
// Old names of renamed types, and the types only the legacy traits use, until the driver and
// the policies move to the replica-keyed contract (docs/design/convergence.md §2). The legacy
// `Ctx`, `RecoveryPolicy` and `ReplicaView` are NOT re-exported here: import them from
// `spotlab_core::legacy`.
pub use legacy::{
    PpActionError, PpActionId, PpActionOutcome, PpFailure, PpFailureCause, PpPhysicalLoss,
    PpPhysicalLossKind, PpPlan, PpReplicaView, PpRetirement, PpRoleTxnId, PpStageInfo,
    PpStandbyAssignment,
};
pub use workload::{BlockPath, Release, SessionTrie};
