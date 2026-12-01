//! Notice model `lead_mixture`: lead 0 with probability `p_zero`, else `lead_s`.

use crate::error::CoreError;
use crate::keyhash::{keyed_uniform, KeyPart};
use crate::traits::NoticeModel;
use crate::types::{DeadlineAction, InstanceSlot, Notice, PoolEvent};

/// Two-point lead mixture keyed per (pool, key_ns, slot, event_id), so every candidate sees the
/// same lead for the same slot and event (schemas §0.5 "Notice zero-lead draw").
///
/// The zero-lead choice uses `keyed_uniform(rep_seed, ["notice_zero", pool, key_ns, U(slot),
/// U(event_id)])`. The `"notice"` family is reserved for a continuous lead distribution and is not
/// drawn by this two-point model.
#[derive(Clone, Debug, PartialEq)]
pub struct LeadMixture {
    lead_s: f64,
    p_zero: f64,
}

impl LeadMixture {
    pub const ID: &'static str = "lead_mixture";

    /// `lead_s` ≥ 0, `p_zero` ∈ [0, 1]; CORE accepts only `DeadlineAction::Terminate`.
    pub fn new(lead_s: f64, p_zero: f64, action: DeadlineAction) -> Result<Self, CoreError> {
        if !(lead_s.is_finite() && lead_s >= 0.0) {
            return Err(CoreError::invalid(
                "notice.lead_s",
                format!("{lead_s} must be finite and >= 0"),
            ));
        }
        if !(p_zero.is_finite() && (0.0..=1.0).contains(&p_zero)) {
            return Err(CoreError::invalid(
                "notice.p_zero",
                format!("{p_zero} not in [0, 1]"),
            ));
        }
        if action != DeadlineAction::Terminate {
            return Err(CoreError::invalid(
                "notice.action",
                "only \"terminate\" is supported in CORE (\"stop\" is T2)",
            ));
        }
        Ok(LeadMixture { lead_s, p_zero })
    }

    pub fn lead_s(&self) -> f64 {
        self.lead_s
    }

    pub fn p_zero(&self) -> f64 {
        self.p_zero
    }
}

impl NoticeModel for LeadMixture {
    fn notice(&self, ev: &PoolEvent, slot: &InstanceSlot, seed: u64) -> Notice {
        let pool = slot.pool.to_string();
        let key_ns = slot.key_ns.to_string();
        let u = keyed_uniform(
            seed,
            &[
                KeyPart::S("notice_zero"),
                KeyPart::S(&pool),
                KeyPart::S(&key_ns),
                KeyPart::U(u64::from(slot.slot)),
                KeyPart::U(ev.id.0),
            ],
        );
        let lead_s = if u < self.p_zero { 0.0 } else { self.lead_s };
        Notice {
            lead_s,
            action: DeadlineAction::Terminate,
            early_signal_s: None,
        }
    }
}
