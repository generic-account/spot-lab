//! Billing rules `aws_linux_v1` (arch §6.2, §12.4; schemas §7 category mapping).
//!
//! Rules, for an instance with billing start `running_at`, optional end `(t_end, initiator)` and
//! costed window `[w0, w1)`:
//!
//! 1. **Billed time** is `[running_at, t_end) ∩ [w0, w1)`, split at lifecycle transitions, the notice and
//!    billed price changes. Each piece is charged `price_per_s(pool, piece start) × length` into
//!    a category: any time at or after the notice → `noticed` (precedence); otherwise
//!    `Booting | LoadingWeights | Initializing` → `startup`, `Standby` → `standby` (including the
//!    promotion latency, during which the timeline stays `Standby`), `Serving` → `serving`
//!    (a policy drain without a notice stays `Serving`), `WorkersKilled` → `idle`. `Pending`,
//!    `Stopped` (T2) and `Ended` are unbilled; before its first transition an instance is `Pending`.
//! 2. **Minimum and granularity.** When the instance ends inside the window
//!    (`t_end ∈ [w0, w1)`), its lifetime `t_end − running_at` is rounded up to `granularity_s` and
//!    raised to `minimum_s`; the difference (the top-up) is added to `startup`, priced at
//!    `running_at` (simulation origin for a synthetic pre-origin warm start). An instance alive
//!    at `w1` (censored) gets no top-up: it is billed only for its
//!    in-window time.
//! 3. **Refund** (`provider_kill_within`). If the cause is eligible, the age at kill
//!    (`refund_age_at_kill` if set, else `t_end − running_at`) is `< horizon_s`, and
//!    `t_end < w1 + horizon_s`, every in-window charge is refunded (`refunded = gross`). This
//!    applies also when the kill lies after `w1` (refund resolution of a censored instance).
//!    With `refund_age_at_kill = a` set (event-conditioned victim of a warm-start instance whose
//!    real `running_at` predates the drawn age), only the charges in `[t_end − a, t_end) ∩ window`
//!    are refunded: the instance is treated as launched at `t_end − a`, so time before that
//!    belongs to an earlier, non-refundable instance (review finding 1).
//!    Eligibility is evaluated at the kill time, never at the notice. The default eligible cause
//!    is capacity reclaim. With `refund = { kind = "none" }` nothing is refunded.
//!
//! `total = serving + idle + standby + startup + noticed − refunded`.

use std::cmp::Ordering;

use super::{BillingSpec, RefundSpec};
use crate::error::CoreError;
use crate::traits::{BillingRules, Pricing};
use crate::types::{
    cmp_time, max_time, min_time, Bill, Initiator, KillCause, LifecycleState, PhysicalInstance,
    Time,
};

/// AWS Linux on-demand/spot billing (per-second, 60 s minimum, first-hour interruption refund).
#[derive(Clone, Debug, PartialEq)]
pub struct AwsLinuxV1 {
    granularity_s: f64,
    minimum_s: f64,
    refund: RefundSpec,
}

/// Billing categories of §7.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Category {
    Serving,
    Idle,
    Standby,
    Startup,
    Noticed,
}

fn category(state: LifecycleState) -> Option<Category> {
    match state {
        LifecycleState::Booting | LifecycleState::LoadingWeights | LifecycleState::Initializing => {
            Some(Category::Startup)
        }
        LifecycleState::Standby => Some(Category::Standby),
        LifecycleState::Serving => Some(Category::Serving),
        LifecycleState::WorkersKilled => Some(Category::Idle),
        LifecycleState::Pending | LifecycleState::Stopped | LifecycleState::Ended => None,
    }
}

fn slot(b: &mut Bill, c: Category) -> &mut f64 {
    match c {
        Category::Serving => &mut b.serving,
        Category::Idle => &mut b.idle,
        Category::Standby => &mut b.standby,
        Category::Startup => &mut b.startup,
        Category::Noticed => &mut b.noticed,
    }
}

/// Tolerance for rounding lifetimes up to the billing granularity (absorbs float noise such as
/// 2400.000000000001 s).
const ROUND_EPS: f64 = 1e-9;

impl AwsLinuxV1 {
    pub const ID: &'static str = "aws_linux_v1";

    pub fn new(granularity_s: f64, minimum_s: f64, refund: RefundSpec) -> Result<Self, CoreError> {
        if !(granularity_s.is_finite() && granularity_s > 0.0) {
            return Err(CoreError::invalid("billing.granularity_s", "must be > 0"));
        }
        if !(minimum_s.is_finite() && minimum_s >= 0.0) {
            return Err(CoreError::invalid("billing.minimum_s", "must be >= 0"));
        }
        if let RefundSpec::ProviderKillWithin { horizon_s, .. } = refund {
            if !(horizon_s.is_finite() && horizon_s >= 0.0) {
                return Err(CoreError::invalid(
                    "billing.refund.horizon_s",
                    "must be >= 0",
                ));
            }
        }
        Ok(AwsLinuxV1 {
            granularity_s,
            minimum_s,
            refund,
        })
    }

    pub fn from_spec(spec: &BillingSpec) -> Result<Self, CoreError> {
        if spec.rules != Self::ID {
            return Err(CoreError::UnknownImpl {
                component: "billing.rules",
                name: spec.rules.clone(),
            });
        }
        Self::new(spec.granularity_s, spec.minimum_s, spec.refund.clone())
    }

    /// Lifetime after rounding up to the granularity and applying the minimum.
    fn billed_lifetime(&self, lifetime: f64) -> f64 {
        let g = self.granularity_s;
        let rounded = ((lifetime / g) - ROUND_EPS).ceil().max(0.0) * g;
        rounded.max(self.minimum_s).max(lifetime)
    }

    fn refund_eligible(&self, inst: &PhysicalInstance, w1: Time) -> bool {
        let RefundSpec::ProviderKillWithin { horizon_s, causes } = &self.refund else {
            return false;
        };
        let tl = &inst.timeline;
        let Some((t_end, initiator)) = tl.end else {
            return false;
        };
        let cause = tl.kill_cause.unwrap_or(match initiator {
            Initiator::Provider => KillCause::Capacity,
            Initiator::User => KillCause::User,
        });
        // R5a: when price kills are added, AWS must explicitly set causes = ["capacity", "price"].
        if !causes
            .as_ref()
            .map_or(cause == KillCause::Capacity, |set| set.contains(&cause))
        {
            return false;
        }
        let Some(age) = tl.age_at_end() else {
            return false;
        };
        cmp_time(age, *horizon_s) == Ordering::Less
            && cmp_time(t_end, w1 + horizon_s) == Ordering::Less
    }
}

impl AwsLinuxV1 {
    /// Rule 1: billed time `[max(running_at, w0), min(t_end, w1))`, split at transitions, the
    /// notice and `refund_from`, charged per category. Returns the charges (no top-up, no
    /// refund, not finalized) and the part of them at or after `refund_from`.
    fn usage(
        inst: &PhysicalInstance,
        window: (Time, Time),
        price: &dyn Pricing,
        refund_from: Option<Time>,
    ) -> (Bill, f64) {
        let (w0, w1) = window;
        let tl = &inst.timeline;
        let mut bill = Bill::default();
        let mut refundable = 0.0;
        let Some(run) = tl.running_at else {
            return (bill, refundable);
        };
        let t_end = tl.end.map(|(t, _)| t);
        let lo = max_time(run, w0);
        let hi = min_time(t_end.unwrap_or(f64::INFINITY), w1);
        let notice_t = tl.noticed.map(|(t, _)| t);
        let rate = |t: Time| price.price_per_s(&inst.slot.pool, t);
        if cmp_time(lo, hi) == Ordering::Less {
            let inside =
                |t: Time| cmp_time(lo, t) == Ordering::Less && cmp_time(t, hi) == Ordering::Less;
            // Cut points, allocation-free for the usual short timelines (`gross` is called per
            // instance and output interval). `cmp_time` is a total order whose `Equal` means
            // bit-identical, so an unstable sort plus dedup gives exactly the sorted set.
            let mut stack = [0.0 as Time; 32];
            let mut heap: Vec<Time> = Vec::new();
            let cap = tl.transitions.len() + 4;
            let buf: &mut [Time] = if cap <= stack.len() {
                &mut stack[..]
            } else {
                heap.resize(cap, 0.0);
                &mut heap[..]
            };
            let mut n = 0;
            for t in std::iter::once(lo)
                .chain(
                    tl.transitions
                        .iter()
                        .map(|&(t, _)| t)
                        .filter(|&t| inside(t)),
                )
                .chain(notice_t.filter(|&t| inside(t)))
                .chain(refund_from.filter(|&t| inside(t)))
                .chain(std::iter::once(hi))
            {
                buf[n] = t;
                n += 1;
            }
            buf[..n].sort_unstable_by(|a, b| cmp_time(*a, *b));
            let mut m = 0;
            for k in 0..n {
                if m == 0 || cmp_time(buf[k], buf[m - 1]) != Ordering::Equal {
                    buf[m] = buf[k];
                    m += 1;
                }
            }
            for w in buf[..m].windows(2) {
                let (a, b) = (w[0], w[1]);
                let Some(base) = category(tl.state_at(a)) else {
                    continue;
                };
                let noticed = notice_t.is_some_and(|n| cmp_time(n, a) != Ordering::Greater);
                let c = if noticed { Category::Noticed } else { base };
                let eligible = refund_from.is_none_or(|r| cmp_time(r, a) != Ordering::Greater);
                let mut start = a;
                loop {
                    let end = price
                        .next_change_after(&inst.slot.pool, start)
                        .filter(|&t| t < b)
                        .unwrap_or(b);
                    assert!(
                        cmp_time(end, start) == Ordering::Greater,
                        "pricing change must advance time"
                    );
                    let amount = rate(start) * (end - start);
                    *slot(&mut bill, c) += amount;
                    if eligible {
                        refundable += amount;
                    }
                    if end == b {
                        break;
                    }
                    start = end;
                }
            }
        }
        (bill, refundable)
    }
}

impl BillingRules for AwsLinuxV1 {
    fn gross(&self, inst: &PhysicalInstance, window: (Time, Time), price: &dyn Pricing) -> Bill {
        let (mut bill, _) = Self::usage(inst, window, price, None);
        bill.finalize();
        bill
    }

    fn bill(&self, inst: &PhysicalInstance, window: (Time, Time), price: &dyn Pricing) -> Bill {
        let (w0, w1) = window;
        let tl = &inst.timeline;
        let Some(run) = tl.running_at else {
            return Bill::default(); // never reached `running`: unbilled
        };
        let t_end = tl.end.map(|(t, _)| t);
        let rate = |t: Time| price.price_per_s(&inst.slot.pool, t);
        // Start of the refundable span: `t_end − refund_age_at_kill` when the age is overridden.
        let refund_from = match (tl.refund_age_at_kill, t_end) {
            (Some(a), Some(te)) => Some(te - a),
            _ => None,
        };

        // 1. in-window time, split at transitions and the notice.
        let (mut bill, mut refundable) = Self::usage(inst, window, price, refund_from);

        // 2. minimum / granularity top-up, charged only when the end lies in the window.
        if let Some(te) = t_end {
            let in_window =
                cmp_time(w0, te) != Ordering::Greater && cmp_time(te, w1) == Ordering::Less;
            if in_window && cmp_time(te, run) != Ordering::Less {
                let lifetime = te - run;
                let top_up = self.billed_lifetime(lifetime) - lifetime;
                if top_up > 0.0 {
                    // A synthetic pre-origin timestamp represents age only.
                    let charge = rate(run.max(0.0)) * top_up;
                    bill.startup += charge;
                    if refund_from.is_none_or(|r| cmp_time(r, run) != Ordering::Greater) {
                        refundable += charge;
                    }
                }
            }
        }

        // 3. refund.
        if self.refund_eligible(inst, w1) {
            bill.refunded = refundable;
        }
        bill.finalize();
        bill
    }

    fn refund_horizon_s(&self) -> f64 {
        self.refund.horizon_s()
    }
}
