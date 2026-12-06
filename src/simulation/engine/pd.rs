//! SPOTLAB: PP package 4 (docs/design/pp.md §6.3) & convergence WP3.
//! Disaggregated prefill/decode transport and connector semantics.
//!
//! * **Connector.** Explicitly configured via [`HandoffConnector`] (default
//!   [`HandoffConnector::Nixl`] at every `P`; [`HandoffConnector::FirstTokenWithKv`]
//!   is the SGLang/Dynamo opt-in), not derived from `pp > 1`.
//! * **Prefill side (NIXL).** The proxy's prefill call runs with a one-token limit:
//!   the token it samples is internal (no client output, no commit, no
//!   router first-token report), and the request never finishes there, even
//!   with `max_tokens = 1` ([`Request::pd_base`]). When its prefill is
//!   complete with no entry in flight, it leaves the pipeline at the batch's
//!   retirement and its hand-off starts; its blocks stay held on the prefill
//!   replica until the transfer's last leg lands (`defer_block_free`).
//! * **Transport.** Every P/D hand-off goes through
//!   [`crate::kv_cache::MemoryGraph::submit_kv_transfer`]: 1-leg fast path for
//!   single-member endpoints, or one leg per intersecting layer range for PP
//!   stages, after the decoder's resident prefix is skipped. A zero-byte
//!   transfer lands at once.
//! * **Decoder side (NIXL).** At the last leg the KV is ready (`handoff_done_time`)
//!   and the request joins the decoder's queue with its output back at the
//!   client's count `k` and its computed frontier at `L − 1` (`L` = prompt
//!   plus `k`): its first decoder work recomputes that one row against the
//!   transferred prefix and samples. Only decoder results commit client
//!   output, so TTFT includes the transfer, decoder queueing and compute.

use super::*;
pub use crate::kv_cache::HandoffConnector;
use crate::kv_cache::{KvLeg, KvTransferKind, KvTransferSpec};
use crate::scheduler::PpRetired;

/// SPOTLAB: PP package 4 & convergence WP3. Per-engine P/D transport state.
#[derive(Debug, Default)]
pub(crate) struct PdState {
    /// Decoder layers per member (stage order) of each configured PP pool's
    /// workers, one layout per width: the configured one first, then any
    /// shrink variant's ([`Engine::set_pool_kv_layers`]).
    kv_layers: HashMap<PoolId, Vec<Vec<u32>>>,
    /// Explicit prefill → decode hand-off connector (default [`HandoffConnector::Nixl`]
    /// at every `P`; [`HandoffConnector::FirstTokenWithKv`] is opt-in).
    connector: HandoffConnector,
}

impl Engine {
    /// SPOTLAB: PP package 4. Declare that a worker of PP `pool` running
    /// `layers.len()` stages owns `layers[s]` decoder layers on its member
    /// `s` (stage order, vLLM `get_pp_indices`): KV transfers to and from it
    /// are split by layer ownership, one leg per member pair. Call it first
    /// with the configured width, then (review r3, PP recovery) once per
    /// prevalidated narrower variant of more than one stage; a width-1
    /// variant owns every layer on its one member. Each layout covers the
    /// same layers.
    pub fn set_pool_kv_layers(&mut self, pool: PoolId, layers: Vec<u32>) -> Result<(), String> {
        let spec = &self
            .topology
            .pools
            .get(pool)
            .ok_or_else(|| format!("no pool {pool}"))?
            .spec;
        let width = layers.len() as u32;
        let known = self.pd.kv_layers.get(&pool);
        let width_ok = match known {
            None => spec.pp == Some(width),
            Some(_) => spec.pp_variants.iter().any(|v| v.stages == width),
        };
        if !width_ok || layers.len() < 2 || layers.contains(&0) {
            return Err(format!(
                "pool {pool}: KV layer ownership {layers:?} needs one positive count per stage of a \
                 configured PP pool with more than one stage, the configured width first and then \
                 its variants' (configured {:?})",
                spec.pp
            ));
        }
        if let Some(set) = known {
            let total = set[0].iter().sum::<u32>();
            if layers.iter().sum::<u32>() != total || set.iter().any(|l| l.len() == layers.len()) {
                return Err(format!(
                    "pool {pool}: variant KV layers {layers:?} must cover the same {total} layers once per width"
                ));
            }
        }
        self.pd.kv_layers.entry(pool).or_default().push(layers);
        Ok(())
    }

    /// SPOTLAB: PP package 4 (review r3). The registered layer layouts of
    /// `pool`, configured width first.
    pub fn pool_kv_layers(&self, pool: PoolId) -> Option<&[Vec<u32>]> {
        self.pd.kv_layers.get(&pool).map(Vec::as_slice)
    }

    /// Configure the prefill → decode hand-off connector explicitly (from
    /// `[engine] handoff_connector`, not derived from `pp > 1`).
    pub fn set_handoff_connector(&mut self, connector: HandoffConnector) {
        self.pd.connector = connector;
    }

    /// The configured prefill → decode hand-off connector:
    /// [`HandoffConnector::Nixl`] by default at every `P`, or
    /// [`HandoffConnector::FirstTokenWithKv`] when opted in.
    pub fn handoff_connector(&self) -> HandoffConnector {
        self.pd.connector
    }

    /// Layer ownership of a transfer from graph worker `from` of pool
    /// `from.0` to graph worker `to` of pool `to.0`: `None` when neither is
    /// a layered PP pool (the 1-leg case), else per-member layers. Review r3:
    /// each side's layout is its worker's actual width (members in the graph),
    /// so a worker restarted smaller on survivors uses its variant's layers;
    /// a one-member side owns them all.
    pub(super) fn kv_transfer_layers(
        &self,
        (fp, from): (PoolId, usize),
        (tp, to): (PoolId, usize),
    ) -> Option<(Vec<u32>, Vec<u32>)> {
        let (a, b) = (self.pd.kv_layers.get(&fp), self.pd.kv_layers.get(&tp));
        let total = a.or(b)?[0].iter().sum::<u32>();
        let g = self.topology.memory.lock().unwrap();
        let pick = |set: Option<&Vec<Vec<u32>>>, w: usize| -> Vec<u32> {
            let n = g.kv_member_count(w);
            set.and_then(|s| s.iter().find(|l| l.len() == n).cloned())
                .unwrap_or_else(|| if n <= 1 { vec![total] } else { a.or(b).unwrap()[0].clone() })
        };
        Some((pick(a, from), pick(b, to)))
    }

    /// Start hand-off `id` of `bytes` from `(sp, from)` to `(decode, to)` on
    /// the unified KV transport (`submit_kv_transfer`). Returns whether the
    /// transfer crosses the node NICs (`via_nics`).
    pub(super) fn pd_submit_handoff(
        &mut self,
        id: &str,
        (sp, from): (PoolId, usize),
        (decode, to): (PoolId, usize),
        bytes: u64,
        now: f64,
    ) -> Result<bool, String> {
        let layers = self.kv_transfer_layers((sp, from), (decode, to));
        let (fl, tl): (&[u32], &[u32]) = match &layers {
            Some((fl, tl)) => (fl.as_slice(), tl.as_slice()),
            None => (&[1], &[1]),
        };
        let spec = KvTransferSpec {
            from,
            from_layers: fl,
            to,
            to_layers: tl,
            bytes,
            kind: KvTransferKind::Handoff,
        };
        let mut g = self.topology.memory.lock().unwrap();
        g.submit_kv_transfer(id, &spec, now)?;
        let multi = fl.len() > 1 || tl.len() > 1;
        Ok(multi || g.handoff_via_nics(from, to))
    }

    /// SPOTLAB: PP package 4 & convergence WP3. Seconds a new hand-off of
    /// `bytes` from prefill worker `from` to decode worker `to` would take
    /// now, on the unified KV transport (`estimate_kv_transfer`), under the
    /// flows in flight.
    pub fn handoff_estimate_s(&self, from: WorkerId, to: WorkerId, bytes: u64) -> Result<f64, String> {
        let layers = match (self.topology.slot_of.get(&from), self.topology.slot_of.get(&to)) {
            (Some(&(fp, _)), Some(&(tp, _))) => {
                self.kv_transfer_layers((fp, from.0 as usize), (tp, to.0 as usize))
            }
            _ => None,
        };
        let (fl, tl): (&[u32], &[u32]) = match &layers {
            Some((fl, tl)) => (fl.as_slice(), tl.as_slice()),
            None => (&[1], &[1]),
        };
        let g = self.topology.memory.lock().unwrap();
        g.estimate_kv_transfer(&KvTransferSpec {
            from: from.0 as usize,
            from_layers: fl,
            to: to.0 as usize,
            to_layers: tl,
            bytes,
            kind: KvTransferKind::Handoff,
        })
    }

    /// A request entering `pool`: on a NIXL prefill pool it carries its
    /// client output count for the one-token prefill call.
    pub(super) fn pd_prefill_entry(&self, pool: PoolId, req: &mut Request) {
        if self.handoff_connector() == HandoffConnector::Nixl
            && matches!(self.topology.roles, Roles::Disagg { prefill, .. } if prefill == pool)
            && req.pd_base.is_none()
        {
            req.pd_base = Some(req.num_output_tokens);
        }
    }

    /// A retired batch of a prefill pool does not commit client tokens for
    /// requests that will hand off: under NIXL the prefill token is internal
    /// (`completed` is empty); under `FirstTokenWithKv`, 1-token requests that
    /// finish on prefill keep their commit and first-token report, while
    /// handing-off requests commit on delivery.
    pub(super) fn pd_strip_prefill_outputs(role: PoolRole, retired: &mut PpRetired) {
        if matches!(role, PoolRole::DisaggPrefill) {
            if retired.completed.is_empty() {
                retired.tokens.clear();
                retired.prefilled.clear();
            } else {
                retired.tokens.retain(|(id, _)| {
                    retired.completed.iter().any(|r| &r.request_id == id)
                });
                retired.prefilled.retain(|id| {
                    retired.completed.iter().any(|r| &r.request_id == id)
                });
            }
        }
    }

    /// After a retirement on PP prefill replica `(pool, slot)`: every
    /// request whose prefill is complete leaves the pipeline, holding its
    /// blocks, and its hand-off starts now.
    pub(super) fn pd_hand_off_pp(&mut self, pool: PoolId, slot: usize) {
        if !matches!(self.topology.role_for_pool(pool), PoolRole::DisaggPrefill) {
            return;
        }
        let now = self.current_time;
        let carry_resume = self.handoff_connector() == HandoffConnector::FirstTokenWithKv;
        let w = self.topology.pools[pool].worker_mut(slot);
        let gid = w.global_id;
        let handed = w.scheduler.take_pp_prefill_complete();
        for req in handed {
            let id = req.request_id.clone();
            if carry_resume && req.handoff_done_time.is_some() {
                *self.handoff_carry.entry(id.clone()).or_default() += 1;
            }
            self.handoff_source.insert(id.clone(), gid);
            self.queued_handoffs.insert(id.clone(), req);
            self.push(now, EventKind::HandoffStart(id));
        }
    }

    /// NIXL delivery at the last leg: no client token; the decoder's first
    /// work recomputes the last input position (`L − 1`) and samples.
    pub(super) fn pd_land_nixl(req: &mut Request, now: f64) {
        let base = req.pd_base.take().unwrap_or(req.num_output_tokens);
        req.num_output_tokens = base;
        if base == 0 {
            req.first_token_time = None;
        }
        let known = req.num_prompt_tokens + base;
        req.num_computed_tokens = req.num_computed_tokens.min(known.saturating_sub(1));
        req.last_pass = None;
        req.handoff_done_time = Some(now);
    }

    /// A request failing while on a NIXL prefill pool hands back only the
    /// client's output: the prefill-side token never reached it.
    pub(super) fn pd_forget_internal(req: &mut Request) {
        if let Some(base) = req.pd_base.take() {
            req.num_output_tokens = base;
            if base == 0 {
                req.first_token_time = None;
            }
        }
    }

    /// The legs of ended hand-off or migration transfer `id`, drained.
    pub(super) fn pd_take_legs(&mut self, id: &str) -> Vec<KvLeg> {
        self.topology.memory.lock().unwrap().take_kv_legs(id).unwrap_or_default()
    }
}
