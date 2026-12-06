//! SPOTLAB: PP package 4 (docs/design/pp.md §6.3). Disaggregated
//! prefill/decode with a pipelined prefill pool, over vLLM 0.32's NIXL
//! connector semantics.
//!
//! * **Connector.** A topology whose prefill pool runs more than one stage
//!   uses [`HandoffConnector::Nixl`]; every other pair keeps IL's legacy
//!   first-token-with-KV hand-off ([`HandoffConnector::FirstTokenWithKv`]).
//! * **Prefill side.** The proxy's prefill call runs with a one-token limit:
//!   the token it samples is internal (no client output, no commit, no
//!   router first-token report), and the request never finishes there, even
//!   with `max_tokens = 1` ([`Request::pd_base`]). When its prefill is
//!   complete with no entry in flight, it leaves the pipeline at the batch's
//!   retirement and its hand-off starts; its blocks stay held on the prefill
//!   replica until the transfer's last leg lands (`defer_block_free`).
//! * **Transport.** Each prefill stage's members send their own layers' KV
//!   to the decoder: one leg per stage, sharing the decoder NIC's ingress,
//!   bytes split by layer ownership after the decoder's resident prefix is
//!   skipped ([`crate::kv_cache::MemoryGraph::submit_kv_transfer`]). A
//!   zero-byte transfer lands at once.
//! * **Decoder side.** At the last leg the KV is ready (`handoff_done_time`)
//!   and the request joins the decoder's queue with its output back at the
//!   client's count `k` and its computed frontier at `L − 1` (`L` = prompt
//!   plus `k`): its first decoder work recomputes that one row against the
//!   transferred prefix and samples. Only decoder results commit client
//!   output, so TTFT includes the transfer, decoder queueing and compute.

use super::*;
use crate::kv_cache::{KvLeg, KvTransferKind, KvTransferSpec};
use crate::scheduler::PpRetired;

/// SPOTLAB: PP package 4. The prefill → decode KV connector's semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HandoffConnector {
    /// IL's legacy hand-off: the prefill pass's first token travels with
    /// the KV and reaches the client on delivery (Dynamo / SGLang P/D).
    #[default]
    FirstTokenWithKv,
    /// vLLM 0.32 NIXL: the prefill-side token is internal; the decoder
    /// recomputes the last input position and samples the first token.
    Nixl,
}

impl HandoffConnector {
    pub fn name(self) -> &'static str {
        match self {
            Self::FirstTokenWithKv => "first_token_with_kv",
            Self::Nixl => "nixl",
        }
    }
}

/// SPOTLAB: PP package 4. Per-engine P/D transport state.
#[derive(Debug, Default)]
pub(crate) struct PdState {
    /// Decoder layers per member (stage order) of each configured PP pool's
    /// workers, one layout per width: the configured one first, then any
    /// shrink variant's ([`Engine::set_pool_kv_layers`]).
    kv_layers: HashMap<PoolId, Vec<Vec<u32>>>,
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

    /// SPOTLAB: PP package 4. The connector the prefill → decode hand-offs
    /// use: NIXL when the prefill pool runs more than one stage.
    pub fn handoff_connector(&self) -> HandoffConnector {
        match self.topology.roles {
            Roles::Disagg { prefill, .. }
                if self.topology.pools[prefill].spec.pp.is_some_and(|p| p > 1) =>
            {
                HandoffConnector::Nixl
            }
            _ => HandoffConnector::FirstTokenWithKv,
        }
    }

    /// Layer ownership of a transfer from graph worker `from` of pool
    /// `from.0` to graph worker `to` of pool `to.0`: `None` when neither is
    /// a layered PP pool (the legacy single-flow route), else per-member
    /// layers. Review r3: each side's layout is its worker's actual width
    /// (members in the graph), so a worker restarted smaller on survivors
    /// uses its variant's layers; a one-member side owns them all.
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
    /// the layer-sliced transport. Returns whether it is layered (else the
    /// caller uses the legacy single flow).
    pub(super) fn pd_submit_handoff(
        &mut self,
        id: &str,
        (sp, from): (PoolId, usize),
        (decode, to): (PoolId, usize),
        bytes: u64,
        now: f64,
    ) -> Result<bool, String> {
        let Some((from_layers, to_layers)) = self.kv_transfer_layers((sp, from), (decode, to)) else {
            return Ok(false);
        };
        let spec = KvTransferSpec {
            from,
            from_layers: &from_layers,
            to,
            to_layers: &to_layers,
            bytes,
            kind: KvTransferKind::Handoff,
        };
        self.topology.memory.lock().unwrap().submit_kv_transfer(id, &spec, now)?;
        Ok(true)
    }

    /// SPOTLAB: PP package 4. Seconds a new hand-off of `bytes` from prefill
    /// worker `from` to decode worker `to` would take now, on the transport
    /// [`Engine::start_handoff`] would use (layer-sliced legs sharing the
    /// decoder's ingress for a PP prefill), under the flows in flight.
    pub fn handoff_estimate_s(&self, from: WorkerId, to: WorkerId, bytes: u64) -> Result<f64, String> {
        // Workers without a live slot keep the legacy single-flow estimate.
        let layers = match (self.topology.slot_of.get(&from), self.topology.slot_of.get(&to)) {
            (Some(&(fp, _)), Some(&(tp, _))) => {
                self.kv_transfer_layers((fp, from.0 as usize), (tp, to.0 as usize))
            }
            _ => None,
        };
        let g = self.topology.memory.lock().unwrap();
        match layers {
            Some((fl, tl)) => g.estimate_kv_transfer(&KvTransferSpec {
                from: from.0 as usize,
                from_layers: &fl,
                to: to.0 as usize,
                to_layers: &tl,
                bytes,
                kind: KvTransferKind::Handoff,
            }),
            None => g.estimate_handoff(from.0 as usize, to.0 as usize, bytes),
        }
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

    /// A retired batch of a NIXL prefill pool commits nothing to the client:
    /// its sampled tokens are internal and its first tokens are reported as
    /// the hand-offs start.
    pub(super) fn pd_strip_prefill_outputs(role: PoolRole, retired: &mut PpRetired) {
        if matches!(role, PoolRole::DisaggPrefill) {
            retired.tokens.clear();
            retired.prefilled.clear();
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
        let w = self.topology.pools[pool].worker_mut(slot);
        let gid = w.global_id;
        let handed = w.scheduler.take_pp_prefill_complete();
        for req in handed {
            let id = req.request_id.clone();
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
