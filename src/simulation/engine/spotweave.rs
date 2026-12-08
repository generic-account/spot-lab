//! Read-only route forecasts for SpotWeave. Admission, the Prefill pipeline,
//! KV hand-offs, and failure processing use the ordinary engine lifecycle.

use super::{Engine, PoolId, Worker};
use crate::request::Request;
use crate::router::{PrefixSignal, WorkerEstimate, WorkerId, WorkerSignal};

struct DecodeEstimate {
    worker: WorkerId,
    resident: u32,
    estimate: WorkerEstimate,
}

impl Engine {
    /// Route an arrival (`source = None`) or a hand-off from an actual
    /// Prefill worker. Build forecasts only for policies that request them.
    pub(super) fn route_worker(
        &mut self,
        pool: PoolId,
        req: &Request,
        source: Option<(PoolId, usize)>,
    ) -> Result<Option<usize>, String> {
        let workers = &self.topology.pools[pool];
        if workers.routable.is_empty() {
            return Ok(None);
        }
        let mut signals = workers.routing_signals(req, workers.router.prefix_signal());
        if source.is_some() {
            self.add_incoming_kv(pool, &mut signals);
        }
        let mut estimates = workers.router.wants_timing_estimates().then(|| match source {
            Some((sp, slot)) => {
                let source = self.topology.pools[sp].worker(slot);
                self.decode_estimates(pool, req, req.num_computed_tokens, &signals)
                    .iter()
                    .map(|dst| self.handoff_route_estimate(source, req.num_computed_tokens, dst))
                    .collect()
            }
            None => self.prefill_estimates(pool, req, &signals),
        });
        if source.is_some() && estimates.is_none() {
            // The prefix a hand-off can skip is capped as the connector caps
            // it (`start_handoff`): under NIXL the boundary block travels.
            let workers = &self.topology.pools[pool];
            for (signal, &slot) in signals.iter_mut().zip(&workers.routable) {
                if let Some(cached) = signal.cached_prefix_tokens {
                    let bs = workers.worker(slot).scheduler.kv_cache_manager().block_size();
                    signal.cached_prefix_tokens =
                        Some(self.pd_handoff_resident(req, req.num_prompt_tokens, cached, bs));
                }
            }
        }
        if source.is_some() && self.pd.direct_decode_started {
            let regular: Vec<_> = workers.routable.iter().enumerate().filter_map(|(index, &slot)| {
                (!workers.worker(slot).has_decode_fallback_work()).then_some(index)
            }).collect();
            if !regular.is_empty() && regular.len() < signals.len() {
                signals = regular.iter().map(|&index| signals[index].clone()).collect();
                estimates = estimates.map(|all| regular.iter().map(|&index| all[index]).collect());
            }
        }
        self.topology.pools[pool].pick(req, &signals, estimates.as_deref(), self.current_time)
    }

    /// Fill each decode signal's `incoming_kv_tokens`: the blocks that
    /// hand-offs in flight to it, and requests delivered to it and waiting
    /// for admission, still have to allocate there — what a router tracking
    /// the requests it routed would count as that worker's load.
    fn add_incoming_kv(&self, pool: PoolId, signals: &mut [WorkerSignal]) {
        let workers = &self.topology.pools[pool];
        let capacity = |slot: usize, blocks: u64| {
            blocks * u64::from(workers.worker(slot).scheduler.kv_cache_manager().block_size())
        };
        for (signal, &slot) in signals.iter_mut().zip(&workers.routable) {
            let waiting = workers.worker(slot).scheduler.waiting_kv_blocks();
            signal.incoming_kv_tokens = capacity(slot, waiting);
        }
        for (parked, slot) in self.parked.values() {
            if let Some(i) = workers.routable.iter().position(|&s| s == *slot) {
                let sched = &workers.worker(*slot).scheduler;
                let blocks = sched
                    .kv_cache_manager()
                    .blocks_for_context(parked.num_computed_tokens)
                    .saturating_sub(sched.handoff_pin_blocks(&parked.request_id));
                signals[i].incoming_kv_tokens += capacity(*slot, blocks as u64);
            }
        }
    }

    fn prefill_estimates(
        &self,
        pool: PoolId,
        req: &Request,
        signals: &[WorkerSignal],
    ) -> Vec<WorkerEstimate> {
        let mut probe = req.clone();
        self.pd_prefill_entry(pool, &mut probe);
        let context = probe.prefill_len();

        // When both routers use SpotWeave, include a downstream estimate
        // using current link load. Re-evaluate from the actual Prefill
        // worker when its hand-off starts.
        let downstream = self.topology.decode_pool().and_then(|decode| {
            let workers = &self.topology.pools[decode];
            workers.router.wants_timing_estimates().then(|| {
                let signals = workers.routing_signals(&probe, PrefixSignal::Resident);
                self.decode_estimates(decode, &probe, context, &signals)
            })
        });
        let workers = &self.topology.pools[pool];
        workers
            .routable
            .iter()
            .zip(signals)
            .map(|(&slot, signal)| {
                let worker = workers.worker(slot);
                let sched = &worker.scheduler;
                let mgr = sched.kv_cache_manager();
                let feasible =
                    !sched.refuses_prompt(req) && mgr.blocks_for_context(context) <= mgr.total_blocks();
                if !feasible {
                    return WorkerEstimate {
                        seconds: f64::INFINITY,
                        fits: false,
                    };
                }

                // A still-routable rank that stopped serving during the
                // detection delay offers the same empty cache as its signal.
                let (cached, fetch_s) = if worker.dead.is_none() {
                    sched.prefill_routing_prefix(&probe)
                } else {
                    (0, 0.0)
                };
                let ranks = workers.groups[workers.group_of[slot]].len();
                let work_s = self.prefill_work_s(worker, ranks, &probe, cached);
                let backlog_s = self.prefill_backlog_s(worker, ranks, signal.queued_prefill_tokens);
                let handoff_s = downstream.as_ref().map_or(0.0, |candidates| {
                    candidates
                        .iter()
                        .map(|dst| self.handoff_route_estimate(worker, context, dst))
                        .filter(|estimate| estimate.seconds.is_finite())
                        .min_by(WorkerEstimate::compare)
                        .map_or(0.0, |estimate| estimate.seconds)
                });
                // Backlog is already part of the cost. A busy Prefill can
                // win if its cached prefix saves more time than the wait.
                WorkerEstimate {
                    seconds: backlog_s + fetch_s + work_s + handoff_s,
                    fits: true,
                }
            })
            .collect()
    }

    fn prefill_work_s(&self, worker: &Worker, ranks: usize, req: &Request, cached: u32) -> f64 {
        let end = req.prefill_len();
        let chunk = worker.scheduler.config().max_num_batched_tokens.max(1);
        let mut probe = req.clone();
        probe.num_computed_tokens = cached.min(end);
        probe.load_overlap_credit = 0.0;
        let mut seconds = 0.0;
        while probe.num_computed_tokens < end {
            let n = chunk.min(end - probe.num_computed_tokens);
            seconds += Self::price_step(
                None,
                &worker.compute_engine,
                &[&probe],
                &[n],
                &[true],
                self.time_correction,
                Some((&[worker.rank], ranks)),
            )
            .0;
            probe.num_computed_tokens += n;
        }
        seconds
    }

    /// Approximate queue time by pricing a representative chunk and scaling
    /// by the observed prefill backlog. The arriving request's own work is
    /// priced separately with its prefix context.
    fn prefill_backlog_s(&self, worker: &Worker, ranks: usize, queued: u64) -> f64 {
        if queued == 0 {
            return 0.0;
        }
        let sample = queued
            .min(worker.scheduler.config().max_num_batched_tokens.max(1) as u64)
            .min(self.topology.model.max_seq_len.max(1) as u64) as u32;
        let probe = Request::new("spotweave-backlog".into(), 0, self.current_time, sample, 1);
        self.prefill_work_s(worker, ranks, &probe, 0) * queued as f64 / f64::from(sample)
    }

    fn decode_estimates(
        &self,
        pool: PoolId,
        req: &Request,
        context: u32,
        signals: &[WorkerSignal],
    ) -> Vec<DecodeEstimate> {
        let workers = &self.topology.pools[pool];
        let mut incoming = vec![(0usize, 0usize); workers.slots.len()];
        for (request, slot) in self.parked.values() {
            let sched = &workers.worker(*slot).scheduler;
            let blocks = sched
                .kv_cache_manager()
                .blocks_for_context(request.num_computed_tokens)
                .saturating_sub(sched.handoff_pin_blocks(&request.request_id));
            let (requests, unpinned_blocks) = &mut incoming[*slot];
            *requests += 1;
            *unpinned_blocks = unpinned_blocks.saturating_add(blocks);
        }
        workers
            .routable
            .iter()
            .zip(signals)
            .map(|(&slot, signal)| {
                let sched = &workers.worker(slot).scheduler;
                let mgr = sched.kv_cache_manager();
                let block_size = mgr.block_size();
                let resident = self.pd_handoff_resident(
                    req,
                    context,
                    signal.cached_prefix_tokens.unwrap_or(0),
                    block_size,
                );
                let needed = mgr.blocks_for_context(context);
                let (incoming_requests, incoming_blocks) = incoming[slot];
                // Transfer pins already count against free KV. Charge only
                // the additional blocks these hand-offs would need to land.
                let free_blocks = (signal.free_kv_tokens / u64::from(block_size.max(1))) as usize;
                let fits = mgr.handoff_context_fits(
                    &req.prompt_block_hashes,
                    needed,
                    resident,
                    free_blocks.saturating_sub(incoming_blocks),
                );
                let ahead = signal.in_system() + incoming_requests;
                let slots = sched.config().max_num_seqs.max(1) as usize;
                // Price the current decode pass, with a queue pressure term.
                // A hand-off still on the wire counts toward the receiver's
                // load even though its request has not joined the batch yet.
                let seconds = if sched.refuses_prompt(req) || needed > mgr.total_blocks() {
                    f64::INFINITY
                } else {
                    self.decode_step_estimate_s(signal.worker).unwrap_or(f64::INFINITY)
                        * (1.0 + ahead as f64 / slots as f64)
                };
                DecodeEstimate {
                    worker: signal.worker,
                    resident,
                    estimate: WorkerEstimate {
                        seconds,
                        fits: fits && ahead < slots,
                    },
                }
            })
            .collect()
    }

    fn handoff_route_estimate(
        &self,
        source: &Worker,
        context: u32,
        destination: &DecodeEstimate,
    ) -> WorkerEstimate {
        // Forecast from the visible resident prefix. Transfer submission
        // still checks the prefix pin and sends the full KV if it cannot hold it.
        let (_, bytes) = self.pd_handoff_bytes(source, context, destination.resident);
        let transport = self
            .handoff_estimate_s(source.id(), destination.worker, bytes)
            .unwrap_or(f64::INFINITY);
        WorkerEstimate {
            seconds: transport + destination.estimate.seconds,
            fits: destination.estimate.fits,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, DisaggTopology, RouterConfig};
    use crate::kv_cache::Endpoint;
    use crate::simulation::{HandoffFlow, Topology};

    fn disaggregated(prefill_workers: u32, decode_workers: u32) -> Engine {
        let base = Config::test_default();
        let mut prefill = base.cluster();
        prefill.num_workers = prefill_workers;
        prefill.replicas_per_node = Some(1);
        prefill.hardware.memory = Some(
            toml::from_str(
                "[nic]\nbandwidth = 1e9\ndefault_protocol = 'ip'\nhandoff_protocol = 'ip'\n[nic.protocols]\nip = 5e8\n",
            )
            .unwrap(),
        );
        let mut decode = prefill.clone();
        decode.num_workers = decode_workers;
        let topology = Topology::from_disagg(
            &DisaggTopology {
                prefill,
                decode,
                kv_link_bw: Some(1e9),
            },
            base.model,
            base.scheduler,
        )
        .unwrap()
        .with_router(&RouterConfig::SpotWeave {});
        Engine::new(topology)
    }

    fn submit_until_handoff(engine: &mut Engine) -> HandoffFlow {
        engine.submit(Request::new("query".into(), 0, 0.0, 128, 2));
        while engine.next_event_time().is_some() {
            engine.step().unwrap();
            if let Some(flow) = engine.handoff_flows_in_flight().pop() {
                return flow;
            }
        }
        panic!("the request must hand off");
    }

    #[test]
    fn spotweave_prefill_looks_ahead_at_native_handoff_paths() {
        let mut engine = disaggregated(2, 1);
        engine
            .submit_flow_via(
                "busy-prefill-nic",
                Endpoint::Node(0),
                Endpoint::Network,
                10_000_000_000,
                None,
                Some("ip"),
            )
            .unwrap();

        let flow = submit_until_handoff(&mut engine);
        assert_eq!((flow.from, flow.to), (1, 2));
    }

    #[test]
    fn spotweave_late_route_prices_receiver_nic_contention() {
        let mut engine = disaggregated(1, 2);
        engine
            .submit_flow_via(
                "busy-decoder-nic",
                Endpoint::Network,
                Endpoint::Node(1),
                10_000_000_000,
                None,
                Some("ip"),
            )
            .unwrap();

        let flow = submit_until_handoff(&mut engine);
        assert_eq!((flow.from, flow.to), (0, 2));
        assert!(flow.via_nics);
    }

    #[test]
    fn spotweave_fit_accounts_for_kv_already_in_flight() {
        let mut engine = disaggregated(1, 2);
        let first = submit_until_handoff(&mut engine);
        let pool = engine.decode_pool().unwrap();
        let (parked, slot) = &engine.parked[&first.request_id];
        let context = parked.num_computed_tokens;
        let mgr = engine.topology.pools[pool].worker(*slot).scheduler.kv_cache_manager();

        // Both workers show room for a single new context before counting KV
        // that is still on the wire. There is room in the batch for both.
        let req = Request::new("next".into(), 0, 0.0, context, 2);
        let mut signals = engine.topology.pools[pool].routing_signals(&req, PrefixSignal::Resident);
        for signal in &mut signals {
            signal.free_kv_tokens = mgr.blocks_for_context(context) as u64 * u64::from(mgr.block_size());
        }
        let candidates = engine.decode_estimates(pool, &req, context, &signals);
        for candidate in candidates {
            assert_eq!(candidate.estimate.fits, candidate.worker.0 as usize != first.to);
        }
    }

    #[test]
    fn spotweave_reserved_prefix_leaves_nixl_boundary_in_handoff_size() {
        let engine = disaggregated(1, 2);
        let source = engine.topology.pools[0].worker(0);
        let mgr = source.scheduler.kv_cache_manager();
        let bs = mgr.block_size();
        let context = 2 * bs;
        let req = Request::new("query".into(), 0, 0.0, context, 2);

        let skip = engine.pd_handoff_resident(&req, context, context, bs);
        assert_eq!(skip, bs);
        let (full, bytes) = engine.pd_handoff_bytes(source, context, skip);
        assert_eq!(full, mgr.sequence_transfer_bytes(context));
        assert_eq!(bytes, full - mgr.bytes_per_block());
        assert!(bytes > 0);
    }

    #[test]
    fn spotweave_does_not_route_around_an_undetected_kill() {
        let mut engine = disaggregated(1, 2);
        engine.kill_worker_deferred(1, WorkerId(1)).unwrap();
        engine.submit(Request::new("query".into(), 0, 0.0, 128, 2));
        while engine.next_event_time().is_some() {
            engine.step().unwrap();
        }
        assert_eq!(engine.dead_parked(), 1);
        assert_eq!(engine.handoff_stats().transfers, 0);
    }
}
