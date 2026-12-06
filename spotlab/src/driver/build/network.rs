//! Instance NICs and the P/D hand-off network.

use inference_lab::kv_cache::Endpoint;

use super::*;
use crate::driver::{instances::Inst, LoadKind, LoadPlan, LoadReadiness, LoadStage, PpMemberKey, WEIGHT_SOURCE};

impl WeightLoad {
    /// Resolve the current loaders for the one-member replica layout.
    pub(in crate::driver) fn single_member_plan(&self, inst: &Inst) -> Result<LoadPlan, String> {
        let (stages, deser_s) = match *self {
            #[cfg(test)]
            Self::Fixed { s } => (Vec::new(), s),
            Self::Flow {
                bytes,
                fetches,
                cap_bytes_per_s,
                deser_s,
            } => {
                let count = fetches.max(1) as usize;
                let workers = inst.workers();
                let stages: Vec<_> = if !workers.is_empty() {
                    workers
                        .iter()
                        .cycle()
                        .take(count)
                        .map(|w| LoadStage {
                            bytes,
                            src: Endpoint::External(WEIGHT_SOURCE.into()),
                            dst: Endpoint::Gpu(w.0 as usize),
                            cap_bytes_per_s,
                            kind: LoadKind::Weights,
                        })
                        .collect()
                } else if let Some(node) = inst.node {
                    (0..count)
                        .map(|_| LoadStage {
                            bytes,
                            src: Endpoint::External(WEIGHT_SOURCE.into()),
                            dst: Endpoint::Node(node),
                            cap_bytes_per_s,
                            kind: LoadKind::Weights,
                        })
                        .collect()
                } else {
                    return Err(format!("instance {} loads weights without a worker or node", inst.id()));
                };
                (stages, deser_s)
            }
        };
        Ok(LoadPlan {
            readiness: LoadReadiness {
                pp: None,
                required_stages: (0..stages.len()).collect(),
                replicas: inst.replicas.clone(),
                deser_s,
            },
            stages,
        })
    }
    pub(in crate::driver) fn pp_member_plan(
        &self,
        inst: &Inst,
        member: PpMemberKey,
        local_rate: Option<f64>,
        deserialize_rate: f64,
        source: Option<Endpoint>,
    ) -> Result<LoadPlan, String> {
        let node = inst.node.ok_or_else(|| format!("PP member {} has no node", inst.id()))?;
        let (stages, deser_s) = match *self {
            #[cfg(test)]
            Self::Fixed { s } => (Vec::new(), s),
            Self::Flow { bytes, cap_bytes_per_s, deser_s, .. } => match local_rate {
                Some(rate) if source.is_none() => (Vec::new(), bytes as f64 / rate.min(deserialize_rate)),
                _ if bytes == 0 => (Vec::new(), deser_s),
                _ => (vec![LoadStage {
                    bytes,
                    src: source.unwrap_or_else(|| Endpoint::External(WEIGHT_SOURCE.into())),
                    dst: Endpoint::Node(node),
                    cap_bytes_per_s,
                    kind: LoadKind::Weights,
                }], deser_s),
            }
        };
        Ok(LoadPlan {
            readiness: LoadReadiness {
                pp: Some(member),
                required_stages: (0..stages.len()).collect(),
                replicas: vec![member.execution.replica],
                deser_s,
            },
            stages,
        })
    }

}

/// The NIC of `ty` as IL's node-shared `[memory.nic]` (arch §8.6), in bytes/s scaled by the
/// transport efficiency: a total edge at the sustained rate (burstable types: the baseline), and
/// IP / RDMA sub-cap edges when the catalog gives either cap (an unknown one defaults to the
/// total). Burstable types (`burst_gbps > baseline_gbps`, `burst_s > 0`; `[network].burst_s`
/// overrides the catalog duration) also get the burst terms the driver applies at launch.
///
/// With P/D hand-offs over the NICs (`handoff.protocol`), the NIC names the hand-off protocol
/// and per-flow cap, and always has both sub-caps (an unknown one at the NIC total); likewise
/// the migration protocol of a migrating aggregated candidate (`handoff.migration_protocol`).
pub(super) fn nic_of(
    ty: &spotlab_core::InstanceTypeSpec,
    cfg: &RunConfig,
    eff: f64,
    handoff: &HandoffNet,
) -> Result<(NicTemplate, Option<NicBurst>), String> {
    let b = |g: f64| gbps_to_bytes(g) * eff;
    let burst_s = match &cfg.network.burst_s {
        None => None,
        Some(toml::Value::String(s)) if s == "catalog" => None,
        Some(toml::Value::Float(x)) => Some(*x),
        Some(toml::Value::Integer(x)) => Some(*x as f64),
        Some(v) => return Err(format!("network.burst_s {v}: a number of seconds or \"catalog\"")),
    };
    let burst = ty.burst.as_ref().and_then(|t| {
        let d = burst_s.unwrap_or(t.burst_s);
        (t.burst_gbps > t.baseline_gbps && d > 0.0).then(|| NicBurst {
            burst_bytes_per_s: b(t.burst_gbps),
            baseline_bytes_per_s: b(t.baseline_gbps),
            burst_s: d,
        })
    });
    let total = ty
        .burst
        .as_ref()
        .map_or(ty.nic_total_gbps, |t| t.baseline_gbps.min(ty.nic_total_gbps));
    let caps = &ty.nic_protocol_cap_gbps;
    let mut protocols = BTreeMap::new();
    let over_nics = handoff.protocol.is_some() || handoff.migration_protocol.is_some();
    if caps.ip.is_some() || caps.rdma.is_some() || over_nics {
        protocols.insert("ip".to_string(), b(caps.ip.unwrap_or(ty.nic_total_gbps)));
        protocols.insert("rdma".to_string(), b(caps.rdma.unwrap_or(ty.nic_total_gbps)));
    }
    let nic = NicTemplate {
        bandwidth: b(total),
        latency: 0.0,
        protocols,
        default_protocol: None,
        handoff_protocol: handoff.protocol.clone(),
        handoff_flow_cap: handoff.protocol.as_ref().and(handoff.cap),
        migration_protocol: handoff.migration_protocol.clone(),
    };
    nic.validate()?;
    Ok((nic, burst))
}

/// Resolved `[network].handoff_protocol` of a run (see the config module docs).
#[derive(Clone, Debug)]
pub struct HandoffNet {
    /// NIC protocol of P/D hand-offs; `None` = off (IL's template-link route).
    pub protocol: Option<String>,
    /// NIC protocol of decode migrations of an aggregated candidate whose policy migrates
    /// (`None` otherwise: P/D migrations take `protocol`).
    pub migration_protocol: Option<String>,
    /// Per-flow cap of one hand-off (and of one migration `rec` flow), bytes/s (× transport
    /// efficiency); `None` = uncapped.
    pub cap: Option<f64>,
    /// Manifest `components.handoff`.
    pub info: Value,
    pub warnings: Vec<String>,
}

/// Resolves `[network].handoff_protocol` for the candidate's roles: off for `"off"`; `"auto"` =
/// `"rdma"` when every role's type has a catalog RDMA sub-cap (EFA), else `"ip"`. The per-flow
/// cap is min over roles of TP × the per-stream limit: IP the catalog single-flow limit outside a
/// placement group; RDMA the catalog single-flow RDMA limit, else the per-GPU share of the RDMA
/// sub-cap (or NIC total).
///
/// An aggregated candidate has no hand-offs; when its policy `migrates`, the same rule resolves
/// the protocol and per-flow cap of its decode migrations (`migration_protocol`), so the KV
/// crosses both node NICs and contends with weight loads (review H2).
pub fn handoff_net(
    requested: &str,
    plans: &[RolePlan],
    eff: f64,
    migrates: bool,
) -> Result<HandoffNet, String> {
    let pd = plans.iter().any(|p| p.role == Role::Prefill);
    let mut warnings = Vec::new();
    let (protocol, why) = match requested {
        "off" => (None, "off".to_string()),
        _ if !pd && !migrates => (None, "aggregated candidate: no hand-offs".to_string()),
        "auto" => {
            if plans.iter().all(|p| p.ty.nic_protocol_cap_gbps.rdma.is_some()) {
                (Some("rdma"), "auto: every role's type has a catalog RDMA (EFA) sub-cap".into())
            } else {
                (Some("ip"), "auto: a role's type has no catalog RDMA sub-cap".into())
            }
        }
        "ip" | "rdma" => (Some(requested), "config".to_string()),
        x => {
            return Err(format!(
                "network.handoff_protocol {x:?}: \"auto\", \"ip\", \"rdma\" or \"off\""
            ))
        }
    };
    let mut roles = Vec::new();
    let mut cap: Option<f64> = None;
    if let Some(proto) = protocol {
        for p in plans {
            let ty = &p.ty;
            let caps = &ty.nic_protocol_cap_gbps;
            let (sub_cap, per_stream, from) = if proto == "rdma" {
                if caps.rdma.is_none() {
                    warnings.push(format!(
                        "network.handoff_protocol = \"rdma\": {} has no catalog RDMA sub-cap \
                         (assumed the NIC total)",
                        ty.name
                    ));
                }
                let sub = caps.rdma.unwrap_or(ty.nic_total_gbps);
                match ty.single_flow_gbps.rdma {
                    Some(g) => (sub, Some(g), "catalog single_flow_gbps.rdma"),
                    None => (sub, Some(sub / f64::from(ty.gpus)), "per-GPU share of the RDMA sub-cap"),
                }
            } else {
                let sub = caps.ip.unwrap_or(ty.nic_total_gbps);
                match ty.single_flow_gbps.ip {
                    Some(g) => (sub, Some(g), "catalog single_flow_gbps.ip"),
                    None => (sub, None, "none (no catalog IP single-flow limit)"),
                }
            };
            let streams = p.cfg.tp;
            let role_cap = per_stream.map(|g| gbps_to_bytes(g * f64::from(streams)) * eff);
            if let Some(c) = role_cap {
                cap = Some(cap.map_or(c, |x: f64| x.min(c)));
            }
            roles.push(json!({
                "role": p.role.to_string(), "instance_type": ty.name,
                "protocol_sub_cap_bytes_per_s": gbps_to_bytes(sub_cap) * eff,
                "per_stream_gbps": per_stream, "per_stream_from": from, "streams": streams,
                "flow_cap_bytes_per_s": role_cap,
            }));
        }
    }
    // Aggregated + migrating: the protocol is the migrations' only (no hand-offs).
    let (handoff, migration) = if pd { (protocol, None) } else { (None, protocol) };
    let mut info = json!({
        "requested": requested, "resolved": handoff, "why": why,
        "flow_cap_bytes_per_s": cap, "roles": roles,
    });
    if !pd && migrates {
        info["why"] = json!("aggregated candidate: no hand-offs");
        info["migration"] = json!({ "resolved": migration, "why": why });
    }
    Ok(HandoffNet {
        protocol: handoff.map(str::to_string),
        migration_protocol: migration.map(str::to_string),
        cap,
        info,
        warnings,
    })
}

/// Apply `[engine] handoff_connector` to `engine` and record the resolved
/// connector (and any PP layer splits) in `handoff.info` for P/D runs.
#[allow(dead_code)]
pub(in crate::driver) fn configure_handoff_connector(
    cfg: &RunConfig,
    engine: &mut inference_lab::simulation::Engine,
    handoff: &mut HandoffNet,
    pd: bool,
    pp_stage_layers: &[Option<Vec<u32>>],
    pp_variant_layers: &[Vec<Vec<u32>>],
) {
    if !pd {
        return;
    }
    let connector = cfg.engine.handoff_connector();
    engine.set_handoff_connector(connector);
    handoff.info["connector"] = json!(connector.name());
    if pp_stage_layers.iter().any(Option::is_some) {
        handoff.info["kv_layers"] = json!(pp_stage_layers);
    }
    if pp_variant_layers.iter().any(|v| !v.is_empty()) {
        handoff.info["kv_layer_variants"] = json!(pp_variant_layers);
    }
}
