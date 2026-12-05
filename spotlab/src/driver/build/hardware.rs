//! IL hardware for a role: catalog GPU names, `hardware = "auto"`, KV capacity, model loading.

use super::*;
use spotlab_core::provider::accelerator_binding;

/// KV capacity of `kv_blocks` scheduler blocks of `block_size` tokens: blocks are counted in
/// [`ModelSpec::kv_block_bytes`] (the content KV of a block), the unit IL's KV manager uses.
/// `kv_storage_bytes(block_size)` would add each windowed layer's per-request window state to
/// every block and oversize capacity for sliding-window / auxiliary-state models.
pub fn kv_capacity_bytes(model: &ModelSpec, kv_blocks: u64, block_size: u32) -> u64 {
    kv_blocks * model.kv_block_bytes(block_size)
}

pub(crate) fn load_model(path: &Path) -> Result<ModelSpec, String> {
    let model: ModelSpec = toml::from_str(
        &std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?,
    )
    .map_err(|e| format!("{}: {e}", path.display()))?;
    model.validate()?;
    Ok(model)
}

pub(crate) fn size_scheduler(
    mut scheduler: SchedulerConfig,
    model: &ModelSpec,
    kv_blocks: u64,
) -> SchedulerConfig {
    scheduler.block_size = blocks::hashing_block_size(scheduler.block_size);
    scheduler.max_model_len = Some(model.max_seq_len);
    scheduler.kv_cache_capacity = kv_capacity_bytes(model, kv_blocks, scheduler.block_size);
    scheduler
}

/// IL hardware catalog name of a provider-catalog GPU (an AIC system name).
pub fn il_gpu_name(gpu: &str) -> Result<String, String> {
    Ok(match accelerator_binding(gpu)? {
        Some(binding) => binding.il_hardware.clone(),
        // Older custom provider catalogs may spell unregistered GPUs as IL preset aliases.
        None => gpu
            .trim_end_matches("_sxm")
            .trim_end_matches("_server")
            .replace('_', "-"),
    })
}

/// The IL hardware of `ty` for `hardware = "auto"` (arch §8.6): the GPU's compute spec (FLOP
/// rates, memory bandwidth, collective latencies, `[memory]` stores) from IL's catalog by GPU
/// name, with the instance's shape from the provider catalog: `gpus_per_node` = the instance's
/// GPUs, HBM = `hbm_gib_per_gpu` GiB, the scale-up fabric NVLink (the IL entry's) or PCIe (the
/// entry's GPU→PCIe link, no in-network reduction) per `intra_node`, and scale-out plus the
/// GPU→network `nic` link at each GPU's share of the instance NIC (RDMA sub-cap if given, else
/// the sustained total), scaled by `eff`. The node-shared NIC itself (sub-caps, burst) is added
/// by the driver for every hardware choice.
pub fn auto_hardware(ty: &InstanceTypeSpec, eff: f64) -> Result<HardwareConfig, String> {
    let name = il_gpu_name(&ty.gpu)?;
    let mut hw = inference_lab::catalog::hardware(&name)
        .map_err(|e| format!("hardware = \"auto\" for {} (GPU {}): {e}", ty.name, ty.gpu))?;
    let entry_fabric = hw
        .fabric
        .ok_or_else(|| format!("IL hardware {name:?} has no [fabric]"))?;
    hw.memory_capacity = (ty.hbm_gib_per_gpu * 1_073_741_824.0) as u64;
    let mem = hw.memory.get_or_insert_with(Default::default);
    mem.gpus_per_node = Some(ty.gpus);
    let has_nvlink =
        mem.links.iter().any(|l| l.name == "nvlink") || entry_fabric.scale_up.in_network_reduction;
    let scale_up = match ty.intra_node {
        IntraNode::Nvlink => {
            if !has_nvlink {
                return Err(format!(
                    "{}: intra_node = \"nvlink\" but IL hardware {name:?} has no NVLink",
                    ty.name
                ));
            }
            entry_fabric.scale_up
        }
        IntraNode::Pcie => FabricLink {
            bandwidth: mem
                .links
                .iter()
                .find(|l| l.from == "gpu" && l.name == "pcie")
                .map_or(entry_fabric.scale_up.bandwidth, |l| l.bandwidth),
            latency: entry_fabric.scale_up.latency,
            in_network_reduction: false,
        },
    };
    let sustained = ty
        .burst
        .as_ref()
        .map_or(ty.nic_total_gbps, |b| b.baseline_gbps.min(ty.nic_total_gbps));
    let per_gpu_nic = |gbps: f64| gbps_to_bytes(gbps) * eff / f64::from(ty.gpus);
    let out_bw = per_gpu_nic(ty.nic_protocol_cap_gbps.rdma.unwrap_or(sustained).min(sustained));
    let out_latency = entry_fabric.scale_out.map_or(2e-5, |o| o.latency);
    hw.fabric = Some(FabricConfig {
        gpus_per_node: ty.gpus,
        scale_up,
        scale_out: Some(FabricLink {
            bandwidth: out_bw,
            latency: out_latency,
            in_network_reduction: false,
        }),
    });
    let nic_link = per_gpu_nic(sustained);
    let mut has_nic_link = false;
    for l in mem.links.iter_mut().filter(|l| l.to == "network") {
        l.bandwidth = nic_link;
        has_nic_link = true;
    }
    if !has_nic_link {
        mem.links.push(LinkTemplate {
            name: "nic".into(),
            from: "gpu".into(),
            to: "network".into(),
            bandwidth: nic_link,
            latency: 0.0,
        });
    }
    hw.name = format!("{} ({} auto)", hw.name, ty.name);
    mem.validate()?;
    Ok(hw)
}

/// Resolves hardware for unit tests that supply a single spec string.
#[cfg(test)]
pub fn resolve_hardware(
    spec: &str,
    ty: &InstanceTypeSpec,
    base: &Path,
    eff: f64,
) -> Result<HardwareConfig, String> {
    resolve_hardware_input(spec, spec.ends_with(".toml"), ty, base, eff)
}

/// The IL hardware of a role: `"auto"` ([`auto_hardware`]), a path to a `HardwareConfig` TOML
/// (resolved against `base`), or an IL catalog name. Its `gpus_per_node` must equal the
/// instance's GPUs (IL nodes are instances).
pub(super) fn resolve_hardware_input(
    spec: &str,
    is_file: bool,
    ty: &InstanceTypeSpec,
    base: &Path,
    eff: f64,
) -> Result<HardwareConfig, String> {
    let hw = if spec == "auto" && !is_file {
        auto_hardware(ty, eff)?
    } else if is_file {
        let path = resolve(base, Path::new(spec));
        let hw: HardwareConfig = toml::from_str(
            &std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?,
        )
        .map_err(|e| format!("{}: {e}", path.display()))?;
        if let Some(m) = &hw.memory {
            m.validate().map_err(|e| format!("{}: {e}", path.display()))?;
        }
        hw
    } else {
        inference_lab::catalog::hardware(spec)?
    };
    if hw.gpus_per_node() != ty.gpus {
        return Err(format!(
            "IL hardware {spec} has {} GPUs per node, instance type {} has {}",
            hw.gpus_per_node(),
            ty.name,
            ty.gpus
        ));
    }
    Ok(hw)
}
