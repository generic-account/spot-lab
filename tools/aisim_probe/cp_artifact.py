"""Slice-1 timing artifact identity, input closure, and capacity."""

import hashlib
import json
from pathlib import Path, PureWindowsPath

from tools.planner.cp_support import load_registry
from tools.validation.cp import mla_memory

A4_EXTRA = {
    "spotlab.mla_vllm_partition": "1",
    "spotlab.mla_decode_threshold": "512",
}
REUSE_MANIFEST = "perf_data_reuse_manifest.yaml"


def compiler_row(tuple_id):
    row = load_registry().rows().get(tuple_id)
    if row is None or row["status"] == "excluded":
        raise ValueError(f"cp_tuple {tuple_id!r}: unknown or excluded")
    if (row["checkpoint"], row["gpu"], row["backend"], row["precision"], row["tp"], row["ep"]) != (
        "moonshotai/Kimi-K2.5", "h200_sxm", "FLASH_ATTN_MLA", "int4-experts", 8, 8
    ):
        raise ValueError(f"cp_tuple {tuple_id!r}: outside the audited Kimi layout")
    return row


def compiler_options(row):
    artifact = row["artifact"]
    return {
        "model": row["checkpoint"],
        "system": artifact["aisim_system"],
        "backend": artifact["aisim_backend"],
        "backend_version": artifact["aisim_backend_version"],
        "tp": row["tp"],
        "moe_tp": row["tp"] // row["ep"],
        "moe_ep": row["ep"],
        "dcp_size": row["dcp"],
        "kv_block_size": row["b_phys"],
    }


def capacity(row):
    budget = mla_memory.Budget(b_phys=row["b_phys"], multicast=False)
    result = mla_memory.kv_capacity(
        mla_memory.KIMI_K25, tp=row["tp"], ep=row["ep"], dcp=row["dcp"],
        budget=budget,
    )
    return {
        **result,
        "hbm_bytes": budget.hbm_bytes,
        "gpu_memory_utilization": budget.util,
        "activation_bytes": mla_memory.AIC_ACTIVATION_BYTES,
        "runtime_overhead_bytes": mla_memory.AIC_RUNTIME_BYTES,
        "comm_overhead_bytes": mla_memory.AIC_COMM_BYTES,
        "overhead_source": "Kimi TP8/EP8 AISim capacity memory breakdown (cp_mla_audit.md §A2)",
        "workspace_source": "vLLM 0.32 MLA chunked prefill workspace (cp_mla_audit.md §A2)",
    }


def _ops(spec):
    def walk(ops):
        for op in ops:
            ((kind, body),) = op.items()
            yield kind, body
            if kind == "Fallback":
                yield from walk([body["primary"], *body["fallback"]])
            if kind == "Overlap":
                yield from walk([*body["group_a"], *body["group_b"]])

    yield from walk([*spec["context_ops"], *spec["generation_ops"]])


def decoded_identity(spec, row):
    """Verify the exposed slice-1 fields and return the decoded timing dtypes."""
    engine = spec["engine"]
    artifact = row["artifact"]

    def check(key, actual, expected):
        if actual != expected:
            raise ValueError(f"cp artifact {key}: expected {expected!r}, got {actual!r}")

    for key, expected in {
        "model_name": row["checkpoint"], "system_name": artifact["aisim_system"],
        "backend": artifact["aisim_backend"], "backend_version": artifact["aisim_backend_version"],
        "tp_size": row["tp"], "moe_tp_size": row["tp"] // row["ep"], "moe_ep_size": row["ep"],
        "dcp_size": None if row["dcp"] == 1 else row["dcp"], "kv_block_size": row["b_phys"],
        "kv_cache_dtype": row["kv_dtype"], "weight_dtype": "bfloat16", "moe_dtype": "int4",
        "attention_dp_size": 1, "pp_size": 1, "forward_model": "op_level",
        "systems_path": None, "fpm_parquet_path": None,
    }.items():
        check(key, engine[key], expected)
    check("cp_size", 1 if engine["cp_size"] is None else engine["cp_size"], row["pcp"])
    check("extra", {k: v for k, v in engine["extra"].items() if k.startswith("spotlab.")}, A4_EXTRA)

    modules = []
    expected_companions = {
        "q_all_gather": ("Nccl", "all_gather"),
        "lse_all_gather": ("Nccl", "all_gather"),
        "lse_correct": ("Elementwise", None),
        "out_reduce_scatter": ("Nccl", "reduce_scatter"),
    } if row["dcp"] > 1 else {}
    collectives = []
    for kind, body in _ops(spec):
        name = body["name"]
        if kind in {"MlaModuleContext", "MlaModuleGeneration", "ContextAttention", "GenerationAttention"}:
            for field, expected in (("dcp_size", row["dcp"]), ("cp_size", row["pcp"])):
                actual = body.get(field)
                check(f"{name}.{field}", 1 if actual is None else actual, expected)
        if kind in {"MlaModuleContext", "MlaModuleGeneration"}:
            modules.append(kind)
            for field in ("kv_cache_dtype", "fmha_quant_mode", "gemm_quant_mode"):
                check(f"{name}.{field}", body[field], "bfloat16")
        if "_dcp_" in name:
            suffix = name.split("_dcp_", 1)[1]
            collectives.append(suffix)
            if suffix in expected_companions:
                expected_kind, operation = expected_companions[suffix]
                check(f"{name}.kind", kind, expected_kind)
                if expected_kind == "Nccl":
                    check(f"{name}.operation", body["operation"], operation)
                    check(f"{name}.num_gpus", body["num_gpus"], row["dcp"])
    check("MLA module kinds", set(modules), {"MlaModuleContext", "MlaModuleGeneration"})
    check("DCP companion ops", sorted(collectives), sorted(expected_companions))
    return {"gemm_dtype": engine["weight_dtype"], "moe_dtype": engine["moe_dtype"],
            "kv_dtype": engine["kv_cache_dtype"], "fmha_dtype": "bfloat16"}


def systems_manifest(systems_root, system):
    """Return sorted [relative path, size, sha256] entries (see schemas §6.8)."""
    import yaml

    root = Path(systems_root).resolve(strict=True)
    if not system or Path(system).name != system or system in {".", ".."}:
        raise ValueError("system must be a single path component")

    def resolve(path):
        target = path.resolve(strict=True)
        if not target.is_relative_to(root):
            raise ValueError(f"{path}: resolves outside systems_root")
        return target

    entries = {}

    def record(path, target):
        if not target.is_file():
            raise ValueError(f"{path}: expected regular file")
        if path.name == "reuse.yaml":
            document = yaml.safe_load(target.read_text(encoding="utf-8"))
            donors = document.get("reuse") if isinstance(document, dict) else None
            if not isinstance(donors, list):
                raise ValueError(f"{path}: reuse must be a list")
            for index, entry in enumerate(donors):
                version = entry.get("from_version") if isinstance(entry, dict) else None
                if (
                    not isinstance(version, str) or not version.strip()
                    or version in {".", ".."} or "/" in version or "\\" in version
                    or "\0" in version or PureWindowsPath(version).drive
                ):
                    raise ValueError(
                        f"{path}: reuse[{index}].from_version must be a single safe path component"
                    )
        with target.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
            entries[path.relative_to(root).as_posix()] = [target.stat().st_size, digest]

    def walk(path, ancestors):
        target = resolve(path)
        if not target.is_dir():
            record(path, target)
            return
        if target in ancestors:
            raise ValueError(f"{path}: cycle in systems closure")
        for child in sorted(path.iterdir()):
            walk(child, ancestors | {target})

    system_yaml = root / f"{system}.yaml"
    target = resolve(system_yaml)
    record(system_yaml, target)
    config = yaml.safe_load(target.read_text(encoding="utf-8"))
    data_dir = config.get("data_dir") if isinstance(config, dict) else None
    if not isinstance(data_dir, str) or not data_dir or Path(data_dir).is_absolute():
        raise ValueError("data_dir must be a nonempty path relative to systems_root")
    # Keep in-root aliases visible to the loader, but normalize dot components.
    # Reject '..' because collapsing it lexically can change symlink traversal.
    if ".." in Path(data_dir).parts:
        raise ValueError("data_dir must not contain '..'")
    data = root / data_dir
    if not resolve(data).is_dir():
        raise ValueError("data_dir must be a directory")
    for key in ("nccl_version", "oneccl_version"):
        version = config.get("misc", {}).get(key)
        if version is not None and (
            not isinstance(version, str) or not version or Path(version).name != version
            or version in {".", ".."}
        ):
            raise ValueError(f"misc.{key} must be a single path component")
    # AISim searches both backend layouts under data_dir for each donor
    # version. A single-component version keeps those lookups in this walk.
    walk(data, set())
    reuse = root / REUSE_MANIFEST
    if reuse.exists() or reuse.is_symlink():
        record(reuse, resolve(reuse))
    else:
        entries[REUSE_MANIFEST] = ["absent"]
    return [[path, *entries[path]] for path in sorted(entries)]


def systems_digest(manifest):
    payload = json.dumps(manifest, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
