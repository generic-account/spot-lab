#!/usr/bin/env python3
"""Compile an AISim EngineSpec (bincode bytes) for one (model, system, backend,
parallelism) tuple, for `AisimPricer` (arch.md §8.5; the step-0 probe crate is archived).

Run inside a venv with AISim installed at the pinned commit, e.g.

    AICONFIGURATOR_SYSTEMS_PATH=<aic>/aic-core/src/aiconfigurator_core/systems \
    AISIM_DATA_OFFLINE=1 \
    python compile_spec.py --model Qwen/Qwen3-32B-FP8 --system h200_sxm \
        --backend vllm --tp 1 --out qwen32b_h200_vllm_tp1.bin

The spec's ``engine.systems_path`` is cleared before encoding so that the
``systems_root`` passed to ``Engine::from_spec_bytes`` at runtime is
authoritative (a set ``systems_path`` would silently override it). A JSON
sidecar ``<out>.json`` records the tuple, the resolved backend version, the
spec's SHA-256 and the systems_path that was cleared.

SPOTLAB: patch 16 (spec). Speculative schemes (docs/design/specdec.md §3.3):
``--spec-method mtp`` compiles ``nextn`` (the MTP module inside the generation
ops); ``eagle3`` and ``ngram`` compile AISim's canonical ``speculation`` cost
identity (``{"kind", "params": {"num_speculative_tokens": nextn}}``, plus the
draft checkpoint id and its parsed ``config.json`` for EAGLE-3), exactly as
``aisim predict`` builds it from an engine ``speculation`` block. The timing
key gains ``spec_method`` and ``draft_checkpoint`` next to ``nextn``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def compile_spec(
    model: str,
    system: str,
    backend: str,
    *,
    backend_version: str | None = None,
    tp: int = 1,
    attention_dp: int = 1,
    dcp_size: int | None = None,
    mla_vllm_partition: bool = False,
    moe_tp: int | None = None,
    moe_ep: int | None = None,
    nextn: int = 0,
    kv_block_size: int | None = None,
    systems_path: str | None = None,
    gemm_quant_mode: str | None = None,
    spec_method: str | None = None,
    draft_checkpoint: str | None = None,
    draft_config: dict | None = None,
) -> tuple[bytes, dict]:
    """Return (bincode spec bytes with systems_path cleared, metadata)."""
    if dcp_size == 1:
        dcp_size = None
    speculation = speculation_cost_config(spec_method, nextn, draft_checkpoint, draft_config)
    compile_nextn = nextn if speculation is None else 0
    import aisim_core
    from aisim_core.sdk.engine import compile_engine

    captured: dict = {}
    encode = aisim_core.engine_spec_bincode_from_json

    def encode_without_systems_path(spec_json: str):
        spec = json.loads(spec_json)
        captured["cleared_systems_path"] = spec["engine"].get("systems_path")
        captured["backend_version"] = spec["engine"].get("backend_version")
        captured["database_mode"] = spec["engine"].get("database_mode")
        spec["engine"]["systems_path"] = None
        if mla_vllm_partition:
            spec["engine"]["extra"].update({
                "spotlab.mla_vllm_partition": "1",
                "spotlab.mla_decode_threshold": "512",
            })
        return encode(json.dumps(spec))

    aisim_core.engine_spec_bincode_from_json = encode_without_systems_path
    try:
        spec = compile_engine(
            model,
            system,
            backend,
            backend_version,
            tp_size=tp,
            attention_dp_size=attention_dp,
            **({"dcp_size": dcp_size} if dcp_size is not None else {}),
            moe_tp_size=moe_tp,
            moe_ep_size=moe_ep,
            nextn=compile_nextn,
            **({"speculation": speculation} if speculation is not None else {}),
            kv_block_size=kv_block_size,
            systems_path=systems_path,
            # e.g. "fp8": dynamic FP8 GEMMs on a BF16 checkpoint (coverage label *-fp8dyn).
            **({"gemm_quant_mode": gemm_quant_mode} if gemm_quant_mode else {}),
        )
    finally:
        aisim_core.engine_spec_bincode_from_json = encode
    if "backend_version" not in captured:
        raise RuntimeError("compile_engine did not go through engine_spec_bincode_from_json")
    meta = {
        "model": model,
        "system": system,
        "backend": backend,
        "tp": tp,
        "attention_dp": attention_dp,
        **({"dcp_size": dcp_size} if dcp_size is not None else {}),
        **({"mla_vllm_partition": True} if mla_vllm_partition else {}),
        "moe_tp": moe_tp,
        "moe_ep": moe_ep,
        "nextn": nextn,
        "spec_method": spec_method if nextn else None,
        "draft_checkpoint": draft_checkpoint,
        "speculation": speculation,
        "kv_block_size": kv_block_size,
        "gemm_quant_mode": gemm_quant_mode,
        **captured,
        "spec_sha256": hashlib.sha256(spec).hexdigest(),
        "spec_bytes": len(spec),
    }
    return bytes(spec), meta


def speculation_cost_config(
    spec_method: str | None, nextn: int, draft_checkpoint: str | None, draft_config: dict | None
) -> dict | None:
    """AISim's canonical speculation cost identity for a non-MTP scheme (None for MTP / none)."""
    if spec_method in (None, "none", "mtp"):
        if draft_checkpoint is not None:
            raise ValueError("draft_checkpoint needs spec_method eagle3")
        return None
    if not 1 <= nextn <= 5:
        raise ValueError(f"spec_method {spec_method} needs nextn in 1..=5, got {nextn}")
    if spec_method == "ngram":
        if draft_checkpoint is not None:
            raise ValueError("ngram has no draft checkpoint")
        return {"kind": "ngram", "params": {"num_speculative_tokens": nextn}}
    if spec_method == "eagle3":
        if draft_checkpoint is None:
            raise ValueError("eagle3 needs draft_checkpoint")
        out = {"kind": "eagle3", "params": {"num_speculative_tokens": nextn}, "draft_model_path": draft_checkpoint}
        if draft_config is not None:
            out["draft_config"] = draft_config
        return out
    raise ValueError(f"spec_method {spec_method!r}: mtp | eagle3 | ngram")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--backend-version")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--attention-dp", type=int, default=1, help="attention data-parallel ranks (IL dp_attention: tp=1 here, IL tp = this)")
    parser.add_argument("--dcp-size", type=int)
    parser.add_argument("--mla-vllm-partition", action="store_true",
                        help="enable exact row input for an MLA cp_tuple artifact, including DCP1")
    parser.add_argument("--moe-tp", type=int)
    parser.add_argument("--moe-ep", type=int)
    parser.add_argument("--nextn", type=int, default=0)
    parser.add_argument("--kv-block-size", type=int)
    parser.add_argument(
        "--systems-path",
        default=os.environ.get("AICONFIGURATOR_SYSTEMS_PATH"),
        help="AIC systems root used to compile (default: $AICONFIGURATOR_SYSTEMS_PATH); cleared in the spec",
    )
    parser.add_argument("--gemm-quant-mode", help='GEMM precision override, e.g. "fp8" (dynamic FP8)')
    parser.add_argument("--spec-method", choices=["mtp", "eagle3", "ngram"], help="speculative scheme (with --nextn)")
    parser.add_argument("--draft-checkpoint", help="eagle3: draft checkpoint id (HF repo id)")
    parser.add_argument("--draft-config", type=Path, help="eagle3: the draft checkpoint's config.json (offline)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    spec, meta = compile_spec(
        args.model,
        args.system,
        args.backend,
        backend_version=args.backend_version,
        tp=args.tp,
        attention_dp=args.attention_dp,
        dcp_size=args.dcp_size,
        mla_vllm_partition=args.mla_vllm_partition,
        moe_tp=args.moe_tp,
        moe_ep=args.moe_ep,
        nextn=args.nextn,
        kv_block_size=args.kv_block_size,
        systems_path=args.systems_path,
        gemm_quant_mode=args.gemm_quant_mode,
        spec_method=args.spec_method,
        draft_checkpoint=args.draft_checkpoint,
        draft_config=json.loads(args.draft_config.read_text()) if args.draft_config else None,
    )
    args.out.write_bytes(spec)
    args.out.with_suffix(args.out.suffix + ".json").write_text(json.dumps(meta, indent=2) + "\n")
    json.dump(meta, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
