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
written bytes' full SHA-256 and the systems_path that was cleared. For coverage
artifacts, use the filename in the coverage entry's ``spec_path`` as ``--out``
under the planner's timing directory. That filename may be a historical alias.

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


def runtime_spec_bytes(spec: bytes) -> bytes:
    """The runtime artifact bytes of a compiled spec: ``engine.systems_path`` cleared, encoded
    as ``compile_spec`` writes it (non-CP specs). Coverage digests hash these bytes, so a probe
    compiled with an explicit systems root (AIC mode) names the same ``<sha16>.bin`` that
    ``compile_spec`` stages. Specs without a systems_path come back unchanged."""
    import aisim_core
    from aisim_core import _native

    decoded = json.loads(_native.engine_spec_json_from_bincode(bytes(spec)))
    if decoded["engine"].get("systems_path") is None:
        return bytes(spec)
    decoded["engine"]["systems_path"] = None
    return bytes(aisim_core.engine_spec_bincode_from_json(json.dumps(decoded)))


def compile_spec(
    model: str,
    system: str,
    backend: str,
    *,
    backend_version: str | None = None,
    tp: int = 1,
    attention_dp: int = 1,
    dcp_size: int | None = None,
    cp_tuple: str | None = None,
    moe_tp: int | None = None,
    moe_ep: int | None = None,
    nextn: int = 0,
    kv_block_size: int | None = None,
    systems_path: str | None = None,
    gemm_quant_mode: str | None = None,
    spec_method: str | None = None,
    draft_checkpoint: str | None = None,
    draft_config: dict | None = None,
    database_mode: str | None = None,
    pp_stage: bool = False,
) -> tuple[bytes, dict]:
    """Return (bincode spec bytes with systems_path cleared, metadata).

    ``pp_stage`` marks a PP1 compute spec compiled for PP stages at the stage-local TP/EP
    (docs/design/pp.md §3.2, §7): the spec bytes are the plain PP1 spec (this function never
    checks whole-model memory fit); the sidecar gains ``coverage_scope = "pp_stage"``.
    ``database_mode`` (SILICON | HYBRID) matches a coverage probe that needed HYBRID; unset,
    AISim's default applies. Neither option changes the output when left at its default.
    """
    if pp_stage and (cp_tuple is not None or attention_dp != 1 or nextn != 0 or spec_method is not None):
        raise ValueError("pp_stage compiles the plain PP1 compute spec (no CP, attention DP or speculation)")
    if cp_tuple is not None:
        from tools.aisim_probe.cp_artifact import (
            A4_EXTRA, capacity, compiler_options, compiler_row, decoded_identity, systems_digest,
            systems_manifest,
        )

        if not systems_path:
            raise ValueError("cp_tuple requires an explicit systems_path")
        row = compiler_row(cp_tuple)

        expected = compiler_options(row)
        supplied = dict(model=model, system=system, backend=backend, backend_version=backend_version,
                        tp=tp, moe_tp=moe_tp, moe_ep=moe_ep, dcp_size=dcp_size,
                        kv_block_size=kv_block_size)
        for key, value in expected.items():
            if supplied[key] != value:
                raise ValueError(f"cp_tuple {cp_tuple!r}: {key} must be {value!r}")
        if (attention_dp != 1 or nextn != 0 or
                any(value is not None for value in (gemm_quant_mode, spec_method, draft_checkpoint, draft_config))):
            raise ValueError(f"cp_tuple {cp_tuple!r}: unsupported compiler override")
        manifest = systems_manifest(systems_path, system)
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
        if cp_tuple is not None:
            spec["engine"]["extra"].update(A4_EXTRA)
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
            **({"database_mode": database_mode} if database_mode else {}),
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
        **({"cp_tuple": cp_tuple} if cp_tuple is not None else {}),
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
        **({"coverage_scope": "pp_stage"} if pp_stage else {}),
    }
    if cp_tuple is not None:
        from aisim_core import _native

        identity = decoded_identity(json.loads(_native.engine_spec_json_from_bincode(spec)), row)
        meta.update({
            **{key: row[key] for key in (
                "checkpoint", "checkpoint_revision", "gpu", "precision", "ep", "dcp", "pcp",
                "dcp_comm", "b_phys", "interleave",
            )},
            **identity,
            "bin_sha256": meta["spec_sha256"],
            "aisim_commit": row["artifact"]["aisim_commit"],
            "aisim_data_rev": row["artifact"]["aisim_data_rev"],
            "aisim_patches": row["patches"],
            "systems_digest": systems_digest(manifest),
            "capacity": capacity(row),
        })
    return bytes(spec), meta


def compile_cp_spec(cp_tuple: str, *, systems_path: str) -> tuple[bytes, dict]:
    """Compile and describe an audited MLA tuple using the pinned AISim environment."""
    from tools.aisim_probe.cp_artifact import compiler_options, compiler_row

    return compile_spec(**compiler_options(compiler_row(cp_tuple)),
                        cp_tuple=cp_tuple, systems_path=systems_path)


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
    parser.add_argument("--cp-tuple", help="compile a reviewed MLA tuple, including DCP1")
    parser.add_argument("--model")
    parser.add_argument("--system")
    parser.add_argument("--backend")
    parser.add_argument("--backend-version")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--attention-dp", type=int, default=1, help="attention data-parallel ranks (IL dp_attention: tp=1 here, IL tp = this)")
    parser.add_argument("--dcp-size", type=int)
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
    parser.add_argument("--database-mode", choices=["SILICON", "HYBRID"],
                        help="AISim database mode (default: AISim's); match the coverage probe's")
    parser.add_argument("--pp-stage", action="store_true",
                        help="PP1 compute spec for PP stages (pp.md §7): tags the sidecar coverage_scope")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.cp_tuple is not None:
        if any(getattr(args, key) != parser.get_default(key) for key in vars(args)
               if key not in {"cp_tuple", "systems_path", "out"}):
            parser.error("--cp-tuple derives compiler options from the registry")
        if not args.systems_path:
            parser.error("--cp-tuple requires --systems-path or AICONFIGURATOR_SYSTEMS_PATH")
        spec, meta = compile_cp_spec(args.cp_tuple, systems_path=args.systems_path)
    else:
        if not (args.model and args.system and args.backend):
            parser.error("--model, --system and --backend are required without --cp-tuple")
        spec, meta = compile_spec(
            args.model,
            args.system,
            args.backend,
            backend_version=args.backend_version,
            tp=args.tp,
            attention_dp=args.attention_dp,
            dcp_size=args.dcp_size,
            moe_tp=args.moe_tp,
            moe_ep=args.moe_ep,
            nextn=args.nextn,
            kv_block_size=args.kv_block_size,
            systems_path=args.systems_path,
            gemm_quant_mode=args.gemm_quant_mode,
            spec_method=args.spec_method,
            draft_checkpoint=args.draft_checkpoint,
            draft_config=json.loads(args.draft_config.read_text()) if args.draft_config else None,
            database_mode=args.database_mode,
            pp_stage=args.pp_stage,
        )
    args.out.write_bytes(spec)
    args.out.with_suffix(args.out.suffix + ".json").write_text(json.dumps(meta, indent=2) + "\n")
    json.dump(meta, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.exit(main())
