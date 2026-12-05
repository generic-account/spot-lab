"""Shared records for coverage reports and the planner's legacy readers."""

SCHEMA = "timing.coverage.v2"


def _point_buckets(points, ctx_key, phase, batch1_only=False):
    by_ctx = {}
    for point in points or []:
        if batch1_only and point.get("batch", 1) != 1:
            continue
        ctx = int(point[ctx_key])
        silicon = (point.get("fractions") or {}).get("silicon", 0.0)
        by_ctx[ctx] = min(by_ctx.get(ctx, 1.0), silicon)
    buckets, prev = [], 0
    for ctx in sorted(by_ctx):
        buckets.append({"phase": phase, "context": [prev + 1, ctx], "silicon_frac": by_ctx[ctx]})
        prev = ctx
    return buckets


def coverage_entry(row, *, long_context=False):
    """Normalize a probe part or legacy report row, preserving planner order and defaults."""
    entry = dict(row)
    key = {name: entry.pop(name) for name in (
        "model", "gpu", "backend", "backend_version", "tp", "ep", "pp", "kv_block_size",
    ) if name in entry}
    compile_info = entry.get("compile") or {}
    if long_context:
        key.update(precision="checkpoint", database_mode=entry.pop("database_mode", None), nextn=0)
        entry.update(spec_path=None, compiles=key["database_mode"] is not None,
                     worker_types=None, mixed_ops_supported=None)
        if "provenance_by_context" in entry:
            entry["provenance_by_context"] = [
                {**bucket, "silicon_frac": float(bucket["silicon_frac"])}
                for bucket in entry["provenance_by_context"]
            ]
    else:
        old_key = entry.pop("key", None) or {}
        for name in ("nextn", "spec_method", "draft_checkpoint"):
            key[name] = entry.pop(name, None) or old_key.get(name)
        key["precision"] = entry.pop("precision")
        key["database_mode"] = compile_info.get("database_mode")
        legacy_digest = compile_info.get("spec_sha256")
        entry.setdefault("spec_path", f"{legacy_digest}.bin" if legacy_digest is not None else None)
        if "spec_sha256" in compile_info:
            entry["compile"] = {k: v for k, v in compile_info.items() if k != "spec_sha256"}
            entry["compile"]["probe_sha256_16"] = legacy_digest
        entry.update(
            compiles=bool(compile_info.get("ok")),
            mixed_ops_supported=(entry.get("mixed") or {}).get("supported"),
            provenance_by_context=(
                _point_buckets(entry.get("prefill_points"), "isl", "prefill", batch1_only=True)
                + _point_buckets(entry.get("decode_points"), "context", "decode")
            ),
        )
    entry["key"] = key
    return entry
