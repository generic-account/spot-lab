import hashlib
import json
import re
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

from tools.planner.catalog import load_il_model, load_registry

ROOT = Path(__file__).resolve().parents[2]
MODEL = "qwen3-235b-2507-fp8"


def test_qwen_model_kv_geometry():
    entry = load_registry(ROOT / "tools/planner/registry.toml")["models"][MODEL]
    model = load_il_model(ROOT / entry["il_toml"])
    assert entry["precision"] == {"fp8": "checkpoint"}
    assert model.max_seq_len == 262144
    assert model.attn_heads == [64]
    assert model.kv_heads == [4]
    assert model.kv_bytes(1) == 192512
    # The AIC values are bytes per logical token per rank after DCP striping.
    for dcp, aic_bytes in ((1, 48128), (2, 24064)):
        assert model.kv_bytes(1) / model.kv_heads[0] == aic_bytes * dcp


# §6 binding classes. Metadata is validated separately from binding keys.
ARTIFACT_KEYS = {
    "checkpoint", "checkpoint_revision", "precision", "gpu", "tp", "ep",
    "dcp", "pcp", "kv_dtype", "dcp_comm", "patches", "artifact",
}
RUN_KEYS = {"instance_types", "role", "b_phys", "interleave", "prefix_caching"}
LAUNCH_KEYS = {"engine_version", "backend", "runner", "connector", "launch_env"}
METADATA_KEYS = {"id", "row_digest", "launch", "status", "evidence"}
DIGEST_EXCLUSIONS = {"row_digest", "launch", "status", "evidence"}
DIRECT_GATHERS_OFF = {
    "VLLM_USE_DIRECT_DCP_Q_GATHER": "0",
    "VLLM_USE_DIRECT_DCP_KV_GATHER": "0",
}
UNMEASURED_LAUNCH = {
    "status": "none",
    "log_sha256": "",
    "config_dump_sha256": "",
    "date": "",
    "m1_records": [],
}


def row_digest(row):
    payload = {key: value for key, value in row.items() if key not in DIGEST_EXCLUSIONS}
    if isinstance(payload.get("artifact"), dict):
        # cp.md §6 / schemas.md: the trusted artifact digests keep their keys but hash as "".
        payload["artifact"] = {**payload["artifact"], "bin_sha256": "", "systems_digest": ""}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def test_support_rows_match_rev_8_1_schema():
    data = tomllib.loads((ROOT / "tools/planner/cp_support.toml").read_text())
    assert set(data) == {"schema", "engine", "engine_version", "tuple"}
    assert (data["schema"], data["engine"], data["engine_version"]) == (
        "cp_support.v1", "vllm", "0.32.0",
    )

    rows = data["tuple"]
    assert len({row["id"] for row in rows}) == len(rows)
    coverage = {}
    for row in rows:
        row_id = row["id"]
        artifact_keys = ARTIFACT_KEYS.copy()
        launch_keys = LAUNCH_KEYS - {"engine_version"}  # registry-level launch binding
        if row["backend"] == "FLASH_ATTN_MLA":
            launch_keys.add("mla_prefill_backend")
        elif row["backend"] == "FLASH_ATTN":
            artifact_keys.add("dcp_skip_rule")
            launch_keys.add("fa_version")
        else:
            assert row["backend"] == "B12X" and row["status"] == "excluded", row_id
        classes = (artifact_keys, RUN_KEYS, launch_keys, METADATA_KEYS)
        assert set(row) == set.union(*classes), row_id
        assert len(row) == sum(map(len, classes)), row_id

        assert row["launch"] == UNMEASURED_LAUNCH, row_id
        assert re.fullmatch(r"[0-9a-f]{40}", row["checkpoint_revision"]), row_id
        assert row["evidence"] and all(isinstance(ref, str) and ref for ref in row["evidence"])
        for ref in row["evidence"]:
            url = urlsplit(ref)
            if url.netloc == "github.com" and url.path.startswith("/vllm-project/vllm/"):
                assert url.path.startswith("/vllm-project/vllm/blob/v0.32.0/vllm/"), ref
            elif url.netloc == "raw.githubusercontent.com" and url.path.startswith(
                    "/vllm-project/vllm/"):
                assert url.path.startswith("/vllm-project/vllm/v0.32.0/vllm/"), ref
            elif not url.scheme:
                path = Path(url.path)
                assert not path.is_absolute() and (ROOT / path).is_file(), ref
        artifact = row["artifact"].copy()
        assert bool(artifact["bin_sha256"]) == bool(artifact["systems_digest"]), row_id
        for key in ("bin_sha256", "systems_digest"):
            assert re.fullmatch(r"(?:[0-9a-f]{64})?", artifact.pop(key)), row_id
        assert artifact == {
            "aisim_commit": "8d4c500a",
            "aisim_data_rev": "c231f32b",
            "aisim_system": row["gpu"],
            "aisim_backend": "vllm",
            "aisim_backend_version": "0.32.0",
        }, row_id
        assert row["row_digest"] == row_digest(row), row_id
        assert row["row_digest"] == row_digest({
            **row, "launch": {}, "status": "launch_verified", "evidence": ["edited"],
        }), row_id

        for key in ("tp", "ep", "dcp", "pcp", "interleave", "b_phys"):
            assert type(row[key]) is int, (row_id, key)
        assert row["tp"] == row["ep"] == 8 and row["pcp"] == row["interleave"] == 1, row_id
        assert (row["role"], row["runner"], row["connector"]) == ("aggregated", "v1", "none")
        assert row["kv_dtype"] == "bfloat16" and row["dcp_comm"] == "ag_rs", row_id
        assert row["prefix_caching"] is True, row_id
        assert len(row["instance_types"]) == 1, row_id
        key = (row["checkpoint"], row["gpu"], row["instance_types"][0])
        widths = coverage.setdefault(key, set())
        assert row["dcp"] not in widths, row_id
        widths.add(row["dcp"])

        if row["checkpoint"] in {"moonshotai/Kimi-K2.5", "deepseek-ai/DeepSeek-V3"}:
            assert row["backend"] == "FLASH_ATTN_MLA", row_id
            assert row["mla_prefill_backend"] == "FLASH_ATTN" and row["b_phys"] == 16, row_id
            assert row["launch_env"] == DIRECT_GATHERS_OFF and row["patches"] == ["A1", "A4"]
            assert "docs/design/cp_mla_audit.md" in row["evidence"], row_id
            assert any("/vllm/platforms/interface.py#" in ref for ref in row["evidence"]), row_id
            expected = (
                ("int4-experts", "source_checked")
                if row["checkpoint"] == "moonshotai/Kimi-K2.5" else ("fp8", "excluded")
            )
            assert (row["precision"], row["status"]) == expected, row_id
        else:
            assert row["precision"] == "fp8" and row["patches"] == ["A1", "A3"], row_id
            assert row["launch_env"] == {}, row_id
            if row["gpu"] == "rtx_pro_6000_server":
                assert (row["backend"], row["b_phys"], row["status"]) == ("B12X", 128, "excluded")
            else:
                assert (row["backend"], row["b_phys"], row["status"]) == (
                    "FLASH_ATTN", 16, "source_checked",
                )
                assert row["dcp_skip_rule"] == "max_context_zero", row_id
                assert type(row["fa_version"]) is int, row_id
                assert row["fa_version"] == (2 if row["gpu"] == "l40s" else 3), row_id

    qwen = "Qwen/Qwen3-235B-A22B-Instruct-2507-FP8"
    assert coverage == {
        ("moonshotai/Kimi-K2.5", "h200_sxm", "p5en.48xlarge"): {1, 2, 4, 8},
        ("deepseek-ai/DeepSeek-V3", "h200_sxm", "p5en.48xlarge"): {1, 2},
        (qwen, "h100_sxm", "p5.48xlarge"): {1, 2},
        (qwen, "h200_sxm", "p5en.48xlarge"): {1, 2},
        (qwen, "l40s", "g6e.48xlarge"): {1, 2},
        (qwen, "rtx_pro_6000_server", "g7e.48xlarge"): {2},
    }
