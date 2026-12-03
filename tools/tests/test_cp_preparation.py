import json
import subprocess
import sys
import tomllib
from pathlib import Path

from tools.planner.catalog import load_il_model, load_registry
from tools.validation.cp import m1_grid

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


def test_support_rows_are_per_instance_and_unmeasured():
    data = tomllib.loads((ROOT / "tools/planner/cp_support.toml").read_text())
    assert (data["schema"], data["engine"], data["engine_version"]) == (
        "cp_support.v1", "vllm", "0.32.0",
    )
    rows = data["tuple"]
    assert len({row["id"] for row in rows}) == len(rows)
    assert all(row["launch"] == {"status": "none", "log_sha256": "", "date": ""}
               for row in rows)
    assert all(len(row["checkpoint_revision"]) == 40 and row["evidence"] for row in rows)
    assert {(row["instance_types"][0], row["dcp"]) for row in rows
            if row["status"] == "source_checked"} == {
        (instance, dcp)
        for instance in ("p5.48xlarge", "p5en.48xlarge", "g6e.48xlarge")
        for dcp in (1, 2)
    }
    assert {row["dcp"] for row in rows if row["checkpoint"] == "moonshotai/Kimi-K2.5"
            and row["status"] == "excluded"} == {2, 4, 8}
    assert all(row["status"] == "excluded" for row in rows
               if row["gpu"] == "rtx_pro_6000_server")


def test_grid_reports_integer_boundaries_and_capacity_only_cells():
    grid = m1_grid.build_grid(196, 196)
    decode = {(row["decode_kv"], row["decode_batch"]): row for row in grid["cells"]
              if row["kind"] == "decode"}
    assert len(decode) == 24
    assert decode[1024, 2]["classification"] == "shared"
    assert decode[1024, 2]["checks"]["1"]["blocks_required"] == 130
    assert decode[1024, 4]["classification"] == "dcp2_only"
    assert decode[1024, 8]["classification"] == "infeasible"
    assert decode[1024, 8]["checks"]["2"]["reasons"] == ["usable_blocks"]
    assert grid["decode_max_batch"]["1024"] == {"1": 3, "2": 5}
    assert grid["decode_max_batch"]["256000"] == {"1": 0, "2": 0}
    assert grid["tuples"]["1"]["usable_blocks"] == 195
    assert m1_grid.build_grid(195, 196)["decode_max_batch"]["1024"]["1"] == 2
    assert m1_grid.build_grid(65, 33)["cells"][0]["classification"] == "infeasible"
    reverse = m1_grid.build_grid(66, 33)
    assert reverse["cells"][0]["classification"] == "dcp1_only"


def test_prefill_grid_and_mixed_memory_checked_per_request():
    grid = m1_grid.build_grid(10000, 10000)
    cold = [row["prefill_tokens"] for row in grid["cells"] if row["kind"] == "cold"]
    assert cold == [2048, 16384, 65536]
    warm = [row for row in grid["cells"] if row["kind"] == "warm"]
    assert len(warm) == 4
    mixed = [row for row in grid["cells"] if row["kind"] == "mixed"]
    keys = {(row["prefix"], row["prefill_tokens"], row["decode_batch"]) for row in mixed}
    assert len(keys) == len(mixed)
    first = mixed[0]
    assert first["decode_kv"] == 32768
    assert first["checks"]["1"]["blocks_required"] == 2049 + 2177
    assert first["checks"]["2"]["blocks_required"] == 1025 + 1089
    assert all(row["classification"] == "shared" for row in mixed)
    assert (131072, 16384, 16) not in keys

    full_grid = m1_grid.build_grid(1_000_000, 1_000_000)
    assert full_grid["runtime_estimate"]["shared_cells_per_tuple"] == 55
    assert full_grid["runtime_estimate"]["session_minutes"] <= 180


def test_grid_cli_writes_manifest_and_rejects_counts_without_null_block(tmp_path):
    output = tmp_path / "grid.json"
    cmd = [sys.executable, "-I", str(ROOT / "tools/validation/cp/m1_grid.py"),
           "--output", str(output), "--dcp1-blocks", "65", "--dcp2-blocks"]
    subprocess.run([*cmd, "33"], check=True)
    assert json.loads(output.read_text()) == m1_grid.build_grid(65, 33)
    for invalid in ("0", "-1"):
        result = subprocess.run([*cmd, invalid], capture_output=True, text=True)
        assert result.returncode == 2
        assert "reserved null block" in result.stderr
