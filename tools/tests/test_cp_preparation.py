import tomllib
from pathlib import Path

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
