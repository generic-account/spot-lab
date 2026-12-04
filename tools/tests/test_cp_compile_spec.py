import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType

import pytest

from tools.aisim_probe.compile_spec import compile_cp_spec, compile_spec
from tools.aisim_probe.cp_artifact import (
    A4_EXTRA, capacity, compiler_row, decoded_identity, systems_digest, systems_manifest,
)
from tools.planner.cp_support import load_registry, row_digest

ROOT = Path(__file__).resolve().parents[2]
KIMI = "kimi-k2.5.h200_sxm.tp8.dcp"
GOLDENS = {1: (47146, 754336), 2: (47112, 1507584), 4: (47129, 3016256), 8: (47138, 6033664)}
ARTIFACTS = ROOT / "tools/planner/cp_artifacts"
PRE_ARTIFACT_ROW_DIGESTS = {
    1: "2eaab6a3b00c9eb903997c5dfe92d1005a4b23a5c93af7ab78c3664ff0f5cdcd",
    2: "852f70168499ab68c3b1e791e7dccfcecb900eb6d3f3bddd01d14985ee77e73d",
    4: "b52fe3d03ff79f2a79bcd8b01cc30ee04917957f210b8b7a18758f26f266bd6b",
    8: "2056b91ae5771a5c1908c2a7da7edb70f4776645bb08505ad3efcc8644f4a225",
}


@pytest.mark.parametrize("dcp", sorted(PRE_ARTIFACT_ROW_DIGESTS))
def test_final_cp_artifact_hash_and_stable_row_digest(dcp):
    row = compiler_row(KIMI + str(dcp))
    blob = (ARTIFACTS / f"{row['id']}.bin").read_bytes()
    assert hashlib.sha256(blob).hexdigest() == row["artifact"]["bin_sha256"]
    assert row["artifact"]["systems_digest"]
    assert row_digest(row) == row["row_digest"] == PRE_ARTIFACT_ROW_DIGESTS[dcp]


@pytest.fixture
def fake_aisim(monkeypatch):
    core = ModuleType("aisim_core")
    core.engine_spec_bincode_from_json = str.encode
    core._native = ModuleType("aisim_core._native")
    core._native.engine_spec_json_from_bincode = bytes.decode
    engine = ModuleType("aisim_core.sdk.engine")

    def compile_engine(model, system, backend, backend_version, **options):
        dcp = options.get("dcp_size")
        module = {"name": "mla", "dcp_size": dcp, "kv_cache_dtype": "bfloat16",
                  "fmha_quant_mode": "bfloat16", "gemm_quant_mode": "bfloat16"}
        companions = [
            {"Nccl": {"name": f"mla_dcp_{suffix}", "num_gpus": dcp, "operation": operation}}
            for suffix, operation in (
                ("q_all_gather", "all_gather"), ("lse_all_gather", "all_gather"),
                ("out_reduce_scatter", "reduce_scatter"),
            )
        ] + [{"Elementwise": {"name": "mla_dcp_lse_correct"}}] if dcp else []
        return core.engine_spec_bincode_from_json(json.dumps({
            "engine": {
                "model_name": model, "system_name": system, "backend": backend,
                "backend_version": backend_version, "systems_path": options["systems_path"],
                "fpm_parquet_path": None, "forward_model": "op_level",
                "dcp_size": dcp, "cp_size": 1, "kv_block_size": options["kv_block_size"],
                "extra": {"existing": "identity"}, "tp_size": options["tp_size"],
                "pp_size": 1, "attention_dp_size": options["attention_dp_size"],
                "moe_tp_size": options["moe_tp_size"], "moe_ep_size": options["moe_ep_size"],
                "kv_cache_dtype": "bfloat16", "weight_dtype": "bfloat16", "moe_dtype": "int4",
            },
            "context_ops": [{"Fallback": {"name": "fallback", "fallback": [],
                                         "primary": {"MlaModuleContext": module}}}],
            "generation_ops": [{"MlaModuleGeneration": module}, *companions],
        }))

    engine.compile_engine = compile_engine
    monkeypatch.setitem(sys.modules, "aisim_core", core)
    monkeypatch.setitem(sys.modules, "aisim_core.sdk.engine", engine)


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "systems"
    for name in (
        "data/h200_sxm/vllm/0.32.0/INCOMPLETE.txt",
        "data/h200_sxm/mla/vllm/0.32.0/reuse.yaml",
        "data/h200_sxm/mla/vllm/0.31.0/mla_generation_module_perf.parquet",
        "data/h200_sxm/mla/sglang/0.5.10/mla_context_module_perf.parquet",
        "data/h200_sxm/comm/nccl/2.26.2/nccl_perf.parquet",
        "data/h200_sxm/nccl/2.26.2/nccl_perf.parquet",
        "data/other/ignored.parquet",
    ):
        file = root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(name if file.name != "reuse.yaml" else (
            'reuse: [{table: mla_generation_module_perf, from_version: "0.31.0", '
            'reason: test, approved_by: test}]\n'
        ))
    (root / "h200_sxm.yaml").write_text("data_dir: data/h200_sxm\nmisc: {nccl_version: '2.26.2'}\n")
    return root


def test_legacy_extra_and_dcp_default(fake_aisim):
    args = ("model", "h200_sxm", "vllm")
    implicit = compile_spec(*args)
    assert compile_spec(*args, dcp_size=1) == implicit
    for value in (None, 2):
        spec, _ = compile_spec(*args, dcp_size=value)
        assert json.loads(spec)["engine"]["extra"] == {"existing": "identity"}


@pytest.mark.parametrize("dcp", GOLDENS)
def test_capacity_golden_and_cp_compiler_keys(dcp, fake_aisim, tree):
    assert {row["dcp"] for key, row in load_registry().rows().items() if key.startswith(KIMI)} == GOLDENS.keys()
    blob, meta = compile_cp_spec(KIMI + str(dcp), systems_path=str(tree))
    decoded = json.loads(blob)
    assert decoded["engine"]["extra"] == {
        "existing": "identity", "spotlab.mla_vllm_partition": "1", "spotlab.mla_decode_threshold": "512",
    }
    assert decoded["engine"]["dcp_size"] == (dcp if dcp > 1 else None)
    assert decoded["engine"]["systems_path"] is None
    assert meta["aisim_patches"] == ["A1", "A4"]
    assert meta["cp_tuple"] == KIMI + str(dcp)
    assert meta["bin_sha256"] == hashlib.sha256(blob).hexdigest()
    assert meta["systems_digest"] == systems_digest(systems_manifest(tree, "h200_sxm"))
    cap = meta["capacity"]
    assert (cap["kv_blocks"], cap["tokens_per_replica"]) == GOLDENS[dcp]
    assert cap["weights_bytes"] == 77_124_904_416
    free = (151_397_597_184 * 9 // 10 - cap["weights_bytes"] - 1_879_048_192
            - 3_758_096_384 - 411_041_792 - cap["dcp_workspace_bytes"])
    assert cap["free_kv_bytes"] == free
    assert cap["kv_blocks"] == free // (16 * 61 * 576 * 2)
    assert cap["b_sched"] == 16 * dcp


@pytest.mark.parametrize(("key", "value"), [
    ("fpm_parquet_path", "/external.parquet"), ("forward_model", "fpm"),
    ("systems_path", "/external"), ("dcp_size", 8), ("cp_size", 2),
    ("moe_ep_size", 4), ("kv_cache_dtype", "fp8"), ("extra", {}),
])
def test_decoded_artifact_rejects_mismatches(key, value, fake_aisim, tree):
    row = compiler_row(KIMI + "2")
    blob, _ = compile_cp_spec(row["id"], systems_path=str(tree))
    spec = json.loads(blob)
    spec["engine"][key] = value
    with pytest.raises(ValueError, match=key):
        decoded_identity(spec, row)


def test_decoded_collectives_and_nested_ops(fake_aisim, tree):
    row = compiler_row(KIMI + "2")
    blob, _ = compile_cp_spec(row["id"], systems_path=str(tree))
    spec = json.loads(blob)
    spec["context_ops"][0]["Fallback"]["primary"]["MlaModuleContext"]["dcp_size"] = 8
    with pytest.raises(ValueError, match="dcp_size"):
        decoded_identity(spec, row)
    spec = json.loads(blob)
    spec["generation_ops"][3]["Nccl"]["name"] = "mla_dcp_out_all_to_all"
    with pytest.raises(ValueError, match="DCP companion ops"):
        decoded_identity(spec, row)


@pytest.mark.parametrize("tuple_id", ["missing", "deepseek-v3.h200_sxm.tp8.dcp1"])
def test_compiler_requires_eligible_tuple(tuple_id, tree):
    with pytest.raises(ValueError, match="unknown or excluded"):
        compile_cp_spec(tuple_id, systems_path=str(tree))


def test_closure_layout_and_relocation(tree, tmp_path):
    manifest = systems_manifest(tree, "h200_sxm")
    expected_paths = sorted([
        "h200_sxm.yaml", "perf_data_reuse_manifest.yaml",
        *(path.relative_to(tree).as_posix() for path in tree.glob("data/h200_sxm/**/*") if path.is_file()),
    ])
    assert [entry[0] for entry in manifest] == expected_paths
    assert ["perf_data_reuse_manifest.yaml", "absent"] in manifest
    for path, *value in manifest:
        if value != ["absent"]:
            payload = (tree / path).read_bytes()
            assert value == [len(payload), hashlib.sha256(payload).hexdigest()]
    relocated = shutil.copytree(tree, tmp_path / "relocated")
    assert systems_manifest(relocated, "h200_sxm") == manifest
    (relocated / "perf_data_reuse_manifest.yaml").write_text("{}")
    assert systems_digest(systems_manifest(relocated, "h200_sxm")) != systems_digest(manifest)
    comm = tree / "data/h200_sxm/comm/nccl/2.26.2/nccl_perf.parquet"
    comm.write_bytes(b"x" * comm.stat().st_size)
    assert systems_digest(systems_manifest(tree, "h200_sxm")) != systems_digest(manifest)


@pytest.mark.parametrize("version", ["/tmp/donor", "..", "../donor", "sub/donor", r"sub\donor"])
def test_closure_rejects_unsafe_reuse_donor(tree, version):
    reuse = tree / "data/h200_sxm/mla/vllm/0.32.0/reuse.yaml"
    reuse.write_text(
        f"reuse: [{{table: mla_generation_module_perf, from_version: '{version}', "
        "reason: test, approved_by: test}]\n"
    )
    with pytest.raises(ValueError, match=r"reuse\[0\]\.from_version"):
        systems_manifest(tree, "h200_sxm")


def test_closure_hashes_declared_reuse_donor(tree):
    before = systems_digest(systems_manifest(tree, "h200_sxm"))
    donor = tree / "data/h200_sxm/mla/vllm/0.31.0/mla_generation_module_perf.parquet"
    donor.write_bytes(b"x" * donor.stat().st_size)
    assert systems_digest(systems_manifest(tree, "h200_sxm")) != before


@pytest.mark.parametrize("data_dir", ["/tmp", "../external"])
def test_closure_rejects_external_data_dir(tree, data_dir):
    (tree / "h200_sxm.yaml").write_text(f"data_dir: {data_dir}\n")
    with pytest.raises(ValueError, match="data_dir"):
        systems_manifest(tree, "h200_sxm")


@pytest.fixture
def native():
    python = os.environ.get("AISIM_PYTHON")
    systems = os.environ.get("AICONFIGURATOR_SYSTEMS_PATH")
    if not (python and systems):
        pytest.skip("set AISIM_PYTHON and AICONFIGURATOR_SYSTEMS_PATH for pinned native checks")

    def run(code, *args):
        return json.loads(subprocess.check_output(
            [python, "-I", "-c", code, str(ROOT), systems, *args],
            env={**os.environ, "AISIM_DATA_OFFLINE": "1"}, text=True, timeout=60,
        ))

    return run


def test_existing_compiled_specs_are_byte_identical(native):
    assert native("""
import json
from pathlib import Path
import sys
from aisim_core import _native

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from tools.aisim_probe.compile_spec import compile_spec

matches = {}
for name in ("llama", "kimi", "deepseek"):
    existing = (root / f"spotlab/tests/fixtures/cp_a4/{name}.bin").read_bytes()
    engine = json.loads(_native.engine_spec_json_from_bincode(existing))["engine"]
    actual, _ = compile_spec(
        engine["model_name"], engine["system_name"], engine["backend"],
        backend_version=engine["backend_version"], tp=engine["tp_size"],
        moe_tp=engine["moe_tp_size"], moe_ep=engine["moe_ep_size"],
        kv_block_size=engine["kv_block_size"], systems_path=sys.argv[2],
    )
    matches[name] = actual == existing
print(json.dumps(matches))
""") == {"llama": True, "kimi": True, "deepseek": True}


def test_native_cp_decoded_keys_and_comm_closure(native):
    results = native("""
import json
import sys
sys.path.insert(0, sys.argv[1])
from aisim_core import _native
from tools.aisim_probe.compile_spec import compile_cp_spec
from tools.aisim_probe.cp_artifact import systems_manifest

results = {}
for dcp in (1, 2, 4, 8):
    blob, meta = compile_cp_spec(f"kimi-k2.5.h200_sxm.tp8.dcp{dcp}", systems_path=sys.argv[2])
    engine = json.loads(_native.engine_spec_json_from_bincode(blob))["engine"]
    results[dcp] = [engine["extra"], engine["dcp_size"], meta["capacity"]["kv_blocks"]]
results["nccl"] = any(path.startswith("data/h200_sxm/comm/nccl/") and path.endswith("nccl_perf.parquet")
                      for path, *_ in systems_manifest(sys.argv[2], "h200_sxm"))
print(json.dumps(results))
""")
    assert results.pop("nccl")
    assert results == {str(d): [A4_EXTRA, d if d > 1 else None, GOLDENS[d][0]] for d in GOLDENS}


@pytest.mark.parametrize("dcp", sorted(PRE_ARTIFACT_ROW_DIGESTS))
def test_final_cp_artifact_clean_recompile(native, tmp_path, dcp):
    row = compiler_row(KIMI + str(dcp))
    out = tmp_path / "compiled.bin"
    digests = native("""
import json
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from tools.aisim_probe.compile_spec import compile_cp_spec

blob, meta = compile_cp_spec(sys.argv[3], systems_path=sys.argv[2])
Path(sys.argv[4]).write_bytes(blob)
print(json.dumps({key: meta[key] for key in ("bin_sha256", "systems_digest")}))
""", row["id"], str(out))
    assert out.read_bytes() == (ARTIFACTS / f"{row['id']}.bin").read_bytes()
    assert digests == {key: row["artifact"][key] for key in ("bin_sha256", "systems_digest")}


def test_aisim_gpu_block_count_disagrees(native):
    observed = native("""
import json
import sys
from aisim.capacity import estimate_num_gpu_blocks

counts = {}
for dcp in (2, 8):
    counts[dcp] = estimate_num_gpu_blocks(
        backend_name="vllm", backend_version="0.32.0", system="h200_sxm",
        model_path="moonshotai/Kimi-K2.5", tp_size=8, moe_tp_size=1, moe_ep_size=8,
        dcp_size=dcp, block_size=16, max_num_batched_tokens=8192, systems_path=sys.argv[2],
    )
print(json.dumps(counts))
""")
    assert observed == {"2": 104819, "8": 419276}
    for d in (2, 8):
        cap = capacity(compiler_row(KIMI + str(d)))
        assert cap["kv_blocks"] == cap["free_kv_bytes"] // (16 * 61 * 576 * 2)
        assert cap["kv_blocks"] != observed[str(d)]
