import json
import sys
from types import ModuleType

from tools.aisim_probe.compile_spec import compile_spec


def test_dcp1_compiles_to_omitted_dcp_bytes(monkeypatch):
    core = ModuleType("aisim_core")
    core.engine_spec_bincode_from_json = str.encode
    engine = ModuleType("aisim_core.sdk.engine")

    def compile_engine(*_, **kwargs):
        return core.engine_spec_bincode_from_json(json.dumps({
            "engine": {"extra": {}, "dcp_size": kwargs.get("dcp_size")},
        }))

    engine.compile_engine = compile_engine
    monkeypatch.setitem(sys.modules, "aisim_core", core)
    monkeypatch.setitem(sys.modules, "aisim_core.sdk.engine", engine)
    for flagged in (False, True):
        args = ("model", "h200_sxm", "vllm")
        implicit = compile_spec(*args, mla_vllm_partition=flagged)
        assert compile_spec(*args, dcp_size=1, mla_vllm_partition=flagged) == implicit
        spec, meta = compile_spec(*args, dcp_size=2, mla_vllm_partition=flagged)
        assert json.loads(spec)["engine"]["dcp_size"] == meta["dcp_size"] == 2
