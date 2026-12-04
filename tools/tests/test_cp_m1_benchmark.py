import builtins
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from tools.validation.cp import m1_benchmark, m1_grid
from tools.validation.cp.m1_benchmark import Benchmark, engine_args


def test_pinned_engine_args():
    planned = m1_grid.build_grid()["tuples"]["2"]
    args = engine_args(2, planned)
    assert args["max_num_batched_tokens"] == planned["max_num_scheduled_tokens"]
    assert args["attention_config"] == {"backend": "FLASH_ATTN_MLA",
                                        "mla_prefill_backend": "FLASH_ATTN"}
    assert args["scheduler_reserve_full_isl"] and args["enable_prefix_caching"]
    assert args["disable_log_stats"] is False
    assert args["speculative_config"] is None
    assert args["long_prefill_token_threshold"] == 0


def test_mixed_steps_submit_fresh_one_token_prefills():
    class Engine:
        def __init__(self):
            self.scheduler = NS(schedule=self.schedule)
            self.engine_core = NS(engine_core=NS(scheduler=self.scheduler))
            self.queue = {}
            self.prompts = {}
            self.decode_past = None
            self.decode_id = None

        def add_request(self, request_id, prompt, params):
            tokens = prompt["prompt_token_ids"]
            self.prompts[request_id] = tokens
            self.queue[request_id] = params["max_tokens"]
            if params["max_tokens"] > 1:
                self.decode_id = request_id
            return request_id

        def has_unfinished_requests(self):
            return bool(self.queue)

        def schedule(self, throttle_prefills=False):
            assert throttle_prefills is True
            return self.next_schedule

        def step(self):
            tokens = {}
            new = []
            cached = NS(req_ids=[], num_computed_tokens=[])
            outputs = []
            for req, remaining in list(self.queue.items()):
                prompt_len = len(self.prompts[req])
                if req != self.decode_id:
                    hit = 32 if self.decode_past is not None and prompt_len == 96 else 0
                    tokens[req] = prompt_len - hit
                    new.append(NS(req_id=req, num_computed_tokens=hit))
                elif self.decode_past is None:
                    self.decode_past = prompt_len
                else:
                    tokens[req] = 1
                    cached.req_ids.append(req)
                    cached.num_computed_tokens.append(self.decode_past)
                    self.decode_past += 1
                outputs.append(NS(request_id=req, outputs=[NS(token_ids=[1])],
                                  finished=remaining == 1, num_cached_tokens=32))
                if remaining == 1:
                    del self.queue[req]
                else:
                    self.queue[req] -= 1
            self.next_schedule = NS(scheduled_new_reqs=new, scheduled_cached_reqs=cached,
                                    num_scheduled_tokens=tokens)
            self.scheduler.schedule(True)
            return outputs

    engine = Engine()
    bench = Benchmark(engine, lambda **params: params)
    cell = {"id": "mixed", "decode": [1024], "prefills": [[32, 64]]}
    grid = {"w": 1, "h_steps": 2, "prefix_alignment": 32}
    result = bench.run_cell(cell, grid, 1, m1_grid.Limits(100, 16), None)
    assert result["executed"], result
    first, second, third = [next(req for req, row in step["scheduled_batch"].items() if row[1] == 64)
                            for step in result["steps"]]
    assert len({first, second, third}) == 3
    assert engine.prompts[first][:32] == engine.prompts[second][:32] == engine.prompts[third][:32]
    assert engine.prompts[first][32:] != engine.prompts[second][32:]
    assert [step["measured"] for step in result["steps"]] == [False, True, True]


def test_schedule_capture_forwards_keyword_argument():
    output = object()

    def schedule(throttle_prefills=False):
        assert throttle_prefills
        return output

    scheduler = NS(schedule=schedule)
    engine = NS(engine_core=NS(engine_core=NS(scheduler=scheduler)))
    bench = Benchmark(engine, None)
    assert scheduler.schedule(throttle_prefills=True) is bench.schedule_output is output


def effective_dump():
    return {
        "cache_config": {"num_gpu_blocks": 123, "b_sched": 32},
        "model_config": {"max_model_len": 256000},
        "scheduler_config": {
            "max_num_seqs": 30,
            "max_num_batched_tokens": 32768,
            "max_num_scheduled_tokens": 16000,
            "long_prefill_token_threshold": 1024,
            "long_prefill_token_threshold_adaptive": True,
        },
        "attention_workers": [],
    }


def test_limits_from_effective_dump():
    assert m1_grid.Limits.from_dump(effective_dump()) == m1_grid.Limits(
        123, 32, 256000, 30, 16000, 1024, True)


@pytest.mark.parametrize("dcp,shared_executes", [(1, True), (2, True), (2, False)])
def test_main_sets_env_before_import_and_records_capacity(
        monkeypatch, tmp_path, dcp, shared_executes):
    grid = m1_grid.build_grid()
    grid_path, output = tmp_path / "grid.json", tmp_path / "output"
    grid_path.write_text(json.dumps(grid))
    monkeypatch.setattr(sys, "argv", [
        "m1_benchmark", "--dcp", str(dcp), "--grid", str(grid_path), "--output", str(output),
    ])
    expected_env = dict(m1_grid.LAUNCH_ENV, VLLM_USE_V2_MODEL_RUNNER="0",
                        VLLM_ENABLE_V1_MULTIPROCESSING="0")
    for key in (*expected_env, "VLLM_LOGGING_LEVEL"):
        monkeypatch.setenv(key, "before")
    real_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        if name == "vllm":
            assert {key: os.environ[key] for key in expected_env} == expected_env
            return NS(LLM=lambda **_: NS(llm_engine=None), SamplingParams=None)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    monkeypatch.setattr(m1_benchmark, "version", lambda _: m1_benchmark.VERSION)
    dump = effective_dump()
    dump["cache_config"]["b_sched"] = grid["tuples"][str(dcp)]["b_sched"]
    monkeypatch.setattr(m1_benchmark, "effective_config", lambda *_: dump)

    def run_cell(cell, *_):
        return {"cell_id": cell["id"],
                "executed": shared_executes and cell["classification"] == "shared"}

    monkeypatch.setattr(m1_benchmark, "Benchmark", lambda *_: NS(run_cell=run_cell))
    if shared_executes:
        m1_benchmark.main()
    else:
        with pytest.raises(SystemExit, match="required M1 cells"):
            m1_benchmark.main()
    records = [json.loads(line) for line in (output / "cells.jsonl").read_text().splitlines()]
    classifications = {"shared"} if dcp == 1 else {"shared", "dcp2_only"}
    assert [r["cell_id"] for r in records] == [
        cell["id"] for cell in grid["cells"] if cell["classification"] in classifications]


def test_m1_record_schema():
    path = Path(m1_benchmark.__file__).with_name("m1_record.schema.json")
    schema = json.loads(path.read_text())
    split = schema["$defs"]["step"]["properties"]["attention_split"]
    assert split["additionalProperties"] is False
    assert set(split["required"]) == {"decode_rows", "prefill_rows"}


def test_m1_record_schema_validation():
    jsonschema = pytest.importorskip("jsonschema")
    path = Path(m1_benchmark.__file__).with_name("m1_record.schema.json")
    schema = json.loads(path.read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    validate = jsonschema.Draft202012Validator(schema).validate
    split = {"decode_rows": 1, "prefill_rows": 0}
    step = dict(step=0, measured=True, step_time_ms=1.0, scheduled_batch={"r": [32, 1]},
                num_cached_tokens=[32], stripe_sum=33, attention_split=split)
    measurement = dict(cell_id="m1-000", executed=True, num_gpu_blocks=10, steps=[step])
    result = dict(predicted_step_time_ms=[1.0], measurement=measurement, verdict="pass")
    digest = "a" * 64
    launch = dict(row_digest=digest, effective_config_sha256=digest, launch_log_sha256=digest,
                  artifact=dict(bin_sha256=digest, systems_digest=digest,
                                aisim_commit="8d4c500a", aisim_data_rev="c231f32b",
                                patches=["A1", "A4"]))
    record = dict(schema="m1_record.v1", pair=["dcp1", "dcp2"], grid_sha256=digest,
                  spotlab_commit="1234567", verdict="pass",
                  baseline=dict(launch, tuple_id="dcp1", dcp=1),
                  candidate=dict(launch, tuple_id="dcp2", dcp=2),
                  cells=[dict(cell_id="m1-000", baseline=result, candidate=result,
                              predicted_dcp_ratio=1.0, measured_dcp_ratio=1.0, verdict="pass")])
    validate(record)
    split["unexpected"] = 0
    with pytest.raises(jsonschema.ValidationError, match="unexpected"):
        validate(record)
    del split["unexpected"]
    measurement.update(executed=False, steps=[])
    with pytest.raises(jsonschema.ValidationError, match="errors"):
        validate(record)


def test_effective_dump_records_resolved_dcp_q_replicate(monkeypatch):
    for key, value in m1_grid.LAUNCH_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(m1_benchmark, "version", lambda _: m1_benchmark.VERSION)
    manager = NS(block_size=32, kv_cache_spec=NS(dtype="bfloat16"))
    scheduler = NS(connector=None, max_num_scheduled_tokens=32768, kv_cache_manager=NS(
        coordinator=NS(single_type_managers=[manager])))
    parallel = NS(tensor_parallel_size=8, data_parallel_size=1, enable_expert_parallel=True,
                  decode_context_parallel_size=2, prefill_context_parallel_size=1,
                  dcp_comm_backend="ag_rs", dcp_q_replicate=False, cp_kv_cache_interleave_size=1)
    config = NS(
        parallel_config=parallel, use_v2_model_runner=False,
        cache_config=NS(block_size=16, num_gpu_blocks=47112, enable_prefix_caching=True,
                        cache_dtype="bfloat16"),
        model_config=NS(model=m1_benchmark.MODEL, revision=m1_benchmark.REVISION, hf_config=NS(),
                        dtype="bfloat16", quantization="compressed-tensors", max_model_len=262144),
        scheduler_config=NS(max_num_batched_tokens=32768, max_num_seqs=33,
                            long_prefill_token_threshold=0, long_prefill_token_threshold_adaptive=False,
                            scheduler_reserve_full_isl=True),
    )
    engine = NS(vllm_config=config, engine_core=NS(engine_core=NS(scheduler=scheduler)))
    llm = NS(llm_engine=engine, collective_rpc=lambda _: [])
    dump = m1_benchmark.effective_config(llm, {})
    assert dump["parallel_config"]["dcp_q_replicate"] is False
