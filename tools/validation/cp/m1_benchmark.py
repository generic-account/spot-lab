#!/usr/bin/env python3
"""Launch one side of the pinned M1 grid on an already provisioned p5en."""

import argparse
import itertools
import json
import os
import random
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

if __package__:
    from . import m1_grid as grid_api
else:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import m1_grid as grid_api


MODEL = "moonshotai/Kimi-K2.5"
REVISION = "94b44e57fb4797fde1c1872bed70aef3c93a07f6"
VERSION = "0.32.0"


def engine_args(dcp, planned):
    return dict(
        model=MODEL, revision=REVISION, tokenizer_revision=REVISION,
        trust_remote_code=True, tensor_parallel_size=8, enable_expert_parallel=True,
        decode_context_parallel_size=dcp, prefill_context_parallel_size=1,
        dcp_comm_backend="ag_rs", cp_kv_cache_interleave_size=1,
        attention_config={"backend": "FLASH_ATTN_MLA", "mla_prefill_backend": "FLASH_ATTN"},
        block_size=grid_api.B_PHYS, dtype="bfloat16", kv_cache_dtype="bfloat16",
        enable_prefix_caching=True, enable_chunked_prefill=True,
        scheduler_reserve_full_isl=True, async_scheduling=False,
        long_prefill_token_threshold=0, speculative_config=None,
        gpu_memory_utilization=0.9, max_model_len=planned["max_model_len"],
        max_num_seqs=planned["max_num_seqs"],
        max_num_batched_tokens=planned["max_num_scheduled_tokens"],
        disable_log_stats=False,
    )


def worker_attention(worker):
    """Run in each TP worker, where the actual builders and layers live."""
    from vllm import envs
    from vllm.distributed import get_dcp_group
    from vllm.v1.attention.ops.dcp import direct_cp_enabled

    runner = worker.model_runner
    config = runner.vllm_config
    layers = config.compilation_config.static_forward_context
    builders = []
    for group in itertools.chain.from_iterable(runner.attn_groups):
        for builder in group.metadata_builders:
            builders.append({
                "backend": group.backend.get_name(),
                "backend_class": group.backend.__name__,
                "prefill_backends": sorted({
                    layers[name].prefill_backend.get_name() for name in group.layer_names
                }),
                "prefill_backend_classes": sorted({
                    type(layers[name].prefill_backend).__name__ for name in group.layer_names
                }),
                "builder_class": type(builder).__name__,
                "reorder_batch_threshold": builder.reorder_batch_threshold,
                "kernel_block_size": runner._kernel_block_sizes[group.kv_cache_group_id],
            })
    env = {name: os.environ.get(name) for name in (
        "VLLM_USE_DIRECT_DCP_Q_GATHER", "VLLM_USE_DIRECT_DCP_KV_GATHER",
    )}
    group = get_dcp_group()
    direct = {
        name: group.world_size > 1 and direct_cp_enabled(
            group, config.model_config.dtype, getattr(envs, name))
        for name in env
    }
    return {"builders": builders, "launch_env": env, "direct_cp_enabled": direct}


def effective_config(llm, args):
    engine = llm.llm_engine
    config = engine.vllm_config
    scheduler = engine.engine_core.engine_core.scheduler
    managers = scheduler.kv_cache_manager.coordinator.single_type_managers
    if len(managers) != 1:
        raise ValueError("M1 expects one effective KV cache group")
    parallel = config.parallel_config
    cache = config.cache_config
    model = config.model_config
    sched = config.scheduler_config
    ranks = llm.collective_rpc(worker_attention)
    return {
        "schema": "m1_effective_config.v1", "engine_version": version("vllm"),
        "launch_args": args, "launch_env": {key: os.environ[key] for key in grid_api.LAUNCH_ENV},
        "runner": "v2" if config.use_v2_model_runner else "v1",
        "connector": "none" if scheduler.connector is None else type(scheduler.connector).__name__,
        "parallel_config": {
            "tp": parallel.tensor_parallel_size,
            "ep": parallel.tensor_parallel_size * parallel.data_parallel_size
            if parallel.enable_expert_parallel else 1,
            "dcp": parallel.decode_context_parallel_size,
            "pcp": parallel.prefill_context_parallel_size,
            "dcp_comm": parallel.dcp_comm_backend,
            "dcp_q_replicate": parallel.dcp_q_replicate,
            "cp_kv_cache_interleave_size": parallel.cp_kv_cache_interleave_size,
        },
        "cache_config": {
            "block_size": cache.block_size, "b_sched": managers[0].block_size,
            "num_gpu_blocks": cache.num_gpu_blocks,
            "enable_prefix_caching": cache.enable_prefix_caching,
            "cache_dtype": cache.cache_dtype,
            "resolved_cache_dtype": str(managers[0].kv_cache_spec.dtype),
        },
        "model_config": {
            "model": model.model, "revision": model.revision,
            "hf_commit_hash": getattr(model.hf_config, "_commit_hash", None),
            "dtype": str(model.dtype), "quantization": model.quantization,
            "max_model_len": model.max_model_len,
        },
        "scheduler_config": {
            "max_num_scheduled_tokens": scheduler.max_num_scheduled_tokens,
            "max_num_batched_tokens": sched.max_num_batched_tokens,
            "max_num_seqs": sched.max_num_seqs,
            "long_prefill_token_threshold": sched.long_prefill_token_threshold,
            "long_prefill_token_threshold_adaptive": sched.long_prefill_token_threshold_adaptive,
            "scheduler_reserve_full_isl": sched.scheduler_reserve_full_isl,
        },
        "attention_workers": ranks,
    }


def scheduled_rows(output):
    cached = output.scheduled_cached_reqs
    past = dict(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
    past.update((row.req_id, row.num_computed_tokens) for row in output.scheduled_new_reqs)
    return {req: [past[req], q] for req, q in output.num_scheduled_tokens.items()}


class Benchmark:
    def __init__(self, engine, sampling_params):
        self.engine = engine
        self.sampling_params = sampling_params
        self.scheduler = engine.engine_core.engine_core.scheduler
        self.random = random.Random(1)
        self.ids = itertools.count()
        self.schedule_output = None
        schedule = self.scheduler.schedule

        def capture(*args, **kwargs):
            self.schedule_output = schedule(*args, **kwargs)
            return self.schedule_output

        self.scheduler.schedule = capture

    def tokens(self, length):
        return self.random.choices(range(1024, 8192), k=length)

    def submit(self, tokens, max_tokens=1):
        request_id = f"m1-request-{next(self.ids)}"
        params = self.sampling_params(
            max_tokens=max_tokens, temperature=0, ignore_eos=True, detokenize=False)
        internal_id = self.engine.add_request(request_id, {"prompt_token_ids": tokens}, params)
        return request_id, internal_id

    def prime(self, tokens):
        self.submit(tokens)
        while self.engine.has_unfinished_requests():
            self.engine.step()

    def run_cell(self, cell, grid, dcp, limits, control):
        decode = cell["decode"]
        total_steps = grid["w"] + grid["h_steps"]
        result = dict(cell_id=cell["id"], executed=False, steps=[],
                      num_gpu_blocks=limits.num_gpu_blocks)
        check = grid_api.feasibility(
            decode, cell["prefills"], limits, prefix_alignment=grid["prefix_alignment"],
            w=grid["w"], h_steps=grid["h_steps"])
        if check["reasons"]:
            return dict(result, errors=check["reasons"])

        try:
            prompts = [self.tokens(k) for k in decode]
            for prompt in prompts:
                self.prime(prompt)
            prefixes = [self.tokens(p) for p, _ in cell["prefills"]]
            for prefix in prefixes:
                if prefix:
                    self.prime(prefix + self.tokens(1))
            decode_ids = [self.submit(prompt[:-1], total_steps + 1) for prompt in prompts]
            if decode:
                # Cached prompts leave at most one block to finish in this setup pass.
                complete = {out.request_id for out in self.engine.step() if out.outputs
                            and out.outputs[0].token_ids}
                if complete != {external for external, _ in decode_ids}:
                    raise ValueError("decode rows did not all reach decode in the setup pass")

            for step in range(total_steps):
                prefill_ids = [
                    self.submit(prefix + self.tokens(t))
                    for prefix, (_, t) in zip(prefixes, cell["prefills"], strict=True)
                ]
                expected = {internal: [k + step - 1, 1]
                            for (_, internal), k in zip(decode_ids, decode, strict=True)}
                expected.update({internal: [p, t] for (_, internal), (p, t)
                                 in zip(prefill_ids, cell["prefills"], strict=True)})
                self.schedule_output = None
                start = perf_counter_ns()
                outputs = self.engine.step()
                elapsed_ms = (perf_counter_ns() - start) / 1e6
                if self.schedule_output is None:
                    raise ValueError(f"step {step}: engine did not schedule a batch")
                actual = scheduled_rows(self.schedule_output)
                finished = {out.request_id: out.num_cached_tokens for out in outputs if out.finished}
                hits = [finished.get(external) for external, _ in prefill_ids]
                row = dict(step=step, measured=step >= grid["w"], step_time_ms=elapsed_ms,
                           scheduled_batch=actual, num_cached_tokens=hits, stripe_sum=None,
                           attention_split=None)
                result["steps"].append(row)
                if actual != expected or hits != [p for p, _ in cell["prefills"]]:
                    raise ValueError(f"step {step}: scheduled composition or prefix hit differs")
                if set(finished) != {external for external, _ in prefill_ids} | (
                    {external for external, _ in decode_ids} if step == total_steps - 1 else set()
                ):
                    raise ValueError(f"step {step}: unexpected completion")
                if decode and row["measured"]:
                    actual_k = [sum(actual[internal]) for _, internal in decode_ids]
                    row["stripe_sum"] = grid_api.stripe_sums(actual_k, dcp, [0])[0]
                    if control is not None:
                        grid_api.check_equal_s(
                            [k + step for k in control["decode"]], actual_k, dcp, [0])
            result["executed"] = True
        except ValueError as exc:
            result["errors"] = [str(exc)]
            active = list(self.engine.output_processor.request_states)
            self.engine.abort_request(active, internal=True)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--dcp", type=int, choices=grid_api.WIDTHS, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New evidence directory")
    parser.add_argument("--config-only", action="store_true", help="Stop after the GPU launch and dump")
    args = parser.parse_args()
    grid_bytes = args.grid.read_bytes()
    grid = json.loads(grid_bytes)
    if (grid["schema"] != "m1_grid.v1" or grid["launch_env"] != grid_api.LAUNCH_ENV
            or grid["prefix_alignment"] != 32 or grid_api.missing_classes(grid)):
        parser.error("expected a complete pinned rev-8.1 M1 grid")
    os.environ.update(grid_api.LAUNCH_ENV, VLLM_USE_V2_MODEL_RUNNER="0",
                      VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_LOGGING_LEVEL="INFO")
    if version("vllm") != VERSION:
        parser.error(f"M1 requires vLLM {VERSION}")
    from vllm import LLM, SamplingParams

    launch_args = engine_args(args.dcp, grid["tuples"][str(args.dcp)])
    args.output.mkdir()
    (args.output / "grid.json").write_bytes(grid_bytes)
    print(json.dumps({"args": launch_args, "env": {
        key: os.environ[key] for key in (*grid_api.LAUNCH_ENV, "VLLM_USE_V2_MODEL_RUNNER",
                                         "VLLM_ENABLE_V1_MULTIPROCESSING", "VLLM_LOGGING_LEVEL")
    }}), flush=True)
    llm = LLM(**launch_args)
    dump = effective_config(llm, launch_args)
    (args.output / "effective_config.json").write_text(json.dumps(dump, indent=2) + "\n")
    limits = grid_api.Limits.from_dump(dump)
    if limits.b_sched != grid["tuples"][str(args.dcp)]["b_sched"]:
        raise SystemExit("effective scheduler block size differs from the grid")
    if args.config_only:
        return
    for rank in dump["attention_workers"]:
        if rank["launch_env"] != grid_api.LAUNCH_ENV or any(rank["direct_cp_enabled"].values()):
            raise SystemExit("effective direct DCP gather settings differ from the grid")
        if not rank["builders"] or any(
            builder["backend"] != "FLASH_ATTN_MLA"
            or builder["prefill_backends"] != ["FLASH_ATTN"]
            or builder["kernel_block_size"] != grid_api.B_PHYS
            or builder["reorder_batch_threshold"] != 512
            for builder in rank["builders"]
        ):
            raise SystemExit("effective attention builders differ from the pinned MLA path")
    benchmark = Benchmark(llm.llm_engine, SamplingParams)
    cells = {cell["id"]: cell for cell in grid["cells"]}
    failed = False
    with (args.output / "cells.jsonl").open("x") as stream:
        for cell in cells.values():
            required = cell["classification"] == "shared"
            if not required and not (args.dcp == 2 and cell["classification"] == "dcp2_only"):
                continue
            control = cells.get(cell.get("uniform_cell_id"))
            record = benchmark.run_cell(cell, grid, args.dcp, limits, control)
            print(json.dumps(record), file=stream, flush=True)
            failed |= required and not record["executed"]
    if failed:
        raise SystemExit("one or more required M1 cells did not execute")


if __name__ == "__main__":
    main()
