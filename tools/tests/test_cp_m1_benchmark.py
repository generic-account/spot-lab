from types import SimpleNamespace as NS

from tools.validation.cp import m1_grid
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

        def schedule(self):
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
            self.scheduler.schedule()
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
