"""Regenerate the session-form release-rule fixture from the Python adapter.

Inputs (normative references):
  tools/tests/fixtures/agentx_3sessions.jsonl             3 raw AgentX sessions
  tools/tests/fixtures/agentx_3sessions.aisim_times.json  AISim dispatch/terminal times (ms)
Outputs (next to this script):
  agentx_3sessions.session.jsonl     workload.session.v2 lines (no context / idle policy)
  agentx_3sessions.session.meta.json sidecar
  agentx_3sessions.release_ref.json  per session-form request id:
      "aisim": [dispatch_s, terminal_s] from AISim, relative to the session's first dispatch,
      "py_const7": [release_s, completion_s] from the Python release-rule simulator, S = 7 s.

Run from the repo root with the tools venv:
  .venvs/tools/bin/python spotlab-core/tests/fixtures/gen_agentx_release_fixture.py
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.adapters import agentx  # noqa: E402
from tools.adapters.agentx import Config, build_session  # noqa: E402
from tools.tests.test_agentx import simulate  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
SRC = ROOT / "tools" / "tests" / "fixtures"
NOPOLICY = Config(max_context=10**9, context_policy="none", idle_gap="none")

traces = [json.loads(l) for l in open(SRC / "agentx_3sessions.jsonl")]
aisim = json.load(open(SRC / "agentx_3sessions.aisim_times.json"))
lines, ref = [], {}
for trace in traces:
    id_map = {}
    out = build_session(trace, NOPOLICY, id_map=id_map)
    assert len(out) == 1
    line = out[0]
    lines.append(line)
    a = aisim[trace["id"]]
    t0 = a[id_map[line["requests"][0]["id"]]][0]
    sim = simulate(line, lambda r: 7.0)
    for r in line["requests"]:
        d, t = a[id_map[r["id"]]]
        ref[r["id"]] = {
            "aisim": [(d - t0) / 1000.0, (t - t0) / 1000.0],
            "py_const7": list(sim[r["id"]]),
        }

with open(HERE / "agentx_3sessions.session.jsonl", "w") as f:
    for line in lines:
        f.write(json.dumps(line, separators=(",", ":")) + "\n")
meta = {
    "schema": "workload.session.v2",
    "source": agentx.SOURCE,
    "source_version": "fixture",
    "adapter": "tools/adapters/agentx.py",
    "block_size": agentx.BLOCK_SIZE,
    "hash_scope": "session",
    "max_context": 10**9,
    "context_policy": "none",
    "idle_gap_policy": {"name": "none", "g_idle_s": None},
    "model_policy": "serve_all_as_experiment_model",
    "gap_definition": "t_next - (t + api_time)",
    "dependency_inference": "aisim-agentx-v1",
    "time_base": "trace",
}
with open(HERE / "agentx_3sessions.session.meta.json", "w") as f:
    json.dump(meta, f, indent=1)
with open(HERE / "agentx_3sessions.release_ref.json", "w") as f:
    json.dump(ref, f, indent=0, sort_keys=True)
print(len(lines), "sessions,", len(ref), "requests")
