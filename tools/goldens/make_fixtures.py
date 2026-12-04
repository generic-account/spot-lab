"""Write the golden fixtures (docs/design/outputs.md §8, WP G) to spotlab/tests/golden/fixtures/.

    python3 tools/goldens/make_fixtures.py

Small IL-roofline runs (no AISim spec, no data/): one 90 s window, 2 instances of 2 replicas
(TP4 on p5.48xlarge), one scripted full-pool event on the spot pool at 20 s (notice lead 30 s, so
the spot instance is killed at 50 s), unless the fixture says otherwise. All paths are relative to
the repo root, the directory the golden test runs spotlab-run from.

The fixture files are committed. Re-running this script must not change them; if a fixture has
to change, the goldens must be re-captured from a commit that predates any change they guard.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FX_REL = "spotlab/tests/golden/fixtures"
FX = ROOT / FX_REL


def compact(x):
    return json.dumps(x, separators=(",", ":"))


def request_workload(stem, max_context):
    """240 requests over 60 s (run_cli.rs's shapes, denser and with longer outputs, so both
    instances hold work at the notice and at the kill); every third shares a system-prompt
    block. `max_context` must equal the model's."""
    lines = []
    for k in range(240):
        inp = 1000 + 37 * (k % 60)
        n = -(-inp // 512)
        blocks = [0 if (j == 0 and k % 3 == 0) else 1 + 100 * k + j for j in range(n)]
        lines.append(compact({"id": f"{k:08}", "arrival_s": k * 0.25, "input_tokens": inp,
                              "output_tokens": 400 + 23 * (k % 80), "blocks": blocks}))
    (FX / f"{stem}.jsonl").write_text("\n".join(lines) + "\n")
    (FX / f"{stem}.meta.json").write_text(compact({
        "schema": "workload.request.v2", "source": "synthetic", "block_size": 512,
        "hash_scope": "global", "max_context": max_context, "context_policy": "filter_requests",
        "duration_s": 60.0}) + "\n")


def session_workload():
    """12 closed-loop sessions of 4 chained turns (the driver tests' session_file, scaled up)."""
    lines = []
    for s in range(12):
        reqs = []
        for k in range(4):
            preds = [] if k == 0 else [{"id": f"s{s}:{k - 1}", "gap_s": 0.5}]
            reqs.append({"id": f"s{s}:{k}", "thread": "main", "group": None, "model": "m",
                         "streaming": True, "input_tokens": 512 * (k + 1),
                         "output_tokens": 300 + 20 * s, "leaf_block": k, "ext_leaf_block": None,
                         "rec_arrival_s": 2.0 * k, "rec_service_s": 1.0, "rec_ttft_s": None,
                         "preds": preds, "anchor": None})
        lines.append(compact({"session": f"s{s}", "hash_ns_key": f"s{s}",
                              "rec_start_offset_s": 4.0 * s, "block_parents": [-1, 0, 1, 2],
                              "block_ids": [0, 1, 2, 3], "requests": reqs}))
    (FX / "s.jsonl").write_text("\n".join(lines) + "\n")
    (FX / "s.meta.json").write_text(compact({
        "schema": "workload.session.v2", "source": "synthetic", "block_size": 512,
        "hash_scope": "session", "max_context": 131072, "context_policy": "none"}) + "\n")


SCRIPTED = '''availability = "windowed"
process = { name = "scripted", events = [ { event_id = 5, t_s = 20.0, pool = "p5.48xlarge|us-east-1a|spot", severity = { kind = "fraction", value = 1.0 } } ] }'''

AGG = '''[candidate.aggregated]
instance_type = "p5.48xlarge"
tp = 4
replicas = 4
spot_fraction = 0.5'''


def fixture(name, policy, *, about, env=SCRIPTED, model="catalog/models/llama-3.1-8b-instruct.toml",
            kv_blocks=20000, workload="w.jsonl", form="request", candidate=AGG, policy_sec="",
            extra="", lead_s=30, mode="long_horizon", artifacts='{ requests = "full", flows = "full" }'):
    text = f'''# Golden fixture "{name}": {about}
# docs/design/outputs.md §8 (WP G); written by tools/goldens/make_fixtures.py.
schema = "run.v2"
experiment = "golden"
mode = "{mode}"
rep = 1
seed_base = 7
provider = "providers/aws.toml"
zone = "us-east-1a"

[engine]
model = "{model}"
hardware = "h100"
kv_blocks = {kv_blocks}
[engine.scheduler]
max_num_batched_tokens = 8192
max_num_seqs = 64
enable_chunked_prefill = true
block_size = 64
policy = "fcfs"

[workload]
file = "{FX_REL}/{workload}"
form = "{form}"
composition = {{ op = "replay" }}

[windows]
t_warm_s = 0
t_end_s = 90

[[slo]]
name = "interactive"
ttft = {{ a_s = 2.0, b_s_per_input_token = 1e-4 }}
tpot_max_s = 0.1
max_gap_g_s = 2.0

[timeouts]
t_abandon_s = 600

[candidate]
policy = "{policy}"
{candidate}
{policy_sec}
[lifecycle]
boot_s = 10
init_s = 5
promotion_latency_s = 3

[runs]
artifacts = {artifacts}

[environment]
victim = "fraction"
notice = {{ lead_s = {lead_s} }}
discount = 0.6
{env}
{extra}'''
    (FX / f"{name}.toml").write_text(text)


def migrate(name, mode):
    return fixture(name, "migrate_all", about=f"migrate_all, {mode}", policy_sec=f'''
[policy]
name = "migrate_all"
max_concurrent_migrations_per_source = 1
migration_mode = "{mode}"
migration_setup_s = 0.005
''')


def main():
    FX.mkdir(parents=True, exist_ok=True)
    request_workload("w", 131072)
    request_workload("w32k", 32768)
    session_workload()
    fixture("replay", "replay", about="Replay policy")
    fixture("drain", "drain", about="drain policy, replacement at the kill; 2 s notice, so requests die mid-flight",
            lead_s=2)
    fixture("drain_notice", "drain", about="drain policy, replacement at the notice",
            candidate='replace_at = "notice"\n' + AGG)
    fixture("avail_windows", "overprovision_fallback",
            about="OPF replaces at notice while scripted availability windows are open",
            candidate='replace_at = "notice"\n' + AGG,
            env='''availability = "windowed"
availability_window_start = "event"
process = { name = "scripted", events = [{ event_id = 5, t_s = 20.0, pool = "p5.48xlarge|us-east-1a|spot", severity = { kind = "fraction", value = 1.0 } }, { event_id = 6, t_s = 40.0, pool = "p5.48xlarge|us-east-1a|spot", severity = { kind = "fraction", value = 1.0 } }] }''',
            extra='''
[environment.unavailable]
params = "spotlab/tests/fixtures/availability/params_v3.json"
params_sha256 = "b9cb5b5f46e98c551318d875ed3d8fbc13907d8d0eb95f9946536a3a158d2310"
scale = 1.0
''')
    fixture("overprovision_fallback", "overprovision_fallback",
            about="one on-demand standby promoted at the kill",
            candidate=AGG + '\nstandby = 1\nstandby_market = "on_demand"')
    migrate("migrate_all_stop_and_copy", "stop_and_copy")
    migrate("migrate_all_two_phase", "two_phase")
    fixture("jit_hybrid", "jit_hybrid", about="jit_hybrid migration policy, 3 s notice", lead_s=3, policy_sec='''
[policy]
name = "jit_hybrid"
max_concurrent_migrations_per_source = 1
migration_mode = "stop_and_copy"
safety_s = 1.0
p_finish = 0.5
replan_s = 2.0
''')
    fixture("pd", "drain", about="P/D: spot prefill, on-demand decode, KV hand-offs over the NICs",
            candidate='''pd_ratio = "1:1"
[candidate.prefill]
instance_type = "p5.48xlarge"
tp = 4
replicas = 2
spot_fraction = 1.0
[candidate.decode]
instance_type = "p5.48xlarge"
tp = 4
replicas = 2
spot_fraction = 0.0''')
    fixture("sessions", "drain", about="closed-loop session workload, 2 s notice", lead_s=2, workload="s.jsonl",
            form="session", artifacts='{ requests = "full", sessions = "full", flows = "full" }')
    fixture("dp_attention", "drain", about="MoE with attention DP over TP4, EP4",
            model="catalog/models/qwen3-30b-a3b.toml", workload="w32k.jsonl", candidate='''[candidate.aggregated]
instance_type = "p5.48xlarge"
tp = 4
ep = 4
dp_attention = true
replicas = 4
spot_fraction = 0.5''')
    fixture("spec_decode", "drain", about="n-gram speculative decoding, nextn 2", extra='''
[roles.aggregated.spec]
method = "ngram"
nextn = 2
acceptance = [0.7, 0.4]''')
    fixture("kv_preemption", "drain", about="small KV: vLLM recompute preemptions", kv_blocks=120)
    fixture("event_conditioned", "drain", about="event-conditioned arm: one injected 1-victim shock",
            mode="event_conditioned", env='''availability = "always"
process = { name = "event_conditioned", k = 1, j = 3, t0_s = 25.0, age_samples_s = [600.0, 1800.0, 3600.0] }''',
            extra='''
[pair]
pair_id = "golden-ec"
arm = "event"
k = 1
t0_index = 3
h_rec_s = 60.0''')


if __name__ == "__main__":
    main()
