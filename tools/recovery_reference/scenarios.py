"""Write the scripted recovery-gate scenarios (run.v2 TOMLs + one synthetic workload).

    python -m tools.recovery_reference.scenarios [out_dir]   # default tools/recovery_reference/fixtures

Every scenario uses the same fleet shape as the golden fixtures' engine (Llama-3.1-8B, IL roofline,
p5.48xlarge) but TP8, so one replica per instance, and a weight source that makes the weight load
hand-computable: 16.06e9 B at min(16 Gbps per client, 5 Gbps x 100 streams, deser 1000 Gbps,
NIC 800 Gbps) = 2 GB/s -> 8.03 s. Lifecycle: pending 15 s, boot 10 s, init 5 s, promotion 5 s, so a
replacement launched at t is running at t + 15 and ready at t + 38.03.

Prices: p5.48xlarge on-demand $55.04/h; spot at discount 0.6 = $22.016/h.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REL = "tools/recovery_reference/fixtures"
SPOT = "p5.48xlarge|us-east-1a|spot"


def workload(out: Path):
    """5000 requests, one every 0.1 s from 0.37 s; input 2000; output 2000 (every 100th: 100000,
    long enough to outlive a 120 s notice)."""
    lines = []
    for k in range(5000):
        inp = 2000
        blocks = [1 + 10 * k + j for j in range(-(-inp // 512))]
        out_toks = 100000 if k % 100 == 0 else 2000
        lines.append(json.dumps({"id": f"{k:06}", "arrival_s": round(0.37 + 0.1 * k, 3), "input_tokens": inp,
                                 "output_tokens": out_toks, "blocks": blocks}, separators=(",", ":")))
    (out / "rg.jsonl").write_text("\n".join(lines) + "\n")
    (out / "rg.meta.json").write_text(json.dumps({
        "schema": "workload.request.v2", "source": "synthetic", "block_size": 512, "hash_scope": "global",
        "max_context": 131072, "context_policy": "filter_requests", "duration_s": 500.0},
        separators=(",", ":")) + "\n")


def ev(eid, t, unavailable_s=None, count=None):
    u = "" if unavailable_s is None else f", unavailable_s = {unavailable_s}"
    sev = '{ kind = "fraction", value = 1.0 }' if count is None else f'{{ kind = "count", value = {count} }}'
    return f'{{ event_id = {eid}, t_s = {t}, pool = "{SPOT}", severity = {sev}{u} }}'


def run_toml(name, about, *, policy="drain", replace_at=None, spot_fraction=0.34, standby=0,
             standby_market="spot", lead_s=120, events=(), policy_sec="", router=None):
    ra = "" if replace_at is None else f'replace_at = "{replace_at}"\n'
    rt = "" if router is None else f'[engine.router]\npolicy = "{router}"\n'
    sb = "" if not standby else f'standby = {standby}\nstandby_market = "{standby_market}"\n'
    if events:
        proc = 'process = { name = "scripted", events = [ ' + ", ".join(events) + " ] }"
    else:
        proc = 'process = { name = "none" }'
    return f'''# Recovery-gate scenario "{name}": {about}
# Written by tools/recovery_reference/scenarios.py.
schema = "run.v2"
experiment = "recovery-gate"
mode = "long_horizon"
rep = 1
seed_base = 7
provider = "providers/aws.toml"
zone = "us-east-1a"

[engine]
model = "catalog/models/llama-3.1-8b-instruct.toml"
hardware = "h100"
kv_blocks = 20000
[engine.scheduler]
max_num_batched_tokens = 8192
max_num_seqs = 64
enable_chunked_prefill = true
block_size = 64
policy = "fcfs"
{rt}
[workload]
file = "{REL}/rg.jsonl"
form = "request"
composition = {{ op = "replay" }}

[windows]
t_warm_s = 0
t_end_s = 600

[[slo]]
name = "interactive"
ttft = {{ a_s = 2.0, b_s_per_input_token = 1e-4 }}
tpot_max_s = 0.1
max_gap_g_s = 2.0

[timeouts]
t_abandon_s = 600

[candidate]
policy = "{policy}"
{ra}[candidate.aggregated]
instance_type = "p5.48xlarge"
tp = 8
replicas = 3
spot_fraction = {spot_fraction}
{sb}{policy_sec}
[lifecycle]
pending_s = 15
boot_s = 10
init_s = 5
promotion_latency_s = 5

[network]
deser_gbps = 1000
deser_gbps_per_gpu = 1000
parallel_streams = 100
weight_source = {{ per_client_gbps = 16, aggregate_gbps = "inf" }}

[runs]
artifacts = {{ requests = "full", flows = "full" }}

[environment]
victim = "fraction"
notice = {{ lead_s = {lead_s} }}
discount = 0.6
availability = "windowed"
{proc}
'''


SCENARIOS = {
    "s1_no_evictions": dict(about="no evictions (1 spot + 2 on-demand)"),
    "s2_kill120_drain": dict(about="one spot kill, 120 s notice, drain, replace at kill",
                             events=[ev(5, 100.0)]),
    "s2r_kill120_replay": dict(about="one spot kill, 120 s notice, replay, replace at notice",
                               policy="replay", replace_at="notice", events=[ev(5, 100.0)]),
    "s2n_kill120_drain_notice": dict(about="one spot kill, 120 s notice, drain, replace at notice",
                                     replace_at="notice", events=[ev(5, 100.0)]),
    "s3_kill0_drain": dict(about="one spot kill with zero notice, drain", lead_s=0, events=[ev(5, 100.0)]),
    "s4_corr2_drain": dict(about="two spot instances killed at the same instant, 120 s notice",
                           spot_fraction=0.67, events=[ev(5, 100.0)]),
    "s5_kill_during_load": dict(about="2 s notice; the replacement is killed during its weight load",
                                lead_s=2, events=[ev(5, 100.0), ev(6, 130.0)]),
    "s6_standby_promote": dict(about="OPF, one on-demand standby promoted at the notice",
                               policy="overprovision_fallback", standby=1, standby_market="on_demand",
                               events=[ev(5, 100.0)]),
    "s7_opf_od_fallback": dict(about="OPF at the notice; spot refused (1000 s window), on-demand fallback",
                               policy="overprovision_fallback", replace_at="notice",
                               events=[ev(5, 100.0, 1000.0)]),
    "s9_kill_during_pending": dict(about="2 s notice; the replacement is hit while still pending (unbilled)",
                                   lead_s=2, events=[ev(5, 100.0), ev(6, 110.0)]),
    "s10_cancel_sibling_load": dict(about="two replacements load concurrently; one is noticed mid-load "
                                    "(count-1 event), its flows are cancelled; the other must still be ready "
                                    "at launch + 38.03 s", spot_fraction=0.67, lead_s=2,
                                    events=[ev(5, 100.0), ev(6, 130.0, count=1)]),
    "s8_post_window_refund": dict(about="replacement killed after t_end (700 s) inside its first hour",
                                  lead_s=0, events=[ev(5, 100.0), ev(6, 700.0)]),
    # Detection delay (arch §8.9). Round robin makes the requests routed to a dead replica during
    # the detection window predictable from the failure-free run (the routable set and the routing
    # sequence are unchanged until detection): s1rr is their failure-free baseline.
    "s1rr_no_evictions": dict(about="no evictions, round-robin router (failure-free baseline of the rr cases)",
                              router="round_robin"),
    "s3rr_kill0_drain": dict(about="one spot kill with zero notice, drain, round-robin router", lead_s=0,
                             events=[ev(5, 100.0)], router="round_robin"),
    # The kill lands exactly on the release of request 000999 (100.27 s), which the failure-free
    # round-robin run places on the victim: the kill is applied before arrivals at the same t, so
    # it is never in flight; with d > 0 the router still sends it to the dead replica.
    "s3rrt_kill0_at_arrival": dict(about="zero-notice spot kill exactly at an arrival on the victim, drain, "
                                   "round-robin router", lead_s=0, events=[ev(5, 100.27)], router="round_robin"),
    "s4rr_corr2_kill0": dict(about="two spot instances killed at the same instant with zero notice, drain, "
                             "round-robin router (simultaneous deferred kills)", spot_fraction=0.67, lead_s=0,
                             events=[ev(5, 100.0)], router="round_robin"),
    "s6z_standby_promote_kill0": dict(about="OPF, one on-demand standby promoted at a zero-notice kill",
                                      policy="overprovision_fallback", standby=1, standby_market="on_demand",
                                      lead_s=0, events=[ev(5, 100.0)], router="round_robin"),
}


def main(out=None):
    out = Path(out) if out else ROOT / REL
    out.mkdir(parents=True, exist_ok=True)
    workload(out)
    for name, kw in SCENARIOS.items():
        (out / f"{name}.toml").write_text(run_toml(name, **kw))


if __name__ == "__main__":
    main(*sys.argv[1:])
