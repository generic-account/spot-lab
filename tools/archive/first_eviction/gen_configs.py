#!/usr/bin/env python3
"""Generate the run.v2 configs of the first-eviction sanity runs
(data/runs/first-eviction/report.md).

    python gen_configs.py <replicas> [--sizing]

Writes <OUT>/<name>/run.toml (OUT = data/runs/first-eviction of the main checkout). Paths in the
configs are absolute (spotlab-run resolves relative paths against its cwd). The constants here are
the pre-declared ones recorded in report.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path("/home/generic-account/Documents/networks_project")
OUT = ROOT / "data/runs/first-eviction"
ENV = ROOT / "data/env"

SEED_BASE = 20261201
ZONE = "us-west-2c"
SPOT = f"p5.48xlarge|{ZONE}|spot"
T_WARM = 3600.0
T_END = 13 * 3600.0          # 12 h costed window [1 h, 13 h)
COPIES = 14                  # 14 x 3537 s = 13.75 h of Mooncake conversation
TRACE_OFFSET = 76 * 3600.0   # first 1-h-grid window whose costed drop count = round(mean 9.26) = 9
EC_T0 = 7 * 3600.0           # event-conditioned shock mid-window


def base(*, replicas: int, spot_fraction: float, policy: str, standby: int, env: str,
         t_end: float = T_END, copies: int = COPIES) -> str:
    return f'''schema = "run.v2"
experiment = "first-eviction"
mode = "long_horizon"
rep = 0
split = "selection"
seed_base = {SEED_BASE}
provider = "{ROOT}/providers/aws.toml"
zone = "{ZONE}"

[engine]
model = "{ROOT}/spotlab/configs/models/llama-3.1-70b.toml"
hardware = "h100"
kv_blocks = 7000
spec = "{OUT}/spec/llama3.1_70b_h100_vllm_tp4_kv64.bin"
systems = "{ROOT}/data/vendor/aisim_data_cache/systems/local-1532e7b8a25266a9-7874681bc00f"
[engine.scheduler]
max_num_batched_tokens = 8192
max_num_seqs = 256
policy = "fcfs"
enable_chunked_prefill = true
mix_prefill_with_decode = true
long_prefill_token_threshold = 0
max_num_partial_prefills = 1
block_size = 64
admission = "full_sequence"

[workload]
file = "{ROOT}/data/workloads/mooncake-conversation.c131072.jsonl"
form = "request"
composition = {{ op = "splice", copies = {copies}, random_offset = true, ns_mode = "per_copy" }}

[windows]
t_warm_s = {T_WARM}
t_end_s = {t_end}
max_tail_s = 7200.0

[[slo]]
name = "interactive"
ttft = {{ a_s = 2.0, b_s_per_input_token = 1.5e-4 }}
tpot_max_s = 0.1

[[slo]]
name = "relaxed"
ttft = {{ a_s = 10.0, b_s_per_input_token = 3e-4 }}
tpot_max_s = 0.2

[timeouts]
t_abandon_s = 600.0

[candidate]
policy = "{policy}"
[candidate.aggregated]
instance_type = "p5.48xlarge"
tp = 4
replicas = {replicas}
spot_fraction = {spot_fraction}
standby = {standby}
standby_market = "spot"

[lifecycle]
boot_s = 120.0
init_s = 90.0
promotion_latency_s = 30.0
standby_weights_resident = true

[network]
weight_source = {{ per_client_gbps = "catalog", aggregate_gbps = 80.0 }}
deser_gbps = 40.0
parallel_streams = 16
transport_efficiency = 1.0

[runs]
artifacts = {{ requests = "full" }}

[environment]
victim = "fraction"
discount = 0.6
{env}
'''


NONE = 'availability = "windowed"\nprocess = { name = "none" }'


def trace(file: str) -> str:
    return (f'availability = "windowed"\nprocess = {{ name = "trace", file = "{ENV / file}", '
            f't_offset_s = {TRACE_OFFSET}, '
            f'pool_map = {{ "skypilot:p3.2xlarge|{ZONE}" = "{SPOT}" }} }}')


def regime(h: float) -> str:
    return (f'availability = "windowed"\nprocess = {{ name = "regime_compound_k2", '
            f'fit = "{ENV / "fit_pooled.json"}" }}\nh_per_instance_day = {h}\n'
            'unavailable = { from_fit = true }')


def ec(k: int, t0: float) -> str:
    return (f'availability = "windowed"\nprocess = {{ name = "event_conditioned", k = {k}, '
            f'j = 0, t0_s = {t0}, composition = {{ "{SPOT}" = {k} }} }}')


POLICIES = {"drain": 0, "replay": 0, "overprovision_fallback": 1}


def runs(replicas: int) -> dict[str, str]:
    out = {
        "ff-ondemand": base(replicas=replicas, spot_fraction=0.0, policy="drain", standby=0,
                            env=NONE),
        "ff-spot": base(replicas=replicas, spot_fraction=1.0, policy="drain", standby=0,
                        env=NONE),
    }
    for pol, sb in POLICIES.items():
        for tag, f in [("r1-indep", "skypilot_us-west-2c_R1_indep.jsonl"),
                       ("r2-cluster", "skypilot_us-west-2c_R2_cluster.jsonl")]:
            out[f"trace-{tag}-{pol}"] = base(replicas=replicas, spot_fraction=1.0, policy=pol,
                                             standby=sb, env=trace(f))
        for h in (1, 10):
            out[f"regime-h{h}-{pol}"] = base(replicas=replicas, spot_fraction=1.0, policy=pol,
                                             standby=sb, env=regime(h))
    # Event-conditioned pair (drain): event arm k = 2 at EC_T0; the base arm is ff-spot (same
    # candidate, seeds and workload, process none).
    out["ec-k2-drain-event"] = base(replicas=replicas, spot_fraction=1.0, policy="drain",
                                    standby=0, env=ec(2, EC_T0))
    return out


def sizing(replicas: int) -> dict[str, str]:
    # 3 h failure-free (costed [1 h, 3 h)), all on-demand.
    return {f"sizing/r{replicas}": base(replicas=replicas, spot_fraction=0.0, policy="drain",
                                        standby=0, env=NONE, t_end=3 * 3600.0, copies=4)}


def main() -> None:
    replicas = int(sys.argv[1])
    sel = sizing(replicas) if "--sizing" in sys.argv else runs(replicas)
    for name, text in sel.items():
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.toml").write_text(text)
        print(d)


if __name__ == "__main__":
    main()
