"""Run outputs v1: the frozen contract (docs/schemas.md §6.7, docs/design/outputs.md).

Single source of truth for the Parquet tables, `outputs.json`, the `summary.json` additions and
the `instance_events.jsonl` filter. The Rust writer (WP R) must produce exactly these column names,
Arrow types, nullability flags and row orders; the planner (WP P) and analysis (WP A) read against
them. `markdown()` renders the column tables of schemas.md §6.7 (a test keeps the two in sync), and
`validate_run_dir()` checks one run directory against the contract.

Logical types: `dict` columns are UTF-8 strings that writers dictionary-encode; readers may see
`dictionary<int32, string>` or `string`, and validation normalizes both to `string`. Durations
are float32 seconds relative to the request's `release_s` unless stated; absolute times are
float64 seconds of simulated time; money is USD; bytes are bytes; tokens are tokens.

Usage: `python -m tools.common.outputs_schema --markdown` (prints the §6.7 tables),
`python -m tools.common.outputs_schema RUN_DIR...` (validates, exit 1 on errors).
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

OUTPUTS_SCHEMA = "outputs.v1"
LEVELS = ("minimal", "standard", "full")
LEVEL_RANK = {"legacy": 0, "minimal": 1, "standard": 2, "full": 3}
INSTANCE_EVENTS_FILTER = "used_pools.v2"
COST_ATTRIBUTION = "final_bill_split.v1"

# Interval length (s) per series and level; None = the table is not written.
DT_S = {
    "minimal": {"fleet": 60.0, "role": 60.0, "replica": None},
    "standard": {"fleet": 10.0, "role": 10.0, "replica": 10.0},
    "full": {"fleet": 1.0, "role": 1.0, "replica": 10.0},
}

# Table name -> (file name, schema id).
TABLES = {
    "requests": ("requests.parquet", "requests.v3"),
    "sessions": ("sessions.parquet", "sessions.v2"),
    "flows": ("flows.parquet", "flows.v2"),
    "ts_fleet": ("ts_fleet.parquet", "ts_fleet.v1"),
    "ts_role": ("ts_role.parquet", "ts_role.v1"),
    "ts_replica": ("ts_replica.parquet", "ts_replica.v1"),
    "actions": ("actions.parquet", "actions.v1"),
}


def tables_for(level: str, workload_form: str) -> List[str]:
    """Tables a run at `level` writes. `sessions` only for `workload_form == "session"`."""
    if level not in LEVELS:
        raise ValueError(f"unknown output level {level!r}")
    out = ["actions", "ts_fleet", "ts_role"]
    if level in ("standard", "full"):
        out += ["ts_replica", "requests"] + (["sessions"] if workload_form == "session" else [])
    if level == "full":
        out.append("flows")
    return out


# Files compared between two executions of one run (P: merge-runs, backfill-outputs). Output
# files (TABLES + outputs.json) are level-dependent; the rest are volatile (runner.VOLATILE_FILES).
CORE_FILES = ("run.toml", "provider.toml", "instances.jsonl", "instance_events.jsonl", "summary.json",
              "manifest.json", "requests.jsonl.zst", "sessions.jsonl.zst", "flows.jsonl.zst")
# summary.json keys added by outputs v1 (absent in legacy runs; ignored when comparing with one).
SUMMARY_V1_KEYS = ("slo_fail", "session_slo_fail", "hist_by", "occupancy", "router")

# ------------------------------------------------------------------------------ enumerations
STATUS = ("completed", "timed_out", "censored", "dropped", "rejected")
RECOVERY_PATHS = ("in_place", "migrated", "recomputed_at_notice", "recomputed_at_kill", "evicted_prefill")
RECOVERY_KINDS = ("noticed", "failed", "migrated", "evicted", "reroute", "resubmit")
SESSION_STATUS = ("completed", "abandoned", "censored")
ROLES = ("aggregated", "prefill", "decode")
REPLICA_STATES = ("starting", "standby", "serving", "noticed", "draining", "ended")
FLOW_CLASSES = ("wl", "rec", "handoff")
HANDOFF_OUTCOMES = ("delivered", "cancelled", "source_killed", "destination_killed")
ACTION_KINDS = ("mig_begin", "mig_frozen", "mig_delivered", "mig_aborted", "mig_refused",
                "evict_request", "reroute", "resubmit", "policy_action")
POLICY_ACTIONS = ("drain", "kill_workers", "terminate", "launch", "promote", "resubmit", "drop",
                  "timer", "migrate", "cancel_migration", "evict")
ABORT_REASONS = ("no_capacity", "precondition", "source_killed", "dest_killed", "finished",
                 "preempted", "cancelled", "policy")

ENUMS = {
    ("requests", "status"): STATUS,
    ("requests", "recovery_path"): RECOVERY_PATHS,
    ("requests", "recovery.kind"): RECOVERY_KINDS,
    ("sessions", "status"): SESSION_STATUS,
    ("flows", "class"): FLOW_CLASSES,
    ("flows", "outcome"): HANDOFF_OUTCOMES,
    ("ts_role", "role"): ROLES,
    ("ts_replica", "role"): ROLES,
    ("ts_replica", "state"): REPLICA_STATES,
    ("actions", "kind"): ACTION_KINDS,
    ("actions", "action"): POLICY_ACTIONS,
    ("actions", "reason"): ABORT_REASONS + ("notice",),
}

# slo_fail_<L> bits. Requests: TTFT > bound, TPOT > TPOT_max, max gap > g, not completed (then
# only bit 8 is set). Sessions: a released turn failed, turns left unreleased, a turn completed
# after t_end + T_sess_max. 0 = the SLO is met. Computed in f64 by the simulator (authoritative).
SLO_TTFT, SLO_TPOT, SLO_GAP, SLO_NOT_COMPLETED = 1, 2, 4, 8
SESSION_TURN_FAILED, SESSION_UNRELEASED, SESSION_LATE = 1, 2, 4


# ------------------------------------------------------------------------------ columns
@dataclass(frozen=True)
class Col:
    name: str            # "{L}" is replaced by each SLO name of the run, in [[slo]] order
    type: str            # see _ARROW
    nullable: bool
    unit: str
    doc: str

    @property
    def per_slo(self) -> bool:
        return "{L}" in self.name


_ARROW = {
    "bool": pa.bool_(), "u8": pa.uint8(), "u16": pa.uint16(), "u32": pa.uint32(), "u64": pa.uint64(),
    "f32": pa.float32(), "f64": pa.float64(), "string": pa.string(), "dict": pa.string(),
    "list<u32>": pa.list_(pa.field("item", pa.uint32(), nullable=False)),
    "list<recovery>": pa.list_(pa.field("item", pa.struct([
        pa.field("t_s", pa.float64(), nullable=False),
        pa.field("kind", pa.string(), nullable=False),
        pa.field("instance", pa.uint64(), nullable=True)]), nullable=False)),
}

REQUESTS = [
    Col("copy", "u32", False, "-", "copy (splice) or draw (sessions) index of the RequestId; 0 under replay; > u32::MAX is a writer error"),
    Col("req_id", "string", False, "-", "file request id (the part of the RequestId after `/`), verbatim"),
    Col("unit", "dict", True, "-", "file unit (session) id; null for open loop"),
    Col("thread", "dict", True, "-", "session thread (main-thread SLO); null if none"),
    Col("model", "dict", True, "-", "workload model field; null if none"),
    Col("streaming", "bool", False, "-", "streaming request"),
    Col("class", "dict", True, "-", "workload class/tenant; null until a workload carries one"),
    Col("release_s", "f64", False, "s (abs)", "release time (= recorded arrival for open-loop replay)"),
    Col("counted", "bool", False, "-", "inside the counting window (arch §6.2)"),
    Col("status", "dict", False, "-", "final status: " + " | ".join(STATUS)),
    Col("final_s", "f32", True, "s", "time the final status was reached − release; null iff completed"),
    Col("attempts", "u16", False, "-", "engine submissions incl. notice re-routes (0 if never submitted); saturates at 65535"),
    Col("input_tokens", "u32", False, "tokens", "prompt tokens"),
    Col("output_tokens", "u32", False, "tokens", "target output tokens"),
    Col("delivered_tokens", "u32", False, "tokens", "delivered output tokens (completions + failure progress)"),
    Col("cached_tokens", "list<u32>", False, "tokens", "prefix-cache hit per completed or failed attempt, in order (re-routed, timed-out, censored and rejected attempts add none)"),
    Col("decode_cached_tokens", "u32", True, "tokens", "P/D: prompt tokens resident on the decoder at hand-off; null otherwise or if not completed"),
    Col("ttft_s", "f32", True, "s", "first committed token − release; null before a first token and for rejected"),
    Col("tpot_s", "f32", True, "s", "(last − first commit) / (committed − 1); completed requests with > 1 token only"),
    Col("max_gap_s", "f32", True, "s", "largest gap between consecutive commits (across kills); null before a first token and for rejected"),
    Col("e2e_s", "f32", True, "s", "completion − release; completed only"),
    Col("stall_count", "u16", True, "-", "gaps > stall threshold g; null when the run has no finite g; saturates at 65535"),
    Col("num_preemptions", "u16", True, "-", "KV preemptions of the completing attempt (IL RequestTiming); null if not completed; saturates"),
    Col("buffer_s", "f32", True, "s", "first engine submission − release (driver buffering, e.g. gate closed); null if never submitted"),
    Col("lost_s", "f32", True, "s", "last submission − first submission (time lost to earlier attempts); null if never submitted"),
    Col("first_sched_s", "f32", True, "s", "start of the first prefill pass of any attempt − release; write-once; null if never scheduled"),
    Col("sched_s", "f32", True, "s", "start of the first prefill pass of the final attempt − release (write-once per attempt; KV-preemption recomputes do not move it); null if the final attempt was never scheduled"),
    Col("prefill_done_s", "f32", True, "s", "IL RequestTiming.prefill_done_time − release, as IL reports it; completed only. After a retry IL may report an earlier attempt's time (aggregated) or the final attempt's (P/D): decompose TTFT with it only when attempts = 1"),
    Col("handoff_done_s", "f32", True, "s", "IL RequestTiming.handoff_done_time − release (= prefill_done_s when aggregated); completed only; same retry caveat"),
    Col("instance", "u64", True, "-", "instance of `worker`"),
    Col("worker", "u32", True, "-", "LEADER worker id of the replica holding the final attempt when it ended (queued or running; P/D: the decode replica once handed off, else the prefill replica, incl. 1-token completions); null if the final attempt never reached a replica (driver buffer, rejected)"),
    Col("prefill_instance", "u64", True, "-", "P/D: instance of `prefill_worker`; null when aggregated"),
    Col("prefill_worker", "u32", True, "-", "P/D: leader of the prefill replica of the final attempt that reached prefill (entry-pool passes only); null when aggregated or never scheduled"),
    Col("recovery", "list<recovery>", False, "-", "recovery marks {t_s (abs s), kind, instance}, in time order; usually empty"),
    Col("recovery_path", "dict", True, "-", "how the request got past notices: " + " | ".join(RECOVERY_PATHS) + "; null if no notice touched it"),
    Col("migration_queue_s", "f32", True, "s", "Σ begin → freeze over its migrations; null without one"),
    Col("migration_pause_s", "f32", True, "s", "Σ commit pause over its migrations; null without one"),
    Col("migration_bytes", "u64", True, "bytes", "Σ bytes of delivered migrations; null without one"),
    Col("slo_fail_{L}", "u8", False, "bitmask", "1 TTFT | 2 TPOT | 4 max gap | 8 not completed (alone); 0 = met"),
]

SESSIONS = [
    Col("copy", "u32", False, "-", "draw index"),
    Col("unit", "string", False, "-", "file session id"),
    Col("start_s", "f64", False, "s (abs)", "session start"),
    Col("turns_total", "u16", False, "-", "turns in the session"),
    Col("turns_released", "u16", False, "-", "turns released"),
    Col("turns_completed", "u16", False, "-", "turns completed"),
    Col("status", "dict", False, "-", " | ".join(SESSION_STATUS)),
    Col("makespan_s", "f32", True, "s", "last outcome − start; null if censored"),
    Col("rec_makespan_s", "f32", True, "s", "recorded makespan"),
    Col("counted", "bool", False, "-", "counted unit"),
    Col("slo_fail_{L}", "u8", False, "bitmask", "1 a turn failed | 2 turns unreleased | 4 a turn completed after t_end + T_sess_max; 0 = met"),
]

FLOWS = [
    Col("id", "string", False, "-", "flow id (`wl:…`, `rec:…`, `ho:<request>:<k>`)"),
    Col("class", "dict", False, "-", " | ".join(FLOW_CLASSES) + " (rec reserved: no producer today; engine-owned migrations are not driver flows)"),
    Col("src", "dict", False, "-", "source endpoint (`external:weights`, `instance:<id>`)"),
    Col("dst", "dict", False, "-", "destination endpoint"),
    Col("instance", "u64", True, "-", "owning instance (hand-offs: source instance)"),
    Col("worker", "u32", True, "-", "leader worker (weight loads: the replica being loaded; hand-offs: destination)"),
    Col("src_worker", "u32", True, "-", "hand-offs: source leader worker"),
    Col("dst_instance", "u64", True, "-", "hand-offs: destination instance"),
    Col("copy", "u32", True, "-", "hand-offs: request copy index"),
    Col("req_id", "string", True, "-", "hand-offs: request file id"),
    Col("bytes", "u64", False, "bytes", "flow size"),
    Col("bytes_moved", "u64", True, "bytes", "bytes moved (= bytes when delivered; moved bytes of cancelled weight loads); null while in flight and for non-delivered hand-offs"),
    Col("start_s", "f64", False, "s (abs)", "start"),
    Col("end_s", "f64", True, "s (abs)", "end; null while in flight at the run end"),
    Col("cancelled", "bool", False, "-", "cut before delivery"),
    Col("outcome", "dict", True, "-", "hand-offs: " + " | ".join(HANDOFF_OUTCOMES) + "; null otherwise or in flight"),
    Col("via_nics", "bool", True, "-", "hand-offs: crossed node NICs"),
    Col("deadline_t", "f64", True, "s (abs)", "deadline (patch 7); null without one"),
    Col("deadline_met", "bool", True, "-", "null until completed / without a deadline"),
    Col("slack_at_completion", "f32", True, "s", "deadline − end"),
    Col("slowdown", "f32", True, "-", "actual ÷ alone-on-path duration"),
]

_KEY = [
    Col("t_lo", "f64", False, "s (abs)", "interval start (inclusive)"),
    Col("t_hi", "f64", False, "s (abs)", "interval end (exclusive; the last interval is closed and ends at sim_end)"),
]

TS_FLEET = _KEY + [
    Col("dt_s", "f32", False, "s", "t_hi − t_lo"),
    Col("in_window", "bool", False, "-", "t_warm ≤ t_lo and t_hi ≤ t_end"),
    Col("arrivals", "u32", False, "requests", "requests released in the interval (counted or not)"),
    Col("completions", "u32", False, "requests", "requests completed in the interval"),
    Col("failed", "u32", False, "attempts", "request attempts failed by kills, evictions or no worker"),
    Col("timeouts", "u32", False, "requests", "requests reaching timed_out"),
    Col("drops", "u32", False, "requests", "requests reaching dropped"),
    Col("rejected", "u32", False, "requests", "requests reaching rejected"),
    Col("committed_tokens", "u64", False, "tokens", "output tokens committed to clients (IL patch 11 commits)"),
    Col("released_counted", "u32", False, "requests", "counted requests released in the interval"),
    Col("released_slo_{L}", "u32", False, "requests", "of those, slo_fail_{L} == 0 (computed at the run end)"),
    Col("buffered", "u32", False, "requests", "gauge: requests in the driver buffer (status Pending or HeldFailed), first submissions and resubmissions alike"),
    Col("pending_resubmit", "u32", False, "requests", "gauge: the subset of `buffered` with attempts ≥ 1"),
    Col("nic_s_handoff", "f32", False, "NIC·s", "Δ NIC-seconds, class handoff (IL flow_class_stats_at)"),
    Col("nic_s_rec", "f32", False, "NIC·s", "Δ NIC-seconds, class rec"),
    Col("nic_s_wl", "f32", False, "NIC·s", "Δ NIC-seconds, class wl"),
    Col("nic_s_offload", "f32", False, "NIC·s", "Δ NIC-seconds, class offload"),
    Col("bytes_wl", "u64", False, "bytes", "weight-load bytes of flows completing in the interval"),
    Col("bytes_rec", "u64", False, "bytes", "migration bytes delivered in the interval"),
    Col("transfer_usd", "f64", False, "USD", "transfer charges, computed at the run end exactly as bill.transfer (record.rs): weight loads by start time (delivered: bytes; cancelled: moved bytes; in flight at the end: none), migrations at delivery or abort"),
    Col("notices", "u32", False, "-", "instances noticed"),
    Col("kills", "u32", False, "-", "instances killed by the provider"),
    Col("launches", "u32", False, "-", "instances launched"),
    Col("mig_begun", "u32", False, "-", "migrations begun"),
    Col("mig_delivered", "u32", False, "-", "migrations delivered"),
    Col("mig_aborted", "u32", False, "-", "migrations aborted"),
]

TS_ROLE = _KEY + [
    Col("role", "dict", False, "-", " | ".join(ROLES)),
    Col("inst_pending", "u16", False, "instances", "gauge: lifecycle Pending"),
    Col("inst_booting", "u16", False, "instances", "gauge: Booting, LoadingWeights or Initializing"),
    Col("inst_standby", "u16", False, "instances", "gauge: Standby"),
    Col("inst_serving", "u16", False, "instances", "gauge: Serving"),
    Col("inst_workers_killed", "u16", False, "instances", "gauge: WorkersKilled"),
    Col("inst_noticed", "u16", False, "instances", "gauge: not ended and noticed (orthogonal to the states above)"),
    Col("replicas_serving", "u16", False, "replicas", "gauge: replicas in state serving, noticed or draining"),
    Col("replicas_starting", "u16", False, "replicas", "gauge: replicas in state starting"),
    Col("replicas_standby", "u16", False, "replicas", "gauge: replicas in state standby"),
    Col("running", "u32", False, "requests", "gauge: Σ running over the role's serving replicas (migration shells excluded)"),
    Col("waiting", "u32", False, "requests", "gauge: Σ waiting over serving replicas"),
    Col("inbound", "u32", False, "requests", "gauge: Σ migration inbound shells"),
    Col("kv_util_mean", "f32", True, "fraction", "gauge: mean KV utilization over serving replicas; null if none"),
    Col("kv_util_max", "f32", True, "fraction", "gauge: max KV utilization over serving replicas; null if none"),
    Col("prefill_tokens", "u64", False, "tokens", "as ts_replica.prefill_tokens, summed over the role's replicas, accumulated on ts_role's own grid"),
    Col("output_tokens", "u64", False, "tokens", "as ts_replica.output_tokens, summed over the role's replicas, on ts_role's own grid"),
    Col("busy_s", "f64", False, "replica·s", "as ts_replica.busy_s, summed over the role's replicas, on ts_role's own grid"),
    Col("cost_serving_usd", "f64", False, "USD", "bill category serving (attribution final_bill_split.v1, §6.7.3)"),
    Col("cost_idle_usd", "f64", False, "USD", "bill category idle"),
    Col("cost_standby_usd", "f64", False, "USD", "bill category standby"),
    Col("cost_startup_usd", "f64", False, "USD", "bill category startup"),
    Col("cost_noticed_usd", "f64", False, "USD", "bill category noticed"),
    Col("cost_refunded_usd", "f64", False, "USD", "refunds (positive number), in the settlement interval (§6.7.3)"),
    Col("cost_total_usd", "f64", False, "USD", "serving+idle+standby+startup+noticed − refunded (transfer excluded)"),
]

TS_REPLICA = _KEY + [
    Col("worker", "u32", False, "-", "IL worker id of the replica leader"),
    Col("instance", "u64", False, "-", "hosting instance"),
    Col("role", "dict", False, "-", " | ".join(ROLES)),
    Col("state", "dict", False, "-", "gauge, first match of: ended (removed in the interval; at sim_end: the closed last interval) / noticed (instance noticed) / draining / serving (joined) / standby (instance lifecycle Standby, incl. promotion latency) / starting"),
    Col("running", "u32", True, "requests", "gauge: Σ over DP ranks; null if ended"),
    Col("waiting", "u32", True, "requests", "gauge; null if ended"),
    Col("inbound", "u32", True, "requests", "gauge: migration inbound shells; null if ended"),
    Col("kv_util", "f32", True, "fraction", "gauge: used / total KV blocks over ranks; null if ended"),
    Col("iters", "u32", False, "passes", "passes starting in the interval"),
    Col("busy_s", "f32", False, "s", "pass time [start_time, min(end_time, removal, sim_end)) inside the interval (pro rata; ≤ t_hi − t_lo)"),
    Col("batch_mean", "f32", True, "requests", "mean batch size of passes starting in the interval; null if iters = 0"),
    Col("batch_max", "u32", True, "requests", "max batch size; null if iters = 0"),
    Col("prefill_tokens", "u32", False, "tokens", "Σ num_tokens of prefill entries of passes starting in the interval"),
    Col("output_tokens", "u32", False, "tokens", "Σ num_output of all entries (first tokens incl.) of passes starting in the interval; scheduled work incl. passes later rolled back"),
    Col("verify_tokens", "u32", False, "tokens", "Σ num_tokens of decode entries of passes starting in the interval (with output_tokens: realized speculative acceptance)"),
    Col("preemptions", "u32", False, "-", "Δ KV preemptions (final count of a removed worker from WorkerEvent::Removed)"),
    Col("admissions", "u32", False, "requests", "requests whose first prefill pass of an attempt started here (entry-pool replicas only; 0 on P/D decode replicas)"),
]

ACTIONS = [
    Col("t_s", "f64", False, "s (abs)", "time"),
    Col("kind", "dict", False, "-", " | ".join(ACTION_KINDS)),
    Col("instance", "u64", True, "-", "subject / source instance"),
    Col("dst_instance", "u64", True, "-", "migration destination instance"),
    Col("worker", "u32", True, "-", "subject / destination leader worker"),
    Col("copy", "u32", True, "-", "request copy index"),
    Col("req_id", "string", True, "-", "request file id"),
    Col("mig_id", "u64", True, "-", "migration id"),
    Col("event_id", "u64", True, "-", "causing pool event (cause_of(subject)); joins instance_events"),
    Col("bytes", "u64", True, "bytes", "migration bytes (frozen/delivered/aborted moved)"),
    Col("n", "u32", True, "requests", "policy_action resubmit/drop: number of requests"),
    Col("reason", "dict", True, "-", "abort/refusal reason: " + " | ".join(ABORT_REASONS) + "; reroute: notice"),
    Col("policy", "dict", True, "-", "policy name (policy_action rows)"),
    Col("action", "dict", True, "-", "policy_action: " + " | ".join(POLICY_ACTIONS)),
]

COLUMNS: Dict[str, List[Col]] = {
    "requests": REQUESTS, "sessions": SESSIONS, "flows": FLOWS, "ts_fleet": TS_FLEET,
    "ts_role": TS_ROLE, "ts_replica": TS_REPLICA, "actions": ACTIONS,
}

# Row order every writer must produce (ties never occur for the keys given).
ROW_ORDER = {
    "requests": "(copy, req_id) ascending; req_id compared as UTF-8 bytes",
    "sessions": "(copy, unit) ascending; unit compared as UTF-8 bytes",
    "flows": "(start_s, id) ascending",
    "ts_fleet": "t_lo ascending",
    "ts_role": "(t_lo, role) ascending, role in the order aggregated, prefill, decode",
    "ts_replica": "(t_lo, worker) ascending",
    "actions": "emission order (t_s non-decreasing)",
}


def columns(table: str, slo_names: Sequence[str]) -> List[Col]:
    out = []
    for c in COLUMNS[table]:
        if c.per_slo:
            out += [Col(c.name.replace("{L}", L), c.type, c.nullable, c.unit, c.doc) for L in slo_names]
        else:
            out.append(c)
    return out


def arrow_schema(table: str, slo_names: Sequence[str]) -> pa.Schema:
    return pa.schema([pa.field(c.name, _ARROW[c.type], nullable=c.nullable) for c in columns(table, slo_names)])


def dict_columns(table: str) -> List[str]:
    return [c.name for c in COLUMNS[table] if c.type == "dict"]


# ------------------------------------------------------------------------------ summary additions
HIST_N_BUCKETS = 213  # record.rs LogHist / analysis.hist
INPUT_EDGES = [0, 1024, 4096, 16384, 65536, 131072, 262144, None]
OCC_COUNT_EDGES = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, None]
OCC_KV_EDGES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]  # last bucket [0.9, 1.0] closed
SLO_FAIL_CATEGORIES = ("met", "ttft", "tpot", "gap", "ttft+tpot", "ttft+gap", "tpot+gap", "all3", "not_completed")
HIST_METRICS = ("ttft", "tpot", "max_gap", "e2e")
RECOVERY_GROUPS = ("none",) + RECOVERY_PATHS
SESSION_SLO_CATEGORIES = ("met", "turn_failed", "unreleased", "late", "turn_failed+unreleased", "turn_failed+late",
                          "unreleased+late", "all3")


def slo_category(mask: int) -> str:
    if mask & SLO_NOT_COMPLETED:
        return "not_completed"
    names = [n for b, n in ((SLO_TTFT, "ttft"), (SLO_TPOT, "tpot"), (SLO_GAP, "gap")) if mask & b]
    if not names:
        return "met"
    return "all3" if len(names) == 3 else "+".join(names)


def session_slo_category(mask: int) -> str:
    names = [n for b, n in ((SESSION_TURN_FAILED, "turn_failed"), (SESSION_UNRELEASED, "unreleased"),
                            (SESSION_LATE, "late")) if mask & b]
    if not names:
        return "met"
    return "all3" if len(names) == 3 else "+".join(names)


def bucket_label(lo, hi) -> str:
    return f"{lo}-{'inf' if hi is None else hi}"


def input_bucket(n_tokens: int) -> str:
    for lo, hi in zip(INPUT_EDGES, INPUT_EDGES[1:]):
        if n_tokens >= lo and (hi is None or n_tokens < hi):
            return bucket_label(lo, hi)
    raise ValueError(n_tokens)


def occ_bucket(edges, x: float) -> int:
    """Index of [edges[i], edges[i+1]) containing x; a None upper edge is +inf; for edge lists
    without None (KV) the last bucket is closed."""
    n = len(edges) - 1
    for i in range(n):
        lo, hi = edges[i], edges[i + 1]
        if x >= lo and (hi is None or x < hi or (i == n - 1 and x <= hi)):
            return i
    raise ValueError(x)


def _check_sparse_hist(h, where, errs):
    if not isinstance(h, dict) or set(h) != {"i", "c", "under", "over"}:
        errs.append(f"{where}: sparse histogram needs exactly i, c, under, over")
        return 0
    i, c = h["i"], h["c"]
    if len(i) != len(c) or any(not 0 <= x < HIST_N_BUCKETS for x in i) or list(i) != sorted(set(i)):
        errs.append(f"{where}: i must be strictly ascending bucket indices in [0, {HIST_N_BUCKETS})")
    if any((not isinstance(x, int)) or x <= 0 for x in c):
        errs.append(f"{where}: c must be positive integers")
    return sum(c) + h["under"] + h["over"]


def _check_slo_fail(d, slo_names, where, errs, cats_allowed=SLO_FAIL_CATEGORIES) -> Dict[str, int]:
    totals = {}
    if set(d) != set(slo_names):
        errs.append(f"{where}: SLO names {sorted(d)} != {sorted(slo_names)}")
    for L, cats in d.items():
        if set(cats) != set(cats_allowed):
            errs.append(f"{where}.{L}: categories must be exactly {cats_allowed}")
            continue
        totals[L] = sum(cats.values())
    if len(set(totals.values())) > 1:
        errs.append(f"{where}: category totals differ across SLOs {totals}")
    return totals


def validate_summary_additions(s: dict, slo_names: Sequence[str], workload_form: str = "request",
                               roles: Optional[Sequence[str]] = None) -> List[str]:
    """Checks the outputs-v1 keys of summary.json (docs/schemas.md §6.7.4). `roles`: the run's
    active roles (occupancy keys); None = do not check the key set."""
    errs: List[str] = []
    need = ["slo_fail", "hist_by", "occupancy"] + (["session_slo_fail"] if workload_form == "session" else [])
    for k in need:
        if k not in s:
            errs.append(f"summary: missing {k}")
    if workload_form != "session" and "session_slo_fail" in s:
        errs.append("summary: session_slo_fail only for closed-loop runs")
    if errs:
        return errs
    tot = _check_slo_fail(s["slo_fail"], slo_names, "summary.slo_fail", errs)
    # slo_fail / hist_by count RELEASED counted requests (the rows of requests.parquet).
    # turns_counted also counts unreleased turns of closed-loop sessions (record.rs), so the
    # released total is == turns_counted in open loop and <= in closed loop.
    try:
        n_req = sum(g["n_counted"] for g in s["hist_by"]["input_tokens"]["groups"].values())
    except (KeyError, TypeError, AttributeError):
        n_req = s.get("turns_counted", 0)
    tc = s.get("turns_counted", 0)
    if (n_req != tc) if workload_form == "request" else (n_req > tc):
        errs.append(f"summary.hist_by: released counted requests {n_req} vs turns_counted {tc} "
                    f"(must be {'==' if workload_form == 'request' else '<='})")
    if any(v != n_req for v in tot.values()):
        errs.append(f"summary.slo_fail: category totals {tot} != released counted requests {n_req}")
    if workload_form == "session":
        st = _check_slo_fail(s["session_slo_fail"], slo_names, "summary.session_slo_fail", errs, SESSION_SLO_CATEGORIES)
        for L, v in st.items():
            if v != s.get("n_counted"):
                errs.append(f"summary.session_slo_fail.{L}: total {v} != n_counted {s.get('n_counted')}")
            if s["session_slo_fail"][L]["met"] != s["slo"][L]["n_slo"]:
                errs.append(f"summary.session_slo_fail.{L}.met != slo.{L}.n_slo")
    else:
        for L in slo_names:
            if L in s["slo_fail"] and s["slo_fail"][L].get("met") != s["slo"][L]["n_slo"]:
                errs.append(f"summary.slo_fail.{L}.met != slo.{L}.n_slo")
    hb = s["hist_by"]
    if set(hb) != {"input_tokens", "recovery_path"}:
        errs.append("summary.hist_by: keys must be input_tokens, recovery_path")
        return errs
    if hb["input_tokens"].get("edges") != INPUT_EDGES:
        errs.append(f"summary.hist_by.input_tokens.edges != {INPUT_EDGES}")
    groups = {"input_tokens": [bucket_label(a, b) for a, b in zip(INPUT_EDGES, INPUT_EDGES[1:])],
              "recovery_path": list(RECOVERY_GROUPS)}
    for by, names in groups.items():
        g = hb[by].get("groups", {})
        if set(g) != set(names):
            errs.append(f"summary.hist_by.{by}.groups: keys must be {names}")
            continue
        n_sum = 0
        for name, grp in g.items():
            w = f"summary.hist_by.{by}.{name}"
            if set(grp) != {"n_counted", "n_completed", "slo_fail", *HIST_METRICS}:
                errs.append(f"{w}: keys must be n_counted, n_completed, slo_fail, {', '.join(HIST_METRICS)}")
                continue
            n_sum += grp["n_counted"]
            t = _check_slo_fail(grp["slo_fail"], slo_names, f"{w}.slo_fail", errs)
            if t and next(iter(t.values())) != grp["n_counted"]:
                errs.append(f"{w}: slo_fail totals != n_counted")
            for m in HIST_METRICS:
                n = _check_sparse_hist(grp[m], f"{w}.{m}", errs)
                if m in ("ttft", "e2e") and n != grp["n_completed"]:
                    errs.append(f"{w}.{m}: total {n} != n_completed {grp['n_completed']}")
        if n_sum != n_req:
            errs.append(f"summary.hist_by.{by}: Σ n_counted {n_sum} != released counted requests {n_req}")
    occ_all = s["occupancy"]
    if roles is not None and set(occ_all) != set(roles):
        errs.append(f"summary.occupancy: keys {sorted(occ_all)} != active roles {sorted(roles)}")
    if any(r not in ROLES for r in occ_all):
        errs.append(f"summary.occupancy: keys must be roles {ROLES}")
        return errs
    spec = {"batch_size": (OCC_COUNT_EDGES, "busy_s"), "running": (OCC_COUNT_EDGES, "replica_s"),
            "waiting": (OCC_COUNT_EDGES, "replica_s"), "kv_util": (OCC_KV_EDGES, "replica_s")}
    for role, occ in occ_all.items():
        if set(occ) != set(spec):
            errs.append(f"summary.occupancy.{role}: keys must be {sorted(spec)}")
            continue
        rs = []
        for k, (edges, wkey) in spec.items():
            o = occ[k]
            if o.get("edges") != edges or len(o.get(wkey, [])) != len(edges) - 1:
                errs.append(f"summary.occupancy.{role}.{k}: edges must be {edges} with {len(edges) - 1} {wkey} weights")
                continue
            if any(x < 0 for x in o[wkey]):
                errs.append(f"summary.occupancy.{role}.{k}: negative weight")
            if wkey == "replica_s":
                rs.append(sum(o[wkey]))
        if rs and max(rs) - min(rs) > 1e-6 * max(1.0, max(rs)):
            errs.append(f"summary.occupancy.{role}: running/waiting/kv_util weights differ {rs}")
    return errs


# ------------------------------------------------------------------------------ instance_events filter
def filter_instance_events(rows: Iterable[dict], instances: Iterable[dict]) -> List[dict]:
    """`used_pools.v2`: drop `pool_event` rows whose `details.pool` is neither the pool of any
    instance of the run (at any time) nor the `details.pool` of any `launch_unavailable` row,
    unless an instance names the event as `cause_event_id` or `promote_cause_event_id`. All
    other rows are kept, in order. Pure over (unfiltered rows, instances.jsonl), so older files
    can be filtered before comparing with a v1 run."""
    insts = list(instances)
    rows = list(rows)
    pools = {i["pool"] for i in insts} | ({(r.get("details") or {}).get("pool") for r in rows
                                          if r.get("kind") == "launch_unavailable"} - {None})
    refs = {i.get(k) for i in insts for k in ("cause_event_id", "promote_cause_event_id")} - {None}
    return [r for r in rows
            if r.get("kind") != "pool_event" or (r.get("details") or {}).get("pool") in pools
            or r.get("event_id") in refs]


def read_jsonl(path: Path) -> List[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


# ------------------------------------------------------------------------------ outputs.json
# Optional outputs.json keys: `anomalies` is written only when some observer count is nonzero.
OUTPUTS_JSON_OPTIONAL = frozenset({"anomalies"})
# Observer anomaly counters (never expected; each callback is ignored and counted).
ANOMALIES = {
    "unknown_replica": "IL pass or replica removal on a replica the observer never registered",
}


def validate_outputs_json(o: dict) -> List[str]:
    errs = []
    req = {"schema", "level", "workload_form", "roles", "slo_names", "dt_s", "files", "instance_events_filter",
           "cost_attribution", "spotlab", "backfilled_from"}
    if set(o) - OUTPUTS_JSON_OPTIONAL != req:
        errs.append(f"outputs.json: keys {sorted(o)} != {sorted(req)} (+ optional {sorted(OUTPUTS_JSON_OPTIONAL)})")
        return errs
    a = o.get("anomalies")
    if a is not None and (not isinstance(a, dict) or not a or set(a) - set(ANOMALIES)
                          or not all(isinstance(v, int) and v > 0 for v in a.values())):
        errs.append(f"outputs.json: anomalies must be a non-empty object of positive counts over {list(ANOMALIES)}")
    if o["schema"] != OUTPUTS_SCHEMA:
        errs.append(f"outputs.json: schema {o['schema']!r} != {OUTPUTS_SCHEMA!r}")
    if o["level"] not in LEVELS:
        errs.append(f"outputs.json: level {o['level']!r}")
        return errs
    if o["workload_form"] not in ("request", "session"):
        errs.append(f"outputs.json: workload_form {o['workload_form']!r}")
    if o["dt_s"] != DT_S[o["level"]]:
        errs.append(f"outputs.json: dt_s {o['dt_s']} != {DT_S[o['level']]}")
    if o["instance_events_filter"] != INSTANCE_EVENTS_FILTER:
        errs.append("outputs.json: instance_events_filter")
    if o["cost_attribution"] != COST_ATTRIBUTION:
        errs.append("outputs.json: cost_attribution")
    if o["roles"] not in (["aggregated"], ["prefill", "decode"]):
        errs.append(f"outputs.json: roles {o['roles']!r} must be [aggregated] or [prefill, decode]")
    want = {TABLES[t][0]: TABLES[t][1] for t in tables_for(o["level"], o["workload_form"])}
    if set(o["files"]) != set(want):
        errs.append(f"outputs.json: files {sorted(o['files'])} != {sorted(want)}")
    for f, meta in o["files"].items():
        if set(meta) != {"rows", "bytes", "schema"} or meta.get("schema") != want.get(f):
            errs.append(f"outputs.json: files.{f} must be {{rows, bytes, schema={want.get(f)!r}}}")
    b = o["backfilled_from"]
    if b is not None and set(b) != {"old_spotlab", "new_spotlab"}:
        errs.append("outputs.json: backfilled_from must be null or {old_spotlab, new_spotlab}")
    return errs


# ------------------------------------------------------------------------------ tables
def _normalize(t: pa.Table) -> pa.Table:
    """dictionary<…, string> -> string, so dict columns compare as logical strings."""
    cols, fields = [], []
    for f, c in zip(t.schema, t.columns):
        if pa.types.is_dictionary(f.type):
            c = c.cast(f.type.value_type)
            f = pa.field(f.name, f.type.value_type, nullable=f.nullable)
        cols.append(c)
        fields.append(f)
    return pa.Table.from_arrays(cols, schema=pa.schema(fields))


def read_table(path: Path) -> pa.Table:
    return _normalize(pq.read_table(path))


def validate_table(t: pa.Table, table: str, slo_names: Sequence[str]) -> List[str]:
    errs: List[str] = []
    t = _normalize(t)
    want = arrow_schema(table, slo_names)
    if t.schema.names != want.names:
        return [f"{table}: columns {t.schema.names} != {want.names}"]
    for f, w in zip(t.schema, want):
        if not f.type.equals(w.type):
            errs.append(f"{table}.{f.name}: type {f.type} != {w.type}")
        if f.nullable != w.nullable:
            errs.append(f"{table}.{f.name}: nullable {f.nullable} != {w.nullable}")
        if not w.nullable and t.column(f.name).null_count:
            errs.append(f"{table}.{f.name}: nulls in a non-nullable column")
    if errs:
        return errs
    d = t.to_pydict()
    for (tb, col), allowed in ENUMS.items():
        if tb != table:
            continue
        if col == "recovery.kind":
            vals = {m["kind"] for ms in d["recovery"] for m in ms}
        else:
            vals = set(d[col]) - {None}
        bad = vals - set(allowed)
        if bad:
            errs.append(f"{table}.{col}: values {sorted(bad)} not in {allowed}")
    errs += _check_order(table, d)
    if table == "requests":
        for k, (st, fs) in enumerate(zip(d["status"], d["final_s"])):
            if (st == "completed") == (fs is not None):
                errs.append(f"requests row {k}: final_s must be null iff status == completed")
                break
        for L in slo_names:
            for k, (st, m) in enumerate(zip(d["status"], d[f"slo_fail_{L}"])):
                if (st != "completed") != (m == SLO_NOT_COMPLETED) or m > 8 or (m & 8 and m != 8):
                    errs.append(f"requests row {k}: slo_fail_{L} = {m} inconsistent with status {st}")
                    break
    if table.startswith("ts_") and t.num_rows:
        for k, (a, b) in enumerate(zip(d["t_lo"], d["t_hi"])):
            if not a < b:
                errs.append(f"{table} row {k}: t_lo < t_hi violated")
                break
    return errs


def _check_order(table: str, d: dict) -> List[str]:
    if table == "requests":
        key = list(zip(d["copy"], [s.encode() for s in d["req_id"]]))
    elif table == "sessions":
        key = list(zip(d["copy"], [s.encode() for s in d["unit"]]))
    elif table == "flows":
        key = list(zip(d["start_s"], d["id"]))
    elif table == "ts_fleet":
        key = d["t_lo"]
    elif table == "ts_role":
        key = list(zip(d["t_lo"], [ROLES.index(r) for r in d["role"]]))
    elif table == "ts_replica":
        key = list(zip(d["t_lo"], d["worker"]))
    else:
        key = d["t_s"]
        return [] if all(a <= b for a, b in zip(key, key[1:])) else [f"{table}: rows not in {ROW_ORDER[table]}"]
    ok = all(a < b for a, b in zip(key, key[1:]))
    return [] if ok else [f"{table}: rows not strictly in {ROW_ORDER[table]}"]


def grid(dt: float, window, sim_end: float) -> List[tuple]:
    """The intervals of §6.7.3: boundaries {k·dt ≤ sim_end} ∪ {t_warm, t_end, sim_end}, sorted
    (window edges beyond sim_end dropped). Empty when sim_end == 0."""
    b = {k * dt for k in range(int(math.floor(sim_end / dt)) + 1)} | {w for w in window if w <= sim_end} | {sim_end}
    b = sorted(b)
    return list(zip(b, b[1:]))


def _check_grid(d: dict, dt: float, window, sim_end_min: float, where: str, tile: bool) -> List[str]:
    """`tile`: the intervals are exactly the grid of [0, sim_end] (ts_fleet, ts_role);
    otherwise (ts_replica) every interval is a grid interval and gaps are allowed (total outage)."""
    errs = []
    pairs = sorted(set(zip(d["t_lo"], d["t_hi"])))
    if not pairs:
        return [f"{where}: empty series, but events exist up to {sim_end_min}"] if tile and sim_end_min > 0 else []
    sim_end = pairs[-1][1]
    if tile and sim_end < sim_end_min:
        errs.append(f"{where}: series ends at {sim_end} before the last event {sim_end_min}")
    g = grid(dt, window, sim_end)
    if tile and pairs != g:
        errs.append(f"{where}: intervals are not the §6.7.3 grid of [0, {sim_end}]")
    elif not tile and not set(pairs) <= set(g):
        errs.append(f"{where}: intervals off the §6.7.3 grid")
    return errs


def validate_run_dir(run_dir: Path) -> List[str]:
    """Validates an outputs-v1 run directory: outputs.json, every listed table against its frozen
    schema, the summary additions, the instance_events filter, and the cross-file invariants of
    schemas.md §6.7.6 that can be checked from the files."""
    run_dir = Path(run_dir)
    p = run_dir / "outputs.json"
    if not p.is_file():
        return [f"{run_dir}: no outputs.json (legacy run)"]
    o = json.loads(p.read_text())
    errs = validate_outputs_json(o)
    if errs:
        return errs
    slo = o["slo_names"]
    summary = json.loads((run_dir / "summary.json").read_text())
    if sorted(summary.get("slo", {})) != sorted(slo):
        errs.append("outputs.json slo_names != summary.slo keys")
    errs += validate_summary_additions(summary, slo, o["workload_form"], o["roles"])
    t: Dict[str, dict] = {}
    for name in tables_for(o["level"], o["workload_form"]):
        fname, _ = TABLES[name]
        fp = run_dir / fname
        if not fp.is_file():
            errs.append(f"missing {fname}")
            continue
        tab = pq.read_table(fp)
        meta = o["files"][fname]
        if meta["rows"] != tab.num_rows or meta["bytes"] != fp.stat().st_size:
            errs.append(f"outputs.json files.{fname}: rows/bytes do not match the file")
        errs += validate_table(tab, name, slo)
        t[name] = _normalize(tab).to_pydict()
    insts = read_jsonl(run_dir / "instances.jsonl")
    evs = read_jsonl(run_dir / "instance_events.jsonl")
    if filter_instance_events(evs, insts) != evs:
        errs.append("instance_events.jsonl is not filtered (used_pools.v1)")
    if errs:
        return errs
    # cross-file invariants
    window = summary["window"]
    last = max([e["t_s"] for e in evs] + [0.0])
    for name, key in (("ts_fleet", "fleet"), ("ts_role", "role")):
        errs += _check_grid(t[name], o["dt_s"][key], window, last, name, tile=True)
    if "ts_replica" in t:
        end = max(t["ts_fleet"]["t_hi"], default=0.0)
        errs += _check_grid(t["ts_replica"], o["dt_s"]["replica"], window, last, "ts_replica", tile=False)
        if any(h > end for h in t["ts_replica"]["t_hi"]):
            errs.append("ts_replica extends past sim_end")
    r = t["ts_role"]
    if any(x not in o["roles"] for x in r["role"]):
        errs.append(f"ts_role: roles {sorted(set(r['role']))} not all active {o['roles']}")
    if len(r["t_lo"]) != len(t["ts_fleet"]["t_lo"]) * len(o["roles"]):
        errs.append("ts_role must have one row per (interval, active role)")
    f = t["ts_fleet"]
    for k, (a, b, w) in enumerate(zip(f["t_lo"], f["t_hi"], f["in_window"])):
        if w != (window[0] <= a and b <= window[1]):
            errs.append(f"ts_fleet row {k}: in_window wrong")
            break
    win = {(a, b) for a, b, w in zip(f["t_lo"], f["t_hi"], f["in_window"]) if w}
    cost = sum(c for a, b, c in zip(r["t_lo"], r["t_hi"], r["cost_total_usd"]) if (a, b) in win)
    cost += sum(c for c, w in zip(f["transfer_usd"], f["in_window"]) if w)
    if not math.isclose(cost, summary["bill"]["total"], rel_tol=1e-9, abs_tol=1e-9):
        errs.append(f"Σ in-window cost_total_usd + transfer_usd = {cost} != bill.total {summary['bill']['total']}")
    for k in range(len(r["t_lo"])):
        parts = sum(r[c][k] for c in ("cost_serving_usd", "cost_idle_usd", "cost_standby_usd",
                                      "cost_startup_usd", "cost_noticed_usd")) - r["cost_refunded_usd"][k]
        if not math.isclose(parts, r["cost_total_usd"][k], rel_tol=1e-9, abs_tol=1e-12):
            errs.append(f"ts_role row {k}: cost_total_usd != categories − refunded")
            break
    if "requests" in t:
        q = t["requests"]
        n_done = sum(1 for s in q["status"] if s == "completed")
        if sum(f["completions"]) != n_done:
            errs.append(f"Σ ts_fleet.completions {sum(f['completions'])} != completed requests {n_done}")
        if sum(f["arrivals"]) != len(q["status"]):
            errs.append("Σ ts_fleet.arrivals != requests")
        for L in slo:
            met = sum(1 for c, m in zip(q["counted"], q[f"slo_fail_{L}"]) if c and m == 0)
            if sum(f[f"released_slo_{L}"]) != met:
                errs.append(f"Σ released_slo_{L} != counted requests meeting {L}")
            cats = {c: 0 for c in SLO_FAIL_CATEGORIES}
            for c, m in zip(q["counted"], q[f"slo_fail_{L}"]):
                if c:
                    cats[slo_category(m)] += 1
            if cats != summary["slo_fail"][L]:
                errs.append(f"summary.slo_fail.{L} != counts from requests.parquet")
        if "sessions" in t:
            se = t["sessions"]
            n_rel = sum(n for c, n in zip(se["counted"], se["turns_released"]) if c)
            n_rows = sum(1 for c in t["requests"]["counted"] if c) if "requests" in t else n_rel
            n_hb = sum(g["n_counted"] for g in summary["hist_by"]["input_tokens"]["groups"].values())
            if not n_rel == n_rows == n_hb:
                errs.append(f"released counted turns: sessions {n_rel}, requests rows {n_rows}, "
                            f"summary.hist_by {n_hb} must be equal")
            for L in slo:
                cats = {c: 0 for c in SESSION_SLO_CATEGORIES}
                for c, m in zip(se["counted"], se[f"slo_fail_{L}"]):
                    if m > 7:
                        errs.append(f"sessions.slo_fail_{L}: value {m} > 7")
                        break
                    if c:
                        cats[session_slo_category(m)] += 1
                if cats != summary["session_slo_fail"][L]:
                    errs.append(f"summary.session_slo_fail.{L} != counts from sessions.parquet")
        if "ts_replica" in t:
            rep = t["ts_replica"]
            workers = set(rep["worker"])
            served = {w for w in q["worker"] if w is not None}
            if not served <= workers:
                errs.append(f"requests.worker {sorted(served - workers)} not in ts_replica")
    if "ts_replica" in t:
        rep = t["ts_replica"]
        for k, (a, b, bs) in enumerate(zip(rep["t_lo"], rep["t_hi"], rep["busy_s"])):
            if bs > (b - a) * (1 + 1e-6) + 1e-6:
                errs.append(f"ts_replica row {k}: busy_s > interval length")
                break
    return errs


# ------------------------------------------------------------------------------ markdown
_TITLES = {
    "requests": "`requests.parquet` (`requests.v3`): one row per logical request",
    "sessions": "`sessions.parquet` (`sessions.v2`): one row per started session (closed loop)",
    "flows": "`flows.parquet` (`flows.v2`, full only): one row per flow",
    "ts_fleet": "`ts_fleet.parquet` (`ts_fleet.v1`): one row per interval",
    "ts_role": "`ts_role.parquet` (`ts_role.v1`): one row per (interval, role)",
    "ts_replica": "`ts_replica.parquet` (`ts_replica.v1`): one row per (interval, replica)",
    "actions": "`actions.parquet` (`actions.v1`): one row per action",
}


def markdown() -> str:
    """The column tables of docs/schemas.md §6.7.2 (generated; keep in sync via the test)."""
    out = []
    for name, cols in COLUMNS.items():
        out.append(f"**{_TITLES[name]}.** Row order: {ROW_ORDER[name]}.\n")
        out.append("| Column | Type | Null | Unit | Meaning |")
        out.append("|---|---|---|---|---|")
        for c in cols:
            out.append(f"| `{c.name}` | {c.type} | {'yes' if c.nullable else 'no'} | {c.unit} | {c.doc.replace('|', '/')} |")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--markdown"]:
        sys.stdout.write(markdown())
        return 0
    bad = 0
    for d in argv:
        errs = validate_run_dir(Path(d))
        print(f"{d}: {'ok' if not errs else ''}")
        for e in errs:
            print(f"  {e}")
        bad += bool(errs)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
