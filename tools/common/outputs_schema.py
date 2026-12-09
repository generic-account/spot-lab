"""Run outputs (`outputs.v3`): the frozen contract (docs/schemas.md §6.7, docs/design/outputs.md,
docs/design/convergence.md §2(g)).

Every run writes `outputs.v3`, whatever its pipeline width. Directories written by older binaries
(`outputs.v1`; `outputs.v2` = v1 plus the PP-only tables) stay readable: `table_file`, `columns`,
`arrow_schema` and `tables_for` take the run's schema, and `validate_run_dir` checks each
directory against the contract of the schema it declares. `LEGACY_TABLES` / `LEGACY_COLUMNS`
hold what differs in the older schemas; everything else is shared.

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

OUTPUTS_SCHEMA = "outputs.v3"
# Older schemas, still read: v1 (single-instance runs) and v2 (v1 + `pp_replica_events`, PP runs).
V1_OUTPUTS_SCHEMA = "outputs.v1"
PP_OUTPUTS_SCHEMA = "outputs.v2"
LEGACY_OUTPUTS_SCHEMAS = (V1_OUTPUTS_SCHEMA, PP_OUTPUTS_SCHEMA)
OUTPUTS_SCHEMAS = LEGACY_OUTPUTS_SCHEMAS + (OUTPUTS_SCHEMA,)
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
    "ts_replica": ("ts_replica.parquet", "ts_replica.v2"),
    "actions": ("actions.parquet", "actions.v1"),
    "replica_events": ("replica_events.parquet", "replica_events.v1"),
    # Per-pass tables (§6.7.9): any level, only with `spotlab-run --passes` (outputs.json "passes").
    "passes": ("passes.parquet", "passes.v2"),
    "pass_entries": ("pass_entries.parquet", "pass_entries.v1"),
    "pass_stages": ("pass_stages.parquet", "pass_stages.v1"),
}
PASS_TABLES = ("passes", "pass_entries", "pass_stages")
# What the older schemas (LEGACY_OUTPUTS_SCHEMAS) name or shape differently: table -> (file, schema id).
LEGACY_TABLES = {
    "ts_replica": ("ts_replica.parquet", "ts_replica.v1"),
    "replica_events": ("pp_replica_events.parquet", "pp_replica_events.v1"),
    "passes": ("passes.parquet", "passes.v1"),
    "pass_stages": ("pp_stages.parquet", "pp_stages.v1"),
}
# Pre-convergence table names readers still accept.
TABLE_ALIASES = {"pp_replica_events": "replica_events", "pp_stages": "pass_stages"}


def _known_schema(schema: str) -> str:
    if schema not in OUTPUTS_SCHEMAS:
        raise ValueError(f"unknown outputs schema {schema!r}; one of {OUTPUTS_SCHEMAS}")
    return schema


def table_name(table: str) -> str:
    """The canonical table name (`TABLE_ALIASES` resolved)."""
    table = TABLE_ALIASES.get(table, table)
    if table not in TABLES:
        raise ValueError(f"unknown table {table!r}; one of {sorted(TABLES)}")
    return table


def table_file(table: str, schema: str = OUTPUTS_SCHEMA) -> tuple:
    """(file name, schema id) of `table` in a run directory of outputs schema `schema`."""
    table = table_name(table)
    if _known_schema(schema) != OUTPUTS_SCHEMA and table in LEGACY_TABLES:
        return LEGACY_TABLES[table]
    return TABLES[table]


def all_table_files() -> List[str]:
    """Every file name any schema version can write for a table (stale-file recognition)."""
    return sorted({f for f, _ in TABLES.values()} | {f for f, _ in LEGACY_TABLES.values()})


def tables_for(level: str, workload_form: str, schema: str = OUTPUTS_SCHEMA, passes: bool = False) -> List[str]:
    """Tables a run at `level` writes. `sessions` only for `workload_form == "session"`; the
    per-pass tables only with ``passes`` (`spotlab-run --passes`, outputs.json ``"passes": true``).
    `replica_events` is written at every level by `outputs.v3` and by `outputs.v2` (there as
    `pp_replica_events.parquet`); `outputs.v1` has none."""
    if level not in LEVELS:
        raise ValueError(f"unknown output level {level!r}")
    out = ["actions", "ts_fleet", "ts_role"]
    if level in ("standard", "full"):
        out += ["ts_replica", "requests"] + (["sessions"] if workload_form == "session" else [])
    if level == "full":
        out.append("flows")
    if _known_schema(schema) != V1_OUTPUTS_SCHEMA:
        out.append("replica_events")
    if passes:
        out += list(PASS_TABLES)
    return out


# Files compared between two executions of one run (P: merge-runs, backfill-outputs). Output
# files (TABLES + outputs.json) are level-dependent; the rest are volatile (runner.VOLATILE_FILES).
CORE_FILES = ("run.toml", "provider.toml", "instances.jsonl", "instance_events.jsonl", "summary.json",
              "manifest.json", "requests.jsonl.zst", "sessions.jsonl.zst", "flows.jsonl.zst")
# summary.json keys added by outputs v1 (absent in legacy runs; ignored when comparing with one).
# The last four are optional (availability.md §5): written only with `unavailable.params`
# (`availability`) or the `[outputs]` flags `fleet_mix`, `event_digest`, `subwindow_s`.
SUMMARY_V1_OPTIONAL_KEYS = ("availability", "fleet_mix", "event_stream", "subwindows")
SUMMARY_V1_KEYS = ("slo_fail", "session_slo_fail", "hist_by", "occupancy", "router") + SUMMARY_V1_OPTIONAL_KEYS
# summary.json keys of the replica runtime: `replicas` (outputs.v3, every run) and its PP-only
# predecessor `pp` (outputs.v2). Absent in legacy runs, like SUMMARY_V1_KEYS.
SUMMARY_REPLICA_KEYS = ("replicas", "pp")

# ------------------------------------------------------------------------------ enumerations
STATUS = ("completed", "timed_out", "censored", "dropped", "rejected")
RECOVERY_PATHS = ("in_place", "migrated", "recomputed_at_notice", "recomputed_at_kill", "evicted_prefill")
RECOVERY_KINDS = ("noticed", "failed", "migrated", "evicted", "reroute", "resubmit")
SESSION_STATUS = ("completed", "abandoned", "censored")
ROLES = ("aggregated", "prefill", "decode")
REPLICA_STATES = ("starting", "standby", "serving", "noticed", "draining", "ended")
REPLICA_TRANSITIONS = ("planned", "attached", "joined", "drained", "invalidated", "retired")
EXECUTION_STATES = ("orphaned", "reconfiguring", "serving", "retired")
RELOAD_MODES = ("remote_all", "local_survivors")
FLOW_CLASSES = ("wl", "rec", "handoff")
HANDOFF_OUTCOMES = ("delivered", "cancelled", "source_killed", "destination_killed")
ACTION_KINDS = ("mig_begin", "mig_frozen", "mig_delivered", "mig_aborted", "mig_refused",
                "evict_request", "reroute", "resubmit", "decode_fallback", "policy_action")
POLICY_ACTIONS = ("drain", "kill_workers", "terminate", "launch", "promote", "resubmit", "drop",
                  "timer", "migrate", "cancel_migration", "evict",
                  # replica-keyed actions (convergence.md §2f)
                  "reconfigure", "drain_replica", "launch_standby", "retire_replica",
                  # their pre-convergence names (outputs.v1 / v2 directories)
                  "reconfigure_pp", "assign_pp_standby")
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
    ("replica_events", "role"): ROLES,
    ("replica_events", "transition"): REPLICA_TRANSITIONS,
    ("replica_events", "state"): EXECUTION_STATES,
    ("actions", "kind"): ACTION_KINDS,
    ("actions", "action"): POLICY_ACTIONS,
    ("actions", "reason"): ABORT_REASONS + ("notice",),
    ("pass_entries", "outcome"): ("live", "stale", "cancelled", "wasted", "killed"),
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
    "list<u64>": pa.list_(pa.field("item", pa.uint64(), nullable=False)),
    "list<u64?>": pa.list_(pa.field("item", pa.uint64(), nullable=True)),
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
    Col("decode_cached_tokens", "u32", True, "tokens", "P/D: prompt tokens resident on the decoder at hand-off (not sent); under NIXL (PP prefill) capped at `known − 1`, block-aligned, as vLLM's local hit; null otherwise or if not completed"),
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
    Col("class", "dict", False, "-", " | ".join(FLOW_CLASSES) + " (rec: pp_spotserve re-shard KV legs only; engine-owned migrations are not driver flows)"),
    Col("src", "dict", False, "-", "source endpoint (`external:weights`, `instance:<id>`)"),
    Col("dst", "dict", False, "-", "destination endpoint"),
    Col("instance", "u64", True, "-", "owning instance (hand-offs: source instance)"),
    Col("worker", "u32", True, "-", "leader worker (hand-offs: destination; null for weight loads, whose worker exists only from the join)"),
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
    Col("replicas_starting", "u16", False, "replicas", "gauge: replicas being built: `reconfiguring` replicas (placed, loading or initializing, not yet joined), staged replacements of serving replicas, and the replicas unassigned, un-noticed booting standbys will host"),
    Col("replicas_standby", "u16", False, "replicas", "gauge: replicas the role's unassigned, un-noticed warm standbys could host in its planned layout (`k` per standby instance for a packed width-1 role; complete width-W sets of one zone and market for a wider one); a standby a plan reserved counts with that replica in `replicas_starting`, never here"),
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
    Col("worker", "u32", False, "-", "IL worker id of the replica's execution (its leader)"),
    Col("replica_id", "u64", False, "-", "logical replica (joins replica_events)"),
    Col("member_slot", "u16", False, "-", "member slot 0..W-1 of this row's instance in the replica (stage order); 0 for a width-1 replica"),
    Col("instance", "u64", False, "-", "the member instance of this row"),
    Col("role", "dict", False, "-", " | ".join(ROLES)),
    Col("state", "dict", False, "-", "gauge of this member, first match of: ended (removed in the interval; at sim_end: the closed last interval) / noticed (this instance noticed) / draining / serving (joined) / standby (instance lifecycle Standby, incl. promotion latency) / starting"),
    Col("running", "u32", True, "requests", "gauge of the replica's execution, as every gauge and counter below repeated on each member row (take member_slot = 0 rows for replica or fleet totals): Σ over DP ranks; null if ended"),
    Col("waiting", "u32", True, "requests", "gauge; null if ended"),
    Col("inbound", "u32", True, "requests", "gauge: migration inbound shells; null if ended"),
    Col("kv_util", "f32", True, "fraction", "gauge: used / total KV blocks over ranks; null if ended"),
    Col("iters", "u32", False, "passes", "passes starting in the interval"),
    Col("busy_s", "f32", False, "s", "time with a pass in flight, [start_time, min(end_time, removal, sim_end)) inside the interval, overlapping passes counted once (pro rata; ≤ t_hi − t_lo)"),
    Col("batch_mean", "f32", True, "requests", "mean batch size of passes starting in the interval; null if iters = 0"),
    Col("batch_max", "u32", True, "requests", "max batch size; null if iters = 0"),
    Col("prefill_tokens", "u32", False, "tokens", "Σ num_tokens of prefill entries of passes starting in the interval"),
    Col("output_tokens", "u32", False, "tokens", "Σ num_output of all entries (first tokens incl.) of passes starting in the interval; scheduled work incl. passes later rolled back"),
    Col("verify_tokens", "u32", False, "tokens", "Σ num_tokens of decode entries of passes starting in the interval (with output_tokens: realized speculative acceptance)"),
    Col("preemptions", "u32", False, "-", "Δ KV preemptions (final count of a removed worker from WorkerEvent::Removed)"),
    Col("admissions", "u32", False, "requests", "requests whose first prefill pass of an attempt started here, including local admissions during a Prefill outage"),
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
    Col("n", "u32", True, "count", "policy_action resubmit/drop: number of requests; decode_fallback: attempt number"),
    Col("reason", "dict", True, "-", "abort/refusal reason: " + " | ".join(ABORT_REASONS) + "; reroute: notice"),
    Col("policy", "dict", True, "-", "policy name (policy_action rows)"),
    Col("action", "dict", True, "-", "policy_action: " + " | ".join(POLICY_ACTIONS)),
]

REPLICA_EVENTS = [
    Col("t_s", "f64", False, "s", "simulated timestamp"),
    Col("seq", "u64", False, "-", "replica event sequence in this run"),
    Col("role", "dict", False, "-", "configured role"),
    Col("replica_id", "u64", False, "-", "logical replica ID"),
    Col("generation", "u64", False, "-", "execution generation, retiring key on invalidation and drain"),
    Col("layout_id", "u64", False, "-", "role layout"),
    Col("transition", "dict", False, "-", "planned, attached, joined, drained, invalidated or retired"),
    Col("state", "dict", False, "-", "resulting state"),
    Col("p", "u32", False, "members", "number of slots in the layout (pipeline width W; 1 for a single-instance replica)"),
    Col("worker", "u32", True, "-", "historical IL leader, where attached"),
    Col("member_ids", "list<u64>", False, "-", "known members in stage order"),
    Col("causal_instance_ids", "list<u64>", False, "-", "physical loss victims, sorted"),
    Col("causal_event_ids", "list<u64?>", False, "-", "event ID paired with each victim, null for user termination"),
    Col("failure_json", "string", True, "-", "serialized ReplicaLost for invalidated executions (outputs.v2: PpFailure)"),
]

PASSES = [
    Col("pass", "u64", False, "-", "pass number: 0, 1, 2, ... in report order (retirement order)"),
    Col("pool", "u8", False, "-", "IL pool of the pass"),
    Col("worker", "u32", False, "-", "IL global worker id (leader) that ran the pass"),
    Col("replica_id", "u64", False, "-", "logical replica of that worker (joins replica_events)"),
    Col("start_s", "f64", False, "s (abs)", "pass start: its submission (under `async_scheduling`, while the previous pass computes: before its `pass_stages` compute start)"),
    Col("end_s", "f64", False, "s (abs)", "pass end: its retirement (passes lost in flight with their worker are absent)"),
    Col("entries", "u16", False, "requests", "pass_entries rows of the pass (saturates)"),
    Col("rows", "u32", False, "tokens", "positions computed: sum of the entries' num_tokens (saturates)"),
    Col("seq", "u64", False, "-", "batch submission sequence on the worker"),
    Col("step", "u64", True, "-", "async runner (`async_v2` or `async_scheduling`): the scheduler step that formed the pass (zero-row steps form no pass: gaps); null under the sync runner"),
]

# passes.v1 (outputs.v1 / v2 directories).
PASSES_V1 = [
    Col("pass", "u64", False, "-", "pass number: 0, 1, 2, ... in report order (a pipelined PP pass at retirement, any other at its start)"),
    Col("pool", "u8", False, "-", "IL pool of the pass"),
    Col("worker", "u32", False, "-", "IL global worker id (leader) that ran the pass"),
    Col("start_s", "f64", False, "s (abs)", "pass start; a pipelined PP pass: its submission"),
    Col("end_s", "f64", False, "s (abs)", "pass end; a pipelined PP pass: its retirement (passes lost in flight with their worker are absent)"),
    Col("entries", "u16", False, "requests", "pass_entries rows of the pass (saturates)"),
    Col("rows", "u32", False, "tokens", "positions computed: sum of the entries' num_tokens (saturates)"),
    Col("pp_seq", "u64", True, "-", "pipelined PP pass: batch submission sequence on the worker; null otherwise"),
    Col("pp_step", "u64", True, "-", "async V2 PP pass: the scheduler step that formed it; null under sync V1 and otherwise"),
]

PASS_ENTRIES = [
    Col("pass", "u64", False, "-", "the pass (joins passes.parquet)"),
    Col("copy", "u32", False, "-", "RequestId copy of the entry (joins requests.parquet)"),
    Col("req_id", "dict", False, "-", "file request id of the entry (joins requests.parquet)"),
    Col("prefill", "bool", False, "-", "the request was in prefill before the pass"),
    Col("context_tokens", "u32", False, "tokens", "positions resident before the pass (prefix KV of a prefill chunk; context of a decode)"),
    Col("num_tokens", "u32", False, "tokens", "positions computed: the prefill chunk or the decode verify width"),
    Col("num_output", "u16", False, "tokens", "output tokens the pass produced for the entry (saturates)"),
    Col("outcome", "dict", False, "-", "live (its attempt live at retirement) | stale (the request was preempted while the entry was in flight; num_output is the sampled token still delivered, 0 or 1) | cancelled (cancelled while in flight; num_output 0) | wasted (async V2: the request finished before this decode, formed past its EOS, retired; num_output 0) | killed (its replica was killed while the pass computed: the pass row is cut at the kill, `end` = kill time; num_output 0). Non-live entries were computed and priced at submission"),
]

PASS_STAGES = [
    Col("pass", "u64", False, "-", "the retired pass (joins passes.parquet)"),
    Col("stage", "u16", False, "-", "pipeline stage 0..P-1 (a width-1 pass has the one stage 0)"),
    Col("stages", "u16", False, "-", "P of the execution that ran the pass (a re-formed replica, e.g. pp_shrink_restart, has its own)"),
    Col("tau_s", "f64", False, "s", "planned compute time of the stage (per-stage split, else T/P; the pass time at P = 1)"),
    Col("compute_start_s", "f64", False, "s (abs)", "stage compute start"),
    Col("compute_end_s", "f64", False, "s (abs)", "stage compute end"),
    Col("hop_start_s", "f64", True, "s (abs)", "start of the hop out of this stage; null on the last stage"),
    Col("hop_end_s", "f64", True, "s (abs)", "end of that hop; null on the last stage"),
    Col("wire_bytes", "u64", True, "bytes", "bytes of that hop across the TP slices; null on the last stage"),
]

COLUMNS: Dict[str, List[Col]] = {
    "requests": REQUESTS, "sessions": SESSIONS, "flows": FLOWS, "ts_fleet": TS_FLEET,
    "ts_role": TS_ROLE, "ts_replica": TS_REPLICA, "actions": ACTIONS,
    "replica_events": REPLICA_EVENTS, "passes": PASSES, "pass_entries": PASS_ENTRIES,
    "pass_stages": PASS_STAGES,
}
# Column sets of the older schemas where they differ (LEGACY_TABLES; the other two legacy tables
# only changed their file names).
LEGACY_COLUMNS: Dict[str, List[Col]] = {
    "ts_replica": [c for c in TS_REPLICA if c.name not in ("replica_id", "member_slot")],
    "passes": PASSES_V1,
}
# v3 column -> its name in the older schema, for readers presenting old directories in the v3 view.
LEGACY_RENAMES = {"passes": {"seq": "pp_seq", "step": "pp_step"}}

# Row order every writer must produce (ties never occur for the keys given).
ROW_ORDER = {
    "requests": "(copy, req_id) ascending; req_id compared as UTF-8 bytes",
    "sessions": "(copy, unit) ascending; unit compared as UTF-8 bytes",
    "flows": "(start_s, id) ascending",
    "ts_fleet": "t_lo ascending",
    "ts_role": "(t_lo, role) ascending, role in the order aggregated, prefill, decode",
    "ts_replica": "(t_lo, worker, member_slot) ascending",
    "actions": "emission order (t_s non-decreasing)",
    "replica_events": "(t_s, seq) ascending",
    "passes": "pass ascending (0, 1, 2, ...)",
    "pass_entries": "pass non-decreasing, entries in batch order",
    "pass_stages": "(pass, stage) ascending",
}


def columns(table: str, slo_names: Sequence[str], schema: str = OUTPUTS_SCHEMA) -> List[Col]:
    """The columns of `table` as a run directory of outputs schema `schema` holds them."""
    table = table_name(table)
    cols = COLUMNS[table]
    if _known_schema(schema) != OUTPUTS_SCHEMA:
        cols = LEGACY_COLUMNS.get(table, cols)
    out = []
    for c in cols:
        if c.per_slo:
            out += [Col(c.name.replace("{L}", L), c.type, c.nullable, c.unit, c.doc) for L in slo_names]
        else:
            out.append(c)
    return out


def arrow_schema(table: str, slo_names: Sequence[str], schema: str = OUTPUTS_SCHEMA) -> pa.Schema:
    return pa.schema([pa.field(c.name, _ARROW[c.type], nullable=c.nullable)
                      for c in columns(table, slo_names, schema)])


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
OUTPUTS_JSON_OPTIONAL = frozenset({"anomalies", "passes"})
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
    if o["schema"] not in OUTPUTS_SCHEMAS:
        errs.append(f"outputs.json: unknown schema {o['schema']!r}")
        return errs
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
    if o.get("passes", False) is not True and "passes" in o:
        errs.append("outputs.json: passes must be true when present")
    want = dict(table_file(t, o["schema"])
                for t in tables_for(o["level"], o["workload_form"], o["schema"], o.get("passes") is True))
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


def validate_table(t: pa.Table, table: str, slo_names: Sequence[str], schema: str = OUTPUTS_SCHEMA) -> List[str]:
    """Checks one table against its frozen schema as outputs schema `schema` defines it."""
    errs: List[str] = []
    table = table_name(table)
    t = _normalize(t)
    want = arrow_schema(table, slo_names, schema)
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
    if table == "replica_events":
        errs += _check_replica_events(t, schema)
    if table == "pass_stages":
        errs += _check_pass_stages(d)
    if table.startswith("ts_") and t.num_rows:
        for k, (a, b) in enumerate(zip(d["t_lo"], d["t_hi"])):
            if not a < b:
                errs.append(f"{table} row {k}: t_lo < t_hi violated")
                break
    return errs


def failure_record(failure_json: Optional[str]) -> Optional[dict]:
    """A `replica_events.failure_json` cell in the `outputs.v3` shape (`ReplicaLost`): `role`,
    `failed_execution`, `expected_repair`, `cause`, `failures`, `lead_zero`, `occurred_at`,
    `detect_at`. An `outputs.v2` cell (`PpFailure`: request ids under `failed`, no per-request
    detail) is lifted into it, each of its request ids becoming `{"id": ...}`. None for null."""
    if failure_json is None:
        return None
    f = json.loads(failure_json)
    if "failures" not in f:
        f["failures"] = [{"id": i} for i in f.pop("failed", [])]
    return f


def _check_replica_events(t: pa.Table, schema: str) -> List[str]:
    """Row rules of `replica_events` (`pp_replica_events` in outputs.v2), §6.7.8."""
    errs: List[str] = []
    placements = {}
    if t.column("seq").to_pylist() != list(range(t.num_rows)):
        errs.append("replica_events: seq must be contiguous from zero")
    for i, row in enumerate(t.to_pylist()):
        transition, state, worker = row["transition"], row["state"], row["worker"]
        members = row["member_ids"]
        victims, events = row["causal_instance_ids"], row["causal_event_ids"]
        if not 0 < row["p"] or len(members) > row["p"] or len(set(members)) != len(members):
            errs.append(f"replica_events row {i}: invalid member list")
        if transition in ("attached", "joined"):
            if len(members) != row["p"] or worker is None:
                errs.append(f"replica_events row {i}: incomplete worker placement")
        if worker is not None:
            placement = (row["role"], row["replica_id"], row["generation"], row["layout_id"], members)
            if placements.setdefault(worker, placement) != placement:
                errs.append(f"replica_events row {i}: inconsistent historical worker placement")
        if ((transition in ("drained", "invalidated") and state not in ("orphaned", "retired"))
                or (transition == "retired") != (state == "retired" and transition not in ("drained", "invalidated"))
                or (transition == "joined" and state != "serving")
                or (transition == "attached" and state != "reconfiguring")):
            errs.append(f"replica_events row {i}: invalid resulting state")
        if (row["failure_json"] is None) != (transition != "invalidated"):
            errs.append(f"replica_events row {i}: invalid failure attribution")
        try:
            failure = failure_record(row["failure_json"]) or {}
            physical = failure.get("cause", {})
            physical = physical.get("physical_loss", {}) if isinstance(physical, dict) else {}
            pairs = [(v["instance"], v["event"]) for v in physical.get("victims", [])]
            if (len(victims) != len(events) or pairs != list(zip(victims, events))
                    or pairs != sorted(set(pairs), key=lambda p: (p[0], -1 if p[1] is None else p[1]))):
                errs.append(f"replica_events row {i}: inconsistent causal victim/event pairs")
            if failure:
                ids = [f["id"] for f in failure["failures"]]
                # v2 lists sorted request ids; v3 lists attempts in replay order (kill-time
                # failures, then window arrivals), each attempt once.
                ordered = (ids == sorted(set(ids)) if schema != OUTPUTS_SCHEMA else
                           len({(f["req_idx"], f["attempt"]) for f in failure["failures"]}) == len(ids))
                if (failure["failed_execution"] != {"replica": row["replica_id"], "generation": row["generation"]}
                        or not ordered or failure["occurred_at"] != row["t_s"] or failure["detect_at"] < row["t_s"]):
                    errs.append(f"replica_events row {i}: inconsistent failure record")
        except (ValueError, TypeError, KeyError, AttributeError):
            errs.append(f"replica_events row {i}: malformed failure record")
    return errs


def _stage_groups(d: dict):
    """(first row, rows listed, declared width) of each pass's consecutive pass_stages rows."""
    k, n = 0, len(d["pass"])
    while k < n:
        j = k
        while j < n and d["pass"][j] == d["pass"][k]:
            j += 1
        yield k, j - k, d["stages"][k]
        k = j


def _check_pass_stages(d: dict) -> List[str]:
    """Each pass lists stages 0..m-1 of its width P = `stages`, a hop leaving every listed stage
    but the last. A retired pass lists all P (m = P, no hop out of the last stage); a pass cut by
    a kill lists the stages that started computing (1 <= m <= P), and its last listed stage may
    carry the hop in flight at the kill. `_check_passes` ties such a prefix to a killed pass."""
    errs: List[str] = []
    for k, m, width in _stage_groups(d):
        rows = range(k, k + m)
        if width < 1 or m > width or any(d["stages"][j] != width or d["stage"][j] != j - k for j in rows):
            errs.append(f"pass_stages row {k}: pass {d['pass'][k]} does not list stages 0..m-1 of its {width}")
            break
        for j in rows:
            hop = [d[c][j] is not None for c in ("hop_start_s", "hop_end_s", "wire_bytes")]
            last = j == k + m - 1
            if len(set(hop)) != 1 or (not last and not hop[0]) or (last and m == width and hop[0]):
                errs.append(f"pass_stages row {j}: hop columns must be set on every stage but the last")
                break
        if errs:
            break
    return errs


def _check_order(table: str, d: dict) -> List[str]:
    if table == "requests":
        key = list(zip(d["copy"], [s.encode() for s in d["req_id"]]))
    elif table == "sessions":
        key = list(zip(d["copy"], [s.encode() for s in d["unit"]]))
    elif table == "flows":
        key = list(zip(d["start_s"], d["id"]))
    elif table == "replica_events":
        key = list(zip(d["t_s"], d["seq"]))
    elif table == "pass_stages":
        key = list(zip(d["pass"], d["stage"]))
    elif table == "passes":
        key = d["pass"]
        return [] if list(key) == list(range(len(key))) else [f"{table}: rows not {ROW_ORDER[table]}"]
    elif table == "pass_entries":
        key = d["pass"]
        return [] if all(a <= b for a, b in zip(key, key[1:])) else [f"{table}: rows not in {ROW_ORDER[table]}"]
    elif table == "ts_fleet":
        key = d["t_lo"]
    elif table == "ts_role":
        key = list(zip(d["t_lo"], [ROLES.index(r) for r in d["role"]]))
    elif table == "ts_replica":  # ts_replica.v1 has one row per (interval, worker): no member_slot
        key = list(zip(d["t_lo"], d["worker"], d.get("member_slot") or [0] * len(d["worker"])))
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


def replica_seconds(events: dict, window, planned_width: Optional[Dict[str, int]] = None) -> Dict[str, dict]:
    """Per-role replica-seconds over `window` from `replica_events` columns (`replica_id`, `t_s`,
    `role`, `state`, `p`): each replica holds the state of its latest event until its next one (or
    the window end). With `planned_width`, also `degraded_replica_s`: time not serving at the
    role's planned width (orphaned + reconfiguring + serving at a narrower width)."""
    lo, hi = window
    totals: Dict[str, dict] = {}
    last = {}

    def add(prev, end):
        t, role, state, p = prev
        dt = max(0, min(end, hi) - max(t, lo))
        tot = totals.setdefault(role, {"orphaned_replica_s": 0.0, "reconfiguring_replica_s": 0.0,
                                       "serving_replica_s_by_p": {}})
        if state == "serving":
            tot["serving_replica_s_by_p"][str(p)] = tot["serving_replica_s_by_p"].get(str(p), 0.0) + dt
        elif state == "retired":
            pass  # retired by its policy (a make-before-break swap): gone, not degraded
        else:
            tot[f"{state}_replica_s"] += dt

    for replica, t, r, st, p in zip(*(events[k] for k in ("replica_id", "t_s", "role", "state", "p"))):
        if replica in last:
            add(last[replica], t)
        last[replica] = (t, r, st, p)
    for prev in last.values():
        add(prev, hi)
    for role, width in (planned_width or {}).items():
        tot = totals.setdefault(role, {"orphaned_replica_s": 0.0, "reconfiguring_replica_s": 0.0,
                                       "serving_replica_s_by_p": {}})
        tot["degraded_replica_s"] = (tot["orphaned_replica_s"] + tot["reconfiguring_replica_s"]
                                     + sum(v for p, v in tot["serving_replica_s_by_p"].items() if int(p) < width))
    return totals


def _totals_differ(entry: dict, expected: dict) -> List[str]:
    out = []
    for k, want in expected.items():
        got = entry[k]
        if isinstance(want, dict):
            # a width with zero seconds may be listed or not
            keys = {p for p in set(got) | set(want) if got.get(p, 0.0) or want.get(p, 0.0)}
            equal = all(math.isclose(got.get(p, 0.0), want.get(p, 0.0), abs_tol=1e-9) for p in keys)
        else:
            equal = math.isclose(got, want, abs_tol=1e-9)
        if not equal:
            out.append(k)
    return out


def _check_pp_summary(summary, events, roles):
    """outputs.v2: `summary.pp` (configured PP roles only) against `pp_replica_events`."""
    pp = summary.get("pp")
    if not isinstance(pp, dict) or not pp or not set(pp) <= set(roles):
        return ["summary.pp: expected PP roles from outputs.json"]
    if not set(events.get("role", ())) <= set(pp):
        return ["pp_replica_events: role missing from summary.pp"]
    errs = []
    totals = replica_seconds(events, summary["window"])
    for role, entry in pp.items():
        try:
            if (entry["reload"] not in RELOAD_MODES
                    or not all(math.isfinite(entry[k]) and entry[k] >= 0 for k in ("detect_s", "restart_s"))
                    or (entry["local_reload_bytes_per_s"] is not None
                        and not (0 < entry["local_reload_bytes_per_s"] < math.inf))):
                errs.append(f"summary.pp.{role}: invalid restart parameters")
            expected = totals.get(role, {"orphaned_replica_s": 0.0, "reconfiguring_replica_s": 0.0,
                                         "serving_replica_s_by_p": {}})
            errs += [f"summary.pp.{role}.{k}: differs from replica events" for k in _totals_differ(entry, expected)]
        except (TypeError, KeyError, AttributeError):
            errs.append(f"summary.pp.{role}: malformed totals")
    return errs


REPLICA_SUMMARY_KEYS = {"planned_width", "orphaned_replica_s", "reconfiguring_replica_s", "degraded_replica_s",
                        "serving_replica_s_by_p", "detect_s", "init_s", "reload"}
DETECT_COUNTERS = ("deferred_kills", "routed_to_dead", "failed_at_detect")


def _check_replica_summary(summary, events, roles) -> List[str]:
    """outputs.v3: `summary.replicas` (every configured role) against `replica_events`, and
    `summary.detection` (present iff some role has `detect_s > 0`)."""
    rep = summary.get("replicas")
    if not isinstance(rep, dict) or sorted(rep) != sorted(roles):
        return [f"summary.replicas: must have exactly the roles {list(roles)} of outputs.json"]
    if "pp" in summary:
        return ["summary.pp is replaced by summary.replicas in outputs.v3"]
    if not set(events.get("role", ())) <= set(rep):
        return ["replica_events: role missing from summary.replicas"]
    errs = []
    try:
        for role, entry in rep.items():
            if set(entry) - {"spotserve"} != REPLICA_SUMMARY_KEYS:
                errs.append(f"summary.replicas.{role}: keys {sorted(entry)} != {sorted(REPLICA_SUMMARY_KEYS)} (+ optional spotserve)")
            elif (not _int(entry["planned_width"]) or entry["planned_width"] < 1 or entry["reload"] not in RELOAD_MODES
                    or not all(_num(entry[k]) and math.isfinite(entry[k]) and entry[k] >= 0 for k in ("detect_s", "init_s"))):
                errs.append(f"summary.replicas.{role}: invalid parameters")
        if errs:
            return errs
        totals = replica_seconds(events, summary["window"], {r: e["planned_width"] for r, e in rep.items()})
        for role, entry in rep.items():
            errs += [f"summary.replicas.{role}.{k}: differs from replica events"
                     for k in _totals_differ(entry, totals[role])]
    except (TypeError, KeyError, AttributeError, ValueError):
        return ["summary.replicas: malformed totals"]
    det = summary.get("detection")
    delayed = any(e["detect_s"] > 0 for e in rep.values())
    if (det is not None) != delayed:
        errs.append("summary.detection: present exactly when some role has detect_s > 0")
    elif det is not None:
        try:
            by_role = det["by_role"]
            if set(det) != set(DETECT_COUNTERS) | {"by_role"} or sorted(by_role) != sorted(roles):
                errs.append("summary.detection: keys must be the counters plus by_role over every role")
            for role, d in by_role.items():
                if set(d) != set(DETECT_COUNTERS) | {"detect_s"} or d["detect_s"] != rep[role]["detect_s"] \
                        or not all(_int(d[k]) and d[k] >= 0 for k in DETECT_COUNTERS):
                    errs.append(f"summary.detection.by_role.{role}: malformed or differs from summary.replicas")
            for k in DETECT_COUNTERS:
                if det[k] != sum(d[k] for d in by_role.values()):
                    errs.append(f"summary.detection.{k}: not the sum over roles")
        except (TypeError, KeyError, AttributeError):
            errs.append("summary.detection: malformed")
    return errs


def role_replica_summaries(summary: dict) -> Dict[str, dict]:
    """Per-role replica summaries of a run, in the `outputs.v3` shape (`summary.replicas`), read
    from either schema: an `outputs.v2` `summary.pp` entry is converted (`restart_s` -> `init_s`;
    it has no `planned_width` / `degraded_replica_s`, which read None). {} for runs with neither
    (`outputs.v1`, legacy)."""
    if isinstance(summary.get("replicas"), dict):
        return summary["replicas"]
    out = {}
    for role, pp in (summary.get("pp") or {}).items():
        e = {k: v for k, v in pp.items() if k not in ("restart_s", "local_reload_bytes_per_s")}
        e.update(init_s=pp.get("restart_s"), planned_width=None, degraded_replica_s=None)
        out[role] = e
    return out


def validate_run_dir(run_dir: Path) -> List[str]:
    """Validates a run directory against the outputs schema it declares (`outputs.v3`, or the
    older `outputs.v1` / `outputs.v2`): outputs.json, every listed table against its frozen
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
    schema = o["schema"]
    for name in tables_for(o["level"], o["workload_form"], schema, o.get("passes") is True):
        fname, _ = table_file(name, schema)
        fp = run_dir / fname
        if not fp.is_file():
            errs.append(f"missing {fname}")
            continue
        tab = pq.read_table(fp)
        meta = o["files"][fname]
        if meta["rows"] != tab.num_rows or meta["bytes"] != fp.stat().st_size:
            errs.append(f"outputs.json files.{fname}: rows/bytes do not match the file")
        errs += validate_table(tab, name, slo, schema)
        t[name] = _normalize(tab).to_pydict()
    if schema == OUTPUTS_SCHEMA and "replica_events" in t and not errs:
        errs += _check_replica_summary(summary, t["replica_events"], o["roles"])
    elif schema == PP_OUTPUTS_SCHEMA and "replica_events" in t and not errs:
        errs += _check_pp_summary(summary, t["replica_events"], o["roles"])
    elif schema == V1_OUTPUTS_SCHEMA and set(summary) & set(SUMMARY_REPLICA_KEYS):
        errs.append("summary.pp requires outputs.v2, summary.replicas outputs.v3")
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
        if schema == OUTPUTS_SCHEMA:
            errs += _check_member_rows(rep, t["replica_events"])
    if "passes" in t and schema == OUTPUTS_SCHEMA:
        errs += _check_passes(t, o["roles"])
    # availability.md §5 blocks (each optional); sim_end = the end of the fleet grid.
    errs += validate_availability_blocks(summary, evs, insts, sim_end_s=max(f["t_hi"], default=None))
    return errs


def _check_member_rows(rep: dict, events: dict) -> List[str]:
    """ts_replica.v2: every row is a member of an execution the replica history placed on that
    worker (`attached`/`joined` rows give worker -> replica and its members in slot order), and
    the member rows of one (interval, worker) agree on the execution's gauges and counters."""
    placed = {}
    for w, rid, members in zip(events["worker"], events["replica_id"], events["member_ids"]):
        if w is not None:
            placed[w] = (rid, list(members))
    shared = [c.name for c in TS_REPLICA if c.name not in ("worker", "replica_id", "member_slot", "instance", "state",
                                                            "running", "waiting", "inbound", "kv_util")]
    first = {}
    for k in range(len(rep["worker"])):
        w, rid, slot, inst = rep["worker"][k], rep["replica_id"][k], rep["member_slot"][k], rep["instance"][k]
        if w not in placed:
            return [f"ts_replica row {k}: worker {w} has no attached or joined row in replica_events"]
        if placed[w][0] != rid or slot >= len(placed[w][1]) or placed[w][1][slot] != inst:
            return [f"ts_replica row {k}: (replica_id, member_slot, instance) differs from replica_events"]
        lead = first.setdefault((rep["t_lo"][k], w), k)
        if any(rep[c][k] != rep[c][lead] for c in shared):
            return [f"ts_replica row {k}: execution counters differ between member rows of worker {w}"]
    return []


def _check_passes(t: dict, roles: Sequence[str]) -> List[str]:
    """Per-pass tables (outputs.v3): every pass has its stage rows (one at P = 1) and its entry
    rows, and each worker's `seq` strictly increases in report order."""
    ps, st, en = t["passes"], t["pass_stages"], t["pass_entries"]
    errs = []
    if sorted(set(st["pass"])) != list(ps["pass"]):
        errs.append("pass_stages: every pass of passes.parquet must have its stage rows")
    # A pass listing fewer than its P stages was cut by a kill: every entry of it is `killed`
    # (schemas §6.7.9).
    killed: Dict[int, bool] = {}
    for x, outcome in zip(en["pass"], en["outcome"]):
        killed[x] = killed.get(x, True) and outcome == "killed"
    for k, m, width in _stage_groups(st):
        if m < width and not killed.get(st["pass"][k], False):
            errs.append(f"pass_stages: pass {st['pass'][k]} lists {m} of its {width} stages "
                        "but is not a killed pass (every entry outcome killed)")
            break
    counts: Dict[int, int] = {}
    for x in en["pass"]:
        counts[x] = counts.get(x, 0) + 1
    if any(min(counts.get(x, 0), 65535) != n for x, n in zip(ps["pass"], ps["entries"])):
        errs.append("passes.entries: differs from the rows of pass_entries")
    last: Dict[int, int] = {}
    for w, q in zip(ps["worker"], ps["seq"]):
        if last.get(w, -1) >= q:
            errs.append(f"passes: seq of worker {w} not strictly increasing")
            break
        last[w] = q
    return errs


# ------------------------------------------------------------------------------ availability (§5)
# docs/design/availability.md §5 (rev. 7). Owned by WP P3; R3's binary and its outputs fixture
# (spotlab/tests/fixtures/avail_outputs_v1/, README there) must satisfy these rules.
WINDOW_OUTCOMES = ("opened", "suppressed", "not_triggered", "not_applicable")
WINDOW_KEYS = {
    "opened": {"outcome", "start_s", "end1_s", "end_s", "d_s", "u", "set"},
    "suppressed": {"outcome", "open_until_s"},
    "not_triggered": {"outcome"},
    "not_applicable": {"outcome"},
}
UNAVAIL_REASONS = ("window", "cap", "launch_draw", "od_in_spot_window")
LAUNCH_UNAVAILABLE_V4_KEYS = ("reason", "window_event_id", "retry_at_s", "key_ns")
PURPOSES = ("initial", "replacement", "standby", "fallback", "rebalance")
RECOVERY_PHASES = ("notice", "kill", "retry")
RECOVERY_OUTCOMES = {"promoted": {"standby"}, "launched": {"inst", "market"}, "adopted": {"inst"},
                     "retry": {"at"}, "open": set()}
REBALANCE_TRANSITIONS = ("fallback_created", "prespin_started", "abandoned", "committed", "committed_od_terminated",
                         "drained", "drain_timeout", "drain_interrupted", "fallback_interrupted",
                         "adopted_as_recovery")
REBALANCE_TERMINAL = ("committed_od_terminated", "drained", "drain_timeout", "drain_interrupted",
                      "fallback_interrupted", "adopted_as_recovery")
AFTER_COMMITTED = ("drained", "drain_timeout", "drain_interrupted")
NOTE_REASONS = ("none", "notice", "kill", "refused")
FULFILMENT_OUTCOMES = ("promoted", "launched", "adopted")
REBALANCE_COUNTERS = ("prespin_started", "committed", "committed_od_terminated", "abandoned", "drained",
                      "drain_timeouts", "drain_interrupted", "adopted_as_recovery", "probe_deferred_deficit",
                      "probe_deferred_budget")
AVAIL_COUNTERS = ("events", "opened", "suppressed", "not_triggered", "not_applicable", "coverage_s", "refusals")
AVAIL_SCOPES = ("window", "run")
EVENT_STREAM_VERSION = "pool_event_stream.v1"
# Contract chosen by P3 where §5 says only "the same share and seconds per sub-window": each role
# of `fleet_mix` carries `subwindows: [{k, realized_spot_share, od_fallback_instance_s, deficit_s}]`,
# one entry per `summary.subwindows.items` entry (an empty list when `subwindow_s` is unset).
FLEET_MIX_ROLE_KEYS = {"realized_spot_share", "od_fallback_instance_s", "deficit_s", "rebalance", "subwindows"}
FLEET_MIX_SUBWINDOW_KEYS = {"k", "realized_spot_share", "od_fallback_instance_s", "deficit_s"}
SUBWINDOW_ITEM_KEYS = {"k", "t0_s", "t1_s", "cost", "bill", "n_counted", "n_slo"}
BILL_ITEMS = ("serving", "idle", "standby", "startup", "noticed", "refunded", "transfer", "total")
_TOL = 1e-9


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _close(a, b) -> bool:
    return math.isclose(a, b, rel_tol=_TOL, abs_tol=_TOL)


def _pool_ok(p) -> bool:
    if not isinstance(p, str):
        return False
    parts = p.split("|")
    return len(parts) == 3 and all(parts) and parts[2] in ("spot", "on_demand")


def _key_ns_ok(k) -> bool:
    if not isinstance(k, str) or ":" not in k:
        return False
    a, b = k.split(":", 1)
    return a in ("active", "standby") and b in ROLES


def check_window_details(w, where: str) -> List[str]:
    """`pool_event.details.window` (the WindowOutcome serde form, spotlab-core/tests/serde_forms.rs).
    `u` and `set` are nullable: both are null for an explicit event `unavailable_s`."""
    if not isinstance(w, dict) or w.get("outcome") not in WINDOW_OUTCOMES:
        return [f"{where}: window must be an object with outcome in {WINDOW_OUTCOMES}"]
    o = w["outcome"]
    if set(w) != WINDOW_KEYS[o]:
        return [f"{where}: window keys {sorted(w)} != {sorted(WINDOW_KEYS[o])}"]
    errs = []
    if o == "opened":
        for k in ("start_s", "end1_s", "end_s", "d_s"):
            if not _num(w[k]):
                errs.append(f"{where}: window.{k} must be a finite number")
        if errs:
            return errs
        if w["d_s"] < 0 or w["end_s"] < w["start_s"] or w["end1_s"] < w["start_s"]:
            errs.append(f"{where}: an opened window needs d_s ≥ 0 and start_s ≤ end_s, end1_s")
        if w["u"] is not None and not (_num(w["u"]) and 0.0 <= w["u"] < 1.0):
            errs.append(f"{where}: window.u must be null or in [0, 1)")
        if w["set"] is not None and not (isinstance(w["set"], str) and w["set"]):
            errs.append(f"{where}: window.set must be null or a non-empty string")
    elif o == "suppressed" and not _num(w["open_until_s"]):
        errs.append(f"{where}: window.open_until_s must be a finite number")
    return errs


def check_policy_note(n, where: str) -> List[str]:
    """`opf_note` row `details`: the typed PolicyNote (availability.md §3.5.3, §5)."""
    if not isinstance(n, dict) or n.get("note") not in ("recovery", "rebalance"):
        return [f"{where}: note must be an object with note = recovery | rebalance"]
    if n["note"] == "recovery":
        extra = RECOVERY_OUTCOMES.get(n.get("outcome"))
        if extra is None:
            return [f"{where}: recovery outcome {n.get('outcome')!r} not in {list(RECOVERY_OUTCOMES)}"]
        want = {"note", "victim", "phase", "outcome"} | extra
        if set(n) != want:
            return [f"{where}: recovery keys {sorted(n)} != {sorted(want)}"]
        errs = []
        if not _int(n["victim"]) or n["phase"] not in RECOVERY_PHASES:
            errs.append(f"{where}: recovery victim must be an instance id and phase in {RECOVERY_PHASES}")
        for k in ("standby", "inst"):
            if k in n and not _int(n[k]):
                errs.append(f"{where}: recovery {k} must be an instance id")
        if "market" in n and n["market"] not in ("spot", "on_demand"):
            errs.append(f"{where}: recovery market {n['market']!r}")
        if "at" in n and not _num(n["at"]):
            errs.append(f"{where}: recovery at must be a finite time")
        return errs
    want = {"note", "od", "spot", "transition", "reason"}
    if set(n) != want:
        return [f"{where}: rebalance keys {sorted(n)} != {sorted(want)}"]
    errs = []
    if not _int(n["od"]) or not (n["spot"] is None or _int(n["spot"])):
        errs.append(f"{where}: rebalance od must be an instance id and spot an id or null")
    if n["transition"] not in REBALANCE_TRANSITIONS:
        errs.append(f"{where}: rebalance transition {n['transition']!r}")
    if n["reason"] not in NOTE_REASONS:
        errs.append(f"{where}: rebalance reason {n['reason']!r}")
    return errs


# Rebalance transitions that end a replacement's ownership (schemas.md §6.3a `deficit_s`).
OWNERSHIP_CLOSE = ("committed", "committed_od_terminated", "abandoned", "adopted_as_recovery")


def check_note_invariants(notes: Sequence[dict]) -> List[str]:
    """Check §5 invariant 6 and the schemas.md §6.3a ownership rules in row order.

    A prespin opens one replacement id per fallback. An ownership-closing note must name the
    same id. Other terminal transitions require ownership to be closed already. Open ownership
    at the run end is valid.
    """
    errs = []
    fb: Dict[int, List[str]] = {}
    fulfil: Dict[int, int] = {}
    owner: Dict[int, int] = {}  # od -> replacement whose ownership is open
    for n in notes:
        if n.get("note") == "rebalance":
            fb.setdefault(n["od"], []).append(n["transition"])
            t, od, spot = n["transition"], n["od"], n.get("spot")
            if t == "prespin_started":
                if spot is None:
                    errs.append(f"opf_note: fallback od={od}: prespin_started must name its replacement in spot")
                elif od in owner:
                    errs.append(f"opf_note: fallback od={od}: prespin_started while replacement {owner[od]} is still owned")
                else:
                    owner[od] = spot
            elif t in OWNERSHIP_CLOSE:
                if od not in owner:
                    errs.append(f"opf_note: fallback od={od}: {t} has no open ownership")
                elif spot != owner[od]:
                    errs.append(f"opf_note: fallback od={od}: {t} must name replacement {owner[od]} "
                                f"in spot (got {spot}); its ownership would stay open")
                else:
                    del owner[od]
            elif t in REBALANCE_TERMINAL and od in owner:
                errs.append(f"opf_note: fallback od={od}: {t} while replacement {owner[od]} is still owned")
        elif n.get("note") == "recovery" and n.get("outcome") in FULFILMENT_OUTCOMES:
            fulfil[n["victim"]] = fulfil.get(n["victim"], 0) + 1
    for od, seq in sorted(fb.items()):
        term = [i for i, t in enumerate(seq) if t in REBALANCE_TERMINAL]
        if len(term) > 1:
            errs.append(f"opf_note: fallback od={od} has {len(term)} terminal transitions {seq}")
        elif term and term[0] != len(seq) - 1:
            errs.append(f"opf_note: fallback od={od} has transitions after its terminal one {seq}")
        for i, t in enumerate(seq):
            nxt = seq[i + 1] if i + 1 < len(seq) else None
            if t == "committed" and nxt is not None and nxt not in AFTER_COMMITTED:
                errs.append(f"opf_note: fallback od={od}: committed followed by {nxt!r} {seq}")
    for v, k in sorted(fulfil.items()):
        if k > 1:
            errs.append(f"opf_note: recovery victim {v} has {k} promoted/launched/adopted outcomes")
    return errs


def validate_availability_blocks(summary: dict, instance_events: Sequence[dict], instances: Sequence[dict],
                                 sim_end_s: Optional[float] = None) -> List[str]:
    """The availability.md §5 additions of one run: `details.window`, the `launch_unavailable`
    details, `instances.purpose`, `opf_note` rows, `summary.{availability, fleet_mix, event_stream,
    subwindows}` and invariants 1–6, each in its declared scope. Every block is optional; a
    present block is checked. ``sim_end_s`` enables the run-scope bound of invariant 4. Usable on
    the hand-written 3-file fixture (§4.0 (i)); `validate_run_dir` calls it too."""
    errs: List[str] = []
    window = summary.get("window") or [0.0, 0.0]
    t_warm, t_end = float(window[0]), float(window[1])
    in_win = lambda t: t_warm <= t < t_end  # noqa: E731
    avail = summary.get("availability")
    evs = list(instance_events)
    insts = list(instances)
    # pool_event rows: details.window iff `params` is set (summary.availability present).
    for k, e in enumerate(evs):
        if e.get("kind") != "pool_event":
            continue
        d = e.get("details") or {}
        if avail is not None:
            if "window" not in d:
                errs.append(f"instance_events row {k}: pool_event without details.window")
            else:
                errs += check_window_details(d["window"], f"instance_events row {k}")
        elif "window" in d:
            errs.append(f"instance_events row {k}: details.window without summary.availability")
    # launch_unavailable details (new binary): required with availability, typed when present.
    refusals: Dict[str, List[float]] = {}
    for k, e in enumerate(evs):
        if e.get("kind") != "launch_unavailable":
            continue
        d = e.get("details") or {}
        w = f"instance_events row {k} (launch_unavailable)"
        present = [x for x in LAUNCH_UNAVAILABLE_V4_KEYS if x in d]
        if not present and avail is None:
            continue
        if len(present) != len(LAUNCH_UNAVAILABLE_V4_KEYS):
            errs.append(f"{w}: details must carry all of {LAUNCH_UNAVAILABLE_V4_KEYS}")
            continue
        if d["reason"] not in UNAVAIL_REASONS:
            errs.append(f"{w}: reason {d['reason']!r} not in {UNAVAIL_REASONS}")
        we = d["window_event_id"]
        if we is not None and not _int(we):
            errs.append(f"{w}: window_event_id must be an event id or null")
        if d["reason"] in ("cap", "launch_draw") and we is not None:
            errs.append(f"{w}: window_event_id must be null for reason {d['reason']}")
        if not (_num(d["retry_at_s"]) and d["retry_at_s"] >= e["t_s"]):
            errs.append(f"{w}: retry_at_s must be a finite time ≥ t_s")
        if not _key_ns_ok(d["key_ns"]):
            errs.append(f"{w}: key_ns {d['key_ns']!r} must be active|standby:<role>")
        if d["reason"] == "window":
            refusals.setdefault(d.get("pool"), []).append(e["t_s"])
    # instances.purpose iff fleet_mix.
    fm = summary.get("fleet_mix")
    for i in insts:
        if fm is not None and i.get("purpose") not in PURPOSES:
            errs.append(f"instances.jsonl id {i.get('id')}: purpose {i.get('purpose')!r} not in {PURPOSES}")
        elif fm is None and "purpose" in i:
            errs.append(f"instances.jsonl id {i.get('id')}: purpose without summary.fleet_mix")
    # opf_note rows and invariant 6.
    notes = []
    for k, e in enumerate(evs):
        if e.get("kind") == "opf_note":
            ne = check_policy_note(e.get("details"), f"instance_events row {k} (opf_note)")
            errs += ne
            if not ne:
                notes.append(e["details"])
    errs += check_note_invariants(notes)
    es = summary.get("event_stream")
    es_ok = isinstance(es, dict) and set(es) == {"version", "cutoff_s", "n_events", "sha256"}
    # summary.availability and invariants 1–5.
    if avail is not None:
        if not isinstance(avail, dict) or set(avail) != {"per_pool"} or not isinstance(avail["per_pool"], dict):
            errs.append("summary.availability: must be {per_pool: {<PoolKey>: counters}}")
        else:
            want = {f"{c}_{s}" for c in AVAIL_COUNTERS for s in AVAIL_SCOPES}
            used = {i.get("pool") for i in insts} | {(e.get("details") or {}).get("pool") for e in evs
                                                     if e.get("kind") == "launch_unavailable"}
            sum_events_window = 0
            for pool, c in sorted(avail["per_pool"].items()):
                w = f"summary.availability.per_pool[{pool}]"
                if not _pool_ok(pool):
                    errs.append(f"{w}: not a canonical PoolKey")
                if not isinstance(c, dict) or set(c) != want:
                    errs.append(f"{w}: keys must be {sorted(want)}")
                    continue
                bad = sorted(k for k, v in c.items()
                             if not (_num(v) and v >= 0 and (k.startswith("coverage_s") or _int(v))))
                if bad:
                    errs.append(f"{w}: {bad} must be non-negative (integer counts, finite coverage_s)")
                    continue
                for s in AVAIL_SCOPES:  # invariant 1
                    parts = sum(c[f"{x}_{s}"] for x in WINDOW_OUTCOMES)
                    if parts != c[f"events_{s}"]:
                        errs.append(f"{w}: invariant 1 ({s}): outcomes sum {parts} != events_{s} {c[f'events_{s}']}")
                pe = ((summary.get("per_pool") or {}).get(pool) or {}).get("pool_events", 0)
                if c["events_window"] != pe:  # invariant 2
                    errs.append(f"{w}: invariant 2: events_window {c['events_window']} != "
                                f"summary.per_pool.pool_events {pe}")
                sum_events_window += c["events_window"]
                ts = refusals.get(pool, [])
                if c["refusals_run"] != len(ts):  # invariant 3
                    errs.append(f"{w}: invariant 3: refusals_run {c['refusals_run']} != {len(ts)} "
                                "launch_unavailable rows with reason window")
                if c["refusals_window"] != sum(1 for t in ts if in_win(t)):
                    errs.append(f"{w}: refusals_window {c['refusals_window']} != window refusals in [t_warm, t_end)")
                if c["coverage_s_window"] > (t_end - t_warm) * (1 + _TOL) + _TOL:  # invariant 4
                    errs.append(f"{w}: invariant 4: coverage_s_window > t_end − t_warm")
                if sim_end_s is not None and c["coverage_s_run"] > sim_end_s * (1 + _TOL) + _TOL:
                    errs.append(f"{w}: invariant 4: coverage_s_run > sim_end")
                for x in ("events", "refusals", "coverage_s"):
                    if c[f"{x}_window"] > c[f"{x}_run"] * (1 + _TOL) + _TOL:
                        errs.append(f"{w}: {x}_window > {x}_run")
                if pool in used:  # every pool_event row of a used pool is kept (used_pools.v2)
                    rows = [e for e in evs if e.get("kind") == "pool_event"
                            and (e.get("details") or {}).get("pool") == pool
                            and isinstance((e.get("details") or {}).get("window"), dict)]
                    for s, sel in (("run", rows), ("window", [e for e in rows if in_win(e["t_s"])])):
                        got = {x: sum(1 for e in sel if e["details"]["window"].get("outcome") == x)
                               for x in WINDOW_OUTCOMES}
                        exp = {x: c[f"{x}_{s}"] for x in WINDOW_OUTCOMES}
                        if got != exp:
                            errs.append(f"{w}: {s}-scope outcome counts {exp} != pool_event rows {got}")
            # The converse of invariants 2 and 3, and §5's pool set: every `summary.per_pool` pool
            # (the universe, every instantiated pool, pools with events), every instance's pool and
            # every pool with window refusals has a per_pool entry (none is dropped silently).
            per_pool = avail["per_pool"]
            for pool, pc in sorted((summary.get("per_pool") or {}).items()):
                pe = (pc or {}).get("pool_events", 0) if isinstance(pc, dict) else 0
                if pool not in per_pool:
                    errs.append(f"summary.availability.per_pool: missing pool {pool} "
                                f"(in summary.per_pool; pool_events = {pe})")
            for pool in sorted({i.get("pool") for i in instances if isinstance(i, dict)} - set(per_pool)
                               - set(summary.get("per_pool") or {}) - {None}):
                errs.append(f"summary.availability.per_pool: missing pool {pool} (an instance's pool)")
            for pool in sorted(p for p in refusals if isinstance(p, str) and p not in per_pool):
                errs.append(f"summary.availability.per_pool: missing pool {pool} "
                            f"({len(refusals[pool])} launch_unavailable rows with reason window)")
            if es_ok and _int(es["n_events"]):  # invariant 5
                if es["n_events"] < sum_events_window or (t_warm == 0 and es["n_events"] != sum_events_window):
                    errs.append(f"invariant 5: event_stream.n_events {es['n_events']} vs Σ events_window "
                                f"{sum_events_window} (≥, and = when t_warm = 0)")
    # summary.event_stream
    if es is not None:
        if not es_ok:
            errs.append("summary.event_stream: keys must be version, cutoff_s, n_events, sha256")
        else:
            if es["version"] != EVENT_STREAM_VERSION:
                errs.append(f"summary.event_stream.version {es['version']!r} != {EVENT_STREAM_VERSION!r}")
            if not (_num(es["cutoff_s"]) and _close(es["cutoff_s"], t_end)):
                errs.append(f"summary.event_stream.cutoff_s {es['cutoff_s']} != t_end {t_end}")
            if not (_int(es["n_events"]) and es["n_events"] >= 0):
                errs.append("summary.event_stream.n_events must be a non-negative integer")
            h = es["sha256"]
            if not (isinstance(h, str) and len(h) == 64 and all(ch in "0123456789abcdef" for ch in h)):
                errs.append("summary.event_stream.sha256 must be 64 lowercase hex digits")
    # summary.subwindows
    sw = summary.get("subwindows")
    n_items = 0
    if sw is not None:
        errs += _check_subwindows(sw, summary, t_warm, t_end)
        if isinstance(sw, dict) and isinstance(sw.get("items"), list):
            n_items = len(sw["items"])
    # summary.fleet_mix
    if fm is not None:
        if not isinstance(fm, dict) or not fm or any(r not in ROLES for r in fm):
            errs.append(f"summary.fleet_mix: keys must be roles {ROLES}")
        else:
            for role, m in fm.items():
                w = f"summary.fleet_mix.{role}"
                if not isinstance(m, dict) or set(m) != FLEET_MIX_ROLE_KEYS:
                    errs.append(f"{w}: keys must be {sorted(FLEET_MIX_ROLE_KEYS)}")
                    continue
                errs += _check_share_seconds(m, w)
                rb = m["rebalance"]
                if not isinstance(rb, dict) or set(rb) != set(REBALANCE_COUNTERS) or \
                        not all(_int(v) and v >= 0 for v in rb.values()):
                    errs.append(f"{w}.rebalance: keys must be {REBALANCE_COUNTERS} with non-negative counts")
                subs = m["subwindows"]
                if not isinstance(subs, list) or len(subs) != n_items:
                    errs.append(f"{w}.subwindows: one entry per summary.subwindows item ({n_items})")
                    continue
                for k, x in enumerate(subs):
                    if not isinstance(x, dict) or set(x) != FLEET_MIX_SUBWINDOW_KEYS or x["k"] != k:
                        errs.append(f"{w}.subwindows[{k}]: keys must be {sorted(FLEET_MIX_SUBWINDOW_KEYS)}, k = {k}")
                        continue
                    errs += _check_share_seconds(x, f"{w}.subwindows[{k}]")
    return errs


def _check_share_seconds(m: dict, w: str) -> List[str]:
    errs = []
    s = m["realized_spot_share"]
    if s is not None and not (_num(s) and -_TOL <= s <= 1 + _TOL):
        errs.append(f"{w}: realized_spot_share must be null or in [0, 1]")
    for k in ("od_fallback_instance_s", "deficit_s"):
        if not (_num(m[k]) and m[k] >= 0):
            errs.append(f"{w}: {k} must be a non-negative number")
    return errs


def subwindow_bounds(t_warm: float, t_end: float, d: float) -> List[float]:
    """The sub-window boundaries of [t_warm, t_end) (§5; `record.rs` `subwindow_bounds`, same
    doubles): b_k = t_warm + kΔ for every k with b_k < t_end, then t_end, keeping only boundaries
    strictly greater than the previous one; [] when t_end ≤ t_warm. No zero-width item
    (⌈(t_end − t_warm)/Δ⌉ items up to floating-point rounding)."""
    at = lambda k: t_warm + k * d  # noqa: E731 (the Rust expression `t_warm + k as f64 * delta`)
    n = max(0, math.ceil((t_end - t_warm) / d))
    while n > 0 and at(n - 1) >= t_end:
        n -= 1
    while at(n) < t_end:
        n += 1
    if not n:
        return []
    b = []
    for x in [at(k) for k in range(n)] + [t_end]:
        if not b or x > b[-1]:
            b.append(x)
    return b


def _check_subwindows(sw, summary: dict, t_warm: float, t_end: float) -> List[str]:
    """`summary.subwindows` (§5): w_k = [b_k, b_{k+1}) over `subwindow_bounds` (b_k = t_warm + kΔ
    while < t_end, then t_end); each bill itemized like `summary.bill`; residual = bill.total −
    Σ cost_k; the sub-windows tile the costed window, so Σ n_counted and Σ n_slo equal the summary's."""
    if not isinstance(sw, dict) or set(sw) != {"subwindow_s", "items", "residual_cost"}:
        return ["summary.subwindows: keys must be subwindow_s, items, residual_cost"]
    d = sw["subwindow_s"]
    if not (_num(d) and d > 0) or not isinstance(sw["items"], list) or not _num(sw["residual_cost"]):
        return ["summary.subwindows: subwindow_s > 0, items a list and residual_cost a number"]
    errs = []
    bounds = subwindow_bounds(t_warm, t_end, d)
    n_want = max(0, len(bounds) - 1)
    items = sw["items"]
    if len(items) != n_want:
        errs.append(f"summary.subwindows: {len(items)} items != ⌈(t_end − t_warm)/Δ⌉ = {n_want} "
                    "(the subwindow_bounds count)")
    slo = sorted(summary.get("slo") or {})
    tot_cost, tot_n, tot_slo = 0.0, 0, {L: 0 for L in slo}
    for k, it in enumerate(items):
        w = f"summary.subwindows.items[{k}]"
        if not isinstance(it, dict) or set(it) != SUBWINDOW_ITEM_KEYS:
            errs.append(f"{w}: keys must be {sorted(SUBWINDOW_ITEM_KEYS)}")
            continue
        t0, t1 = (bounds[k], bounds[k + 1]) if k < n_want else (math.nan, math.nan)
        if it["k"] != k or not (_num(it["t0_s"]) and _close(it["t0_s"], t0)) or \
                not (_num(it["t1_s"]) and _close(it["t1_s"], t1)):
            errs.append(f"{w}: k, t0_s, t1_s must be {k}, {t0}, {t1}")
        b = it["bill"]
        if not isinstance(b, dict) or set(b) != set(BILL_ITEMS) or not all(_num(v) for v in b.values()):
            errs.append(f"{w}.bill: keys must be {BILL_ITEMS} (finite numbers)")
            continue
        parts = b["serving"] + b["idle"] + b["standby"] + b["startup"] + b["noticed"] - b["refunded"] + b["transfer"]
        if not _close(parts, b["total"]):
            errs.append(f"{w}.bill: total {b['total']} != categories − refunded + transfer {parts}")
        if not (_num(it["cost"]) and _close(it["cost"], b["total"])):
            errs.append(f"{w}: cost != bill.total")
        if not (_int(it["n_counted"]) and it["n_counted"] >= 0):
            errs.append(f"{w}: n_counted must be a non-negative integer")
            continue
        if not isinstance(it["n_slo"], dict) or sorted(it["n_slo"]) != slo or \
                not all(_int(v) and 0 <= v <= it["n_counted"] for v in it["n_slo"].values()):
            errs.append(f"{w}: n_slo must map every SLO name {slo} to a count ≤ n_counted")
            continue
        tot_cost += it["cost"]
        tot_n += it["n_counted"]
        for L in slo:
            tot_slo[L] += it["n_slo"][L]
    if errs:
        return errs
    total = (summary.get("bill") or {}).get("total")
    if _num(total) and not _close(sw["residual_cost"], total - tot_cost):
        errs.append(f"summary.subwindows.residual_cost {sw['residual_cost']} != bill.total − Σ cost_k {total - tot_cost}")
    if "n_counted" in summary and tot_n != summary["n_counted"]:
        errs.append(f"summary.subwindows: Σ n_counted {tot_n} != summary.n_counted {summary['n_counted']}")
    for L in slo:
        if tot_slo[L] != (summary["slo"][L] or {}).get("n_slo"):
            errs.append(f"summary.subwindows: Σ n_slo.{L} {tot_slo[L]} != summary.slo.{L}.n_slo")
    return errs

# ------------------------------------------------------------------------------ markdown
_TITLES = {
    "requests": "`requests.parquet` (`requests.v3`): one row per logical request",
    "sessions": "`sessions.parquet` (`sessions.v2`): one row per started session (closed loop)",
    "flows": "`flows.parquet` (`flows.v2`, full only): one row per flow",
    "ts_fleet": "`ts_fleet.parquet` (`ts_fleet.v1`): one row per interval",
    "ts_role": "`ts_role.parquet` (`ts_role.v1`): one row per (interval, role)",
    "ts_replica": "`ts_replica.parquet` (`ts_replica.v2`): one row per (interval, replica member)",
    "actions": "`actions.parquet` (`actions.v1`): one row per action",
    "replica_events": "`replica_events.parquet` (`replica_events.v1`, every level, §6.7.8): one row per replica lifecycle transition",
    "passes": "`passes.parquet` (`passes.v2`, `--passes` only, §6.7.9): one row per retired engine pass",
    "pass_entries": "`pass_entries.parquet` (`pass_entries.v1`, `--passes` only): one row per entry of a pass",
    "pass_stages": "`pass_stages.parquet` (`pass_stages.v1`, `--passes` only): one row per stage of a retired pass (a pass cut by a kill: its started stages only)",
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
