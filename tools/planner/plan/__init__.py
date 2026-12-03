"""Run planner: `experiment.v2` / `experiment.v3` (schemas §5, docs/design/search-v3.md) →
`candidates.parquet` + one `run.v2` TOML per run.

experiment.v3 (tools/planner/search3.py) adds engine variants, per-hardware vLLM scheduler
defaults, per-type TP, shape-level feasibility (`plan --stage shapes` → shapes.parquet), exact
dominance, headroom fleet sizing (`size` → sizing.json → `plan --stage main --sizing`), P/D
k-scaling, failure-free re-billing and cell-scoped policy reduction. A v2 spec plans as before.

Stages (arch §4.2 P4 + run planner):

1. **Enumerate** `[search.*]` per role (P/D: prefill × decode filtered by `pd_ratio`), apply
   static feasibility (`feasibility.py`), write `candidates.parquet` with rejection reasons.
2. **Cells**: cross product of the list-valued `[lifecycle]`, `[network]` and `[environment]`
   axes (+ robustness alternatives around `headline_cells`).
3. **t_end = "auto"**: per cell from the reference fleet (largest spot fleet among feasible
   candidates) and §6.3's thresholds.
4. **Runs**: candidates × cells × modes × reps (rep i < n_selection → selection, else held-out),
   keyed by `planner_key` = id of the canonical expanded config (idempotent: re-planning the
   same spec yields byte-identical outputs).

`rate = "calibrate"` is resolved by `calibrate.py` (it needs spotlab-run) and passed in here.
"""

from __future__ import annotations

# Names the module had before it became a package (import surface kept stable).
import copy
import hashlib
import itertools
import json
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
import tomli_w
from .. import catalog as C
from .. import defaults as DF
from .. import search3 as S3
from .. import speculation as SP
from ..feasibility import KV_DERIVED, VLLM_DEFAULT, Context, RoleChoice, RoleResult, check_pair, check_role
from ..ids import canonical_json, id_of, rep_seed, split_of

from .common import (  # noqa: F401
    MODES,
    DEFAULT_ZONE,
    REPO,
    REPLACE_AT,
    REPLACE_AT_POLICIES,
    MIGRATION_POLICIES,
    MIGRATION_PARAMS,
    MIGRATION_MODES,
    POLICY_PARAMS,
    PlanError,
    Options,
    load_spec,
    _find,
    spec_hash,
    resolve,
    _as_list,
    options_dict,
    SIZING_OPTION_KEYS,
    sizing_options,
)
from .candidates import (  # noqa: F401
    Candidate,
    _role_choices,
    _policies,
    _replace_ats,
    _migration_axes,
    _policy_tables,
    _pd_ok,
    _id_table,
    enumerate_candidates,
    _policy_index,
    shape_table,
    _v3_role_choice,
    enumerate_v3,
    _engine_signature,
    assert_candidate_identity,
    build_context,
)
from .reduction import (  # noqa: F401
    dedup_on_demand,
    apply_reduction,
    ff_rebill_groups,
)
from .network import (  # noqa: F401
    NETWORK_FLOATS,
    PER_CLIENT_WORDS,
    AGGREGATE_WORDS,
    HANDOFF_PROTOCOLS,
    _rate,
    network_section,
    SHARING_MODES,
    FLOW_CLASSES,
    HANDOFF_FLOW_CAPS,
    _flow_sharing,
)
from .cells import (  # noqa: F401
    Cell,
    _axes,
    _set_axis,
    _num,
    ENV_FLOAT_KEYS,
    LIFECYCLE_FLOATS,
    expand_cells,
    SHAPE_KEYS,
    _resolve_env,
    _matches,
    robustness_cells,
    provider_variant,
    cell_model,
    regime_cycle_s,
    B_N_REF,
    B_WINDOW_S,
    burstiness_B,
    resolve_t_end,
    refund_horizon_s,
    mark_headline,
)
from .run_config import (  # noqa: F401
    notice_lead_s,
    RUN_LIFECYCLE_DEFAULTS,
    RUN_DESER_GBPS,
    replace_delay_s,
    weight_load_s,
    refstats_key,
    ensure_refstats,
    K_COVERAGE_MIN_SHARE,
    ec_k_set,
    HAZARD_FREE_PROCESSES,
    ec_t0,
    mixed_prefill,
    scheduler_section,
    ROLE_ENGINE_KEYS,
    _role_engine,
    engine_section,
    splice_copies,
    workload_section,
    run_config,
    _candidate_network,
    _floats,
    PlannedRun,
    pd_per_instance_note,
)
from .stages import (  # noqa: F401
    plan,
    _write_candidates,
    _write_rows,
    shape_universe,
    plan_shapes_stage,
)
