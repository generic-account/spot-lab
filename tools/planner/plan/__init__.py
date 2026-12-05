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

from ..policies import MIGRATION_POLICIES as MIGRATION_POLICIES
from .candidates import (
    Candidate as Candidate,
    assert_candidate_identity as assert_candidate_identity,
    build_context as build_context,
    enumerate_candidates as enumerate_candidates,
    shape_table as shape_table,
)
from .cells import (
    expand_cells as expand_cells,
    mark_headline as mark_headline,
    resolve_t_end as resolve_t_end,
    robustness_cells as robustness_cells,
)
from .common import (
    DEFAULT_ZONE as DEFAULT_ZONE,
    Options as Options,
    PP_PARAMS as PP_PARAMS,
    PP_POLICIES as PP_POLICIES,
    PlanError as PlanError,
    load_spec as load_spec,
    sizing_options as sizing_options,
    spec_hash as spec_hash,
)
from .network import network_section as network_section
from .reduction import (
    apply_reduction as apply_reduction,
    dedup_on_demand as dedup_on_demand,
    ff_rebill_groups as ff_rebill_groups,
)
from .run_config import (
    ROLE_ENGINE_KEYS as ROLE_ENGINE_KEYS,
    ec_k_set as ec_k_set,
    ec_t0 as ec_t0,
    engine_section as engine_section,
    mixed_prefill as mixed_prefill,
    replace_delay_s as replace_delay_s,
    run_config as run_config,
    scheduler_section as scheduler_section,
    splice_copies as splice_copies,
    weight_load_s as weight_load_s,
)
from .stages import plan as plan
