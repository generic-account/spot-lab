"""Policy names shared by the planner and CP registry."""

# Decode-migration policies (IL patch 8, docs/design/migration.md §4) and their parameters, each a
# sweepable axis in [search] (or every role's table, like policy). A candidate of such a policy
# carries the chosen values as `policy_params`; run.v2 gets them as a [policy] table.
# `oracle_admission` is the labeled oracle baseline (reads target output lengths).
MIGRATION_POLICIES = ("migrate_all", "jit_hybrid", "admission_hybrid", "oracle_admission")
