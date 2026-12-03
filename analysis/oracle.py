"""Oracle policies (arch §5: any policy reading hidden information is named ``oracle_*``).

An oracle (``oracle_admission``: a clairvoyant surrogate within a restricted plan class, not a
proven upper bound) is a **reference line only**: it is never a selectable candidate, so it is
kept out of c_A / c_F, regret, Pareto fronts and envelopes' selection, and labeled in figures
and tables (``ORACLE_LABEL``).
"""
from __future__ import annotations

from typing import Set

import pandas as pd

ORACLE_PREFIX = "oracle_"
ORACLE_LABEL = "(oracle ref.)"
# Columns that name a row's policy, most specific first.
_POLICY_COLS = ("policy", "policy_label", "policy_variant")


def is_oracle_policy(name) -> bool:
    s = str(name)
    return s.startswith(ORACLE_PREFIX) or ORACLE_LABEL in s


def oracle_mask(df: pd.DataFrame) -> pd.Series:
    """Rows whose policy is an oracle (False where no policy column exists)."""
    for c in _POLICY_COLS:
        if c in df.columns:
            return df[c].map(is_oracle_policy).astype(bool)
    return pd.Series(False, index=df.index)


def oracle_candidates(df: pd.DataFrame, cand_col: str) -> Set[str]:
    """Candidate keys run with an oracle policy."""
    if len(df) == 0 or cand_col not in df.columns:
        return set()
    return set(df.loc[oracle_mask(df), cand_col])


def label(policy_short: str, policy: str) -> str:
    """A policy's display label, marked when it is an oracle."""
    return f"{policy_short} {ORACLE_LABEL}" if is_oracle_policy(policy) and ORACLE_LABEL not in policy_short else policy_short
