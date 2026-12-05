"""Failure-free serving-equivalence re-billing (docs/design/search-v3.md §3.10, lever 1).

In a failure-free run nothing is noticed or killed, so policy, ``replace_at`` and spot fractions
do not change serving: candidates equal up to those share one failure-free run (the planner's
representative, ``meta.ff_siblings`` lists the others). This step derives each sibling's
failure-free ledger row from the representative's: same serving columns (n_slo, n_counted,
tokens, histograms), bill re-priced per instance class:

* active instances (bill items serving, idle, startup, noticed, refunded): scaled by
  Σ_sibling active price / Σ_representative active price, where an on-demand instance costs the
  type's on-demand price and a spot instance on-demand × (1 − discount);
* standby instances (bill item ``standby``): scaled by the standby price ratio (standby market
  ``spot`` by default; the standby count and market are part of the serving identity);
* transfer: unchanged (same flows);
* ``daily[].cost``: scaled by the row's cost ratio (so Σ daily cost = cost still holds).

Both are applied per role and **per instance class** (`rebill_factors`, with the
representative's per-role, per-class bills from ``instances.jsonl``): a standby instance's every
bill category, including the ``startup`` of its boot / weight load (billing.rs ``category``), is
priced at the standby price, an active instance's at the active price (results audit). P/D roles
with different bill profiles are exact.

Known limitation (``ts_role`` series only): ``analysis.outputs`` rescales the per-role cost series
per category (``standby`` by the standby factor, the rest by the active factor), since the series
carry no per-instance split. When a standby instance boots inside the costed window (cold-start
windows) and the sibling changes the standby price, its series' ``startup`` differs from the
ledger row; warm-start windows (standbys booted before t_warm) reconcile exactly.

Every billed instance of a failure-free run is billed over the same window, so the ratio is exact
up to floating-point summation order (acceptance test: tools/tests/test_search_v3.py runs one
sibling for real and compares).
"""
from __future__ import annotations

import json
import math
import tomllib
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from tools.planner.ids import input_path
from tools.planner.layout import MarketCounts, RoleLayout, realized_spot
from tools.planner.legacy_pricing import legacy_ineligibility, legacy_market_counts, read_provider

ACTIVE_ITEMS = ("serving", "idle", "startup", "noticed", "refunded")
ROLES = ("aggregated", "prefill", "decode")


@lru_cache(maxsize=16)
def _prices(provider: str) -> Dict[str, float]:
    d = tomllib.loads(Path(provider).read_text())
    return {t["name"]: float(t["on_demand_per_hour"]) for t in d.get("instance_type", []) if t.get("on_demand_per_hour")}


def require_rebill_eligible(cfg: dict, sib_table: Optional[dict] = None) -> None:
    """Refuse synthesis when the saved representative or sibling violates §4.3."""
    try:
        provider = read_provider(cfg["provider"])
    except (KeyError, OSError, ValueError) as exc:
        raise ValueError(f"rebill_ineligible: cannot verify provider: {exc}") from exc
    reason = _rebill_ineligibility(cfg, provider)
    if reason is None and sib_table is not None:
        reason = _rebill_ineligibility(dict(cfg, candidate=sib_table), provider)
    if reason is not None:
        raise ValueError(f"rebill_ineligible: {reason}")


def check_rebill_metadata(meta: dict) -> None:
    eligible = meta.get("ff_rebill_eligible")
    if isinstance(eligible, (bool, np.bool_)) and not eligible:
        raise ValueError("rebill_ineligible: the planner marked this cell ineligible")


def _pp_width(table: dict, role: dict) -> int | None:
    if role.get("multi_instance", table.get("multi_instance")) == "pp":
        return int(role.get("pp", 1))
    return None


def _rebill_ineligibility(cell: dict, provider: dict) -> str | None:
    """Run the legacy pricing proof with PP active counts expressed in full groups."""
    cand = cell.get("candidate") or {}
    if not any(_pp_width(cand, cand[r]) is not None or "multi_instance" in cand[r]
               for r in ROLES if r in cand):
        return legacy_ineligibility(cell, provider)
    proof = dict(cand)
    pp_roles = set()
    for role in ROLES:
        if role not in cand:
            continue
        rc = cand[role]
        normalized = dict(rc)
        if normalized.get("multi_instance") in ("none", "pp"):
            normalized.pop("multi_instance")
        width = _pp_width(cand, rc)
        if width is not None:
            pp_roles.add(role)
            if width < 1 or rc.get("replicas_per_instance", 1) != 1:
                return f"candidate.{role}: invalid PP replica packing"
            normalized["replicas_per_instance"] = 1
            if "market_mix" in rc:
                mix = rc["market_mix"]
                if not isinstance(mix, list):
                    return f"candidate.{role}.market_mix must be a list"
                groups = []
                for entry in mix:
                    if not isinstance(entry, dict):
                        return f"candidate.{role}.market_mix entries must be tables"
                    if entry.get("slot") == "active":
                        count = entry.get("count")
                        if type(count) is not int or count < 0 or count % width:
                            return f"candidate.{role}.market_mix active counts must form whole PP groups"
                        entry = dict(entry, count=count // width)
                    groups.append(entry)
                normalized["market_mix"] = groups
        proof[role] = normalized
    return legacy_ineligibility(dict(cell, candidate=proof), provider, mixed_standby_roles=pp_roles)


def _rebill_layouts(table: dict, rpi: Dict[str, int]) -> Dict[str, RoleLayout]:
    out = {}
    for r in ROLES:
        if rc := table.get(r):
            width = _pp_width(table, rc)
            if width is None:
                layout = RoleLayout.from_role(rc, rpi=int(rpi[r]))
                n = layout.instances_for_replicas(int(rc["replicas"]))
                out[r] = replace(layout, markets=legacy_market_counts(rc, n))
                continue
            if width < 1:
                raise ValueError("PP width must be positive")
            groups = int(rc["replicas"])
            layout = RoleLayout(int(rc.get("tp", 1)), int(rc.get("ep", 1)), width, 1, width)
            n = layout.instances_for_replicas(groups)
            if "market_mix" in rc:
                markets = MarketCounts.from_mix(rc["market_mix"])
                if markets.total("active") != n or any(markets.count("active", m) % width for m in markets.markets("active")):
                    raise ValueError("PP active market counts must form whole groups")
            else:
                spot = width * realized_spot(groups, rc.get("spot_fraction", 0.0))
                markets = MarketCounts({("active", "spot"): spot, ("active", "on_demand"): n - spot,
                                        ("standby", rc.get("standby_market", "spot")): int(rc.get("standby", 0))})
            out[r] = replace(layout, markets=markets)
    return out


def _prices_by_role(table: dict, prices: Dict[str, float], discount: float,
                    layouts: Dict[str, RoleLayout]) -> Dict[str, tuple]:
    out = {}
    for r, layout in layouts.items():
        p = prices[table[r]["instance_type"]]
        counts = layout.markets
        n, s = counts.total("active"), counts.total("standby")
        spot, od = counts.count("active", "spot"), counts.count("active", "on_demand")
        if _pp_width(table, table[r]) is not None:
            standby_price = (counts.count("standby", "on_demand") * p
                             + counts.count("standby", "spot") * p * (1.0 - discount))
        else:
            sb_price = p if counts.count("standby", "on_demand") else p * (1.0 - discount)
            standby_price = s * sb_price
        out[r] = (od * p + spot * p * (1.0 - discount), standby_price, n, s)
    return out


def price_sums_by_role(table: dict, prices: Dict[str, float], discount: float, rpi: Dict[str, int]) -> Dict[str, tuple]:
    """Per active role: (active $/h, standby $/h, active instances, standby instances). Used to
    rescale ``ts_role`` cost series of ff_rebill siblings per role (analysis.outputs)."""
    return _prices_by_role(table, prices, discount, _rebill_layouts(table, rpi))


def price_sums(table: dict, prices: Dict[str, float], discount: float, rpi: Dict[str, int]) -> tuple:
    """(active $/h, standby $/h, active instances, standby instances) of a candidate table.
    ``rpi``: replicas per instance by role (GPUs / TP)."""
    return _fleet_prices(price_sums_by_role(table, prices, discount, rpi))


def _fleet_prices(by_role: Dict[str, tuple]) -> tuple:
    act = sb = 0.0
    n_act = n_sb = 0
    for a, b, n, s in by_role.values():
        act += a
        sb += b
        n_act += n
        n_sb += s
    return act, sb, n_act, n_sb


def _ratio(new: float, old: float) -> float:
    return new / old if old > 0 else (1.0 if new == 0 else math.nan)


def rebill_factors(cfg: dict, sib_table: dict) -> Dict[str, tuple]:
    """Per role of the representative: (active factor, standby factor) that turn the
    representative's per-role costs into the sibling's. Active bill categories (serving, idle,
    startup, noticed, refunded) scale by the first, ``standby`` by the second; transfer is
    unchanged. ``cfg`` is the representative's run config with ``provider`` pointing at its
    provider.toml. This is the per-role form of `rebill_row`'s fleet-wide ratio: identical for
    one role, and exact per role for P/D (whose roles' bills need not share one profile)."""
    require_rebill_eligible(cfg, sib_table)
    prov = input_path(cfg["provider"])
    prices = _prices(prov)
    disc = float((cfg.get("environment") or {}).get("discount", 0.6))
    rep_table = cfg["candidate"]
    rpi = _rpi(rep_table, _gpus(prov))
    old = price_sums_by_role(rep_table, prices, disc, rpi)
    new = price_sums_by_role(sib_table, prices, disc, rpi)
    out = {}
    for r, (a0, s0, _, _) in old.items():
        a1, s1, _, _ = new.get(r, (0.0, 0.0, 0, 0))
        out[r] = (_ratio(a1, a0), _ratio(s1, s0))
    return out


def _rpi(table: dict, gpus: Dict[str, int]) -> Dict[str, int]:
    out = {}
    for r in ROLES:
        rc = table.get(r)
        if rc and _pp_width(table, rc) is not None:
            out[r] = 1
        elif rc:
            gpu_count = None if rc.get("replicas_per_instance") else gpus[rc["instance_type"]]
            out[r] = RoleLayout.from_role(rc, gpu_count).replicas_per_instance
    return out


@lru_cache(maxsize=16)
def _gpus(provider: str) -> Dict[str, int]:
    d = tomllib.loads(Path(provider).read_text())
    return {t["name"]: int(t["gpus"]) for t in d.get("instance_type", [])}


def role_bills(run_dir: Path) -> Optional[Dict[str, Dict[str, float]]]:
    """Σ of ``instances.jsonl`` bills (over the costed window) per role and category, or None
    without the file. Σ over roles = ``summary.bill`` minus transfer."""
    p = Path(run_dir) / "instances.jsonl"
    if not p.is_file():
        return None
    out: Dict[str, Dict[str, float]] = {}
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        i = json.loads(line)
        b = out.setdefault(i["role"], {})
        for k, v in (i.get("bill") or {}).items():
            if k != "total":
                b[k] = b.get(k, 0.0) + float(v or 0.0)
    return out


def class_bills(run_dir: Path) -> Optional[Dict[str, Dict[str, Dict[str, float]]]]:
    """Σ of ``instances.jsonl`` bills per role, instance class ("active" | "standby", the
    instance's ``standby`` launch flag) and category, or None without the file. A standby
    instance's every category (its boot / weight load is billed as ``startup``) is priced at the
    standby price, an active instance's at the active price (results audit)."""
    p = Path(run_dir) / "instances.jsonl"
    if not p.is_file():
        return None
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        i = json.loads(line)
        b = out.setdefault(i["role"], {}).setdefault("standby" if i.get("standby") else "active", {})
        for k, v in (i.get("bill") or {}).items():
            if k != "total":
                b[k] = b.get(k, 0.0) + float(v or 0.0)
    return out


def daily_transfer(run_dir: Path, t_warm: float, day_s: float = 86400.0) -> Optional[Tuple[Dict[int, float], int]]:
    """({day: transfer USD}, n_straddling) from the run's ``ts_fleet`` series (transfer charged at
    flow start, the bill's own timing), over in-window rows; None without run outputs.

    A bin is assigned to the day its start falls in. A nonzero bin ``[t_lo, t_lo + dt)`` that
    contains a day boundary ``t_warm + k·day_s`` in its interior may hold a charge from either
    day (e.g. t_warm = 5 s, 10 s bins: the bin at 86,400 s spans the boundary at 86,405 s);
    ``n_straddling`` counts those bins, and the caller then labels the split approximate (review
    of the audit fixes). The bin width is the series' ``dt_s``, else the spacing of ``t_lo``."""
    from tools.common.outputs_schema import TABLES

    d = Path(run_dir)
    f = d / TABLES["ts_fleet"][0]
    if not (d / "outputs.json").is_file() or not f.is_file():
        return None
    import pyarrow.parquet as pq

    names = set(pq.read_schema(f).names)
    cols = ["t_lo", "transfer_usd", "in_window"] + (["dt_s"] if "dt_s" in names else [])
    t = pq.read_table(f, columns=cols).to_pandas()
    if "dt_s" in t:
        dts = t["dt_s"].astype(float).to_numpy()
    else:
        lo = np.sort(t["t_lo"].astype(float).unique())
        gaps = np.diff(lo)
        step = float(gaps[gaps > 0].min()) if (gaps > 0).any() else math.inf  # one bin: width unknown
        dts = np.full(len(t), step)
    keep = t["in_window"].astype(bool).to_numpy()
    out: Dict[int, float] = {}
    straddling = 0
    for lo, usd, dt in zip(t["t_lo"][keep], t["transfer_usd"][keep], dts[keep]):
        if usd:
            x = (float(lo) - t_warm) / day_s
            k = int(math.floor(x))
            out[k] = out.get(k, 0.0) + float(usd)
            if not math.isfinite(dt) or float(lo) + float(dt) > t_warm + (k + 1) * day_s + 1e-9:
                straddling += 1
    return out, straddling


def rebill_row(row: pd.Series, cfg: dict, sib_key: str, sib_table: dict) -> dict:
    """The sibling's failure-free ledger row derived from the representative's ``row`` (whose
    run config is ``cfg``)."""
    from .ledger import BILL_KEYS, candidate_columns

    check_rebill_metadata({"ff_rebill_eligible": row.get("meta_ff_rebill_eligible")})
    require_rebill_eligible(cfg, sib_table)
    prov = input_path(cfg["provider"])
    prices = _prices(prov)
    disc = float((cfg.get("environment") or {}).get("discount", 0.6))
    rep_table = cfg["candidate"]
    rpi = _rpi(rep_table, _gpus(prov))
    sib_layouts = _rebill_layouts(sib_table, rpi)
    a0, s0, n_a, n_s = price_sums(rep_table, prices, disc, rpi)
    a1, s1, _, _ = _fleet_prices(_prices_by_role(sib_table, prices, disc, sib_layouts))
    fa = a1 / a0 if a0 > 0 else (1.0 if a1 == 0 else math.nan)
    fs = s1 / s0 if s0 > 0 else (1.0 if s1 == 0 else math.nan)
    out = row.to_dict()
    per_role = class_bills(Path(row["run_dir"])) if isinstance(row.get("run_dir"), str) else None
    if per_role is not None:
        # Per role and instance class (exact for P/D, whose roles' bills need not share one
        # profile, and for standby boots inside the window: a standby instance's startup is
        # priced at the standby price). The analysis.outputs ts_role rescale has no per-instance
        # split and keeps the per-category rule (documented there).
        f = rebill_factors(cfg, sib_table)
        for k in ACTIVE_ITEMS + ("standby",):
            if f"bill_{k}" in out:
                out[f"bill_{k}"] = sum(cls.get(k, 0.0) * f.get(r, (math.nan, math.nan))[1 if c == "standby" else 0]
                                       for r, by in sorted(per_role.items()) for c, cls in sorted(by.items()))
    else:  # no instances.jsonl: the fleet-wide ratio (exact for one role)
        for k in ACTIVE_ITEMS:
            if f"bill_{k}" in out:
                out[f"bill_{k}"] = float(row[f"bill_{k}"]) * fa
        if "bill_standby" in out:
            out["bill_standby"] = float(row["bill_standby"]) * fs
    items = [k for k in BILL_KEYS if k not in ("total", "refunded")]
    # total = serving + idle + standby + startup + noticed − refunded (+ transfer when itemized),
    # the Rust bill's rule (spotlab-core provider/billing.rs): `refunded` is a credit.
    out["bill_total"] = (sum(float(out.get(f"bill_{k}", 0.0) or 0.0) for k in items)
                         - float(out.get("bill_refunded", 0.0) or 0.0))
    # bill.total includes transfer when itemized (ledger.summary_columns rule).
    itemized = bool(row.get("bill_transfer", 0.0)) or float(row.get("cost", 0.0)) == float(row.get("bill_total", 0.0))
    out["cost"] = out["bill_total"] if itemized else out["bill_total"] + float(row.get("transfer_cost", 0.0) or 0.0)
    # Daily blocks: every billed instance of a failure-free run is billed over the same window,
    # so each day's billed part scales by the run's billed-cost ratio; transfer is unchanged by
    # the rebill and is kept on the day it was charged (timed from the run's ts_fleet series;
    # results audit). Without that series a multi-day row with transfer splits it proportional to
    # the day's cost and is labelled ``daily_rebill = "approximate ..."``. Σ daily cost = cost is
    # preserved. An undefined ratio (zero billed cost turning non-zero) writes null day costs
    # rather than non-standard JSON NaN.
    if isinstance(row.get("daily"), str):
        c0 = float(row.get("cost", 0.0) or 0.0)
        t0 = float((row.get("bill_transfer", 0.0) if itemized else row.get("transfer_cost", 0.0)) or 0.0)
        b0, b1 = c0 - t0, out["cost"] - t0
        f = b1 / b0 if b0 > 0 else (1.0 if b1 == 0 else None)
        days = json.loads(row["daily"])
        timed, straddling = None, 0
        if t0 > 0 and isinstance(row.get("run_dir"), str):
            got = daily_transfer(Path(row["run_dir"]), float(row.get("t_warm_s", 0.0) or 0.0))
            if got is not None:
                timed, straddling = got
            if timed is not None and not math.isclose(sum(timed.values()), t0, rel_tol=1e-6, abs_tol=1e-9):
                timed = None  # series and bill disagree: do not trust the split
        method = "exact"
        multi_day = sum(1 for b in days if "cost" in b) > 1
        if t0 > 0 and timed is None and multi_day:
            method = "approximate (transfer split proportional to daily cost; no ts_fleet series)"
        elif timed is not None and straddling and multi_day:
            method = (f"approximate ({straddling} transfer bin(s) straddle a day boundary; each charged to the day "
                      f"its bin starts in)")
        for b in days:
            if "cost" in b:
                d = float(b["cost"] or 0.0)
                if t0 <= 0:
                    dt = 0.0
                elif timed is not None:
                    dt = timed.get(int(b.get("day", 0)), 0.0)
                elif sum(1 for x in days if "cost" in x) == 1:
                    dt = t0
                else:
                    dt = d * t0 / c0 if c0 > 0 else 0.0
                b["cost"] = None if f is None else (d - dt) * f + dt
        out["daily"] = json.dumps(days, separators=(",", ":"))
        out["daily_rebill"] = method
    for key, col in (("usd_per_completed_unit", "completed_units"), ("usd_per_delivered_token", "delivered_tokens")):
        if col in out and out[col]:
            out[key] = out["cost"] / float(out[col])
    # Exposure: identical per instance; moved between the on-demand and spot pools.
    pools = json.loads(row["per_pool"]) if isinstance(row.get("per_pool"), str) else {}
    if pools and (n_a + n_s) > 0:
        days = sum(float(v.get("exposure_instance_days", 0.0)) for v in pools.values()) / (n_a + n_s)
        new = {}
        spot_exp = 0.0
        for r, layout in sib_layouts.items():
            rc = sib_table[r]
            counts = layout.markets
            zone = next(iter(pools)).split("|")[1]
            for m in ("spot", "on_demand"):
                cnt = counts.count("active", m) + counts.count("standby", m)
                k = f"{rc['instance_type']}|{zone}|{m}"
                e = new.setdefault(k, {"exposure_instance_days": 0.0, "pool_events": 0, "provider_losses": 0})
                e["exposure_instance_days"] += cnt * days
                if m == "spot":
                    spot_exp += cnt * days
        for k in pools:
            new.setdefault(k, {"exposure_instance_days": 0.0, "pool_events": 0, "provider_losses": 0})
        out["per_pool"] = json.dumps(dict(sorted(new.items())), separators=(",", ":"), sort_keys=True)
        out["spot_exposure_instance_days"] = spot_exp
    for k in [k for k in out if k.startswith(("aggregated_", "prefill_", "decode_"))
              and k.split("_", 1)[1] in ("instance_type", "tp", "ep", "pp", "replicas", "spot_fraction", "standby", "multi_instance",
                                         "standby_market")]:
        out[k] = None
    out.update(candidate_columns(sib_table))
    for k in ("variant", "scheduler_profile"):
        if k in sib_table or k in out:
            out[k] = sib_table.get(k)
    out["meta_candidate_key"] = sib_key
    out["candidate_id"] = sib_key
    out["rebilled_from"] = row.get("planner_key")
    out["planner_key"] = f"{row.get('planner_key')}+rebill:{sib_key}"
    out["run_id"] = None
    out["meta_ff_siblings"] = None
    return out


def expand(df: pd.DataFrame) -> pd.DataFrame:
    """Adds the re-billed sibling rows of every failure-free row with ``meta_ff_siblings``
    (statuses other than ok are copied as is: a sibling of an infeasible run is infeasible)."""
    if "meta_ff_siblings" not in df.columns or not df["meta_ff_siblings"].notna().any():
        return df
    extra: List[dict] = []
    for _, row in df[df["meta_ff_siblings"].notna()].iterrows():
        sibs = json.loads(row["meta_ff_siblings"]) if isinstance(row["meta_ff_siblings"], str) else row["meta_ff_siblings"]
        if not sibs:
            continue
        check_rebill_metadata({"ff_rebill_eligible": row.get("meta_ff_rebill_eligible")})
        cfg = None
        if row.get("run_dir"):
            p = Path(row["run_dir"]) / "run.toml"
            if p.exists():
                cfg = tomllib.loads(p.read_text())
                provider = p.with_name("provider.toml")
                if provider.is_file():
                    cfg["provider"] = str(provider)
        for s in sibs:
            if str(row.get("status")) == "ok":
                if cfg is None:
                    raise ValueError("rebill_ineligible: missing representative run.toml")
                extra.append(rebill_row(row, cfg, s["candidate_key"], s["table"]))
            else:
                r = row.to_dict()
                r.update(meta_candidate_key=s["candidate_key"], candidate_id=s["candidate_key"],
                         rebilled_from=row.get("planner_key"), planner_key=f"{row.get('planner_key')}+rebill:{s['candidate_key']}",
                         meta_ff_siblings=None)
                extra.append(r)
    if not extra:
        return df
    out = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
    return out.sort_values(["planner_key", "run_id"], na_position="last", kind="stable").reset_index(drop=True)
