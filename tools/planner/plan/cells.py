"""Stage 2-3: environment/lifecycle/network cells, robustness cells and `t_end = "auto"`."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import tomli_w

from ..ids import id_of
from .common import Options, PlanError, resolve
from .candidates import Candidate
from .network import network_section


# ------------------------------------------------------------------------------ cells
@dataclass
class Cell:
    lifecycle: dict
    network: dict
    environment: dict  # experiment-level scalars (incl. discount)
    provider: str  # provider file (absolute)
    axes: dict
    alt: str = ""  # robustness alternative label ("" = baseline)
    headline: str = ""  # key of the baseline headline cell (for alternatives and the cell itself)
    t_end_s: float = math.nan
    regime_cycles: float = math.nan
    expected_losses: float = math.nan
    burstiness_B: Optional[float] = None  # analytic B (arch §12.3), F2 burstiness axis
    first_order_only: bool = False
    base_provider: str = ""  # provider before robustness variants (failure-free runs use it)
    # Event arms carry a hazard-dependent age sample (refstats age_at_kill_s): pairs are then
    # per hazard cell instead of shared across cells with equal failure-free sections.
    ec_hazard: bool = False
    # Robustness alternatives: the baseline cell's environment for the failure-free sections.
    ff_environment: Optional[dict] = None
    load: Optional[dict] = None
    workload: Optional[dict] = None
    availability_bracket: bool = False
    availability_trigger: Optional[str] = None
    availability_p90_s: Optional[float] = None
    resolved_pricing: Optional[dict] = None
    price_starts: dict = field(default_factory=dict)
    # Frontier trace-replay arm (frontier.TraceArm): run_config sets each failure run's pool_map
    # and replay offset from it.
    trace: Optional[object] = None

    def env_section(self) -> dict:
        """run.v2 [environment] for failure runs (process + all scalar axes)."""
        return copy.deepcopy(self.environment)

    def ff_env_section(self) -> dict:
        """Failure-free [environment]: no process; only keys valid for every process. A
        robustness alternative uses its baseline's (``ff_environment``): c_A is
        failure-agnostic, so it pairs with the baseline's failure-free runs (finding 4)."""
        e = self.ff_environment if self.ff_environment is not None else self.environment
        out = {"process": {"name": "none"}, "discount": float(e.get("discount", 0.6))}
        for k in ("victim", "availability", "notice", "availability_window_start", "pricing"):
            if k in e:
                out[k] = copy.deepcopy(e[k])
        if self.availability_bracket:
            out["availability"] = "always"
            out.pop("availability_window_start", None)
        return out

    def ec_env_section(self, k: int, j: int, t0_s: float) -> dict:
        """Event arm of an event-conditioned pair: one injected k-victim shock at t0."""
        out = self.ff_env_section()
        if self.availability_bracket:
            for key in ("availability", *AVAILABILITY_WINDOW_KEYS):
                if key in self.environment:
                    out[key] = copy.deepcopy(self.environment[key])
        out["process"] = {"name": "event_conditioned", "k": int(k), "j": int(j), "t0_s": float(t0_s)}
        return out

    def sections(self, ff: bool) -> dict:
        return {"environment": self.ff_env_section() if ff else self.env_section(), "lifecycle": self.lifecycle,
                "network": self.network, "provider": self.provider}

    @property
    def key(self) -> str:
        s = self.sections(False)
        if self.load is not None:
            s["frontier"] = self.load
        if self.trace is not None:
            s["trace_arm"] = self.trace.identity()
        return id_of(s)

    def ff_key(self, t_end: float) -> str:
        s = self.sections(True)
        s["provider"] = self.base_provider or self.provider
        s["t_end_s"] = float(t_end)
        if self.load is not None:
            s["frontier"] = self.load
        return id_of(s)

    @property
    def ec_key(self) -> str:
        """Event-conditioned pairs do not depend on the hazard process (only the injected shock,
        victim mapping, notice, lifecycle, network, provider), so they are shared by every cell
        with the same failure-free sections; the estimator joins them via ``meta_ec_cell``.
        With reference statistics (``ec_hazard``) the event arm's victim ages depend on the
        hazard process, so the key covers the full failure sections."""
        if self.availability_bracket:
            # Group the injected arms across k/j/t0 and candidate-specific reference files.
            # The concrete emitted environment is also hashed on each event arm.
            environment = self.ec_env_section(0, 0, 0.0)
            key = {"base": self.ec_base_key, "environment": environment}
            if self.ec_hazard:
                key["reference_environment"] = self.env_section()
            return id_of(key)
        s = self.sections(not self.ec_hazard)
        s["provider"] = self.base_provider or self.provider
        s["ec"] = True
        return id_of(s)

    @property
    def ec_base_key(self) -> str:
        """Cell key of base arms: hazard-free even with reference statistics (a base arm has no
        environment process, so it is shared by every hazard cell with the same failure-free
        sections; pair ids use this key and the estimator joins event arms to base arms by
        pair_id). Equals ``ec_key`` without reference statistics."""
        s = self.sections(True)
        s["provider"] = self.base_provider or self.provider
        s["ec"] = True
        return id_of(s)


AVAILABILITY_WINDOW_KEYS = ("unavailable", "launch", "availability_window_start")


def _availability_scale(v) -> float:
    if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
        raise PlanError(f"environment.unavailable.scale {v!r}: expected a positive finite number")
    return float(v)


def _availability_params(unavailable: dict, opts: Options) -> Tuple[Optional[str], Optional[float]]:
    path = resolve(opts, unavailable["params"])
    try:
        raw = path.read_bytes()
        params = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise PlanError(f"environment.unavailable.params {path}: {exc}") from exc
    unavailable.update(params=str(path), params_sha256=hashlib.sha256(raw).hexdigest())
    defaults = params.get("defaults") or {}
    trigger = unavailable.get("trigger", defaults.get("trigger"))
    selected = unavailable.get("parameter_set")
    names = [selected] if selected else {entry["set"] for entry in params.get("pool_map", [])}
    p90 = []
    for name in names:
        sample_set = (params.get("sets") or {}).get(name, {})
        if unavailable.get("duration", defaults.get("duration")) == "lognormal":
            fit = sample_set.get("lognormal") or {}
            if "mu" in fit and "sigma" in fit:
                p90.append(math.exp(fit["mu"] + 1.2815515655446004 * fit["sigma"]))
        else:
            samples = sorted(sample_set.get("samples_s", []) + sample_set.get("censored_s", []))
            if samples:
                p90.append(samples[math.ceil(0.9 * len(samples)) - 1])
    return trigger, max(p90, default=None)


def _axes(table: dict, prefix: str) -> Tuple[List[str], List[list]]:
    names, vals = [], []
    for k in sorted(table):
        v = table[k]
        if isinstance(v, list):
            names.append(f"{prefix}{k}")
            vals.append(v)
        elif isinstance(v, dict) and isinstance(v.get("values"), list):
            names.append(f"{prefix}{k}")
            vals.append(v["values"])
    return names, vals


def _set_axis(table: dict, key: str, v):
    cur = table.get(key)
    if isinstance(cur, dict) and "values" in cur:
        d = {kk: vv for kk, vv in cur.items() if kk != "values"}
        d["value"] = v
        table[key] = d
    else:
        table[key] = v


def _num(v):
    return float(v) if isinstance(v, int) and not isinstance(v, bool) else v


ENV_FLOAT_KEYS = {"h_per_instance_day", "rho", "discount"}


LIFECYCLE_FLOATS = {"pending_s", "boot_s", "init_s", "promotion_latency_s"}


def _pricing_axes(value):
    """Keep native TOML timestamps usable in JSON cell IDs and plan metadata."""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _pricing_axes(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_pricing_axes(item) for item in value]
    return value


def expand_cells(spec: dict, opts: Options) -> List[Cell]:
    lc = spec.get("lifecycle", {})
    nw = spec.get("network", {})
    env = copy.deepcopy(spec.get("environment", {}))
    if "pricing" in spec:
        if "pricing" in env:
            raise PlanError("declare the pricing axis only once")
        env["pricing"] = spec["pricing"]
    if "pricing" in env:
        env["pricing"] = _pricing_axes(env["pricing"])
    if "process" in env and isinstance(env["process"], dict):
        env["process"] = {k: (str(resolve(opts, v)) if k in ("fit", "file") else v) for k, v in env["process"].items()}
    provider = str(resolve(opts, spec["provider"]))
    n_l, v_l = _axes(lc, "lifecycle.")
    n_n, v_n = _axes(nw, "network.")
    n_e, v_e = _axes(env, "environment.")
    unavailable = env.get("unavailable")
    bracket = isinstance(unavailable, dict) and "params" in unavailable
    trigger = p90 = None
    if bracket:
        trigger, p90 = _availability_params(unavailable, opts)
    if isinstance(unavailable, dict) and isinstance(unavailable.get("scale"), list):
        n_e.append("environment.unavailable.scale")
        v_e.append(unavailable["scale"])
    names = n_l + n_n + n_e
    cells = []
    always_seen = set()
    for combo in itertools.product(*(v_l + v_n + v_e)):
        l2, n2, e2 = copy.deepcopy(lc), copy.deepcopy(nw), copy.deepcopy(env)
        axes = {}
        for name, v in zip(names, combo):
            sect, k = name.split(".", 1)
            tgt = {"lifecycle": l2, "network": n2, "environment": e2}[sect]
            if k == "unavailable.scale":
                tgt["unavailable"]["scale"] = _availability_scale(v)
            else:
                _set_axis(tgt, k, v)
            axes[name] = v
        for k in LIFECYCLE_FLOATS & set(l2):
            l2[k] = float(l2[k])
        n2 = network_section(n2)
        for k in ENV_FLOAT_KEYS & set(e2):
            e2[k] = _num(e2[k])
        if isinstance(e2.get("notice"), dict):
            e2["notice"] = {kk: float(vv) for kk, vv in e2["notice"].items()}
        e2.setdefault("discount", 0.6)
        pricing = e2.get("pricing")
        if isinstance(pricing, dict) and "value" in pricing:
            base = {k: v for k, v in pricing.items() if k != "value"}
            selected = pricing["value"]
            pricing = {**base, **selected} if isinstance(selected, dict) else dict(base, model=selected)
            e2["pricing"] = pricing
        if isinstance(pricing, str) and pricing.startswith("discount:"):
            if "discount" in env:
                raise PlanError("discount:rate and environment.discount are competing axes")
            try:
                discount = float(pricing.split(":", 1)[1])
            except ValueError as exc:
                raise PlanError(f"invalid pricing shorthand {pricing!r}") from exc
            if not math.isfinite(discount) or not 0 <= discount <= 1:
                raise PlanError(f"invalid pricing shorthand {pricing!r}")
            e2.update(pricing={"model": "discount"}, discount=discount)
        elif pricing not in (None, "discount", {"model": "discount"}) and "discount" in env:
            raise PlanError("environment.discount is an axis only for discount pricing")
        _resolve_env(e2, opts)
        if bracket:
            if e2.get("availability") == "always":
                for k in AVAILABILITY_WINDOW_KEYS:
                    e2.pop(k, None)
                axes.pop("environment.unavailable.scale", None)
                key = id_of({"lifecycle": l2, "network": n2, "environment": e2, "axes": axes})
                if key in always_seen:
                    continue
                always_seen.add(key)
            else:
                e2["unavailable"]["scale"] = _availability_scale(e2["unavailable"].get("scale", 1.0))
        active = bracket and "unavailable" in e2
        cells.append(Cell(l2, n2, e2, provider, axes, base_provider=provider,
                          availability_bracket=bracket, availability_trigger=trigger if active else None,
                          availability_p90_s=p90 if active else None))
    return cells


SHAPE_KEYS = {"pi_t", "kappa", "tau_t_s", "sev_mean", "sev_c", "sev_t"}


def _resolve_env(e: dict, opts: Options) -> None:
    """experiment.v2 [environment] (one cell) → run.v2 [environment] (spotlab_core::env keys)."""
    sh = e.get("shape")
    if isinstance(sh, dict) and not (set(sh) <= SHAPE_KEYS):
        v = sh.get("value")
        if isinstance(v, dict):
            e["shape"] = v
        elif "path" in sh and v is not None:
            table = ((opts.shape_paths or {}).get(sh["path"]) or {})
            key = repr(float(v)) if isinstance(v, (int, float)) else str(v)
            hit = table.get(key, table.get(str(v)))
            if hit is None:
                raise PlanError(f"shape path {sh['path']!r} value {v!r}: no resolved shape overrides "
                                f"(pass --shape-paths with a {{path: {{value: overrides}}}} table)")
            e["shape"] = dict(hit)
        else:
            raise PlanError(f"[environment].shape {sh!r}: expected overrides {sorted(SHAPE_KEYS)} or path/value")
        bad = set(e["shape"]) - SHAPE_KEYS
        if bad:
            raise PlanError(f"shape overrides: unknown keys {sorted(bad)}")
    ptr = e.get("per_type_hazard_ratio")
    if isinstance(ptr, dict) and ptr.get("mode", "equal") != "equal":
        ratios = ptr.get("ratios")
        if not isinstance(ratios, dict) or "h_per_instance_day" not in e:
            raise PlanError("per_type_hazard_ratio: non-'equal' modes need explicit ratios = { <type> = r } and h")
        h = float(e["h_per_instance_day"])
        hb = dict(e.get("h_by_pool") or {})
        for t, r in sorted(ratios.items()):
            hb[f"{t}|{opts.zone}|spot"] = h * float(r)
        e["h_by_pool"] = hb
        e["per_type_hazard_ratio"] = {"mode": "equal"}


def _matches(cell: Cell, selector: dict) -> bool:
    for k, v in selector.items():
        key = k if "." in k else f"environment.{k}"
        if cell.axes.get(key, cell.axes.get(k)) != v:
            return False
    return True


def robustness_cells(spec: dict, cells: List[Cell], opts: Options) -> List[Cell]:
    rob = spec.get("robustness") or {}
    heads = rob.get("headline_cells") or []
    alts = rob.get("alternatives") or {}
    out = []
    for sel in heads:
        for base in [c for c in cells if _matches(c, sel)]:
            base.headline = base.key
            for comp in sorted(alts):
                for v in alts[comp]:
                    c = copy.deepcopy(base)
                    c.ff_environment = copy.deepcopy(base.environment)
                    c.alt = f"{comp}={v}"
                    c.headline = base.key
                    e = c.environment
                    if comp in ("victim", "availability"):
                        e[comp] = v
                        if comp == "availability" and v == "always":  # windowed-only keys
                            for kk in AVAILABILITY_WINDOW_KEYS:
                                e.pop(kk, None)
                            c.availability_trigger = None
                            c.availability_p90_s = None
                    elif comp == "unavailable_scale":
                        if not (e.get("unavailable") or {}).get("params"):
                            raise PlanError("unavailable_scale requires environment.unavailable.params on the headline cell")
                        e["unavailable"]["scale"] = _availability_scale(v)
                    elif comp == "rho":
                        e["rho"] = _num(v)
                    elif comp == "notice_lead_s":
                        n = dict(e.get("notice") or {"p_zero": 0.0})
                        n["lead_s"] = float(v)
                        e["notice"] = n
                    elif comp == "refund":
                        c.provider = str(provider_variant(Path(base.provider), v, opts.out))
                    else:
                        raise PlanError(f"robustness alternative {comp!r} not supported")
                    c.axes = dict(c.axes, **{f"robustness.{comp}": v})
                    out.append(c)
    return out


def provider_variant(base: Path, refund_kind: str, out_dir: Path) -> Path:
    """Copy of the provider TOML with `[billing].refund.kind` replaced (robustness: refund off)."""
    d = tomllib.loads(base.read_text())
    d["billing"]["refund"] = {"kind": refund_kind} if refund_kind == "none" else dict(d["billing"]["refund"], kind=refund_kind)
    p = out_dir / "providers" / f"{base.stem}.refund-{refund_kind}.toml"
    p.parent.mkdir(parents=True, exist_ok=True)
    data = tomli_w.dumps(d).encode()
    if not p.exists() or p.read_bytes() != data:
        p.write_bytes(data)
    return p.resolve()


# ------------------------------------------------------------------------------ t_end
def cell_model(cell: Cell):
    """The fitted regime model of a cell (fit + shape overrides at the cell's hazard), or None."""
    proc = cell.environment.get("process") or {}
    fit = proc.get("fit")
    if not fit or not Path(fit).exists():
        return None
    from tools.env.model import Model, Shape

    params = dict(json.loads(Path(fit).read_text())["params"])
    ov = cell.environment.get("shape") or {}
    for a, b in (("pi_t", "pi_T"), ("kappa", "kappa"), ("tau_t_s", "tau_T_s")):
        if a in ov:
            params[b] = float(ov[a])
    h = float(cell.environment.get("h_per_instance_day", 1.0))
    return Model(h, Shape.from_params(params))


def regime_cycle_s(cell: Cell) -> float:
    m = cell_model(cell)
    return m.mean_cycle_s() if m is not None else math.nan


B_N_REF = 16  # arch §12.3: reference fleet for the burstiness axis


B_WINDOW_S = 120.0


def burstiness_B(cell: Cell) -> Optional[float]:
    """Analytic burstiness B of the cell's environment (arch §12.3; None without a regime fit)."""
    m = cell_model(cell)
    if m is None or not (float(cell.environment.get("h_per_instance_day", 0.0) or 0.0) > 0):
        return None
    b = m.burstiness_B(B_N_REF, B_WINDOW_S)
    return float(b) if math.isfinite(b) else None


def resolve_t_end(spec: dict, cells: List[Cell], cands: List[Candidate], opts: Options) -> None:
    w = spec["windows"]
    t_warm = float(w.get("t_warm_s", 0.0))
    lh = (spec["runs"].get("long_horizon") or {})
    min_losses = float(lh.get("min_losses", 30))
    min_cycles = float(lh.get("min_regime_cycles", 20))
    if "n_ref_instances" in lh:  # experiment.v3: independent of sizing (search-v3 §3.5)
        n_ref = int(lh["n_ref_instances"])
    else:
        n_ref = max([c.spot_fleet() for c in cands if c.feasible] or [0])
    for cell in cells:
        h = float(cell.environment.get("h_per_instance_day", 0.0) or 0.0)
        cyc = regime_cycle_s(cell)
        if w.get("t_end_s") == "auto":
            need = []
            if h > 0 and n_ref > 0:
                need.append(min_losses * 86400.0 / (h * n_ref))
            if math.isfinite(cyc):
                need.append(min_cycles * cyc)
            if not need:
                raise PlanError("t_end_s = 'auto' needs a hazard and a spot fleet, or a regime fit")
            T = math.ceil(max(need) / 3600.0) * 3600.0
            if T > opts.max_horizon_s:
                cell.first_order_only = True
                T = opts.first_order_window_s
            cell.t_end_s = t_warm + T
        else:
            cell.t_end_s = float(w["t_end_s"])
        T = cell.t_end_s - t_warm
        cell.expected_losses = h * n_ref * T / 86400.0
        cell.regime_cycles = T / cyc if math.isfinite(cyc) and cyc > 0 else math.nan
        cell.burstiness_B = burstiness_B(cell)


def refund_horizon_s(provider: Path) -> float:
    r = (tomllib.loads(Path(provider).read_text()).get("billing") or {}).get("refund") or {}
    return float(r.get("horizon_s", 0.0)) if r.get("kind", "none") != "none" else 0.0


# ------------------------------------------------------------------------------ v3 helpers
def mark_headline(spec: dict, cells: List[Cell]) -> None:
    """experiment.v3: headline cells carry their own key in ``headline`` (cell-scoped candidates
    run there only); alternatives already carry their baseline's."""
    for sel in ((spec.get("robustness") or {}).get("headline_cells") or []):
        for c in cells:
            if not c.alt and _matches(c, sel):
                c.headline = c.key
