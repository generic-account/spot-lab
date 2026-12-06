"""Read a scripted run.v2 TOML (plus the provider and model TOMLs it names) into reference inputs.

Independent of the simulator: the weight-load rule is the documented one (driver/config.rs module
doc, `[network].weight_source`, streaming loader), evaluated without contention.
"""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

from .model import Fleet, Policy, PoolEvent, Scenario, Startup, Terms

PRECISION_BYTES = {"bf16": 2, "fp16": 2, "fp8": 1, "fp32": 4}
DEFAULT_WEIGHT_SOURCE_GBPS = 48.0


def weight_bytes(model: dict) -> float:
    return float(sum(w["resident_params"] * PRECISION_BYTES[w["precision"]] for w in model["weights"]))


def weight_load_s(run: dict, itype: dict, k: int, tp: int, model_bytes: float) -> float:
    net = run.get("network", {})
    eff = float(net.get("transport_efficiency", 1.0))
    ws = net.get("weight_source", {})
    pc = ws.get("per_client_gbps", "catalog")
    per_client = float(itype.get("weight_source_gbps", DEFAULT_WEIGHT_SOURCE_GBPS)) if pc == "catalog" else float(pc)
    deser = float(net.get("deser_gbps", 34.4))
    dpg = net.get("deser_gbps_per_gpu", "auto")
    deser_pg = deser * 1.1 / 4.3 if dpg == "auto" else float(dpg)
    scope = net.get("deser_scope", "per_gpu")
    n = k * tp
    D = deser if scope == "per_instance" else min(deser, n * deser_pg)
    streams = net.get("parallel_streams", "auto")
    streams = math.ceil(model_bytes / 1e9 / 4) if streams == "auto" else int(streams)
    sf_ip = itype.get("single_flow_gbps", {}).get("ip")
    caps = [per_client * eff / k, D / k]
    if sf_ip is not None:
        caps.append(sf_ip * eff * streams)
    # NIC edges: k flows share the IP sub-cap / total (each flow gets at most cap / k)
    nic = itype.get("nic_protocol_cap_gbps", {}).get("ip", itype.get("nic_total_gbps"))
    if nic is not None:
        caps.append(nic * eff / k)
    if ws.get("aggregate_gbps", "inf") != "inf":
        caps.append(float(ws["aggregate_gbps"]) / k)
    rate_Bps = min(caps) * 1e9 / 8
    return model_bytes / rate_Bps


def load(run_path: str | Path, root: str | Path, realized=None) -> Scenario:
    root = Path(root)
    run = tomllib.loads(Path(run_path).read_text())
    prov = tomllib.loads((root / run["provider"]).read_text())
    model = tomllib.loads((root / run["engine"]["model"]).read_text())
    cand = run["candidate"]
    agg = cand["aggregated"]
    itype = next(t for t in prov["instance_type"] if t["name"] == agg["instance_type"])
    fleet = Fleet(agg["instance_type"], run["zone"], itype["gpus"], agg["tp"], agg["replicas"],
                  agg["spot_fraction"], agg.get("standby", 0), agg.get("standby_market", "spot"))
    env = run["environment"]
    notice = dict(prov.get("notice", {}))
    notice.update(env.get("notice", {}))
    bill = prov["billing"]
    refund = bill.get("refund", {"kind": "none"})
    terms = Terms(od_per_hour=itype["on_demand_per_hour"], discount=env["discount"],
                  granularity_s=bill["granularity_s"], minimum_s=bill["minimum_s"],
                  refund_horizon_s=refund["horizon_s"] if refund["kind"] == "provider_kill_within" else None,
                  lead_s=float(notice["lead_s"]))
    lc = run.get("lifecycle", {})
    wl = weight_load_s(run, itype, fleet.k, fleet.tp, weight_bytes(model))
    startup = Startup(float(lc.get("pending_s", 0.0)), float(lc["boot_s"]), float(lc["init_s"]),
                      float(lc.get("promotion_latency_s", 30.0)), wl,
                      bool(lc.get("standby_weights_resident", True)))
    pol_tab = run.get("policy", {})
    policy = Policy(cand["policy"], cand.get("replace_at", "kill"), bool(pol_tab.get("od_fallback", True)),
                    float(pol_tab.get("detect_s", 0.0)))
    events = []
    proc = env.get("process", {"name": "none"})
    if proc["name"] == "scripted":
        for e in proc["events"]:
            sev = e["severity"]
            vids = None
            if sev != {"kind": "fraction", "value": 1.0}:
                # count / partial severities draw keyed U values: take the realized victims
                if realized is None:
                    raise ValueError("severity other than fraction 1.0 needs realized victims")
                vids = next(v for eid, _t, _l, v in realized if eid == e["event_id"])
            events.append(PoolEvent(e["event_id"], float(e["t_s"]), e["pool"], e.get("unavailable_s"),
                                    None, vids))
    elif proc["name"] == "trace":
        if realized is None:
            raise ValueError("trace process: pass the realized victims (compare.sim_realized_victims)")
        for eid, t, lead, vids in realized:
            events.append(PoolEvent(eid, t, fleet.pool("spot"), None, lead, vids))
    w = run["windows"]
    router = run["engine"].get("router", {}).get("policy", "kv_aware")
    return Scenario(Path(run_path).stem, fleet, terms, startup, policy, events,
                    float(w["t_warm_s"]), float(w["t_end_s"]), router)
