"""A small synthetic frontier results dir (index + run dirs with outputs.v3 tables) for
analysis.frontier_charts tests. Deterministic; every number is a closed form of the config so
tests can check the charts' tables by hand.

Shapes: ``A`` = g6e.12xlarge TP1 ×4 (4 GPUs), ``B`` = p5.48xlarge TP8 ×1 (8 GPUs). Loads 0.5 and
2.0. Arms: on-demand and spot failure-free, spot long-horizon at hazards 2.3 / 9.8 / 19. The spot
B config at load 2.0 has two failure-free replicates. Window [600, 2400) s, 10 s intervals.
Long-horizon runs at h ≥ 9.8 have one kill at t = 1200 (notice at 1080), followed by 60 s of
weight-load NIC traffic.

``make(root, replay=True)`` adds a trace-replay arm (``REPLAY_ARM``) for both spot shapes: it
behaves like hazard ``REPLAY_BEHAVE_H`` (no kill) and each run's ``instances.jsonl`` holds one
spot instance running from before the window and provider-noticed at ``NOTICE_T``, so the
realised hazard is closed-form: ``REPLAY_REALISED_H``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tools.common import outputs_schema as S

W0, W1, DT = 600.0, 2400.0, 10.0
SLOS = [{"name": "interactive", "ttft": {"a_s": 2.0, "b_s_per_input_token": 1.5e-4}, "tpot_max_s": 0.1}]
SHAPES = {"A": {"instance_type": "g6e.12xlarge", "tp": 1, "ep": 1, "replicas": 4, "gpu_usd_h": 1.0},
          "B": {"instance_type": "p5.48xlarge", "tp": 8, "ep": 1, "replicas": 1, "gpu_usd_h": 4.0}}
LOADS = (0.5, 2.0)
HAZARDS = (2.3, 9.8, 19.0)
SPOT_DISCOUNT = 0.4
KILL_T, NOTICE_T = 1200.0, 1080.0
REPLAY_ARM, REPLAY_BEHAVE_H = "skypilot-us-west-2c", 4.0
REPLAY_REALISED_H = 86400.0 / (NOTICE_T - W0)  # one notice per (NOTICE_T - W0) s of exposure


def gpus(shape: str) -> int:
    s = SHAPES[shape]
    return s["tp"] * s["replicas"]


def base_tpot(shape: str, load: float, hazard: float) -> float:
    return (0.05 if shape == "A" else 0.01) * (1 + load / 4) * (1 + hazard / 50)


def n_requests(load: float) -> int:
    return int(200 * load)


def n_incomplete(load: float, hazard: float) -> int:
    return int(round(n_requests(load) * hazard / 100))


def usd_per_s(shape: str, spot: bool) -> float:
    return gpus(shape) * SHAPES[shape]["gpu_usd_h"] * (SPOT_DISCOUNT if spot else 1.0) / 3600


def _table(name: str, cols: dict, n: int) -> pa.Table:
    sch = S.arrow_schema(name, [s["name"] for s in SLOS])
    arrays = []
    for f in sch:
        if f.name in cols:
            arrays.append(pa.array(cols[f.name], type=f.type if not pa.types.is_dictionary(f.type) else f.type.value_type))
        elif f.nullable:
            arrays.append(pa.nulls(n, type=f.type if not pa.types.is_dictionary(f.type) else f.type.value_type))
        elif pa.types.is_list(f.type):
            arrays.append(pa.array([[]] * n, type=f.type))
        elif pa.types.is_boolean(f.type):
            arrays.append(pa.array([False] * n))
        elif pa.types.is_string(f.type) or pa.types.is_dictionary(f.type):
            arrays.append(pa.array([""] * n))
        else:
            arrays.append(pa.array(np.zeros(n), type=f.type))
    t = pa.Table.from_arrays(arrays, names=[f.name for f in sch])
    return t.cast(pa.schema([pa.field(f.name, f.type if not pa.types.is_dictionary(f.type) else f.type.value_type,
                                      nullable=f.nullable) for f in sch]))


def write_run(d: Path, shape: str, spot: bool, load: float, hazard: float, rep: int, noticed: bool = False) -> None:
    d.mkdir(parents=True)
    n, nin = n_requests(load), n_incomplete(load, hazard)
    rng = np.random.default_rng(int(load * 10) + rep * 7 + int(hazard * 10) + (shape == "B") * 100)
    tpot = base_tpot(shape, load, hazard) * rng.uniform(0.8, 1.2, n)
    done = np.arange(n) >= nin
    release = W0 + (W1 - W0) * (np.arange(n) + 0.5) / n
    req = {"copy": np.zeros(n, dtype="uint32"), "req_id": [f"{i:06d}" for i in range(n)], "streaming": [True] * n,
           "release_s": release, "counted": [True] * n,
           "status": np.where(done, "completed", "timed_out").tolist(), "attempts": np.ones(n, dtype="uint16"),
           "input_tokens": np.full(n, 1000, dtype="uint32"), "output_tokens": np.full(n, 100, dtype="uint32"),
           "delivered_tokens": np.where(done, 100, 0).astype("uint32"),
           "ttft_s": np.where(done, 0.5, np.nan).astype("float32"),
           "tpot_s": np.where(done, tpot, np.nan).astype("float32"),
           "e2e_s": np.where(done, 0.5 + 99 * tpot, np.nan).astype("float32"), "buffer_s": np.zeros(n, "float32"),
           "lost_s": np.zeros(n, "float32"),
           "slo_fail_interactive": np.where(~done, 8, np.where(tpot > 0.1, 2, 0)).astype("uint8")}
    for k in ("ttft_s", "tpot_s", "e2e_s"):
        req[k] = [None if np.isnan(v) else float(v) for v in req[k]]
    pq.write_table(_table("requests", req, n), d / "requests.parquet")
    lo = np.arange(0.0, W1, DT)
    m = len(lo)
    inw = (lo >= W0) & (lo + DT <= W1)
    nw = int(inw.sum())
    committed = np.where(inw, int(done.sum()) * 100 // nw, 0).astype("uint64")
    killed = hazard >= 9.8
    kills = ((lo == KILL_T) & killed).astype("uint32")
    notices = ((lo == NOTICE_T) & killed).astype("uint32")
    wl = np.where(killed & (lo >= KILL_T) & (lo < KILL_T + 60), 5.0, 0.0).astype("float32")
    transfer = np.where(inw & (lo == KILL_T) & killed, 0.5, 0.0)
    fleet = {"t_lo": lo, "t_hi": lo + DT, "dt_s": np.full(m, DT, "float32"), "in_window": inw,
             "committed_tokens": committed, "kills": kills, "notices": notices, "nic_s_wl": wl,
             "transfer_usd": transfer}
    pq.write_table(_table("ts_fleet", fleet, m), d / "ts_fleet.parquet")
    serving = np.full(m, usd_per_s(shape, spot) * DT)
    role = {"t_lo": lo, "t_hi": lo + DT, "role": ["aggregated"] * m, "cost_serving_usd": serving,
            "cost_total_usd": serving, "output_tokens": committed}
    pq.write_table(_table("ts_role", role, m), d / "ts_role.parquet")
    nk = int(killed) * 2
    act = {"t_s": [NOTICE_T, KILL_T][:nk], "kind": ["notice", "kill"][:nk], "instance": [0, 0][:nk]}
    pq.write_table(_table("actions", act, nk), d / "actions.parquet")
    (d / "instance_events.jsonl").write_text("")
    inst = [{"id": 0, "market": "spot" if spot else "on_demand", "launched_s": -3601.0, "running_s": -3601.0,
             "noticed_s": NOTICE_T if noticed else None, "ended_s": NOTICE_T + 120 if noticed else None,
             "initiator": "provider" if noticed else None}]
    (d / "instances.jsonl").write_text("".join(json.dumps(x) + "\n" for x in inst))
    files = {f: {"rows": 0, "bytes": 0, "schema": s} for f, s in
             (("requests.parquet", "requests.v3"), ("ts_fleet.parquet", "ts_fleet.v1"),
              ("ts_role.parquet", "ts_role.v1"), ("actions.parquet", "actions.v1"))}
    (d / "outputs.json").write_text(json.dumps({
        "schema": "outputs.v3", "level": "standard", "roles": ["aggregated"], "slo_names": ["interactive"],
        "dt_s": {"fleet": DT, "role": DT, "replica": DT}, "files": files, "workload_form": "request",
        "spotlab": "synthetic", "backfilled_from": None, "cost_attribution": "final_bill_split.v1",
        "instance_events_filter": "used_pools.v2"}))
    cost = float(serving[inw].sum() + transfer[inw].sum())
    (d / "summary.json").write_text(json.dumps({"window": [W0, W1], "bill": {"serving": cost, "total": cost},
                                                "n_counted": n}))
    s = SHAPES[shape]
    cand = "\n".join([f'instance_type = "{s["instance_type"]}"', f'tp = {s["tp"]}', f'ep = {s["ep"]}',
                      f'replicas = {s["replicas"]}', f"spot_fraction = {1.0 if spot else 0.0}", "standby = 0"])
    slo = "\n".join(f'[[slo]]\nname = "{x["name"]}"\nttft = {{ a_s = {x["ttft"]["a_s"]}, b_s_per_input_token = '
                    f'{x["ttft"]["b_s_per_input_token"]} }}\ntpot_max_s = {x["tpot_max_s"]}' for x in SLOS)
    (d / "run.toml").write_text(
        f'schema = "run.v2"\nexperiment = "frontier-synth"\nmode = "{"long_horizon" if hazard else "failure_free"}"\n'
        f'rep = {rep}\n{slo}\n\n[engine]\nmodel = "catalog/models/llama-3.1-8b-instruct.toml"\n\n'
        f'[windows]\nt_warm_s = {W0}\nt_end_s = {W1}\n\n[candidate]\npolicy = "drain"\nreplace_at = "notice"\n\n'
        f'[candidate.aggregated]\n{cand}\n')
    (d / "manifest.json").write_text(json.dumps({"run_id": d.name, "status": "ok", "candidate_id": cand_key(shape, spot)}))


def cand_key(shape: str, spot: bool) -> str:
    return f"cand{shape}{'s' if spot else 'o'}"


def make(root: Path, replay: bool = False) -> Path:
    """Write the fixture under ``root/runs`` (``root`` is the results dir); returns ``root``."""
    runs = root / "runs"
    runs.mkdir(parents=True)
    index = []
    i = 0
    for shape in SHAPES:
        for load in LOADS:
            arms = [(False, 0.0, 0, None), (True, 0.0, 0, None)] + [(True, h, 0, None) for h in HAZARDS]
            if shape == "B" and load == 2.0:
                arms.append((True, 0.0, 1, None))
            if replay:
                arms.append((True, REPLAY_BEHAVE_H, 0, REPLAY_ARM))
            for spot, h, rep, trace in arms:
                i += 1
                pk = f"pk{i:03d}"
                write_run(runs / pk, shape, spot, load, h, rep, noticed=trace is not None)
                axes = {"frontier.arrival_rate_multiplier": load}
                if trace:
                    axes["frontier.trace_arm"] = trace
                elif h:
                    axes["environment.h_per_instance_day"] = h
                meta = {"candidate_key": cand_key(shape, spot), "mode": "long_horizon" if h else "failure_free",
                        "rep": rep, "split": "selection", "experiment": "frontier-synth", "planner_key": pk,
                        "axes": axes, "frontier": {"axis": "arrival_rate_multiplier", "value": load}}
                index.append({"planner_key": pk, "run_id": pk, "dir": pk, "status": "ok", "meta": meta,
                              "mode": meta["mode"], "rep": rep, "split": "selection"})
    (runs / "index.jsonl").write_text("".join(json.dumps(e) + "\n" for e in index))
    return root
