"""PP package 4 acceptance (docs/design/pp.md §6.7): Llama-3.1-8B BF16, an 8k-context lone
request, TP1 PP2 prefill on 2x g6e.2xlarge handing off over NIXL to a TP1 PP1 decoder on 1x
g6e.2xlarge (L40S timing), planned and run end to end (experiments/pp_pd/acceptance_llama8b.toml).

The lone-request TTFT and TPOT are hand-calculated from AISim pass times priced independently of
spotlab-run's pricer (experiments/pp_pd/aisim_tb.py → tb_llama8b_l40s_tp1_8k.json) and the
catalog network:

* Prefill (PP2, sync V1, Q = P): 8,064 prompt tokens in chunks of the 2,048-token budget
  (2048, 2048, 2048, 1920). Chunk k's pp = 1 traversal T_k splits per stage as
  tau_{k,s} = (16/32)(T_k - E) + e_s (pp.md §3.2; e_0 = AISim embedding, e_1 = lm_head,
  E = e_0 + e_1). Stage 0 sends each chunk's activations (16,384 wire bytes per row) to stage 1
  over one hop of 100 µs + bytes / 625 MB/s (the g6e.2xlarge NIC baseline; the initial fleet is
  past its launch burst) and forms the next chunk once its send is done; stage 1 keeps up, so the
  last chunk retires at sum_k (tau_{k,0} + h_k) + tau_{3,1}.
* Hand-off (NIXL): ceil(8064 / 16) = 504 blocks x 2 MiB (32 layers x 16 tokens x 8 KV heads x
  128 x K/V x 2 bytes) = 1,056,964,608 bytes, one leg per prefill stage (16 + 16 layers, half
  each) into the decoder's NIC: both legs share its 625 MB/s ingress (max-min, 312.5 MB/s each,
  under their 625 MB/s per-flow caps), so the transfer lands at bytes / 625 MB/s.
* First token: the decoder recomputes the last prompt row (1 token over 8,063 cached) and samples
  it; its pass ends the TTFT.
* TPOT: the mean of the 127 single-row decode passes at contexts 8,065 ... 8,191.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tomllib

import pandas as pd
import pytest

from tools.paths import main_checkout
from tools.tests.test_planner import ROOT

TB = ROOT / "experiments/pp_pd/tb_llama8b_l40s_tp1_8k.json"
SPEC = ROOT / "experiments/pp_pd/acceptance_llama8b.toml"

# AISim end ops of the tuple (AicEngine.decode_step_per_op(1, 1024, 2), as the run manifest records
# them under engine[prefill].pp.timing.stage_split.end_ops).
EMBEDDING_S = 3.011851851851852e-06
LM_HEAD_S = 0.001637063401713855
NIC_BYTES_PER_S = 5e9 / 8  # g6e.2xlarge baseline (catalog), = the hop and hand-off bottleneck
HOP_LATENCY_S = 100e-6  # pp_hop_latency_us default on IP
WIRE_BYTES_PER_ROW = 16384  # hidden 4096 x BF16 x (hidden + residual)
KV_BYTES_PER_BLOCK = 32 * 16 * 8 * 128 * 2 * 2

# Hand-calculated (the closed forms above on the committed AISim table).
TTFT_HAND_S = 2.2997384113416373
TPOT_HAND_S = 0.02273937679873098
PREFILL_DONE_HAND_S = 0.5866487193424768
HANDOFF_HAND_S = 1.6911433728


def closed_form():
    tb = json.loads(TB.read_text())
    e = EMBEDDING_S + LM_HEAD_S
    t, last1 = 0.0, None
    for n, _kv, ms in tb["prefill_chunks_ms"]:
        tk = ms / 1e3
        t += 0.5 * (tk - e) + EMBEDDING_S + HOP_LATENCY_S + WIRE_BYTES_PER_ROW * n / NIC_BYTES_PER_S
        last1 = 0.5 * (tk - e) + LM_HEAD_S
    prefill_done = t + last1
    bytes_ = math.ceil(tb["request"]["input_tokens"] / 16) * KV_BYTES_PER_BLOCK
    handoff = bytes_ / NIC_BYTES_PER_S
    ttft = prefill_done + handoff + tb["decoder_row_ms"] / 1e3
    dec = [v / 1e3 for v in tb["decode_ms"].values()]
    return {"prefill_done": prefill_done, "handoff": handoff, "bytes": bytes_, "ttft": ttft,
            "tpot": sum(dec) / len(dec), "e2e": ttft + sum(dec)}


def test_hand_calculated_ttft_and_tpot():
    cf = closed_form()
    tb = json.loads(TB.read_text())
    assert [c[:2] for c in tb["prefill_chunks_ms"]] == [[2048, 0], [2048, 2048], [2048, 4096], [1920, 6144]]
    assert len(tb["decode_ms"]) == 127
    assert cf["bytes"] == 1_056_964_608
    assert cf["prefill_done"] == pytest.approx(PREFILL_DONE_HAND_S, rel=1e-12)
    assert cf["handoff"] == pytest.approx(HANDOFF_HAND_S, rel=1e-12)
    assert cf["ttft"] == pytest.approx(TTFT_HAND_S, rel=1e-12)
    assert cf["tpot"] == pytest.approx(TPOT_HAND_S, rel=1e-12)
    # The hand-off dominates the TTFT of an 8k prompt on 5 Gbps NICs.
    assert cf["handoff"] / cf["ttft"] > 0.7


def _bin():
    for root in (ROOT, main_checkout(ROOT)):
        b = root / "bin/spotlab-run"
        if b.exists():
            return b
    return None


def _data_root():
    for root in (ROOT, main_checkout(ROOT)):
        if (root / "data/timing/specs").is_dir() and (root / "data/vendor/aisim_data_cache/systems").is_dir():
            return root
    return None


SYSTEMS = "data/vendor/aisim_data_cache/systems/local-1532e7b8a25266a9-7874681bc00f"


def _ready() -> bool:
    data = _data_root()
    return _bin() is not None and data is not None and (data / SYSTEMS).is_dir()


@pytest.mark.skipif(not _ready(), reason="needs bin/spotlab-run and data/ (timing specs, systems)")
def test_acceptance_plans_and_runs_end_to_end(tmp_path):
    data = _data_root()
    plan = tmp_path / "plan"
    subprocess.run([sys.executable, "-m", "tools.planner", "plan", str(SPEC), "--out", str(plan), "--root", str(ROOT),
                    "--data-root", str(data), "--timing-dir", str(data / "data/timing/specs"),
                    "--systems", str(data / SYSTEMS), "--no-refstats", "--stage", "main"],
                   check=True, capture_output=True, cwd=ROOT)
    runs = sorted((plan / "runs").glob("*.toml"))
    assert len(runs) == 1
    cfg = tomllib.loads(runs[0].read_text())
    assert cfg["candidate"]["prefill"]["pp"] == 2 and cfg["candidate"]["prefill"]["multi_instance"] == "pp"
    assert "pp" not in cfg["candidate"]["decode"]
    assert cfg["roles"]["prefill"]["pp"]["stage_layers"] == [16, 16]
    out = tmp_path / "run"
    env = dict(os.environ, SPOTLAB_DATA_ROOT=str(data))
    subprocess.run([str(_bin()), "--outputs", "full", str(runs[0]), str(out)], check=True, capture_output=True,
                   env=env)
    m = json.loads((out / "manifest.json").read_text())
    ho = m["components"]["handoff"]
    assert ho["connector"] == "nixl" and ho["kv_layers"] == [[16, 16], None]
    r = pd.read_parquet(out / "requests.parquet")
    assert len(r) == 10 and (r["status"] == "completed").all()
    cf = closed_form()
    for col, want in (("ttft_s", cf["ttft"]), ("tpot_s", cf["tpot"]), ("e2e_s", cf["e2e"])):
        assert r[col].to_numpy() == pytest.approx([want] * len(r), rel=1e-6), col
    # Both are seconds after release.
    assert r["prefill_done_s"].to_numpy() == pytest.approx([cf["prefill_done"]] * 10, rel=1e-6)
    assert (r["handoff_done_s"] - r["prefill_done_s"]).to_numpy() == pytest.approx([cf["handoff"]] * 10, rel=1e-6)
    f = pd.read_parquet(out / "flows.parquet")
    h = f[f["class"] == "handoff"]
    assert len(h) == 10 and (h["bytes"] == cf["bytes"]).all() and h["via_nics"].all()
    # The legs share the ingress only with each other: no slowdown against the transfer alone.
    assert h["slowdown"].to_numpy() == pytest.approx([1.0] * 10, rel=1e-6)


@pytest.mark.skipif(not _ready(), reason="needs bin/spotlab-run and data/ (timing specs, systems)")
def test_graceful_notice_drain_waits_for_the_pending_handoff(tmp_path):
    """The acceptance shape with the PP2 prefill on spot, replace_at = notice and a scripted
    notice of the whole spot pool at t = 1 s, while request 0's hand-off is in flight (prefill
    done at 0.587 s, landing at 2.278 s). vllm_restart drains the replica gracefully: the
    otherwise idle replica stays draining until the hand-off settles, so its `drained`
    transition is the landing, the hand-off meets the notice deadline and request 0 keeps its
    failure-free TTFT."""
    import tomli_w

    data = _data_root()
    plan = tmp_path / "plan"
    subprocess.run([sys.executable, "-m", "tools.planner", "plan", str(SPEC), "--out", str(plan), "--root", str(ROOT),
                    "--data-root", str(data), "--timing-dir", str(data / "data/timing/specs"),
                    "--systems", str(data / SYSTEMS), "--no-refstats", "--stage", "main"],
                   check=True, capture_output=True, cwd=ROOT)
    cfg = tomllib.loads(next((plan / "runs").glob("*.toml")).read_text())
    cfg["candidate"]["prefill"]["spot_fraction"] = 1.0
    cfg["candidate"]["replace_at"] = "notice"
    pool = next(p for p in cfg["pool_universe"] if p.endswith("|spot"))
    cfg["environment"]["process"] = {"name": "scripted", "events": [
        {"event_id": 1, "t_s": 1.0, "pool": pool, "severity": {"kind": "fraction", "value": 1.0}}]}
    cfg["windows"]["t_end_s"] = 30.0
    (tmp_path / "run.toml").write_text(tomli_w.dumps(cfg))
    out = tmp_path / "run"
    subprocess.run([str(_bin()), "--outputs", "full", str(tmp_path / "run.toml"), str(out)], check=True,
                   capture_output=True, env=dict(os.environ, SPOTLAB_DATA_ROOT=str(data)))
    cf = closed_form()
    land = cf["prefill_done"] + cf["handoff"]
    # outputs.v3: one replica_events table for every role (was pp_replica_events, PP roles).
    ev = pd.read_parquet(out / "replica_events.parquet")
    drained = ev[(ev["transition"] == "drained") & (ev["generation"] == 0) & (ev["role"] == "prefill")]
    assert drained["t_s"].tolist() == pytest.approx([land], rel=1e-6)
    f = pd.read_parquet(out / "flows.parquet")
    h = f[(f["class"] == "handoff") & (f["req_id"] == "00000000")].iloc[0]
    assert h["outcome"] == "delivered" and h["end_s"] == pytest.approx(land, rel=1e-6)
    assert h["deadline_t"] == pytest.approx(121.0) and bool(h["deadline_met"])
    r = pd.read_parquet(out / "requests.parquet").set_index("req_id").loc["00000000"]
    assert r["status"] == "completed" and r["ttft_s"] == pytest.approx(cf["ttft"], rel=1e-6)
