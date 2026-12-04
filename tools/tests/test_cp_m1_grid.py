import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from tools.validation.cp import m1_grid as m1


def reasons(decode, prefills, limits):
    return m1.feasibility(decode, prefills, limits, prefix_alignment=32)["reasons"]


def test_per_request_rounding_and_null_block():
    # Decode rows require ceil(33/16) each, and the warm row needs ceil(34/16).
    limits = m1.Limits(num_gpu_blocks=10, b_sched=16)
    rows = [13, 13], [(32, 2)]
    assert m1.feasibility(*rows, limits, prefix_alignment=32)["blocks_required"] == 9
    assert reasons(*rows, limits) == []
    assert reasons(*rows, replace(limits, num_gpu_blocks=9)) == ["usable_blocks"]


def test_extra_sequences_and_resolved_budget():
    limits = m1.Limits(100, 32, max_num_seqs=2, max_num_scheduled_tokens=65)
    assert reasons([100], [(32, 64)], limits) == []
    assert reasons([100, 100], [(32, 64)], limits) == [
        "max_num_seqs", "max_num_scheduled_tokens",
    ]


def test_long_prefill_threshold_eligibility_and_adaptive_floor():
    limits = m1.Limits(100, 16, max_num_scheduled_tokens=128,
                       long_prefill_token_threshold=16)
    assert reasons([], [(0, 64)], limits) == []
    assert reasons([100], [(0, 64)], limits) == ["long_prefill_token_threshold"]
    adaptive = replace(limits, long_prefill_token_threshold_adaptive=True)
    assert reasons([100], [(0, 64)], adaptive) == []
    assert reasons([100], [(0, 65)], adaptive) == ["long_prefill_token_threshold"]
    assert reasons([100], [(0, 65)], replace(limits, long_prefill_token_threshold=0)) == []


@pytest.mark.parametrize("b_sched", [16, 32])
def test_length_reserve_and_shared_alignment(b_sched):
    limits = m1.Limits(100, b_sched, max_model_len=97)
    assert reasons([77], [(32, 64)], limits) == []
    assert reasons([78], [(32, 65)], limits) == ["max_model_len"]
    assert reasons([], [(16, 64)], limits) == ["warm_prefix_alignment"]


def test_grid_capacity_and_coverage():
    grid = m1.build_grid()
    assert m1.missing_classes(grid) == []
    assert grid["prefix_alignment"] == 32
    assert {d: t["num_gpu_blocks"] for d, t in grid["tuples"].items()} == {
        "1": 47146, "2": 47112,
    }
    assert grid["decode_max_batch"]["256000"] == {"1": 2, "2": 5}
    decode = {tuple(c["decode"]): c for c in grid["cells"] if c["kind"] == "decode"}
    for k in m1.KV_LENGTHS:
        assert decode[k,]["classification"] == "shared"
    assert decode[(256000,) * 5]["classification"] == "dcp2_only"
    assert decode[(256000,) * 32]["classification"] == "infeasible"
    assert {tuple(c["prefills"][0]) for c in grid["cells"] if c["kind"] == "short_extend"} == {
        (131072, t) for t in (64, 128, 512, 1024)
    }
    reduced = m1.build_grid({d: replace(t, num_gpu_blocks=1)
                             for d, t in m1.predicted_limits().items()})
    assert set(m1.missing_classes(reduced)) == set(m1.REQUIRED_CLASSES)


def test_equal_s_across_all_steps():
    grid = m1.build_grid()
    cells = {cell["id"]: cell for cell in grid["cells"]}
    for cell in cells.values():
        if cell["kind"] != "ragged":
            continue
        uniform = cells[cell["uniform_cell_id"]]["decode"]
        assert cell["decode"] != uniform
        for dcp in m1.WIDTHS:
            assert all((k - uniform[0]) % dcp == 0 for k in cell["decode"])
            assert cell["measured_stripe_sums"][str(dcp)] == m1.check_equal_s(
                uniform, cell["decode"], dcp, range(grid["w"], grid["w"] + grid["h_steps"]))
    # These happen to agree on the first step, then diverge on the next.
    assert m1.check_equal_s([7, 7], [6, 8], 4, [0]) == [4]
    with pytest.raises(ValueError, match="stripe sum"):
        m1.check_equal_s([7, 7], [6, 8], 4, [0, 1])


def test_isolated_cli(tmp_path):
    output = tmp_path / "grid.json"
    subprocess.run([sys.executable, "-I", str(Path(m1.__file__)), "--output", str(output)],
                   check=True)
    assert json.loads(output.read_text()) == m1.build_grid()


def test_cold_cells_and_dcp1_only_capacity():
    limits = m1.predicted_limits()

    def cold_lengths(grid):
        return [cell["prefills"][0][1] for cell in grid["cells"] if cell["kind"] == "cold"]

    assert cold_lengths(m1.build_grid()) == [2048, 16384]
    limits[1] = replace(limits[1], max_num_scheduled_tokens=65536)
    assert cold_lengths(m1.build_grid(limits)) == [2048, 16384]
    limits[2] = replace(limits[2], max_num_scheduled_tokens=65536, num_gpu_blocks=100)
    grid = m1.build_grid(limits)
    assert cold_lengths(grid) == [2048, 16384, 65536]
    cell = next(c for c in grid["cells"] if c["decode"] == [256000] and not c["prefills"])
    assert cell["classification"] == "dcp1_only"
    assert cell["checks"]["2"]["reasons"] == ["usable_blocks"]


def test_cli_reports_empty_classes(monkeypatch, tmp_path, capsys):
    limits = {d: replace(t, num_gpu_blocks=1) for d, t in m1.predicted_limits().items()}
    grid = m1.build_grid(limits)
    output = tmp_path / "grid.json"
    monkeypatch.setattr(m1, "build_grid", lambda: grid)
    monkeypatch.setattr(sys, "argv", ["m1_grid", "--output", str(output)])
    with pytest.raises(SystemExit) as exc:
        m1.main()
    assert exc.value.code == 1
    assert "M1 grid has empty classes" in capsys.readouterr().err
    assert json.loads(output.read_text()) == grid
