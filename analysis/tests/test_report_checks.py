import pandas as pd
import pytest

from analysis.__main__ import MixedTimingModel, check_timing_model


def test_one_timing_model_per_experiment():
    ok = pd.DataFrame({"experiment": ["e", "e", "f"], "timing_model": ["aisim", "aisim", "roofline"]})
    check_timing_model(ok)
    bad = pd.DataFrame({"experiment": ["e", "e"], "timing_model": ["aisim", "roofline"]})
    with pytest.raises(MixedTimingModel, match="roofline"):
        check_timing_model(bad)


def test_transfer_cost_is_part_of_cost():
    """Finding 8: cost (the J numerator) includes transfer. New summaries itemize it in
    bill.total; older ones billed it apart in transfer_cost."""
    from analysis.ledger import summary_columns

    new = summary_columns({"window": [0, 1], "bill": {"serving": 10.0, "transfer": 0.5, "total": 10.5},
                           "transfer_cost": 0.5})
    assert new["cost"] == 10.5 and new["bill_transfer"] == 0.5
    old = summary_columns({"window": [0, 1], "bill": {"serving": 10.0, "total": 10.0}, "transfer_cost": 0.5})
    assert old["cost"] == 10.5


def test_timing_model_read_from_top_level_and_commits(tmp_path):
    import json

    from analysis.ledger import row_for_run

    for m, want in (({"timing_model": "aisim"}, "aisim"), ({"commits": {"timing_model": "roofline"}}, "roofline")):
        (tmp_path / "manifest.json").write_text(json.dumps(dict(m, run_id="r", status="ok")))
        assert row_for_run(tmp_path)["timing_model"] == want
