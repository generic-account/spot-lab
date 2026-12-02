import pandas as pd
import pytest

from analysis.__main__ import MixedTimingModel, check_timing_model


def test_one_timing_model_per_experiment():
    ok = pd.DataFrame({"experiment": ["e", "e", "f"], "timing_model": ["aisim", "aisim", "roofline"]})
    check_timing_model(ok)
    bad = pd.DataFrame({"experiment": ["e", "e"], "timing_model": ["aisim", "roofline"]})
    with pytest.raises(MixedTimingModel, match="roofline"):
        check_timing_model(bad)
