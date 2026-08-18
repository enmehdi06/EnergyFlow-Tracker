"""
Regression test for the excess_kw / residual mismatch bug in
generate_recommendations (src/models/recommend.py).

Merge this test's two functions into the existing tests/test_recommend.py
in the real project (don't keep it as a separate file there).
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))

from recommend import generate_recommendations  # noqa: E402


def test_generate_recommendations_excludes_below_typical_despite_positive_residual():
    """The specific bug: a point where actual > predicted (positive
    residual -- the OLD buggy filter condition) but actual < typical for
    that hour (so excess_kw is negative) must NOT produce a
    recommendation. Recommending "reduce usage" for usage that was
    already below the household's normal baseline is nonsensical.
    """
    idx = pd.date_range("2020-01-01 19:00", periods=1, freq="1h")  # hour 19, a peak hour
    anomalies_df = pd.DataFrame(
        {
            "actual": [1.5],       # below typical (2.0)
            "predicted": [1.0],    # actual > predicted -> OLD code's condition was satisfied
            "residual": [0.5],     # positive, would have passed the old (buggy) filter
            "is_anomaly": [True],
        },
        index=idx,
    )
    profile = pd.Series({h: 2.0 for h in range(24)})  # typical usage at hour 19 is 2.0, above actual

    recs = generate_recommendations(anomalies_df, profile, peak_hours=[19], offpeak_hours=[3, 4, 5])
    assert len(recs) == 0  # must be empty -- this is the whole point of the fix


def test_generate_recommendations_includes_above_typical_with_positive_excess():
    idx = pd.date_range("2020-01-01 19:00", periods=1, freq="1h")
    anomalies_df = pd.DataFrame(
        {"actual": [3.0], "predicted": [2.5], "residual": [0.5], "is_anomaly": [True]}, index=idx
    )
    profile = pd.Series({h: 2.0 for h in range(24)})  # typical is 2.0, actual (3.0) is genuinely above it

    recs = generate_recommendations(anomalies_df, profile, peak_hours=[19], offpeak_hours=[3, 4, 5])
    assert len(recs) == 1
    assert recs[0].excess_kw == pytest.approx(1.0)
