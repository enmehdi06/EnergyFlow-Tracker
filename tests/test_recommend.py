"""Unit tests for src/models/recommend.py"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))

from recommend import (  # noqa: E402
    compute_hourly_profile,
    generate_recommendations,
    identify_peak_offpeak_hours,
    _nearest_offpeak_hour,
)


def test_compute_hourly_profile_averages_by_hour():
    idx = pd.date_range("2020-01-01 00:00", periods=48, freq="1h")  # 2 full days
    values = [h for h in range(24)] * 2  # same pattern both days
    df = pd.DataFrame({"Global_active_power": values}, index=idx)
    profile = compute_hourly_profile(df)
    assert profile.loc[5] == pytest.approx(5.0)
    assert profile.loc[23] == pytest.approx(23.0)


def test_identify_peak_offpeak_hours():
    profile = pd.Series({h: h for h in range(24)})  # hour 23 = highest, hour 0 = lowest
    peak, offpeak = identify_peak_offpeak_hours(profile, top_n=3, bottom_n=3)
    assert set(peak) == {23, 22, 21}
    assert set(offpeak) == {0, 1, 2}


def test_nearest_offpeak_hour_wraps_around_midnight():
    # current hour 23, offpeak candidates far away vs one hour away (0, wrapping)
    assert _nearest_offpeak_hour(23, [0, 12]) == 0
    assert _nearest_offpeak_hour(1, [0, 12]) == 0


def test_generate_recommendations_only_flags_positive_peak_anomalies():
    idx = pd.date_range("2020-01-01 19:00", periods=3, freq="1h")  # hours 19, 20, 21
    anomalies_df = pd.DataFrame(
        {
            "actual": [5.0, 1.0, 1.5],
            "predicted": [2.0, 3.0, 4.9],
            "residual": [3.0, -2.0, -3.4],
            "is_anomaly": [True, True, True],
        },
        index=idx,
    )
    profile = pd.Series({h: 2.0 for h in range(24)})
    profile.loc[3] = 0.5  # off-peak hour

    peak_hours = [19, 20, 21]
    offpeak_hours = [3, 4, 5]

    recs = generate_recommendations(anomalies_df, profile, peak_hours, offpeak_hours)
    # only the first row (positive residual, actual > predicted) should generate a recommendation
    assert len(recs) == 1
    assert recs[0].hour == 19
    assert recs[0].suggested_offpeak_hour == 3  # closest to hour 19 among [3,4,5] (distance 8 vs 9 vs 10)
