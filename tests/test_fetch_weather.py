"""Unit tests for src/data/fetch_weather.py (network-free logic only)."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))

from fetch_weather import _compute_is_daylight  # noqa: E402


def test_compute_is_daylight_flags_correct_hours():
    # One day: sunrise 07:00, sunset 19:00
    hourly_index = pd.date_range("2020-06-21 00:00", periods=24, freq="1h")
    daily_dates = ["2020-06-21"]
    sunrise_times = ["2020-06-21T07:00"]
    sunset_times = ["2020-06-21T19:00"]

    result = _compute_is_daylight(hourly_index, daily_dates, sunrise_times, sunset_times)

    assert result.loc["2020-06-21 06:00"] == 0  # before sunrise
    assert result.loc["2020-06-21 07:00"] == 1  # exactly sunrise
    assert result.loc["2020-06-21 12:00"] == 1  # midday
    assert result.loc["2020-06-21 19:00"] == 1  # exactly sunset
    assert result.loc["2020-06-21 20:00"] == 0  # after sunset
    assert result.loc["2020-06-21 00:00"] == 0  # midnight


def test_compute_is_daylight_handles_multiple_days_with_different_times():
    # Winter day: short daylight (sunrise 08:30, sunset 17:00)
    # Summer day: long daylight (sunrise 06:00, sunset 21:30)
    hourly_index = pd.date_range("2020-01-01 00:00", periods=48, freq="1h")
    daily_dates = ["2020-01-01", "2020-01-02"]
    sunrise_times = ["2020-01-01T08:30", "2020-01-02T06:00"]
    sunset_times = ["2020-01-01T17:00", "2020-01-02T21:30"]

    result = _compute_is_daylight(hourly_index, daily_dates, sunrise_times, sunset_times)

    # Day 1 (winter-like, short daylight)
    assert result.loc["2020-01-01 08:00"] == 0
    assert result.loc["2020-01-01 12:00"] == 1
    assert result.loc["2020-01-01 18:00"] == 0

    # Day 2 (summer-like, long daylight) -- different sunrise/sunset applied correctly per-day
    assert result.loc["2020-01-02 07:00"] == 1
    assert result.loc["2020-01-02 21:00"] == 1
    assert result.loc["2020-01-02 22:00"] == 0
