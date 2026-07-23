"""Unit tests for src/data/merge.py"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))

from merge import merge_power_and_weather  # noqa: E402


def test_merge_left_join_keeps_all_power_timestamps():
    power_idx = pd.date_range("2020-01-01", periods=5, freq="1h")
    power_df = pd.DataFrame({"Global_active_power": range(5)}, index=power_idx)

    # weather only covers a subset of the power timestamps
    weather_idx = pd.date_range("2020-01-01 01:00", periods=2, freq="1h")
    weather_df = pd.DataFrame({"temperature_c": [10.0, 11.0]}, index=weather_idx)

    result = merge_power_and_weather(power_df, weather_df)
    assert len(result) == 5  # all power rows kept, none dropped


def test_merge_interpolates_continuous_weather_columns():
    idx = pd.date_range("2020-01-01", periods=5, freq="1h")
    power_df = pd.DataFrame({"Global_active_power": range(5)}, index=idx)
    weather_df = pd.DataFrame(
        {"temperature_c": [10.0, np.nan, np.nan, np.nan, 14.0]}, index=idx
    )

    result = merge_power_and_weather(power_df, weather_df)
    assert result["temperature_c"].isna().sum() == 0
    # linear time interpolation between 10.0 and 14.0 over the gap
    assert result["temperature_c"].iloc[2] == pytest.approx(12.0)


def test_merge_uses_nearest_fill_for_binary_columns_not_interpolation():
    idx = pd.date_range("2020-01-01", periods=5, freq="1h")
    power_df = pd.DataFrame({"Global_active_power": range(5)}, index=idx)
    weather_df = pd.DataFrame(
        {"is_daylight": [0, np.nan, np.nan, np.nan, 1]}, index=idx
    )

    result = merge_power_and_weather(power_df, weather_df)
    # must be filled with 0/1 only (ffill/bfill), never a fractional
    # interpolated value like 0.5 -- that's the whole point of treating
    # binary weather columns differently from continuous ones
    assert set(result["is_daylight"].unique()).issubset({0, 1, 0.0, 1.0})
