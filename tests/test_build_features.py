"""Unit tests for src/features/build_features.py"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "features"))

from build_features import (  # noqa: E402
    add_calendar_features,
    add_lag_features,
    add_rolling_features,
    build_feature_set,
)


@pytest.fixture
def sample_hourly_data():
    idx = pd.date_range("2020-01-01", periods=200, freq="1h")
    values = np.sin(np.arange(200) / 24 * 2 * np.pi) + 5
    return pd.DataFrame({"Global_active_power": values}, index=idx)


def test_add_calendar_features_creates_expected_columns(sample_hourly_data):
    result = add_calendar_features(sample_hourly_data)
    for col in ["hour", "day_of_week", "month", "is_weekend"]:
        assert col in result.columns


def test_add_lag_features_shifts_correctly(sample_hourly_data):
    result = add_lag_features(sample_hourly_data, lags=[1])
    # value at lag_1h for row i should equal the raw value at row i-1
    assert result["Global_active_power_lag_1h"].iloc[5] == sample_hourly_data["Global_active_power"].iloc[4]


def test_add_rolling_features_does_not_leak_current_row(sample_hourly_data):
    result = add_rolling_features(sample_hourly_data, window=3)
    # rolling mean at row i must be computed from rows before i, never row i itself
    manual_mean = sample_hourly_data["Global_active_power"].iloc[7:10].mean()
    assert result["Global_active_power_rolling_mean_3h"].iloc[10] == pytest.approx(manual_mean)


def test_build_feature_set_drops_incomplete_rows(sample_hourly_data):
    result = build_feature_set(sample_hourly_data, drop_na=True)
    assert result.isna().sum().sum() == 0
    assert len(result) < len(sample_hourly_data)
