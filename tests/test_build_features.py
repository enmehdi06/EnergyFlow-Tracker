"""Unit tests for src/features/build_features.py"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "features"))

from build_features import (  # noqa: E402
    add_calendar_features,
    add_cyclical_features,
    add_degree_day_features,
    add_holiday_feature,
    add_lag_features,
    add_rolling_features,
    build_feature_set,
)


@pytest.fixture
def sample_hourly_data():
    idx = pd.date_range("2020-01-01", periods=200, freq="1h")
    values = np.sin(np.arange(200) / 24 * 2 * np.pi) + 5
    temp = 10 + 5 * np.sin(np.arange(200) / 24 * 2 * np.pi)
    return pd.DataFrame({"Global_active_power": values, "temperature_c": temp}, index=idx)


def test_add_calendar_features_creates_expected_columns(sample_hourly_data):
    result = add_calendar_features(sample_hourly_data)
    for col in ["hour", "day_of_week", "month", "is_weekend"]:
        assert col in result.columns


def test_add_lag_features_shifts_correctly(sample_hourly_data):
    result = add_lag_features(sample_hourly_data, lags=[1])
    assert result["Global_active_power_lag_1h"].iloc[5] == sample_hourly_data["Global_active_power"].iloc[4]


def test_add_rolling_features_does_not_leak_current_row(sample_hourly_data):
    result = add_rolling_features(sample_hourly_data, window=3)
    manual_mean = sample_hourly_data["Global_active_power"].iloc[7:10].mean()
    assert result["Global_active_power_rolling_mean_3h"].iloc[10] == pytest.approx(manual_mean)


def test_build_feature_set_drops_incomplete_rows(sample_hourly_data):
    result = build_feature_set(sample_hourly_data, drop_na=True)
    assert result.isna().sum().sum() == 0
    assert len(result) < len(sample_hourly_data)


def test_add_cyclical_features_wraps_correctly(sample_hourly_data):
    calendar_df = add_calendar_features(sample_hourly_data)
    result = add_cyclical_features(calendar_df)
    for col in ["hour_sin", "hour_cos", "month_sin", "month_cos"]:
        assert col in result.columns
    # hour 0 must be numerically close to hour 24 (i.e. hour 0 of the next
    # day) on the cyclical encoding -- this is the whole point of using it
    hour0 = result[result["hour"] == 0].iloc[0]
    hour0_next_day = result[result["hour"] == 0].iloc[1]
    assert hour0["hour_sin"] == pytest.approx(hour0_next_day["hour_sin"])
    assert hour0["hour_cos"] == pytest.approx(hour0_next_day["hour_cos"])


def test_add_holiday_feature_flags_known_french_holiday(sample_hourly_data):
    result = add_holiday_feature(sample_hourly_data)
    jan1 = result[result.index.date == pd.Timestamp("2020-01-01").date()]
    jan2 = result[result.index.date == pd.Timestamp("2020-01-02").date()]
    assert (jan1["is_holiday"] == 1).all()  # New Year's Day
    assert (jan2["is_holiday"] == 0).all()  # ordinary day


def test_add_degree_day_features_computes_hdd_cdd(sample_hourly_data):
    result = add_degree_day_features(sample_hourly_data, base_temp=18.0)
    # temperature below base -> HDD positive, CDD zero
    cold_row = result.loc[result["temperature_c"].idxmin()]
    assert cold_row["hdd"] > 0
    assert cold_row["cdd"] == 0
    # temperature above base -> CDD positive, HDD zero
    warm_row = result.loc[result["temperature_c"].idxmax()]
    if warm_row["temperature_c"] > 18.0:
        assert warm_row["cdd"] > 0
        assert warm_row["hdd"] == 0


def test_add_degree_day_features_requires_temperature_column():
    idx = pd.date_range("2020-01-01", periods=5, freq="1h")
    df = pd.DataFrame({"Global_active_power": [1, 2, 3, 4, 5]}, index=idx)
    with pytest.raises(KeyError):
        add_degree_day_features(df)
