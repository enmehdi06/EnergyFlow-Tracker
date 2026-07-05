"""Unit tests for src/data/preprocess.py"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))

from preprocess import handle_missing_values, resample_to_hourly, sanity_check  # noqa: E402


@pytest.fixture
def sample_minute_data():
    idx = pd.date_range("2020-01-01 00:00", periods=180, freq="1min")
    values = np.linspace(1.0, 2.0, 180)
    values[50:55] = np.nan
    df = pd.DataFrame({"Global_active_power": values}, index=idx)
    return df


def test_handle_missing_values_interpolates_short_gaps(sample_minute_data):
    result = handle_missing_values(sample_minute_data, max_gap_minutes=60)
    assert result["Global_active_power"].isna().sum() == 0


def test_resample_to_hourly_reduces_row_count(sample_minute_data):
    clean = handle_missing_values(sample_minute_data)
    hourly = resample_to_hourly(clean)
    assert len(hourly) < len(clean)


def test_sanity_check_raises_on_negative_power():
    idx = pd.date_range("2020-01-01", periods=3, freq="1h")
    bad_df = pd.DataFrame({"Global_active_power": [-1.0, 2.0, 3.0]}, index=idx)
    with pytest.raises(ValueError):
        sanity_check(bad_df)
