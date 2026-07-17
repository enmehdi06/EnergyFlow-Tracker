"""Unit tests for src/dashboard/data_loader.py"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "dashboard"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))

from data_loader import filter_date_range, resample_daily_history, summarize_anomalies  # noqa: E402


def test_filter_date_range_is_inclusive():
    idx = pd.date_range("2020-01-01", periods=10, freq="1D")
    df = pd.DataFrame({"value": range(10)}, index=idx)
    result = filter_date_range(df, pd.Timestamp("2020-01-03"), pd.Timestamp("2020-01-05"))
    assert len(result) == 3
    assert result.index.min() == pd.Timestamp("2020-01-03")
    assert result.index.max() == pd.Timestamp("2020-01-05")


def test_summarize_anomalies_counts_correctly():
    idx = pd.date_range("2020-01-01", periods=5, freq="1h")
    df = pd.DataFrame({"is_anomaly": [True, False, False, True, False]}, index=idx)
    summary = summarize_anomalies(df)
    assert summary["total_points"] == 5
    assert summary["n_anomalies"] == 2
    assert summary["pct_anomalies"] == pytest.approx(40.0)


def test_summarize_anomalies_handles_empty():
    df = pd.DataFrame({"is_anomaly": []})
    summary = summarize_anomalies(df)
    assert summary["total_points"] == 0
    assert summary["n_anomalies"] == 0
    assert summary["pct_anomalies"] == 0.0


def test_resample_daily_history_reduces_hourly_to_daily():
    idx = pd.date_range("2020-01-01", periods=48, freq="1h")  # 2 days of hourly data
    df = pd.DataFrame({"Global_active_power": range(48), "temperature_c": range(48)}, index=idx)
    daily = resample_daily_history(df)
    assert len(daily) == 2
    assert "Global_active_power" in daily.columns
    assert "temperature_c" in daily.columns
