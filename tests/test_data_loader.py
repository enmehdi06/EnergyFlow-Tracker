"""Unit tests for src/dashboard/data_loader.py"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "dashboard"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))

from data_loader import (  # noqa: E402
    MODEL_FILES,
    filter_date_range,
    list_available_models,
    predict_quantile_bounds,
    resample_daily_history,
    summarize_anomalies,
)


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


def test_list_available_models_only_returns_existing_files(tmp_path, monkeypatch):
    import data_loader

    monkeypatch.setattr(data_loader, "MODELS_DIR", tmp_path)
    # Only create files for 2 of the 4 known models
    (tmp_path / MODEL_FILES["XGBoost"]).touch()
    (tmp_path / MODEL_FILES["CatBoost"]).touch()

    available = list_available_models()
    assert set(available) == {"XGBoost", "CatBoost"}


def test_list_available_models_empty_when_no_models_trained(tmp_path, monkeypatch):
    import data_loader

    monkeypatch.setattr(data_loader, "MODELS_DIR", tmp_path)
    assert list_available_models() == []


def test_predict_quantile_bounds_corrects_crossing():
    class FakeQuantileModel:
        """A model whose predictions deliberately cross (lower > upper)
        for one row, to verify the correction logic."""
        def predict(self, X):
            import numpy as np
            return np.array([
                [1.0, 2.0, 3.0],   # normal: lower < median < upper
                [5.0, 3.0, 2.0],   # crossed: lower(5.0) > upper(2.0)
            ])

    idx = pd.date_range("2020-01-01", periods=2, freq="1h")
    test_df = pd.DataFrame({"f1": [1, 2]}, index=idx)

    result = predict_quantile_bounds(FakeQuantileModel(), test_df, ["f1"])

    assert list(result.columns) == ["lower", "median", "upper"]
    assert (result["lower"] <= result["upper"]).all()
    # for the crossed row, lower/upper should have been swapped to (2.0, 5.0)
    assert result["lower"].iloc[1] == pytest.approx(2.0)
    assert result["upper"].iloc[1] == pytest.approx(5.0)
