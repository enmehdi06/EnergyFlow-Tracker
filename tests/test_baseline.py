"""Unit tests for src/models/baseline.py"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))

from baseline import predict_seasonal_naive  # noqa: E402


def test_predict_seasonal_naive_uses_lag_168h_column():
    idx = pd.date_range("2020-01-01", periods=5, freq="1h")
    df = pd.DataFrame(
        {
            "Global_active_power": [10, 20, 30, 40, 50],
            "Global_active_power_lag_168h": [1, 2, 3, 4, 5],
        },
        index=idx,
    )
    preds = predict_seasonal_naive(df)
    assert list(preds) == [1, 2, 3, 4, 5]


def test_predict_seasonal_naive_raises_if_column_missing():
    idx = pd.date_range("2020-01-01", periods=3, freq="1h")
    df = pd.DataFrame({"Global_active_power": [1, 2, 3]}, index=idx)
    with pytest.raises(KeyError):
        predict_seasonal_naive(df)
