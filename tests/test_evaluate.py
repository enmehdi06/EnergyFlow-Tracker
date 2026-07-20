"""Unit tests for src/models/evaluate.py"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))

from evaluate import (  # noqa: E402
    chronological_train_test_split,
    compute_interval_metrics,
    compute_metrics,
)


def test_chronological_split_preserves_time_order():
    idx = pd.date_range("2020-01-01", periods=100, freq="1h")
    df = pd.DataFrame({"value": range(100)}, index=idx)
    train, test = chronological_train_test_split(df, test_size=0.2)

    assert len(train) == 80
    assert len(test) == 20
    assert train.index[-1] < test.index[0]


def test_chronological_split_rejects_unsorted_index():
    idx = pd.date_range("2020-01-01", periods=10, freq="1h")[::-1]
    df = pd.DataFrame({"value": range(10)}, index=idx)
    with pytest.raises(ValueError):
        chronological_train_test_split(df)


def test_compute_metrics_zero_error():
    y = pd.Series([1.0, 2.0, 3.0])
    metrics = compute_metrics(y, y)
    assert metrics.mae == pytest.approx(0.0)
    assert metrics.rmse == pytest.approx(0.0)
    assert metrics.mape == pytest.approx(0.0)


def test_compute_metrics_known_values():
    y_true = pd.Series([2.0, 4.0])
    y_pred = pd.Series([1.0, 5.0])
    metrics = compute_metrics(y_true, y_pred)
    assert metrics.mae == pytest.approx(1.0)


def test_compute_interval_metrics_full_coverage():
    y_true = pd.Series([1.0, 2.0, 3.0])
    lower = pd.Series([0.0, 1.0, 2.0])
    upper = pd.Series([2.0, 3.0, 4.0])
    result = compute_interval_metrics(y_true, lower, upper, nominal_coverage=0.9)
    assert result.coverage == pytest.approx(1.0)
    assert result.mean_width == pytest.approx(2.0)


def test_compute_interval_metrics_partial_coverage():
    y_true = pd.Series([1.0, 5.0, 3.0])  # middle value (5.0) falls outside its interval
    lower = pd.Series([0.0, 1.0, 2.0])
    upper = pd.Series([2.0, 3.0, 4.0])
    result = compute_interval_metrics(y_true, lower, upper, nominal_coverage=0.9)
    assert result.coverage == pytest.approx(2 / 3)
    assert result.nominal_coverage == 0.9
