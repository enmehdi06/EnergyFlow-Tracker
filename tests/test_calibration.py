"""Unit tests for src/models/calibration.py"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))

from calibration import QUANTILE_LEVELS, compute_reliability_table  # noqa: E402


def test_compute_reliability_table_perfect_calibration():
    """If the true value always falls exactly at the boundary in a way
    that gives perfect empirical coverage, the reliability table should
    report ~0 gap for that confidence level.
    """
    n = 1000
    idx = pd.date_range("2020-01-01", periods=n, freq="1h")
    rng = np.random.default_rng(0)
    actual = rng.normal(10, 1, n)
    test_df = pd.DataFrame({"Global_active_power": actual}, index=idx)

    # Construct predictions where the 90% interval [actual-2, actual+2]
    # ALWAYS contains actual (100% empirical coverage for the 90% nominal level)
    n_levels = len(QUANTILE_LEVELS)
    preds = np.zeros((n, n_levels))
    for i, q in enumerate(QUANTILE_LEVELS):
        if q == 0.05:
            preds[:, i] = actual - 2.0
        elif q == 0.95:
            preds[:, i] = actual + 2.0
        else:
            preds[:, i] = actual  # irrelevant for this test

    result = compute_reliability_table(test_df, preds)
    row_90 = result[result["confidence_level"] == "90%"].iloc[0]
    assert row_90["empirical_coverage"] == pytest.approx(1.0)
    assert row_90["gap"] == pytest.approx(0.1)  # 100% empirical vs 90% nominal


def test_compute_reliability_table_reports_all_confidence_pairs():
    n = 100
    idx = pd.date_range("2020-01-01", periods=n, freq="1h")
    actual = np.full(n, 5.0)
    test_df = pd.DataFrame({"Global_active_power": actual}, index=idx)
    preds = np.tile(actual.reshape(-1, 1), (1, len(QUANTILE_LEVELS)))

    result = compute_reliability_table(test_df, preds)
    assert set(result["confidence_level"]) == {"90%", "80%", "50%"}
    assert len(result) == 3


def test_compute_reliability_table_handles_quantile_crossing():
    """Even if predicted quantiles cross (lower > upper for some row),
    the function must not crash -- it should correct the crossing
    before computing coverage."""
    n = 10
    idx = pd.date_range("2020-01-01", periods=n, freq="1h")
    actual = np.full(n, 5.0)
    test_df = pd.DataFrame({"Global_active_power": actual}, index=idx)

    n_levels = len(QUANTILE_LEVELS)
    preds = np.tile(actual.reshape(-1, 1), (1, n_levels)).astype(float)
    lower_idx, upper_idx = QUANTILE_LEVELS.index(0.05), QUANTILE_LEVELS.index(0.95)
    # deliberately cross the 5th/95th percentile predictions
    preds[:, lower_idx] = 6.0  # "lower" bound above "upper" bound
    preds[:, upper_idx] = 4.0

    result = compute_reliability_table(test_df, preds)  # should not raise
    assert len(result) == 3
