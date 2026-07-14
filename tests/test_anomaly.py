"""Unit tests for src/models/anomaly.py"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))

from anomaly import compute_residuals, detect_anomalies, fit_threshold  # noqa: E402


def test_compute_residuals_sign_convention():
    idx = pd.date_range("2020-01-01", periods=3, freq="1h")
    y_true = pd.Series([5.0, 5.0, 5.0], index=idx)
    y_pred = np.array([3.0, 5.0, 7.0])
    residuals = compute_residuals(y_true, y_pred)
    # actual higher than predicted -> positive residual
    assert residuals.iloc[0] == pytest.approx(2.0)
    # exact match -> zero residual
    assert residuals.iloc[1] == pytest.approx(0.0)
    # actual lower than predicted -> negative residual
    assert residuals.iloc[2] == pytest.approx(-2.0)


def test_fit_threshold_uses_mean_and_std():
    residuals = pd.Series([0.0, 1.0, -1.0, 0.5, -0.5])
    threshold = fit_threshold(residuals, n_std=2.0)
    assert threshold.mean == pytest.approx(residuals.mean())
    assert threshold.std == pytest.approx(residuals.std())
    assert threshold.upper_bound == pytest.approx(threshold.mean + 2 * threshold.std)
    assert threshold.lower_bound == pytest.approx(threshold.mean - 2 * threshold.std)


def test_detect_anomalies_flags_only_outliers():
    idx = pd.date_range("2020-01-01", periods=5, freq="1h")
    # mean=0, std=1 roughly; index 4 is a big outlier
    residuals = pd.Series([0.1, -0.1, 0.2, -0.2, 10.0], index=idx)
    threshold = fit_threshold(residuals.iloc[:4], n_std=3.0)  # fit on "normal" points only
    flags = detect_anomalies(residuals, threshold)
    assert flags.iloc[4] == True  # noqa: E712
    assert flags.iloc[:4].sum() == 0


def test_detect_anomalies_flags_negative_outliers_too():
    idx = pd.date_range("2020-01-01", periods=5, freq="1h")
    residuals = pd.Series([0.1, -0.1, 0.2, -0.2, -10.0], index=idx)
    threshold = fit_threshold(residuals.iloc[:4], n_std=3.0)
    flags = detect_anomalies(residuals, threshold)
    assert flags.iloc[4] == True  # noqa: E712
