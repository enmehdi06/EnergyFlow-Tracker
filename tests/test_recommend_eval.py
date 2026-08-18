"""Unit tests for src/models/recommend_eval.py"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))

from recommend_eval import evaluate_recommendations  # noqa: E402


def test_evaluate_recommendations_computes_savings_correctly():
    idx = pd.date_range("2020-01-01", periods=48, freq="1h")  # 2 days
    anomalies_df = pd.DataFrame({"actual": [2.0] * 48}, index=idx)  # 96 kWh total

    recommendations_df = pd.DataFrame({"excess_kw": [0.5, 0.5]})  # 1.0 kWh potential savings

    result = evaluate_recommendations(recommendations_df, anomalies_df, peak_hours=[19, 20, 21])
    assert result["total_period_kwh"] == pytest.approx(96.0)
    assert result["total_potential_savings_kwh"] == pytest.approx(1.0)
    assert result["pct_of_total_consumption"] == pytest.approx(1.0 / 96.0 * 100)
    assert result["n_recommendations"] == 2
    assert result["n_test_days"] == pytest.approx(2.0)


def test_evaluate_recommendations_handles_empty_recommendations():
    idx = pd.date_range("2020-01-01", periods=24, freq="1h")
    anomalies_df = pd.DataFrame({"actual": [1.0] * 24}, index=idx)
    empty_recs = pd.DataFrame(columns=["excess_kw"])

    result = evaluate_recommendations(empty_recs, anomalies_df, peak_hours=[19])
    assert result["n_recommendations"] == 0
    assert result["total_potential_savings_kwh"] == pytest.approx(0.0)
    assert result["pct_of_total_consumption"] == pytest.approx(0.0)


def test_evaluate_recommendations_peak_reduction_uses_only_peak_hours():
    idx = pd.date_range("2020-01-01 00:00", periods=24, freq="1h")
    actual = [1.0] * 24
    anomalies_df = pd.DataFrame({"actual": actual}, index=idx)

    recommendations_df = pd.DataFrame({"excess_kw": [0.2]})
    # peak hour 19 alone -> peak_hours_original_kwh should be exactly 1.0 (one hour at 1.0 kW)
    result = evaluate_recommendations(recommendations_df, anomalies_df, peak_hours=[19])
    assert result["peak_hours_original_kwh"] == pytest.approx(1.0)
    assert result["peak_reduction_pct"] == pytest.approx(20.0)  # 0.2 / 1.0 * 100
