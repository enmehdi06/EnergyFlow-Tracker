"""Unit tests for src/models/error_analysis.py"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))

from error_analysis import (  # noqa: E402
    _time_of_day,
    build_error_table,
    summarize_by_dimension,
    worst_segments,
)


@pytest.mark.parametrize("hour,expected", [
    (6, "Morning (5-11)"), (11, "Morning (5-11)"),
    (12, "Afternoon (12-16)"), (16, "Afternoon (12-16)"),
    (17, "Evening (17-21)"), (21, "Evening (17-21)"),
    (22, "Night (22-4)"), (2, "Night (22-4)"),
])
def test_time_of_day_buckets(hour, expected):
    assert _time_of_day(hour) == expected


def test_build_error_table_computes_residuals_correctly():
    idx = pd.date_range("2020-01-15 10:00", periods=4, freq="1h")  # Jan 15, a weekday
    test_df = pd.DataFrame({"Global_active_power": [1.0, 2.0, 3.0, 4.0]}, index=idx)
    predictions = np.array([1.5, 2.0, 2.0, 5.0])

    error_df = build_error_table(test_df, predictions)
    assert list(error_df["abs_error"]) == pytest.approx([0.5, 0.0, 1.0, 1.0])
    assert (error_df["season"] == "Winter").all()
    assert (error_df["is_weekend"] == "Weekday").all()  # Jan 15 2020 was a Wednesday


def test_build_error_table_flags_weekend_correctly():
    idx = pd.date_range("2020-01-18 10:00", periods=1, freq="1h")  # Jan 18 2020 was a Saturday
    test_df = pd.DataFrame({"Global_active_power": [1.0]}, index=idx)
    error_df = build_error_table(test_df, np.array([1.0]))
    assert error_df["is_weekend"].iloc[0] == "Weekend"


def test_summarize_by_dimension_computes_pct_diff_correctly():
    idx = pd.date_range("2020-01-01", periods=4, freq="1h")
    error_df = pd.DataFrame(
        {
            "abs_error": [1.0, 1.0, 3.0, 3.0],
            "sq_error": [1.0, 1.0, 9.0, 9.0],
            "group": ["A", "A", "B", "B"],
        },
        index=idx,
    )
    overall_mae = 2.0  # (1+1+3+3)/4
    results = summarize_by_dimension(error_df, "group", overall_mae)

    result_by_segment = {r.segment: r for r in results}
    assert result_by_segment["A"].mae == pytest.approx(1.0)
    assert result_by_segment["A"].pct_diff_vs_overall_mae == pytest.approx(-50.0)
    assert result_by_segment["B"].mae == pytest.approx(3.0)
    assert result_by_segment["B"].pct_diff_vs_overall_mae == pytest.approx(50.0)
    # sorted worst (highest MAE) first
    assert results[0].segment == "B"


def test_worst_segments_returns_top_n_by_pct_diff():
    summary_df = pd.DataFrame({
        "dimension": ["d1", "d1", "d1"],
        "segment": ["low", "medium", "high"],
        "mae": [1.0, 2.0, 5.0],
        "rmse": [1.0, 2.0, 5.0],
        "n": [10, 10, 10],
        "pct_diff_vs_overall_mae": [-50.0, 0.0, 150.0],
    })
    result = worst_segments(summary_df, top_n=2)
    assert list(result["segment"]) == ["high", "medium"]
