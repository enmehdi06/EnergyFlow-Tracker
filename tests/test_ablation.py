"""Unit tests for src/models/ablation.py

Uses a fake, near-instant "model" in place of real XGBoost training so
the orchestration logic (which features get removed, how deltas are
computed, sorting, skip-if-missing behavior) can be tested quickly and
deterministically, without waiting on repeated real training runs.
"""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))

import ablation  # noqa: E402


class _FakeModel:
    """Predicts a value that depends on how many features it was 'trained'
    on -- lets tests assert that fewer features actually changes the MAE
    deterministically, without real training.
    """
    def __init__(self, n_features):
        self.n_features = n_features

    def predict(self, X):
        # more features -> "better" (lower) predictions, purely for a
        # deterministic, checkable relationship in the test
        return np.full(len(X), 5.0 - 0.1 * self.n_features)


def _fake_train_xgboost(train_df, feature_cols, target_col="Global_active_power"):
    return _FakeModel(n_features=len(feature_cols))


@pytest.fixture
def tiny_df():
    idx = pd.date_range("2020-01-01", periods=20, freq="1h")
    return pd.DataFrame(
        {
            "Global_active_power": np.full(20, 5.0),
            "temperature_c": np.arange(20, dtype=float),
            "hdd": np.arange(20, dtype=float),
            "cdd": np.arange(20, dtype=float),
            "is_holiday": np.zeros(20),
            "Global_active_power_lag_168h": np.arange(20, dtype=float),
        },
        index=idx,
    )


def test_run_ablation_baseline_has_zero_delta(tiny_df):
    with patch.object(ablation, "load_features", return_value=tiny_df), \
         patch.object(ablation, "train_xgboost", _fake_train_xgboost):
        results = ablation.run_ablation(save=False)

    baseline_row = results[results["name"] == "Baseline (all features)"].iloc[0]
    assert baseline_row["mae_delta"] == pytest.approx(0.0)
    assert baseline_row["pct_change"] == pytest.approx(0.0)


def test_run_ablation_removing_a_feature_changes_feature_count(tiny_df):
    with patch.object(ablation, "load_features", return_value=tiny_df), \
         patch.object(ablation, "train_xgboost", _fake_train_xgboost):
        results = ablation.run_ablation(save=False)

    baseline_n = results.loc[results["name"] == "Baseline (all features)", "n_features_remaining"].iloc[0]
    hdd_row = results[results["name"] == "Remove hdd"].iloc[0]
    assert hdd_row["n_features_remaining"] == baseline_n - 1


def test_run_ablation_skips_individual_features_not_in_data(tiny_df):
    # tiny_df has no 'is_weekend' or most group features -- should not crash
    with patch.object(ablation, "load_features", return_value=tiny_df), \
         patch.object(ablation, "train_xgboost", _fake_train_xgboost):
        results = ablation.run_ablation(save=False)

    # only ablations for features actually present should appear
    ablated_names = set(results["name"])
    assert "Remove temperature_c" in ablated_names
    assert "Remove is_weekend" not in ablated_names  # not in tiny_df at all


def test_run_ablation_skips_groups_with_no_features_present(tiny_df):
    with patch.object(ablation, "load_features", return_value=tiny_df), \
         patch.object(ablation, "train_xgboost", _fake_train_xgboost):
        results = ablation.run_ablation(save=False)

    # tiny_df has no rolling features at all -> that group should be skipped entirely
    assert "Remove all_rolling_features" not in set(results["name"])
    # tiny_df DOES have some weather features (temperature_c, hdd, cdd) -> group should run
    assert "Remove all_weather_features" in set(results["name"])
