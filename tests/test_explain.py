"""Unit tests for src/models/explain.py"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))

from explain import global_feature_importance  # noqa: E402


def test_global_feature_importance_ranks_by_mean_abs_shap():
    # feature A has large but sign-varying SHAP values (mean signed ~0,
    # but should still rank as highly important via absolute value)
    # feature B has small but consistent SHAP values
    shap_values = np.array([
        [10.0, 1.0],
        [-10.0, 1.0],
        [10.0, 1.0],
        [-10.0, 1.0],
    ])
    feature_names = ["A_high_variance", "B_small_consistent"]

    result = global_feature_importance(shap_values, feature_names)

    assert result.iloc[0]["feature"] == "A_high_variance"
    assert result.iloc[0]["mean_abs_shap"] == pytest.approx(10.0)
    assert result.iloc[1]["feature"] == "B_small_consistent"
    assert result.iloc[1]["mean_abs_shap"] == pytest.approx(1.0)
    assert list(result["rank"]) == [1, 2]


def test_global_feature_importance_handles_shap_explanation_object():
    class FakeExplanation:
        """Mimics the .values attribute of a real shap.Explanation object."""
        def __init__(self, values):
            self.values = values

    shap_values = FakeExplanation(np.array([[5.0, 0.0], [5.0, 0.0]]))
    result = global_feature_importance(shap_values, ["important", "unused"])

    assert result.iloc[0]["feature"] == "important"
    assert result.iloc[1]["mean_abs_shap"] == pytest.approx(0.0)
