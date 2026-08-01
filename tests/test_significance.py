"""Unit tests for src/models/significance.py"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))

from significance import DMTestResult, diebold_mariano_test  # noqa: E402


def test_dm_test_identical_predictions_gives_zero_statistic():
    rng = np.random.default_rng(0)
    y_true = pd.Series(rng.normal(10, 2, 200))
    pred = y_true + rng.normal(0, 1, 200)

    result = diebold_mariano_test(y_true, pred, pred)
    assert result.statistic == pytest.approx(0.0, abs=1e-9)
    assert not result.is_significant()


def test_dm_test_detects_clearly_better_model():
    rng = np.random.default_rng(1)
    n = 1000
    y_true = pd.Series(rng.normal(10, 2, n))
    pred_good = y_true + rng.normal(0, 0.3, n)
    pred_bad = y_true + rng.normal(0, 5.0, n)

    result = diebold_mariano_test(y_true, pred_good, pred_bad)
    assert result.is_significant()
    assert result.mean_loss_differential < 0  # good model (arg 1) has lower loss


def test_dm_test_raises_on_mismatched_lengths():
    y_true = pd.Series([1.0, 2.0, 3.0])
    pred1 = pd.Series([1.0, 2.0])
    pred2 = pd.Series([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        diebold_mariano_test(y_true, pred1, pred2)


def test_dm_test_supports_absolute_loss():
    rng = np.random.default_rng(2)
    n = 500
    y_true = pd.Series(rng.normal(0, 1, n))
    pred1 = y_true + rng.normal(0, 0.5, n)
    pred2 = y_true + rng.normal(0, 0.5, n)

    result = diebold_mariano_test(y_true, pred1, pred2, loss="absolute")
    assert isinstance(result.p_value, float)
    assert 0.0 <= result.p_value <= 1.0


def test_dm_test_rejects_unknown_loss():
    y_true = pd.Series([1.0, 2.0, 3.0, 4.0])
    pred = pd.Series([1.1, 2.1, 3.1, 4.1])
    with pytest.raises(ValueError):
        diebold_mariano_test(y_true, pred, pred, loss="not_a_real_loss")


def test_interpretation_reports_no_difference_when_not_significant():
    result = DMTestResult(statistic=0.5, p_value=0.6, mean_loss_differential=0.01, n_observations=100)
    text = result.interpretation(model1_name="A", model2_name="B")
    assert "No statistically significant difference" in text


def test_interpretation_names_the_better_model_when_significant():
    result = DMTestResult(statistic=-3.0, p_value=0.01, mean_loss_differential=-0.5, n_observations=100)
    text = result.interpretation(model1_name="A", model2_name="B")
    assert "A is statistically significantly more accurate" in text
