"""Unit tests for src/models/walk_forward.py"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))

from walk_forward import (  # noqa: E402
    evaluate_walk_forward,
    summarize_fold_metrics,
    walk_forward_splits,
)


def test_walk_forward_splits_are_chronological_and_expanding():
    idx = pd.date_range("2020-01-01", periods=100, freq="1D")
    df = pd.DataFrame({"value": range(100)}, index=idx)

    splits = list(walk_forward_splits(df, n_splits=4, min_train_fraction=0.5))
    assert len(splits) == 4

    prev_train_len = 0
    for train_df, val_df in splits:
        # expanding window: each fold's train set is >= the previous one's
        assert len(train_df) >= prev_train_len
        prev_train_len = len(train_df)
        # no overlap and correct order: train ends before validation begins
        assert train_df.index[-1] < val_df.index[0]

    # last fold's validation absorbs any remainder up to the end of the data
    assert splits[-1][1].index[-1] == df.index[-1]


def test_walk_forward_splits_rejects_unsorted_index():
    idx = pd.date_range("2020-01-01", periods=10, freq="1D")[::-1]
    df = pd.DataFrame({"value": range(10)}, index=idx)
    with pytest.raises(ValueError):
        list(walk_forward_splits(df, n_splits=2))


def test_walk_forward_splits_rejects_too_many_folds_for_data_size():
    idx = pd.date_range("2020-01-01", periods=10, freq="1D")
    df = pd.DataFrame({"value": range(10)}, index=idx)
    with pytest.raises(ValueError):
        list(walk_forward_splits(df, n_splits=20, min_train_fraction=0.9))


def test_evaluate_walk_forward_runs_train_predict_per_fold():
    idx = pd.date_range("2020-01-01", periods=60, freq="1D")
    df = pd.DataFrame({"target": np.arange(60, dtype=float), "feature": np.arange(60, dtype=float)}, index=idx)

    call_count = {"train": 0}

    def fake_train(train_df, feature_cols):
        call_count["train"] += 1
        # trivial "model": remember the mean of the target
        return train_df["target"].mean()

    def fake_predict(model, val_df, feature_cols):
        return np.full(len(val_df), model)

    fold_metrics = evaluate_walk_forward(
        fake_train, fake_predict, df, feature_cols=["feature"], target_col="target", n_splits=3
    )
    assert len(fold_metrics) == 3
    assert call_count["train"] == 3  # a fresh model trained per fold


def test_summarize_fold_metrics_computes_mean_and_std():
    from evaluate import Metrics

    fold_metrics = [
        Metrics(mae=1.0, rmse=1.5, mape=10.0),
        Metrics(mae=3.0, rmse=3.5, mape=20.0),
    ]
    summary = summarize_fold_metrics(fold_metrics)
    assert summary["mae_mean"] == pytest.approx(2.0)
    assert summary["mae_std"] == pytest.approx(1.0)
    assert summary["n_folds"] == 2
