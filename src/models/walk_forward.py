"""
Walk-forward (rolling-origin) validation for time series.

Why this matters beyond the single chronological train/test split used
everywhere else in this project: a single split tells you how the model
does on ONE specific hold-out window (the last ~20% of the dataset). It
doesn't tell you whether that performance is stable across different time
periods (e.g. does the model do noticeably worse when the "test" window
happens to land on an unusual season?), or whether the reported MAE was
partly a lucky/unlucky draw of which period ended up as the test set.

Walk-forward validation addresses this by evaluating the model on several
sequential folds, each time training on all data BEFORE a cutoff and
validating on a chunk immediately after it (an "expanding window"), then
sliding the cutoff forward. Reporting the mean AND std across folds shows
both typical performance and how much it varies.

This module also serves as the objective-function foundation for
Optuna-based hyperparameter tuning (src/models/tune.py) — hyperparameters
are selected based on walk-forward performance on the TRAINING portion
only, never touching the final held-out test set, so tuning itself
respects the time-series structure instead of just the final evaluation.
"""

from typing import Callable, Iterator

import numpy as np
import pandas as pd

from evaluate import Metrics, compute_metrics


def walk_forward_splits(
    df: pd.DataFrame, n_splits: int = 5, min_train_fraction: float = 0.5
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Yield (train, validation) DataFrame pairs using an expanding window.

    The first `min_train_fraction` of the data is always in the initial
    training window (a fold with almost no training history isn't a
    meaningful validation of the model). The remainder is split into
    `n_splits` equal-sized sequential validation chunks; each fold's
    training set includes everything before that chunk (expanding, not
    sliding, window -- more data is always better for training here, so
    there's no reason to discard older data as the window moves forward).
    """
    if not df.index.is_monotonic_increasing:
        raise ValueError("DataFrame index must be sorted chronologically before splitting.")

    n = len(df)
    initial_train_size = int(n * min_train_fraction)
    remaining = n - initial_train_size
    fold_size = remaining // n_splits

    if fold_size <= 0:
        raise ValueError(
            f"Not enough data for {n_splits} folds after reserving "
            f"{min_train_fraction:.0%} for initial training ({n} rows total)."
        )

    for i in range(n_splits):
        train_end = initial_train_size + i * fold_size
        val_end = train_end + fold_size if i < n_splits - 1 else n  # last fold absorbs remainder
        yield df.iloc[:train_end], df.iloc[train_end:val_end]


def evaluate_walk_forward(
    train_fn: Callable[[pd.DataFrame, list[str]], object],
    predict_fn: Callable[[object, pd.DataFrame, list[str]], np.ndarray],
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    n_splits: int = 5,
    min_train_fraction: float = 0.5,
) -> list[Metrics]:
    """Run walk-forward validation, retraining a fresh model on each fold's
    training window and evaluating on that fold's validation window.

    train_fn(train_df, feature_cols) -> fitted model
    predict_fn(model, val_df, feature_cols) -> predictions array

    Returns one Metrics object per fold (not pre-aggregated), so callers
    can compute both the mean (typical performance) and std (stability
    across time periods) -- collapsing to a single number here would hide
    exactly the instability this method exists to surface.
    """
    fold_metrics = []
    for train_df, val_df in walk_forward_splits(df, n_splits=n_splits, min_train_fraction=min_train_fraction):
        model = train_fn(train_df, feature_cols)
        preds = predict_fn(model, val_df, feature_cols)
        fold_metrics.append(compute_metrics(val_df[target_col], preds))
    return fold_metrics


def summarize_fold_metrics(fold_metrics: list[Metrics]) -> dict:
    """Mean and std of MAE/RMSE/MAPE across folds."""
    maes = [m.mae for m in fold_metrics]
    rmses = [m.rmse for m in fold_metrics]
    mapes = [m.mape for m in fold_metrics]
    return {
        "mae_mean": float(np.mean(maes)), "mae_std": float(np.std(maes)),
        "rmse_mean": float(np.mean(rmses)), "rmse_std": float(np.std(rmses)),
        "mape_mean": float(np.mean(mapes)), "mape_std": float(np.std(mapes)),
        "n_folds": len(fold_metrics),
    }
