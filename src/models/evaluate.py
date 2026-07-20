"""
Shared evaluation utilities for all forecasting models.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


def chronological_train_test_split(
    df: pd.DataFrame, test_size: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a time-indexed DataFrame into train/test sets IN TIME ORDER."""
    if not df.index.is_monotonic_increasing:
        raise ValueError("DataFrame index must be sorted chronologically before splitting.")

    split_idx = int(len(df) * (1 - test_size))
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]
    return train, test


@dataclass
class Metrics:
    mae: float
    rmse: float
    mape: float

    def __str__(self) -> str:
        return f"MAE={self.mae:.4f}  RMSE={self.rmse:.4f}  MAPE={self.mape:.2f}%"


def compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> Metrics:
    """Compute MAE, RMSE, and MAPE."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    errors = y_true - y_pred
    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors**2))

    epsilon = 1e-3
    mape = np.mean(np.abs(errors) / np.maximum(np.abs(y_true), epsilon)) * 100

    return Metrics(mae=mae, rmse=rmse, mape=mape)


@dataclass
class IntervalMetrics:
    coverage: float
    mean_width: float
    nominal_coverage: float

    def __str__(self) -> str:
        return (
            f"Coverage={self.coverage:.1%} (target {self.nominal_coverage:.1%})  "
            f"Mean interval width={self.mean_width:.4f}"
        )


def compute_interval_metrics(
    y_true: pd.Series,
    lower: pd.Series,
    upper: pd.Series,
    nominal_coverage: float,
) -> IntervalMetrics:
    """Evaluate a prediction interval on two axes that trade off against
    each other -- reporting only one would be misleading:

    - coverage: fraction of true values that actually fall within
      [lower, upper]. This should be close to `nominal_coverage` (e.g. a
      90% interval should contain the true value ~90% of the time on
      held-out data). Coverage far below target means the interval is
      overconfident (too narrow); far above means it's wasteful (too wide,
      not useful for decision-making).
    - mean_width: average (upper - lower). A trivially wide interval could
      hit 100% coverage while being useless -- width measures whether the
      interval is actually informative, not just "safe."
    """
    y_true = np.asarray(y_true)
    lower = np.asarray(lower)
    upper = np.asarray(upper)

    within_bounds = (y_true >= lower) & (y_true <= upper)
    coverage = float(np.mean(within_bounds))
    mean_width = float(np.mean(upper - lower))

    return IntervalMetrics(coverage=coverage, mean_width=mean_width, nominal_coverage=nominal_coverage)
