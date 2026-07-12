"""
Shared evaluation utilities for all forecasting models.

Centralizing this logic matters because train/test splitting and metrics
must be IDENTICAL across the baseline, XGBoost, and any future model --
otherwise a model comparison is meaningless (each model would be scored
on a different slice of data or with a different formula).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


def chronological_train_test_split(
    df: pd.DataFrame, test_size: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a time-indexed DataFrame into train/test sets IN TIME ORDER.

    A random split (e.g. sklearn's train_test_split with shuffle=True) is
    wrong for time series: it would let the model "see the future" during
    training (rows from later timestamps ending up in the training set
    while earlier rows end up in test), which silently inflates accuracy
    in a way that would not hold up in real deployment.
    """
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
    """Compute MAE, RMSE, and MAPE.

    MAE is reported as the primary metric since it's directly interpretable
    in kW (average error size), which matters when explaining results to
    a non-technical audience. RMSE is included since it penalizes large
    errors (e.g. missed consumption spikes) more heavily than MAE. MAPE is
    included for scale-independent comparison, with a small epsilon guard
    against division by near-zero consumption values overnight.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    errors = y_true - y_pred
    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors**2))

    epsilon = 1e-3
    mape = np.mean(np.abs(errors) / np.maximum(np.abs(y_true), epsilon)) * 100

    return Metrics(mae=mae, rmse=rmse, mape=mape)
