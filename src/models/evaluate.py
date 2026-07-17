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
