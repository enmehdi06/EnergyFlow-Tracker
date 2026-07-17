"""
Seasonal naive baseline: predicts that consumption at time t equals
consumption at time t - 168h (same hour, same day of week, one week ago).
"""

from pathlib import Path

import pandas as pd

from evaluate import Metrics, chronological_train_test_split, compute_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TARGET_COL = "Global_active_power"
SEASONAL_LAG_COL = f"{TARGET_COL}_lag_168h"


def predict_seasonal_naive(df: pd.DataFrame) -> pd.Series:
    if SEASONAL_LAG_COL not in df.columns:
        raise KeyError(
            f"{SEASONAL_LAG_COL} not found. Run src/features/build_features.py first."
        )
    return df[SEASONAL_LAG_COL]


def evaluate_baseline(df: pd.DataFrame, test_size: float = 0.2) -> Metrics:
    _, test = chronological_train_test_split(df, test_size=test_size)
    y_true = test[TARGET_COL]
    y_pred = predict_seasonal_naive(test)
    return compute_metrics(y_true, y_pred)


if __name__ == "__main__":
    features_path = PROCESSED_DIR / "features.parquet"
    if not features_path.exists():
        raise FileNotFoundError(
            f"{features_path} not found. Run src/features/build_features.py first."
        )

    data = pd.read_parquet(features_path)
    metrics = evaluate_baseline(data)
    print(f"Seasonal naive baseline (test set): {metrics}")
