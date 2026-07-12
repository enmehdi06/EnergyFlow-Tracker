"""
Seasonal naive baseline: predicts that consumption at time t equals
consumption at time t - 168h (same hour, same day of week, one week ago).

Why this is the right baseline (not a plain naive t-1h model):
household energy consumption has a strong WEEKLY pattern (weekday routines
vs weekend routines), so "same hour last week" is a much stronger naive
predictor than "same hour last hour" or "same hour yesterday". Any model
we build (ARIMA, Prophet, XGBoost) must beat THIS baseline to justify its
added complexity -- if it can't, the extra complexity isn't earning its
keep.
"""

from pathlib import Path

import pandas as pd

from evaluate import Metrics, chronological_train_test_split, compute_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TARGET_COL = "Global_active_power"
SEASONAL_LAG_COL = f"{TARGET_COL}_lag_168h"


def predict_seasonal_naive(df: pd.DataFrame) -> pd.Series:
    """The lag_168h feature IS the seasonal naive prediction -- it was
    already computed in build_features.py, so we simply reuse it rather
    than recomputing the same shift here.
    """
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
