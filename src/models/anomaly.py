"""
Residual-based anomaly detection.
"""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from evaluate import chronological_train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

TARGET_COL = "Global_active_power"
DEFAULT_N_STD = 3.0


def compute_residuals(y_true: pd.Series, y_pred: np.ndarray) -> pd.Series:
    return pd.Series(np.asarray(y_true) - np.asarray(y_pred), index=y_true.index)


@dataclass
class ResidualThreshold:
    mean: float
    std: float
    n_std: float

    @property
    def upper_bound(self) -> float:
        return self.mean + self.n_std * self.std

    @property
    def lower_bound(self) -> float:
        return self.mean - self.n_std * self.std


def fit_threshold(train_residuals: pd.Series, n_std: float = DEFAULT_N_STD) -> ResidualThreshold:
    return ResidualThreshold(
        mean=float(train_residuals.mean()),
        std=float(train_residuals.std()),
        n_std=n_std,
    )


def detect_anomalies(residuals: pd.Series, threshold: ResidualThreshold) -> pd.Series:
    return (residuals > threshold.upper_bound) | (residuals < threshold.lower_bound)


def run_anomaly_detection(save: bool = True) -> pd.DataFrame:
    features_path = PROCESSED_DIR / "features.parquet"
    model_path = MODELS_DIR / "xgboost_model.joblib"

    if not features_path.exists():
        raise FileNotFoundError(f"{features_path} not found. Run src/features/build_features.py first.")
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found. Run src/models/train_xgboost.py first.")

    df = pd.read_parquet(features_path)
    model = joblib.load(model_path)

    from feature_config import get_feature_columns

    feature_cols = get_feature_columns(df)
    train_df, test_df = chronological_train_test_split(df, test_size=0.2)

    train_pred = model.predict(train_df[feature_cols])
    test_pred = model.predict(test_df[feature_cols])

    train_residuals = compute_residuals(train_df[TARGET_COL], train_pred)
    test_residuals = compute_residuals(test_df[TARGET_COL], test_pred)

    threshold = fit_threshold(train_residuals)
    print(
        f"Threshold fit on training residuals: mean={threshold.mean:.4f}, "
        f"std={threshold.std:.4f}, bounds=[{threshold.lower_bound:.4f}, {threshold.upper_bound:.4f}]"
    )

    is_anomaly = detect_anomalies(test_residuals, threshold)

    result = pd.DataFrame(
        {
            "actual": test_df[TARGET_COL],
            "predicted": test_pred,
            "residual": test_residuals,
            "is_anomaly": is_anomaly,
        }
    )

    n_anomalies = int(is_anomaly.sum())
    print(f"Detected {n_anomalies} anomalies out of {len(result)} test points ({n_anomalies / len(result) * 100:.2f}%)")

    if save:
        out_path = PROCESSED_DIR / "anomalies.parquet"
        result.to_parquet(out_path)
        print(f"Saved anomaly results to {out_path}")

    return result


if __name__ == "__main__":
    run_anomaly_detection()
