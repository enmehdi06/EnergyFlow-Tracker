"""
Train an XGBoost regressor to forecast household power consumption.

Feature columns used: everything in features.parquet except the target
itself and the raw weather-adjacent columns that were only intermediate
(none currently -- all engineered columns are valid features).
"""

from pathlib import Path

import joblib
import pandas as pd
from xgboost import XGBRegressor

from evaluate import chronological_train_test_split, compute_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

TARGET_COL = "Global_active_power"

# Columns that must NOT be used as features: the target itself, and any
# other raw sub-metering columns that are effectively other views of the
# same target reading (including them would leak near-perfect information
# about Global_active_power, since it's roughly their sum).
LEAKY_COLS = [
    TARGET_COL,
    "Global_reactive_power",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in LEAKY_COLS]


def train_xgboost(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = TARGET_COL,
) -> XGBRegressor:
    model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train_df[feature_cols], train_df[target_col])
    return model


def run_training(save: bool = True):
    features_path = PROCESSED_DIR / "features.parquet"
    if not features_path.exists():
        raise FileNotFoundError(
            f"{features_path} not found. Run src/features/build_features.py first."
        )

    df = pd.read_parquet(features_path)
    train_df, test_df = chronological_train_test_split(df, test_size=0.2)

    feature_cols = get_feature_columns(df)
    print(f"Training on {len(feature_cols)} features: {feature_cols}")

    model = train_xgboost(train_df, feature_cols)

    y_pred = model.predict(test_df[feature_cols])
    metrics = compute_metrics(test_df[TARGET_COL], y_pred)
    print(f"XGBoost (test set): {metrics}")

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODELS_DIR / "xgboost_model.joblib"
        joblib.dump(model, model_path)
        print(f"Saved model to {model_path}")

    return model, metrics


if __name__ == "__main__":
    run_training()
