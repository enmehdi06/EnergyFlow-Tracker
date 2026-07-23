"""
Train an XGBoost quantile regression model to produce prediction
INTERVALS, not just point predictions.

Why this matters: every other model in this project outputs a single
number (e.g. "2.31 kW"), with no indication of how much to trust it. A
household or downstream system acting on that number has no way to
distinguish a confident prediction from a shaky one. This model instead
outputs a lower bound, median, and upper bound simultaneously, giving an
actual prediction INTERVAL (e.g. "somewhere between 1.8 and 2.9 kW, most
likely around 2.3").

Implementation: a single XGBRegressor trained with the
'reg:quantileerror' objective and multiple quantile_alpha targets
(0.05, 0.5, 0.95), which XGBoost >= 2.0 supports natively as one model
with a 3-column output -- no need to train three separate models.
"""

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from evaluate import chronological_train_test_split, compute_interval_metrics
from feature_config import MODELS_DIR, PROCESSED_DIR, TARGET_COL, get_feature_columns, load_features

# 90% prediction interval: 5th percentile (lower), 50th (median), 95th (upper).
QUANTILES = [0.05, 0.5, 0.95]
NOMINAL_COVERAGE = QUANTILES[-1] - QUANTILES[0]  # 0.90


def train_quantile_model(train_df, feature_cols, target_col: str = TARGET_COL) -> XGBRegressor:
    model = XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=QUANTILES,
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
    df = load_features()
    train_df, test_df = chronological_train_test_split(df, test_size=0.2)

    feature_cols = get_feature_columns(df)
    print(f"Training quantile model ({QUANTILES}) on {len(feature_cols)} features")

    model = train_quantile_model(train_df, feature_cols)

    preds = model.predict(test_df[feature_cols])
    # preds has shape (n_samples, 3): columns correspond to QUANTILES order
    lower, median, upper = preds[:, 0], preds[:, 1], preds[:, 2]

    # Enforce lower <= upper -- quantile models are trained independently
    # per quantile (even in the multi-output form), so crossing (lower
    # predicted higher than upper for a given row) can occasionally happen
    # and must be corrected before reporting an interval to a user.
    n_crossed = int(np.sum(lower > upper))
    if n_crossed > 0:
        print(f"Warning: {n_crossed} rows had quantile crossing (lower > upper) — sorting to fix.")
        lower, upper = np.minimum(lower, upper), np.maximum(lower, upper)

    interval_metrics = compute_interval_metrics(
        test_df[TARGET_COL], lower, upper, nominal_coverage=NOMINAL_COVERAGE
    )
    print(f"Prediction interval (test set): {interval_metrics}")

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODELS_DIR / "quantile_model.joblib"
        joblib.dump(model, model_path)
        print(f"Saved model to {model_path}")

        predictions_df = pd.DataFrame(
            {"actual": test_df[TARGET_COL], "lower": lower, "median": median, "upper": upper},
            index=test_df.index,
        )
        predictions_path = PROCESSED_DIR / "quantile_predictions.parquet"
        predictions_df.to_parquet(predictions_path)
        print(f"Saved interval predictions to {predictions_path}")

    return model, interval_metrics


if __name__ == "__main__":
    run_training()
