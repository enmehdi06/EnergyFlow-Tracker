"""
Train an XGBoost regressor to forecast household power consumption.

Hyperparameters below are the result of Optuna tuning (src/models/tune.py,
50 trials, walk-forward objective) on the real project data — not
hand-picked defaults. See docs/model-comparison.md -> "Hyperparameter
Optimization" for the full tuning results and methodology (why the
objective was walk-forward validation on the training portion only,
never the held-out test set).
"""

import joblib
from xgboost import XGBRegressor

from evaluate import chronological_train_test_split, compute_metrics
from feature_config import MODELS_DIR, TARGET_COL, get_feature_columns, load_features

# Tuned via Optuna (50 trials, 3-fold walk-forward objective on training
# data only). Final held-out test MAE with these params: 0.3310 kW,
# vs 0.3330 kW with the original hand-picked defaults (~0.6% improvement).
TUNED_PARAMS = {
    "n_estimators": 449,
    "max_depth": 6,
    "learning_rate": 0.015410150189628671,
    "subsample": 0.7240439037817699,
    "colsample_bytree": 0.7332963035862543,
    "min_child_weight": 10,
    "reg_alpha": 0.0002543262448784409,
    "reg_lambda": 0.4090221919092013,
}


def train_xgboost(train_df, feature_cols, target_col: str = TARGET_COL) -> XGBRegressor:
    model = XGBRegressor(
        **TUNED_PARAMS,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train_df[feature_cols], train_df[target_col])
    return model


def run_training(save: bool = True):
    df = load_features()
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
