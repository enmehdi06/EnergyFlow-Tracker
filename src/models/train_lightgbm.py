"""
Train a LightGBM regressor as a benchmark against XGBoost.

Why include LightGBM: it's the other dominant gradient-boosting
implementation used in industry (often faster to train, sometimes more
accurate on tabular data with many categorical-like integer features
such as hour/day_of_week here). Comparing it directly against XGBoost
tells us whether XGBoost's edge (if any) is specific to this
implementation or would hold with any competent boosting library.
"""

import joblib
from lightgbm import LGBMRegressor

from evaluate import chronological_train_test_split, compute_metrics
from feature_config import MODELS_DIR, TARGET_COL, get_feature_columns, load_features


def train_lightgbm(train_df, feature_cols, target_col: str = TARGET_COL) -> LGBMRegressor:
    model = LGBMRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(train_df[feature_cols], train_df[target_col])
    return model


def run_training(save: bool = True):
    df = load_features()
    train_df, test_df = chronological_train_test_split(df, test_size=0.2)

    feature_cols = get_feature_columns(df)
    print(f"Training LightGBM on {len(feature_cols)} features")

    model = train_lightgbm(train_df, feature_cols)

    y_pred = model.predict(test_df[feature_cols])
    metrics = compute_metrics(test_df[TARGET_COL], y_pred)
    print(f"LightGBM (test set): {metrics}")

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODELS_DIR / "lightgbm_model.joblib"
        joblib.dump(model, model_path)
        print(f"Saved model to {model_path}")

    return model, metrics


if __name__ == "__main__":
    run_training()
