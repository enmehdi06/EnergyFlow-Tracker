"""
Train a CatBoost regressor as a benchmark against XGBoost.

Why include CatBoost: it's designed to handle categorical-like features
(hour, day_of_week, month, is_holiday) natively and often needs less
hyperparameter tuning out of the box than XGBoost/LightGBM. Comparing it
here checks whether its different internal handling of those integer
calendar features produces a meaningfully different result.
"""

import joblib
from catboost import CatBoostRegressor

from evaluate import chronological_train_test_split, compute_metrics
from feature_config import MODELS_DIR, TARGET_COL, get_feature_columns, load_features


def train_catboost(train_df, feature_cols, target_col: str = TARGET_COL) -> CatBoostRegressor:
    model = CatBoostRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        random_state=42,
        verbose=False,
    )
    model.fit(train_df[feature_cols], train_df[target_col])
    return model


def run_training(save: bool = True):
    df = load_features()
    train_df, test_df = chronological_train_test_split(df, test_size=0.2)

    feature_cols = get_feature_columns(df)
    print(f"Training CatBoost on {len(feature_cols)} features")

    model = train_catboost(train_df, feature_cols)

    y_pred = model.predict(test_df[feature_cols])
    metrics = compute_metrics(test_df[TARGET_COL], y_pred)
    print(f"CatBoost (test set): {metrics}")

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODELS_DIR / "catboost_model.joblib"
        joblib.dump(model, model_path)
        print(f"Saved model to {model_path}")

    return model, metrics


if __name__ == "__main__":
    run_training()
