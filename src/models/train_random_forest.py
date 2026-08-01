"""
Train a Random Forest regressor as a benchmark against XGBoost.

Why include Random Forest: it's a natural "sanity check" tree ensemble --
simpler than gradient boosting (no sequential error-correction), so if
XGBoost only marginally beats it, that's a signal the gain from boosting
specifically (vs. just "any tree ensemble") is modest for this data.

Hyperparameters below are the result of Optuna tuning (src/models/tune.py,
50 trials, walk-forward objective) on the real project data. See
docs/model-comparison.md -> "Hyperparameter Optimization".
"""

import joblib
from sklearn.ensemble import RandomForestRegressor

from evaluate import chronological_train_test_split, compute_metrics
from feature_config import MODELS_DIR, TARGET_COL, get_feature_columns, load_features

# Tuned via Optuna (50 trials, 3-fold walk-forward objective on training
# data only). Final held-out test MAE with these params: 0.3326 kW,
# vs 0.3354 kW with the original hand-picked defaults (~0.8% improvement --
# the largest gain from tuning among the 4 models, though Random Forest
# still remains statistically significantly behind the other 3 -- see
# "Statistical Significance Testing" below).
TUNED_PARAMS = {
    "n_estimators": 183,
    "max_depth": 13,
    "min_samples_leaf": 17,
    "max_features": 0.5816826276547954,
}


def train_random_forest(train_df, feature_cols, target_col: str = TARGET_COL) -> RandomForestRegressor:
    model = RandomForestRegressor(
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
    print(f"Training Random Forest on {len(feature_cols)} features")

    model = train_random_forest(train_df, feature_cols)

    y_pred = model.predict(test_df[feature_cols])
    metrics = compute_metrics(test_df[TARGET_COL], y_pred)
    print(f"Random Forest (test set): {metrics}")

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODELS_DIR / "random_forest_model.joblib"
        joblib.dump(model, model_path)
        print(f"Saved model to {model_path}")

    return model, metrics


if __name__ == "__main__":
    run_training()
