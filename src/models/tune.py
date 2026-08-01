"""
Hyperparameter optimization via Optuna, for any of the 4 benchmarked
model types (XGBoost, LightGBM, CatBoost, Random Forest).

Design decisions, and why they matter:

1. Tuning objective = walk-forward validation on the TRAINING portion
   only (src/models/walk_forward.py). The final held-out test set is
   NEVER touched during tuning -- only after the best hyperparameters
   are selected is the final model retrained on the full training set
   and evaluated ONCE on the untouched test set. Tuning against the test
   set (even indirectly, by repeatedly checking test performance while
   adjusting parameters) would leak test-set information into model
   selection and invalidate the final reported number as an honest
   estimate of real-world performance.

2. Walk-forward (not a single train/val split) is used as the tuning
   objective itself, not just for final evaluation -- so hyperparameter
   selection also respects the time-series structure of the data, rather
   than potentially overfitting hyperparameters to one lucky/unlucky
   validation window.

3. Pruning: each trial reports its running mean MAE after every
   walk-forward fold, and Optuna's MedianPruner can stop a clearly
   unpromising trial before all folds finish -- this is real pruning
   (compute saved on trials, not just a settings flag), not just an
   unused pruner object sitting in the study configuration.

Workflow note: this script SEARCHES FOR good hyperparameters and reports
them (plus a `*_tuned_model.joblib` for inspection) -- it does not
automatically change what the production `train_*.py` scripts use. When
a tuning run's results are judged worth adopting, the winning params are
copied into that model's `TUNED_PARAMS` constant in its `train_*.py` file
(see e.g. train_xgboost.py) as a deliberate, reviewed step, not an
automatic side effect of running this script.
"""

import json
from pathlib import Path

import numpy as np
import optuna
from sklearn.ensemble import RandomForestRegressor

from evaluate import chronological_train_test_split, compute_metrics
from feature_config import MODELS_DIR, PROCESSED_DIR, TARGET_COL, get_feature_columns, load_features
from walk_forward import walk_forward_splits

optuna.logging.set_verbosity(optuna.logging.WARNING)  # keep console output readable

TUNING_DIR = PROCESSED_DIR / "tuning"


def _build_xgboost(params):
    from xgboost import XGBRegressor
    return XGBRegressor(**params, random_state=42, n_jobs=-1)


def _build_lightgbm(params):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(**params, random_state=42, n_jobs=-1, verbose=-1)


def _build_catboost(params):
    from catboost import CatBoostRegressor
    return CatBoostRegressor(**params, random_state=42, verbose=False)


def _build_random_forest(params):
    return RandomForestRegressor(**params, random_state=42, n_jobs=-1)


MODEL_BUILDERS = {
    "xgboost": _build_xgboost,
    "lightgbm": _build_lightgbm,
    "catboost": _build_catboost,
    "random_forest": _build_random_forest,
}


def _xgboost_search_space(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }


def _lightgbm_search_space(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }


def _catboost_search_space(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-2, 30.0, log=True),
    }


def _random_forest_search_space(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "max_depth": trial.suggest_int("max_depth", 4, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        "max_features": trial.suggest_float("max_features", 0.3, 1.0),
    }


SEARCH_SPACES = {
    "xgboost": _xgboost_search_space,
    "lightgbm": _lightgbm_search_space,
    "catboost": _catboost_search_space,
    "random_forest": _random_forest_search_space,
}


def make_objective(model_name: str, train_df, feature_cols: list[str], n_splits: int = 3):
    """Build an Optuna objective that trains and walk-forward-validates a
    fresh model per trial, using ONLY the training portion of the data
    (never the held-out test set).
    """
    build_model = MODEL_BUILDERS[model_name]
    search_space = SEARCH_SPACES[model_name]

    def objective(trial):
        params = search_space(trial)
        fold_maes = []

        for fold_idx, (fold_train, fold_val) in enumerate(
            walk_forward_splits(train_df, n_splits=n_splits, min_train_fraction=0.5)
        ):
            model = build_model(params)
            model.fit(fold_train[feature_cols], fold_train[TARGET_COL])
            preds = model.predict(fold_val[feature_cols])
            fold_mae = compute_metrics(fold_val[TARGET_COL], preds).mae
            fold_maes.append(fold_mae)

            # Report the running mean so far -> lets the pruner cut off
            # clearly bad trials before every fold has even run.
            trial.report(float(np.mean(fold_maes)), fold_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(fold_maes))

    return objective


def run_tuning(model_name: str, n_trials: int = 30, n_splits: int = 3, save: bool = True):
    if model_name not in MODEL_BUILDERS:
        raise ValueError(f"Unknown model_name '{model_name}'. Choose from {list(MODEL_BUILDERS)}.")

    df = load_features()
    train_df, test_df = chronological_train_test_split(df, test_size=0.2)
    feature_cols = get_feature_columns(df)

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=1),
    )
    print(f"Tuning {model_name} with {n_trials} trials, {n_splits}-fold walk-forward objective...")
    study.optimize(make_objective(model_name, train_df, feature_cols, n_splits=n_splits), n_trials=n_trials)

    n_pruned = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED)
    print(f"Completed: {len(study.trials)} trials, {n_pruned} pruned early.")
    print(f"Best walk-forward MAE (training portion only): {study.best_value:.4f}")
    print(f"Best params: {study.best_params}")

    try:
        importances = optuna.importance.get_param_importances(study)
        print("\nHyperparameter importance (contribution to objective variance):")
        for name, imp in importances.items():
            print(f"  {name}: {imp:.3f}")
    except Exception as e:  # pragma: no cover -- importance calc is best-effort
        importances = {}
        print(f"Could not compute hyperparameter importance: {e}")

    # Final, unbiased evaluation: retrain ONCE on the full training set
    # with the best params, then evaluate ONCE on the untouched test set.
    final_model = MODEL_BUILDERS[model_name](study.best_params)
    final_model.fit(train_df[feature_cols], train_df[TARGET_COL])
    test_preds = final_model.predict(test_df[feature_cols])
    test_metrics = compute_metrics(test_df[TARGET_COL], test_preds)
    print(f"\nFinal held-out test performance (never seen during tuning): {test_metrics}")

    if save:
        TUNING_DIR.mkdir(parents=True, exist_ok=True)
        result = {
            "model_name": model_name,
            "n_trials": n_trials,
            "n_splits": n_splits,
            "n_pruned": n_pruned,
            "best_params": study.best_params,
            "best_walk_forward_mae": study.best_value,
            "hyperparameter_importance": importances,
            "final_test_mae": test_metrics.mae,
            "final_test_rmse": test_metrics.rmse,
            "final_test_mape": test_metrics.mape,
        }
        result_path = TUNING_DIR / f"{model_name}_tuning_result.json"
        with open(result_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Saved tuning result to {result_path}")

        import joblib
        model_path = MODELS_DIR / f"{model_name}_tuned_model.joblib"
        joblib.dump(final_model, model_path)
        print(f"Saved tuned model to {model_path}")

    return final_model, test_metrics, study


if __name__ == "__main__":
    import sys

    model_name = sys.argv[1] if len(sys.argv) > 1 else "xgboost"
    n_trials = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    run_tuning(model_name, n_trials=n_trials)
