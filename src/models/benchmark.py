"""
Run all forecasting models on the same feature set and test split, and
print/save a single consolidated comparison table.

This exists so the model comparison in docs/model-comparison.md is never
manually assembled from separately-run scripts (a common source of
copy-paste errors, e.g. accidentally comparing models evaluated on
different feature versions). Running this script is the single source
of truth for "what does the comparison currently look like."

Note: the dashboard (src/dashboard/data_loader.py) does NOT depend on this
script's output -- it recomputes live benchmark numbers by loading each
saved model directly, so results in the dashboard can never go stale
relative to whatever models are actually on disk. This script's CSV output
is for docs/README reference and offline inspection only.
"""

import pandas as pd

from baseline import evaluate_baseline
from feature_config import PROCESSED_DIR, load_features

MODEL_RUNNERS = {
    "Random Forest": "train_random_forest",
    "LightGBM": "train_lightgbm",
    "CatBoost": "train_catboost",
    "XGBoost": "train_xgboost",
}


def run_benchmark(save_models: bool = True, save_results: bool = True) -> pd.DataFrame:
    import importlib

    df = load_features()
    rows = []

    baseline_metrics = evaluate_baseline(df)
    rows.append({"model": "Seasonal Naive (baseline)", "mae": baseline_metrics.mae,
                 "rmse": baseline_metrics.rmse, "mape": baseline_metrics.mape})

    for display_name, module_name in MODEL_RUNNERS.items():
        module = importlib.import_module(module_name)
        print(f"\n--- Training {display_name} ---")
        _, metrics = module.run_training(save=save_models)
        rows.append({"model": display_name, "mae": metrics.mae,
                     "rmse": metrics.rmse, "mape": metrics.mape})

    results_df = pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
    results_df.insert(0, "rank", range(1, len(results_df) + 1))

    print("\n=== Benchmark Results (sorted by MAE) ===")
    print(results_df.to_string(index=False))

    if save_results:
        out_path = PROCESSED_DIR / "benchmark_results.csv"
        results_df.to_csv(out_path, index=False)
        print(f"\nSaved benchmark results to {out_path}")

    return results_df


if __name__ == "__main__":
    run_benchmark()
