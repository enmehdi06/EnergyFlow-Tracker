"""
Feature ablation study: how much does MAE actually get WORSE when a
feature (or a group of related features) is removed and the model is
retrained from scratch without it?

Why this is different from, and complementary to, SHAP: SHAP explains
how much a feature influenced predictions ON THE MODEL AS TRAINED. It
does NOT directly answer "if this feature didn't exist at all, how much
would accuracy suffer?" -- a feature can have a large SHAP value while
being largely redundant with other features (the model would recover
most of that signal from correlated features if forced to). Ablation
answers the causal question directly by actually removing the feature
and retraining, at the cost of being much more expensive to run (one
full retrain per ablation, vs. one model + one SHAP pass for everything).

Two granularities are run:
1. Individual features specifically flagged by external reviewers
   (temperature_c, hdd, cdd, is_holiday, the 168h lag) -- these were
   named explicitly as worth checking one at a time.
2. Feature GROUPS (all lag features together, all weather features
   together, etc.) -- more informative than single features in most
   cases, since e.g. removing hdd alone barely matters if temperature_c
   is still present and highly correlated with it; removing the whole
   weather group tests whether weather information matters AT ALL.
"""

from dataclasses import dataclass

import pandas as pd

from evaluate import chronological_train_test_split, compute_metrics
from feature_config import PROCESSED_DIR, TARGET_COL, get_feature_columns, load_features
from train_xgboost import train_xgboost

# Individual features called out explicitly in the external review.
INDIVIDUAL_ABLATIONS = [
    "temperature_c",
    "hdd",
    "cdd",
    "is_holiday",
    "Global_active_power_lag_168h",
]

# Logical feature groups -- removing an entire group tests whether that
# CATEGORY of information matters, independent of redundancy between
# individual features within it.
FEATURE_GROUPS = {
    "all_lag_features": [
        "Global_active_power_lag_1h", "Global_active_power_lag_24h", "Global_active_power_lag_168h",
    ],
    "all_rolling_features": [
        "Global_active_power_rolling_mean_24h", "Global_active_power_rolling_std_24h",
    ],
    "all_weather_features": [
        "temperature_c", "humidity_pct", "wind_speed_kmh", "hdd", "cdd",
    ],
    "all_calendar_features": [
        "hour", "day_of_week", "month", "is_weekend", "hour_sin", "hour_cos",
        "month_sin", "month_cos", "is_holiday", "is_daylight",
    ],
}


@dataclass
class AblationResult:
    name: str
    removed_features: list[str]
    mae: float
    mae_delta: float          # ablated_mae - baseline_mae (positive = got worse)
    pct_change: float         # mae_delta / baseline_mae * 100
    n_features_remaining: int


def _train_and_eval(train_df, test_df, feature_cols: list[str]) -> float:
    model = train_xgboost(train_df, feature_cols)
    preds = model.predict(test_df[feature_cols])
    return compute_metrics(test_df[TARGET_COL], preds).mae


def run_ablation(save: bool = True) -> pd.DataFrame:
    df = load_features()
    train_df, test_df = chronological_train_test_split(df, test_size=0.2)
    all_feature_cols = get_feature_columns(df)

    print(f"Baseline: training with all {len(all_feature_cols)} features...")
    baseline_mae = _train_and_eval(train_df, test_df, all_feature_cols)
    print(f"Baseline MAE: {baseline_mae:.4f} kW\n")

    results = []

    print("=== Individual feature ablations ===")
    for feature in INDIVIDUAL_ABLATIONS:
        if feature not in all_feature_cols:
            print(f"  Skipping '{feature}' (not in current feature set).")
            continue
        reduced_cols = [c for c in all_feature_cols if c != feature]
        mae = _train_and_eval(train_df, test_df, reduced_cols)
        delta = mae - baseline_mae
        pct = delta / baseline_mae * 100
        print(f"  Remove '{feature}': MAE={mae:.4f}  (delta={delta:+.4f}, {pct:+.2f}%)")
        results.append(AblationResult(
            name=f"Remove {feature}", removed_features=[feature], mae=mae,
            mae_delta=delta, pct_change=pct, n_features_remaining=len(reduced_cols),
        ))

    print("\n=== Feature GROUP ablations ===")
    for group_name, group_features in FEATURE_GROUPS.items():
        group_features_present = [f for f in group_features if f in all_feature_cols]
        if not group_features_present:
            print(f"  Skipping '{group_name}' (none of its features are in the current feature set).")
            continue
        reduced_cols = [c for c in all_feature_cols if c not in group_features_present]
        mae = _train_and_eval(train_df, test_df, reduced_cols)
        delta = mae - baseline_mae
        pct = delta / baseline_mae * 100
        print(f"  Remove {group_name} ({len(group_features_present)} features): "
              f"MAE={mae:.4f}  (delta={delta:+.4f}, {pct:+.2f}%)")
        results.append(AblationResult(
            name=f"Remove {group_name}", removed_features=group_features_present, mae=mae,
            mae_delta=delta, pct_change=pct, n_features_remaining=len(reduced_cols),
        ))

    results_df = pd.DataFrame([
        {
            "name": r.name, "removed_features": ", ".join(r.removed_features), "mae": r.mae,
            "mae_delta": r.mae_delta, "pct_change": r.pct_change, "n_features_remaining": r.n_features_remaining,
        }
        for r in results
    ])
    results_df = pd.concat([
        pd.DataFrame([{"name": "Baseline (all features)", "removed_features": "", "mae": baseline_mae,
                        "mae_delta": 0.0, "pct_change": 0.0, "n_features_remaining": len(all_feature_cols)}]),
        results_df,
    ], ignore_index=True).sort_values("pct_change", ascending=False).reset_index(drop=True)

    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        out_path = PROCESSED_DIR / "ablation_results.csv"
        results_df.to_csv(out_path, index=False)
        print(f"\nSaved ablation results to {out_path}")

    return results_df


if __name__ == "__main__":
    run_ablation()
