"""
Error analysis: WHERE does the model fail, not just how much error on
average? Requested explicitly by external reviewers as the single most
important gap in the project (more valuable, in their view, than SHAP
alone, since SHAP explains feature influence but not WHEN predictions
are trustworthy vs. not).

Approach: slice the test set's residuals by meaningful real-world
segments (season, time-of-day, weekend/weekday, holiday/non-holiday,
consumption level) and report MAE/RMSE per segment, compared against
the overall test MAE. A segment doing notably worse than the overall
average is a genuine, actionable finding -- e.g. "the model is 40% worse
at predicting winter evenings" tells a household or downstream system
exactly when to trust the forecast less.
"""

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from evaluate import chronological_train_test_split, compute_metrics
from feature_config import MODELS_DIR, PROCESSED_DIR, TARGET_COL, get_feature_columns, load_features

SEASON_MAP = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn",
}


def _time_of_day(hour: int) -> str:
    if 5 <= hour < 12:
        return "Morning (5-11)"
    if 12 <= hour < 17:
        return "Afternoon (12-16)"
    if 17 <= hour < 22:
        return "Evening (17-21)"
    return "Night (22-4)"


@dataclass
class SegmentResult:
    dimension: str
    segment: str
    mae: float
    rmse: float
    n: int
    pct_diff_vs_overall_mae: float


def build_error_table(test_df: pd.DataFrame, predictions: np.ndarray) -> pd.DataFrame:
    """One row per test point: actual, predicted, residual, and every
    segmentation dimension needed for slicing (season, time-of-day, etc.).
    Kept as a reusable intermediate table (not just the final aggregated
    summary) so callers can slice further ad hoc if needed.
    """
    df = pd.DataFrame(
        {
            "actual": test_df[TARGET_COL].values,
            "predicted": predictions,
            "abs_error": np.abs(test_df[TARGET_COL].values - predictions),
            "sq_error": (test_df[TARGET_COL].values - predictions) ** 2,
        },
        index=test_df.index,
    )
    df["season"] = df.index.month.map(SEASON_MAP)
    df["time_of_day"] = df.index.hour.map(_time_of_day)
    df["is_weekend"] = pd.Series(df.index.dayofweek >= 5, index=df.index).map({True: "Weekend", False: "Weekday"})
    if "is_holiday" in test_df.columns:
        df["is_holiday"] = test_df["is_holiday"].map({1: "Holiday", 0: "Non-holiday"})
    # Consumption level: terciles of ACTUAL consumption (not predicted --
    # we want to know "does the model struggle more when true usage is
    # high," which predicted-based terciles couldn't answer correctly for
    # points the model itself got badly wrong).
    try:
        df["consumption_level"] = pd.qcut(
            df["actual"], q=3, labels=["Low consumption", "Medium consumption", "High consumption"],
            duplicates="drop",
        )
    except ValueError:
        # Not enough distinct values to form 3 meaningful terciles (e.g. a
        # very small or near-constant test set) -- fall back to a single
        # bucket rather than crashing; there's genuinely no consumption-level
        # split to report in that case.
        df["consumption_level"] = "All consumption levels"
    return df


def summarize_by_dimension(error_df: pd.DataFrame, dimension: str, overall_mae: float) -> list[SegmentResult]:
    results = []
    for segment, group in error_df.groupby(dimension, observed=True):
        mae = group["abs_error"].mean()
        rmse = np.sqrt(group["sq_error"].mean())
        pct_diff = (mae - overall_mae) / overall_mae * 100
        results.append(
            SegmentResult(
                dimension=dimension, segment=str(segment), mae=mae, rmse=rmse,
                n=len(group), pct_diff_vs_overall_mae=pct_diff,
            )
        )
    return sorted(results, key=lambda r: r.mae, reverse=True)


def save_error_plots(error_df: pd.DataFrame, overall_mae: float) -> None:
    """Save two bar charts (MAE by season, MAE by hour-of-day) as static
    images -- directly addressing the reviewer feedback that no chart
    existed for "when does the model fail," only numbers.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        docs_assets = MODELS_DIR.parent / "docs" / "assets"
        docs_assets.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        season_order = ["Winter", "Spring", "Summer", "Autumn"]
        season_mae = error_df.groupby("season", observed=True)["abs_error"].mean().reindex(season_order)
        axes[0].bar(season_mae.index, season_mae.values, color="#4C72B0")
        axes[0].axhline(overall_mae, color="red", linestyle="--", label=f"Overall MAE ({overall_mae:.3f})")
        axes[0].set_title("MAE by Season")
        axes[0].set_ylabel("MAE (kW)")
        axes[0].legend()

        hourly_mae = error_df.groupby(error_df.index.hour)["abs_error"].mean()
        axes[1].bar(hourly_mae.index, hourly_mae.values, color="#55A868")
        axes[1].axhline(overall_mae, color="red", linestyle="--", label=f"Overall MAE ({overall_mae:.3f})")
        axes[1].set_title("MAE by Hour of Day")
        axes[1].set_xlabel("Hour")
        axes[1].set_ylabel("MAE (kW)")
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(docs_assets / "error_by_season_and_hour.png", dpi=150)
        plt.close()
        print(f"Saved error analysis plot to {docs_assets / 'error_by_season_and_hour.png'}")
    except Exception as e:  # pragma: no cover -- plotting is best-effort
        print(f"Could not save error analysis plot ({e}); numeric tables above still hold.")


def run_error_analysis(save: bool = True) -> pd.DataFrame:
    df = load_features()
    model_path = MODELS_DIR / "xgboost_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found. Run src/models/train_xgboost.py first.")

    model = joblib.load(model_path)
    feature_cols = get_feature_columns(df)
    _, test_df = chronological_train_test_split(df, test_size=0.2)
    predictions = model.predict(test_df[feature_cols])

    overall = compute_metrics(test_df[TARGET_COL], predictions)
    print(f"Overall test MAE: {overall.mae:.4f} kW\n")

    error_df = build_error_table(test_df, predictions)

    all_results = []
    dimensions = ["season", "time_of_day", "is_weekend", "consumption_level"]
    if "is_holiday" in error_df.columns:
        dimensions.append("is_holiday")

    for dim in dimensions:
        print(f"--- By {dim} ---")
        results = summarize_by_dimension(error_df, dim, overall.mae)
        for r in results:
            sign = "+" if r.pct_diff_vs_overall_mae >= 0 else ""
            print(f"  {r.segment:22s}  MAE={r.mae:.4f}  ({sign}{r.pct_diff_vs_overall_mae:.1f}% vs overall)  n={r.n}")
        all_results.extend(results)
        print()

    summary_df = pd.DataFrame([r.__dict__ for r in all_results])

    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        out_path = PROCESSED_DIR / "error_analysis.csv"
        summary_df.to_csv(out_path, index=False)
        print(f"Saved error analysis to {out_path}")

        error_df.to_parquet(PROCESSED_DIR / "error_analysis_detail.parquet")
        save_error_plots(error_df, overall.mae)

    return summary_df


def worst_segments(summary_df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """The segments where the model is most degraded relative to its own
    overall average -- the direct answer to "when does the model fail?"
    """
    return summary_df.sort_values("pct_diff_vs_overall_mae", ascending=False).head(top_n)


if __name__ == "__main__":
    summary = run_error_analysis()
    print("=== Worst-performing segments (relative to overall MAE) ===")
    print(worst_segments(summary).to_string(index=False))
