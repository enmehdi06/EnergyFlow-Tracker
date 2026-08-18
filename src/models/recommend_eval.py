"""
Quantitative evaluation of the recommendation engine's hypothetical
impact -- addressing the external review gap that the engine had
messages ("shift your laundry to 3am") but no numbers behind them
(what % of energy would this actually save? how much would peak usage
drop?).

Critical honesty note up front: this evaluation is a SIMULATION of
"what would happen if every recommendation were followed exactly,"
computed from the historical data the recommendations were generated
from. It is an upper-bound / best-case estimate, NOT a validated
real-world outcome -- there is no behavioral data on whether a real
household would actually shift the flagged load, and even if they did,
shifting it to the suggested off-peak hour doesn't necessarily mean
that hour's own consumption stays exactly at its historical "typical"
level (shifted load added to an off-peak hour is still added load).
Reporting it as a hard guarantee would be dishonest; reporting it as
"the theoretical ceiling if every suggestion were followed" is accurate
and still a meaningful number.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import chronological_train_test_split
from feature_config import PROCESSED_DIR, load_features
from recommend import compute_hourly_profile, identify_peak_offpeak_hours


def evaluate_recommendations(recommendations_df: pd.DataFrame, anomalies_df: pd.DataFrame, peak_hours: list[int]) -> dict:
    """anomalies_df must have an 'actual' column indexed by timestamp,
    covering the full test period (from src/models/anomaly.py output).
    """
    n_test_hours = len(anomalies_df)
    total_period_kwh = float(anomalies_df["actual"].sum())  # hourly data: kW * 1h = kWh

    if recommendations_df.empty:
        total_potential_savings_kwh = 0.0
    else:
        # Each recommendation's excess_kw is the flexible load above the
        # household's typical usage for that hour -- shifting exactly that
        # excess to an off-peak hour is the modeled "savings" at the peak hour.
        total_potential_savings_kwh = float(recommendations_df["excess_kw"].sum())

    pct_of_total_consumption = (total_potential_savings_kwh / total_period_kwh * 100) if total_period_kwh > 0 else 0.0

    peak_mask = anomalies_df.index.hour.isin(peak_hours)
    peak_hours_original_kwh = float(anomalies_df.loc[peak_mask, "actual"].sum())
    peak_reduction_pct = (
        total_potential_savings_kwh / peak_hours_original_kwh * 100
    ) if peak_hours_original_kwh > 0 else 0.0

    n_days = n_test_hours / 24
    avg_daily_savings_kwh = total_potential_savings_kwh / n_days if n_days > 0 else 0.0

    return {
        "n_recommendations": len(recommendations_df),
        "total_period_kwh": total_period_kwh,
        "total_potential_savings_kwh": total_potential_savings_kwh,
        "pct_of_total_consumption": pct_of_total_consumption,
        "peak_hours_original_kwh": peak_hours_original_kwh,
        "peak_reduction_pct": peak_reduction_pct,
        "avg_daily_savings_kwh": avg_daily_savings_kwh,
        "n_test_days": n_days,
    }


def run_recommend_eval(save: bool = True) -> dict:
    features_path = PROCESSED_DIR / "features.parquet"
    anomalies_path = PROCESSED_DIR / "anomalies.parquet"
    recommendations_path = PROCESSED_DIR / "recommendations.parquet"

    if not anomalies_path.exists():
        raise FileNotFoundError(f"{anomalies_path} not found. Run src/models/anomaly.py first.")

    anomalies_df = pd.read_parquet(anomalies_path)
    if recommendations_path.exists():
        recommendations_df = pd.read_parquet(recommendations_path)
    else:
        recommendations_df = pd.DataFrame(columns=["excess_kw"])  # no recommendations generated

    features_df = load_features()
    train_df, _ = chronological_train_test_split(features_df, test_size=0.2)
    profile = compute_hourly_profile(train_df)
    peak_hours, _ = identify_peak_offpeak_hours(profile)

    result = evaluate_recommendations(recommendations_df, anomalies_df, peak_hours)

    print("=== Recommendation Engine Evaluation (simulated, upper-bound estimate) ===")
    print(f"Recommendations generated: {result['n_recommendations']}")
    print(f"Test period: {result['n_test_days']:.0f} days, {result['total_period_kwh']:.1f} kWh total consumption")
    print(f"Potential savings if ALL recommendations followed: {result['total_potential_savings_kwh']:.2f} kWh "
          f"({result['pct_of_total_consumption']:.2f}% of total consumption)")
    print(f"Average potential savings: {result['avg_daily_savings_kwh']:.3f} kWh/day")
    print(f"Peak-hour consumption: {result['peak_hours_original_kwh']:.1f} kWh")
    print(f"Potential peak-hour reduction: {result['peak_reduction_pct']:.2f}%")

    if save:
        import json
        out_path = PROCESSED_DIR / "recommend_eval.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nSaved evaluation to {out_path}")

    return result


if __name__ == "__main__":
    run_recommend_eval()
