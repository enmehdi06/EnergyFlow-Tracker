"""
Rule-based recommendation engine.

Approach: rule-based, not a black-box optimizer. This is a deliberate
choice, not a shortcut -- recommendations that will actually influence a
household's real behavior need to be auditable and explainable ("why is
it telling me this?"), which a rule-based system gives for free. A more
sophisticated optimization layer can be added later on top of validated
rules, but the rules come first.

Core idea:
1. Learn the household's "typical" hourly consumption profile from the
   TRAINING data (avoid leaking test-period behavior into what counts
   as "typical").
2. From that profile, identify peak hours (most expensive/loaded) and
   off-peak hours (cheapest/least loaded).
3. When the forecasting model flags a point where actual usage is a
   POSITIVE anomaly (higher than expected) during a peak hour, generate
   a concrete recommendation: shift flexible load to a specific
   identified off-peak hour, with an estimated kWh impact.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TARGET_COL = "Global_active_power"


def compute_hourly_profile(df: pd.DataFrame, target_col: str = TARGET_COL) -> pd.Series:
    """Average consumption by hour-of-day (0-23), computed on TRAINING data only."""
    return df.groupby(df.index.hour)[target_col].mean()


def identify_peak_offpeak_hours(
    profile: pd.Series, top_n: int = 3, bottom_n: int = 3
) -> tuple[list[int], list[int]]:
    """Return (peak_hours, offpeak_hours) as lists of hour-of-day integers,
    ranked by the household's own historical average consumption.
    """
    sorted_hours = profile.sort_values(ascending=False)
    peak_hours = sorted_hours.index[:top_n].tolist()
    offpeak_hours = sorted_hours.index[-bottom_n:].tolist()
    return peak_hours, offpeak_hours


@dataclass
class Recommendation:
    timestamp: pd.Timestamp
    hour: int
    actual_kw: float
    typical_kw: float
    excess_kw: float
    suggested_offpeak_hour: int
    message: str


def _nearest_offpeak_hour(current_hour: int, offpeak_hours: list[int]) -> int:
    """Pick the off-peak hour with the smallest 'clock distance' from the
    current hour (wrapping around midnight), so the suggestion is at least
    plausibly close in time rather than an arbitrary off-peak slot.
    """
    def clock_distance(h: int) -> int:
        diff = abs(h - current_hour)
        return min(diff, 24 - diff)

    return min(offpeak_hours, key=clock_distance)


def generate_recommendations(
    anomalies_df: pd.DataFrame,
    profile: pd.Series,
    peak_hours: list[int],
    offpeak_hours: list[int],
) -> list[Recommendation]:
    """anomalies_df must have columns: actual, is_anomaly (from anomaly.py output),
    indexed by timestamp.

    Only POSITIVE anomalies (actual > predicted, i.e. unexpectedly high usage)
    occurring during a peak hour generate a recommendation -- a negative
    anomaly (unexpectedly low usage) or an anomaly outside peak hours has
    nothing useful to suggest shifting.
    """
    recommendations = []

    flagged = anomalies_df[anomalies_df["is_anomaly"]]
    for ts, row in flagged.iterrows():
        hour = ts.hour
        if hour not in peak_hours:
            continue
        if row.get("residual", row["actual"] - row.get("predicted", row["actual"])) <= 0:
            continue  # only recommend on unexpectedly HIGH usage

        typical_kw = float(profile.loc[hour])
        offpeak_hour = _nearest_offpeak_hour(hour, offpeak_hours)
        typical_offpeak_kw = float(profile.loc[offpeak_hour])
        excess_kw = float(row["actual"]) - typical_kw

        message = (
            f"Unusually high usage detected at {hour}:00 "
            f"({row['actual']:.2f} kW vs typical {typical_kw:.2f} kW for this hour). "
            f"This is one of your peak hours. Shifting flexible load "
            f"(e.g. laundry, dishwasher) to around {offpeak_hour}:00 "
            f"(your typical usage there is {typical_offpeak_kw:.2f} kW) "
            f"could reduce peak-hour strain."
        )

        recommendations.append(
            Recommendation(
                timestamp=ts,
                hour=hour,
                actual_kw=float(row["actual"]),
                typical_kw=typical_kw,
                excess_kw=excess_kw,
                suggested_offpeak_hour=offpeak_hour,
                message=message,
            )
        )

    return recommendations


def run_recommendation_engine(save: bool = True) -> pd.DataFrame:
    features_path = PROCESSED_DIR / "features.parquet"
    anomalies_path = PROCESSED_DIR / "anomalies.parquet"

    if not features_path.exists():
        raise FileNotFoundError(f"{features_path} not found. Run src/features/build_features.py first.")
    if not anomalies_path.exists():
        raise FileNotFoundError(f"{anomalies_path} not found. Run src/models/anomaly.py first.")

    features_df = pd.read_parquet(features_path)
    anomalies_df = pd.read_parquet(anomalies_path)

    # Rebuild the same chronological train slice used everywhere else, so
    # the "typical" profile reflects only what the model was trained on.
    from evaluate import chronological_train_test_split

    train_df, _ = chronological_train_test_split(features_df, test_size=0.2)

    profile = compute_hourly_profile(train_df)
    peak_hours, offpeak_hours = identify_peak_offpeak_hours(profile)
    print(f"Peak hours: {peak_hours}  |  Off-peak hours: {offpeak_hours}")

    recommendations = generate_recommendations(anomalies_df, profile, peak_hours, offpeak_hours)
    print(f"Generated {len(recommendations)} recommendations from {int(anomalies_df['is_anomaly'].sum())} total anomalies.")

    result_df = pd.DataFrame([r.__dict__ for r in recommendations])

    if save and not result_df.empty:
        out_path = PROCESSED_DIR / "recommendations.parquet"
        result_df.to_parquet(out_path)
        print(f"Saved recommendations to {out_path}")

    return result_df


if __name__ == "__main__":
    run_recommendation_engine()
