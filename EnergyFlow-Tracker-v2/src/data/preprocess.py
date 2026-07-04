"""
Preprocessing pipeline for the household power consumption data.

Steps:
1. Handle missing values (short gaps -> interpolate, long gaps -> left as NaN)
2. Resample from minute-level to hourly (reduces noise, matches weather data granularity)
3. Basic sanity checks (no negative power, no impossible voltage values)
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def report_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return the count and percentage of missing values per column."""
    missing_count = df.isna().sum()
    missing_pct = (missing_count / len(df) * 100).round(2)
    return pd.DataFrame({"missing_count": missing_count, "missing_pct": missing_pct})


def handle_missing_values(df: pd.DataFrame, max_gap_minutes: int = 60) -> pd.DataFrame:
    """Interpolate short gaps in the minute-level data; leave longer gaps as NaN
    so they are not silently fabricated (important for anomaly detection later,
    since we don't want interpolated values masquerading as real readings).
    """
    df = df.copy()
    limit = max_gap_minutes
    for col in df.select_dtypes(include="number").columns:
        df[col] = df[col].interpolate(method="time", limit=limit, limit_direction="both")
    return df


def resample_to_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Resample minute-level data to hourly means."""
    hourly = df.resample("1h").mean()
    return hourly


def sanity_check(df: pd.DataFrame) -> None:
    """Raise if the data contains physically impossible values."""
    if (df["Global_active_power"] < 0).any():
        raise ValueError("Found negative Global_active_power values.")
    if "Voltage" in df.columns and ((df["Voltage"] < 150) | (df["Voltage"] > 280)).any():
        print("Warning: some Voltage readings are outside the typical 150-280V range.")


def run_pipeline(raw_df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    print("Missing values before cleaning:")
    print(report_missing_values(raw_df))

    cleaned = handle_missing_values(raw_df)
    hourly = resample_to_hourly(cleaned)
    sanity_check(hourly)

    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        out_path = PROCESSED_DIR / "hourly_consumption.parquet"
        hourly.to_parquet(out_path)
        print(f"Saved processed data to {out_path}")

    return hourly


if __name__ == "__main__":
    from make_dataset import RAW_DIR, load_raw_data

    raw = load_raw_data(RAW_DIR / "household_power_consumption.txt")
    run_pipeline(raw)
