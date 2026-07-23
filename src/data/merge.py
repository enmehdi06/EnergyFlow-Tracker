"""
Merge processed hourly power consumption data with hourly weather data.

Input:
- data/processed/hourly_consumption.parquet  (from preprocess.py)
- data/external/weather_*.parquet             (from fetch_weather.py)

Output:
- data/processed/merged.parquet
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EXTERNAL_DIR = PROJECT_ROOT / "data" / "external"


def find_weather_file(external_dir: Path = EXTERNAL_DIR) -> Path:
    """Locate the weather parquet file produced by fetch_weather.py."""
    candidates = sorted(external_dir.glob("weather_*.parquet"))
    if not candidates:
        raise FileNotFoundError(
            f"No weather_*.parquet file found in {external_dir}. "
            "Run src/data/fetch_weather.py first."
        )
    return candidates[-1]


# Columns that are 0/1 flags, not continuous measurements -- time
# interpolation would produce meaningless fractional values (e.g. 0.4) in
# any small gap, so these are filled with nearest-neighbor instead.
BINARY_WEATHER_COLS = ["is_daylight"]


def merge_power_and_weather(
    power_df: pd.DataFrame, weather_df: pd.DataFrame
) -> pd.DataFrame:
    """Left-join power data with weather data on the hourly timestamp index."""
    merged = power_df.join(weather_df, how="left")

    weather_cols = [c for c in weather_df.columns if c in merged.columns]
    continuous_cols = [c for c in weather_cols if c not in BINARY_WEATHER_COLS]
    binary_cols = [c for c in weather_cols if c in BINARY_WEATHER_COLS]

    if continuous_cols:
        merged[continuous_cols] = merged[continuous_cols].interpolate(
            method="time", limit_direction="both"
        )
    if binary_cols:
        merged[binary_cols] = merged[binary_cols].ffill().bfill()

    return merged


def run_merge(save: bool = True) -> pd.DataFrame:
    power_path = PROCESSED_DIR / "hourly_consumption.parquet"
    if not power_path.exists():
        raise FileNotFoundError(
            f"{power_path} not found. Run src/data/preprocess.py first."
        )

    power_df = pd.read_parquet(power_path)
    weather_df = pd.read_parquet(find_weather_file())

    merged = merge_power_and_weather(power_df, weather_df)

    if save:
        out_path = PROCESSED_DIR / "merged.parquet"
        merged.to_parquet(out_path)
        print(f"Saved merged dataset to {out_path} ({len(merged)} rows)")

    return merged


if __name__ == "__main__":
    run_merge()
